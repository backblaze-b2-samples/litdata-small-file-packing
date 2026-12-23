import hashlib
import re
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from .catalog import OWNER, RUN, Catalog
from .local_files import hash_file
from .storage import B2Storage, InputError, StorageError, encode_json, load_config


def publish_run(
    catalog: Catalog, dataset: str, record: dict, files: Mapping[str, bytes | Path], *,
    before_publish: Callable[[dict], None] | None = None,
) -> dict:
    kind = record.get("kind")
    if not isinstance(kind, str):
        raise InputError("Set the run kind, such as benchmark or training.")
    created = datetime.now(UTC)
    identifier = f"{kind}-{created:%Y%m%dT%H%M%S.%fZ}"
    scope = catalog.run_scope(dataset, identifier)
    names = sorted(files)
    if {RUN, OWNER}.intersection(names):
        raise InputError("The run receipt and owner marker names are reserved.")
    inventory = {}
    for name in names:
        catalog.storage.require_write_key(scope.prefix + name)
        body = files[name]
        if isinstance(body, Path):
            with body.open("rb") as file:
                size, digest = hash_file(file)
        elif isinstance(body, bytes):
            size, digest = len(body), hashlib.sha256(body).hexdigest()
        else:
            raise InputError(f"Run file {name!r} must be bytes or a local Path.")
        inventory[name] = {"size": size, "sha256": digest}
    receipt = {
        **record, "dataset": dataset, "run": identifier, "prefix": scope.prefix,
        "created_at": created.isoformat(), "files": inventory,
    }
    try:
        encoded = encode_json(receipt)
    except (TypeError, ValueError):
        raise InputError("The run record must contain valid JSON values.") from None
    if before_publish is not None:
        before_publish(receipt)
    storage = catalog.storage
    catalog.write_owner(scope, [RUN, *names])
    for name in names:
        body = files[name]
        key = scope.prefix + name
        if isinstance(body, Path):
            with body.open("rb") as file:
                storage.upload_file(key, file, scope=scope.prefix)
        else:
            storage.put_bytes(key, body, content_type="application/octet-stream", scope=scope.prefix)
        expected = inventory[name]
        with storage.open_read(key, scope=scope.prefix, expected_size=expected["size"]) as actual:
            if actual is None or hash_file(actual) != (expected["size"], expected["sha256"]):
                raise StorageError(f"Run file {name!r} failed SHA-256 readback under prefix {scope.prefix!r}.")
    storage.put_bytes(scope.prefix + RUN, encoded, content_type="application/json", scope=scope.prefix)
    return receipt


def read_run_file(dataset: str, run: str, name: str = RUN, *, prefix: str | None = None) -> bytes:
    """Read the receipt or a declared file from a completed run."""
    storage = B2Storage(load_config(prefix))
    catalog = Catalog(storage)
    scope = catalog.run_scope(dataset, run)
    owner = catalog.read_owner(scope)
    if owner is None or name not in owner["objects"]:
        raise InputError(f"Run file {name!r} is not owned under prefix {scope.prefix!r}.")
    if name == RUN:
        body = storage.read_bytes(scope.prefix + RUN, scope=scope.prefix)
        if body is None:
            raise StorageError(f"Run receipt is missing under prefix {scope.prefix!r}.")
        return body
    receipt = storage.read_json(scope.prefix + RUN, scope=scope.prefix)
    if receipt is None:
        raise InputError(f"No completed run under prefix {scope.prefix!r}.")
    files = receipt.get("files")
    entry = files.get(name) if isinstance(files, dict) else None
    if not isinstance(entry, dict):
        entry = {}
    size, digest = entry.get("size"), entry.get("sha256")
    if type(size) is not int or size < 0 or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise StorageError(f"Run file {name!r} has no valid size and SHA-256 in the receipt.")
    with storage.open_read(scope.prefix + name, scope=scope.prefix, expected_size=size) as data:
        if data is None:
            raise StorageError(f"Run file {name!r} is missing under prefix {scope.prefix!r}.")
        body = data.read(size + 1)
    if len(body) != size or hashlib.sha256(body).hexdigest() != digest:
        raise StorageError(f"Run file {name!r} failed size or SHA-256 verification under prefix {scope.prefix!r}.")
    return body
