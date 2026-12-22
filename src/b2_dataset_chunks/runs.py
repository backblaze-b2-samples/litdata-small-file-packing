from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from .catalog import OWNER, RUN, Catalog
from .storage import B2Storage, InputError, StorageError, encode_json, load_config


def save_run(
    dataset: str, record: dict, files: Mapping[str, bytes | Path], *, prefix: str | None = None,
) -> dict:
    """Publish report files before the completed run receipt."""
    return publish_run(Catalog(B2Storage(load_config(prefix))), dataset, record, files)


def publish_run(catalog: Catalog, dataset: str, record: dict, files: Mapping[str, bytes | Path]) -> dict:
    kind = record.get("kind")
    if not isinstance(kind, str):
        raise InputError("Set the run kind, such as benchmark or training.")
    created = datetime.now(UTC)
    identifier = f"{kind}-{created:%Y%m%dT%H%M%S.%fZ}"
    scope = catalog.run_scope(dataset, identifier)
    names = sorted(files)
    if {RUN, OWNER}.intersection(names):
        raise InputError("The run receipt and owner marker names are reserved.")
    for name in names:
        catalog.storage.require_write_key(scope.prefix + name)
        if not isinstance(files[name], (bytes, Path)):
            raise InputError(f"Run file {name!r} must be bytes or a local Path.")
    receipt = {
        **record, "dataset": dataset, "run": identifier, "prefix": scope.prefix,
        "created_at": created.isoformat(), "files": names,
    }
    try:
        encoded = encode_json(receipt)
    except (TypeError, ValueError):
        raise InputError("The run record must contain valid JSON values.") from None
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
    if name != RUN and storage.head(scope.prefix + RUN, scope=scope.prefix) is None:
        raise InputError(f"No completed run under prefix {scope.prefix!r}.")
    body = storage.read_bytes(scope.prefix + name, scope=scope.prefix)
    if body is None:
        raise StorageError(f"Run file {name!r} is missing under prefix {scope.prefix!r}.")
    return body
