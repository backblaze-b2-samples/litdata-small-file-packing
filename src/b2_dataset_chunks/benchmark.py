import hashlib
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .catalog import INDEX, Catalog, Scope
from .integrity import group_checksum, read_manifest, verify_item
from .litdata_io import open_verified_version
from .local_files import export_files, hash_file
from .request_log import summarize_attempts
from .runs import publish_run
from .storage import (
    UPLOAD_WORKERS,
    B2Storage,
    InputError,
    StorageError,
    encode_json,
    normalize_prefix,
    transfer_many,
)

Progress = Callable[[str, int, int, int, int | None], None]
_PART_BYTES = 8 * 1024 * 1024
_PACKED_ESTIMATE = "One index GET, one HEAD per chunk, and one GET per 8 MiB part. Retries excluded."
_RAW_ESTIMATE = "One logical GET per raw object. Retries excluded."


def _digest(checksums: list[str]) -> str:
    digest = hashlib.sha256()
    for checksum in checksums:
        digest.update(bytes.fromhex(checksum))
    return digest.hexdigest()


def _inventory(manifest: dict) -> list[dict]:
    inventory: dict[str, dict] = {}
    for position, entry in enumerate(manifest["items"]):
        if not isinstance(entry, dict) or entry.get("index") != position or not entry.get("files"):
            raise StorageError("The packed manifest has an invalid item position or inventory.")
        for file in entry["files"]:
            if (
                not isinstance(file, dict) or file.keys() != {"path", "size", "sha256"}
                or not isinstance(file["path"], str) or file["path"] in inventory
                or type(file["size"]) is not int or file["size"] < 0
                or not isinstance(file["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", file["sha256"])
            ):
                raise StorageError("The packed manifest has an invalid or repeated raw file.")
            inventory[file["path"]] = file
        if group_checksum(entry["files"]) != entry.get("checksum"):
            raise StorageError("A raw group in the packed manifest has an invalid checksum.")
    return list(inventory.values())


def _identity_batch(batch: list[dict]) -> list[dict]:
    return batch


def _original_bytes_available(item: dict, files: list[dict]) -> bool:
    observed = Counter(
        (len(value), hashlib.sha256(value).hexdigest())
        for value in item.values() if type(value) is bytes
    )
    expected = Counter((file["size"], file["sha256"]) for file in files)
    return expected <= observed


def _packed_read(
    storage: B2Storage, scope: Scope, receipt: dict, manifest: dict, workers: int, report: Progress,
) -> tuple[dict, bool]:
    from litdata import StreamingDataLoader

    entries = manifest["items"]
    custom = receipt.get("custom", False)
    raw_bytes = sum(file["size"] for entry in entries for file in entry["files"])
    report("Packed read", 0, len(entries), 0, raw_bytes)
    started = perf_counter()
    reader = open_verified_version(storage, scope, receipt, shuffle=False, drop_last=False)
    batch_size = min(16, max(1, len(entries) // workers))
    loader = StreamingDataLoader(
        reader, batch_size=batch_size, num_workers=workers if workers > 1 else 0,
        multiprocessing_context="spawn" if workers > 1 else None, collate_fn=_identity_batch,
    )
    original: dict[int, str] = {}
    transformed: dict[int, str] = {}
    seen: set[int] = set()
    checked_bytes = 0
    for batch in loader:
        for item in batch:
            position = item.get("index")
            if type(position) is not int or not 0 <= position < len(entries) or position in seen:
                raise StorageError("The packed read yielded an invalid or repeated item index.")
            entry = entries[position]
            files = entry["files"]
            verify_item(item, entry, custom=custom)
            if not custom or _original_bytes_available(item, files):
                original[position] = group_checksum(files)
            if custom:
                transformed[position] = item["packed_checksum"]
            seen.add(position)
            checked_bytes += sum(file["size"] for file in files)
        report("Packed read", len(seen), len(entries), checked_bytes, raw_bytes)
    elapsed = perf_counter() - started
    if len(seen) != len(entries):
        raise StorageError("The packed read did not yield every item exactly once.")
    portable = len(original) == len(entries)
    proven = original if portable else transformed
    chunks = reader.packed_chunks
    index_bytes = reader.packed_index_bytes
    expected = [("GET", scope.prefix + INDEX)]
    for name in chunks:
        expected.extend((method, scope.prefix + name) for method in ("HEAD", "GET"))
    estimate = 1 + sum(1 + (size + _PART_BYTES - 1) // _PART_BYTES for size in chunks.values())
    assert storage.config.request_log is not None
    counts = summarize_attempts(storage.config.request_log, expected, estimate, _PACKED_ESTIMATE)
    return {
        "items": len(seen), "chunks": len(chunks), "bytes": index_bytes + sum(chunks.values()),
        "seconds": elapsed, "sha256": _digest([proven[position] for position in range(len(entries))]),
        "requests": counts,
    }, portable


def _raw_read(
    storage: B2Storage, prefix: str, manifest: dict, inventory: list[dict], report: Progress,
) -> dict:
    observed = {}
    total = sum(file["size"] for file in inventory)
    count = len(inventory)

    def read(file: dict) -> int:
        with storage.open_read(prefix + file["path"], scope=prefix) as stream:
            if stream is None:
                raise StorageError(f"Raw file {file['path']!r} is missing under prefix {prefix!r}.")
            size, checksum = hash_file(stream)
        if size != file["size"] or checksum != file["sha256"]:
            raise StorageError(f"Raw file {file['path']!r} does not match the manifest size or SHA-256.")
        observed[file["path"]] = {"path": file["path"], "size": size, "sha256": checksum}
        return size

    report("Raw read", 0, count, 0, total)
    started = perf_counter()
    transfer_many(inventory, read, lambda n, size: report("Raw read", n, count, size, total))
    elapsed = perf_counter() - started
    checksums = [group_checksum([observed[file["path"]] for file in entry["files"]]) for entry in manifest["items"]]
    assert storage.config.request_log is not None
    counts = summarize_attempts(
        storage.config.request_log, (("GET", prefix + file["path"]) for file in inventory),
        count, _RAW_ESTIMATE,
    )
    return {
        "items": len(checksums), "objects": count, "bytes": sum(file["size"] for file in observed.values()),
        "seconds": elapsed, "sha256": _digest(checksums), "requests": counts,
    }


def _markdown(record: dict) -> bytes:
    packed, raw = record["packed"], record["raw"]
    packed_count, raw_count = packed["requests"]["count"], raw["requests"]["count"]
    request_comparison = ("the same number of" if packed_count == raw_count else
                          "fewer" if packed_count < raw_count else "more")
    time_comparison = ("took the same time" if packed["seconds"] == raw["seconds"] else
                       "finished faster" if packed["seconds"] < raw["seconds"] else "finished more slowly")
    basis = "Based on estimated request counts, " if any(
        data["requests"]["label"] == "estimated" for data in (packed, raw)
    ) else "In this run, "
    chunks = packed["chunks"]
    lines = [
        "# B2 read comparison", "",
        f"{basis}the packed read used {request_comparison} HTTP requests and {time_comparison}.", "",
        "Packed first, then raw. Both reads started without a client data cache.",
        record["parallelism"],
        "Elapsed time includes checksum verification. Bytes are materialized data, including the packed index.", "",
        "| Read | Items | Bytes | Seconds | HTTP requests |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for side in ("packed", "raw"):
        data = record[side]
        requests = data["requests"]
        lines.append(
            f"| {side.title()} | {data['items']:,} | {data['bytes']:,} | {data['seconds']:.3f} | "
            f"{requests['count']:,} ({requests['label']}) |"
        )
    lines += [
        "", f"The packed read shows {packed_count - chunks:,} more requests than its {chunks:,} chunks because "
        "it includes an index GET, one HEAD per chunk, and additional range GETs for large chunks "
        "(measured counts also include any retries).",
        "", f"Packed prefix {record['packed_prefix']!r}. {packed['requests']['method']}",
        f"Raw prefix {record['raw_prefix']!r}. {record['raw']['requests']['method']}", "",
        record["verification"]["summary"], "",
        f"Packed SHA-256 {record['packed']['sha256']}",
        f"Raw SHA-256 {record['raw']['sha256']}", "",
    ]
    return "\n".join(lines).encode("utf-8")


def benchmark(
    catalog: Catalog, dataset: str, version: str | None, *, workers: int, report_dir: Path,
    note: Callable[[str], None], report: Progress,
) -> dict:
    scope, receipt = catalog.resolve_version_record(dataset, version)
    source = receipt.get("source") or {}
    if not isinstance(source, dict):
        raise StorageError("The version has an invalid raw source.")
    if source.get("kind") == "folder":
        raise InputError("This version was packed from a folder and has no raw objects in B2. Upload and pack to compare reads.")
    raw_prefix = source.get("prefix")
    if source.get("kind") not in {"raw", "prefix"} or not isinstance(raw_prefix, str):
        raise InputError("The version has no recorded B2 raw source.")
    raw_prefix = normalize_prefix(raw_prefix)
    manifest = read_manifest(catalog.storage, scope.prefix, receipt)
    inventory = _inventory(manifest)
    if not inventory:
        raise StorageError("The packed manifest has no raw files.")
    parallel = min(workers, len(manifest["items"]))
    base = catalog.storage.config
    with TemporaryDirectory(prefix="b2-compare-") as scratch:
        root = Path(scratch)
        note(f"Reading packed version {scope.name} first under prefix {scope.prefix!r}.")
        packed, portable = _packed_read(
            B2Storage(replace(base, request_log=root / "packed.log")), scope, receipt, manifest, parallel, report,
        )
        note(f"Reading {len(inventory):,} raw objects under prefix {raw_prefix!r}.")
        raw = _raw_read(
            B2Storage(replace(base, request_log=root / "raw.log")), raw_prefix, manifest, inventory, report,
        )
    if portable and packed["sha256"] != raw["sha256"]:
        raise StorageError("The full packed and raw read digests differ.")
    verification = {
        "mode": "raw_digest_match" if portable else "independent",
        "summary": (
            "Verified matching raw-file digests over every item." if portable else
            "The item function changed or left out original bytes, so the packed and raw reads were verified independently. "
            "The packed read matches every manifest packed_checksum, and the raw read matches every raw file hash."
        ),
    }
    record = {
        "kind": "benchmark", "version": scope.name, "packed_prefix": scope.prefix, "raw_prefix": raw_prefix,
        "read_order": ["packed", "raw"], "packed": packed, "raw": raw, "verification": verification,
        "parallelism": (
            f"The packed read used {parallel:,} LitData worker(s) with chunk prefetch. "
            f"The raw read used up to {UPLOAD_WORKERS} concurrent GETs."
        ),
    }
    markdown = _markdown(record)

    def write_reports(receipt: dict) -> None:
        run = receipt["run"]
        export_files(report_dir, {
            f"{run}/benchmark.json": encode_json(receipt, indent=2) + b"\n",
            f"{run}/benchmark.md": markdown,
        })

    receipt = publish_run(catalog, dataset, record, {"benchmark.md": markdown}, before_publish=write_reports)
    return {**receipt, "report_dir": str((report_dir / receipt["run"]).absolute())}
