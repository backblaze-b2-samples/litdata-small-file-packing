import hashlib
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from .catalog import Catalog
from .comparison import Progress, _compare, _parse_cache_limit, _resolve_sources, _validate_options
from .integrity import RESERVED_FIELDS, group_checksum, packed_checksum
from .local_files import export_files
from .runs import publish_run
from .storage import StorageError, encode_json


def _hash_file(data: bytes) -> tuple[int, str]:
    return len(data), hashlib.sha256(data).hexdigest()


def _hash_raw(files: dict[str, bytes]) -> list[tuple[int, str]]:
    return [_hash_file(data) for data in files.values()]


def _hash_default(item: dict) -> list[tuple[int, str]]:
    return [_hash_file(item["data"])]


def _hash_custom(item: dict) -> str:
    # The reader verifies the reserved fields separately.
    fields = {name: value for name, value in item.items() if name not in RESERVED_FIELDS}
    return packed_checksum(fields)


class _VerifyRead:
    def __init__(self, source: str, rows: list[dict], custom: bool, prefix: str):
        self.source, self.rows, self.custom, self.prefix = source, rows, custom, prefix
        self.checksums = [b""] * len(rows)

    def __call__(self, indices: tuple[int, ...], batch: list) -> None:
        for index, result in zip(indices, batch, strict=True):
            entry = self.rows[index]
            if self.custom and self.source == "packed":
                checksum = result
                if checksum != entry.get("packed_checksum"):
                    raise StorageError(
                        f"Item {index:,} failed packed checksum verification under prefix {self.prefix!r}. Repack the dataset."
                    )
            else:
                files = entry["files"]
                if len(result) != len(files):
                    raise StorageError(f"Item {index:,} did not include every file in the manifest under prefix {self.prefix!r}.")
                observed = []
                for file, (size, sha256) in zip(files, result, strict=True):
                    if size != file["size"] or sha256 != file["sha256"]:
                        raise StorageError(
                            f"{self.source.title()} file {file['path']!r} differs from the manifest size or SHA-256. "
                            f"Restore the source under prefix {self.prefix!r} or repack the dataset."
                        )
                    observed.append({"path": file["path"], "size": size, "sha256": sha256})
                checksum = group_checksum(observed)
            self.checksums[index] = bytes.fromhex(checksum)


def _markdown(record: dict) -> bytes:
    packed, raw = record["packed"], record["raw"]
    packed_count, raw_count = packed["requests"]["count"], raw["requests"]["count"]
    request_comparison = ("the same number of" if packed_count == raw_count else
                          "fewer" if packed_count < raw_count else "more")
    packed_time, raw_time = packed["median_seconds"], raw["median_seconds"]
    time_comparison = ("took the same time" if packed_time == raw_time else
                       "finished faster" if packed_time < raw_time else "finished more slowly")
    basis = "Based on estimated request counts, " if any(
        data["requests"]["label"] == "estimated" for data in (packed, raw)
    ) else "Across the measured reads, "
    options = record["configuration"]
    limit = options["cache_limit_bytes"]
    peak = max(run["peak_cache_bytes"] for run in packed["runs"])
    fit = "fit within the limit" if packed["bytes"] <= limit else "exceeded the limit"
    order = ", ".join(source.title() for source in record["read_order"])
    lines = [
        "# B2 read comparison", "",
        f"{basis}the median packed read used {request_comparison} HTTP requests and {time_comparison}.", "",
        f"Read order: {order}. Each read started without a client data cache.",
        f"Packed reader processes: {options['packed_workers']:,}. Batch size: {options['packed_batch_size']:,}.",
        f"Raw reader processes: {options['raw_workers']:,}. Download threads per reader: {options['raw_threads']:,}. "
        f"Batch size: {options['raw_batch_size']:,}.",
        f"Repetitions per source: {options['repeats']:,}. Shuffle is disabled.",
        f"Cooldown: {options['cooldown']:g} seconds before the first read and every read immediately after a raw read. "
        + options["cooldown_reason"],
        "Elapsed time includes checksum verification. Bytes are materialized data, including the packed index.", "",
        f"The packed dataset uses {packed['bytes']:,} bytes and {fit} of {limit:,} bytes. "
        f"Peak sampled cache across packed reads: {peak:,} bytes. The raw reader keeps no data on disk.", "",
        "| Read | Items | Bytes | Median seconds | Seconds range | Median HTTP requests |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for side in ("packed", "raw"):
        data = record[side]
        requests = data["requests"]
        low, high = data["range_seconds"]
        lines.append(
            f"| {side.title()} | {data['items']:,} | {data['bytes']:,} | {data['median_seconds']:.3f} | "
            f"{low:.3f} to {high:.3f} | {requests['count']:,} ({requests['label']}) |"
        )
    lines += [
        "", "| Read | Cooldown (s) | Total (s) | Opening (s) | Waiting for data (s) | Consuming (s) | HTTP requests | "
        "Extra attempts | Peak cache bytes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    runs = {side: iter(record[side]["runs"]) for side in ("packed", "raw")}
    for side in record["read_order"]:
        run = next(runs[side])
        requests = run["requests"]
        extra = requests["extra_attempts"]
        extra = "Unavailable" if extra is None else f"{extra:,}"
        lines.append(
            f"| {side.title()} | {run['cooldown_seconds']:g} | {run['seconds_total']:.3f} | {run['seconds_open']:.3f} | "
            f"{run['seconds_wait']:.3f} | {run['seconds_consume']:.3f} | {requests['count']:,} ({requests['label']}) | "
            f"{extra} | {run['peak_cache_bytes']:,} |"
        )
    chunks = packed["chunks"]
    lines += [
        "", f"The packed read shows {packed_count - chunks:,} more requests than its {chunks:,} chunks because "
        "it includes an index GET, one HEAD per chunk, and additional range GETs for large chunks "
        "(measured counts also include any retries).",
        "", "Extra raw attempts are measured HTTP attempts minus the number of source files.",
        f"Packed prefix {record['packed_prefix']!r}. {packed['requests']['method']}",
        f"Raw prefix {record['raw_prefix']!r}. {raw['requests']['method']}", "",
        record["verification"]["summary"], "",
        f"Packed SHA-256 {packed['sha256']}", f"Raw SHA-256 {raw['sha256']}", "",
    ]
    return "\n".join(lines).encode("utf-8")


def benchmark(
    catalog: Catalog, dataset: str, version: str | None, *, packed_workers: int, raw_workers: int, raw_threads: int,
    repeats: int, cooldown: float, report_dir: Path, note: Callable[[str], None], report: Progress,
    cache_limit: str | int | None = None,
) -> dict:
    options = {
        "packed_workers": packed_workers, "raw_workers": raw_workers, "raw_threads": raw_threads,
        "repeats": repeats, "cooldown": cooldown,
    }
    _validate_options(options)
    limit = _parse_cache_limit(cache_limit) if cache_limit is not None else None
    report_dir.mkdir(parents=True, exist_ok=True)
    # The final directory name comes from the run receipt.
    with TemporaryDirectory(dir=report_dir):
        pass
    sources = _resolve_sources(catalog, dataset, version)
    custom = sources.receipt.get("custom", False)
    checks = {"packed": [], "raw": []}

    def make_consumer(source: str) -> _VerifyRead:
        prefix = sources.scope.prefix if source == "packed" else sources.raw_prefix
        verification = _VerifyRead(source, sources.rows, custom, prefix)
        checks[source].append(verification)
        return verification

    record = _compare(
        sources, batch_size=None, seed=42, shuffle=False, from_packed=_hash_custom if custom else _hash_default,
        from_raw=_hash_raw, collate=list, make_consumer=make_consumer, note=note, report=report,
        options=options, cache_limit=limit,
    )
    for side, verifications in checks.items():
        summary = record[side]
        for result, verification in zip(summary["runs"], verifications, strict=True):
            result["sha256"] = hashlib.sha256(b"".join(verification.checksums)).hexdigest()
        first = summary["runs"][0]
        summary.update(
            items=first["items"], bytes=first["bytes"], seconds=summary["median_seconds"], sha256=first["sha256"],
        )
        attribute = "chunks" if side == "packed" else "objects"
        summary[attribute] = first[attribute]
    if not custom and record["packed"]["sha256"] != record["raw"]["sha256"]:
        raise StorageError("The full packed and raw read digests differ. Restore the source or repack the dataset.")
    record.update(kind="benchmark", verification={
        "mode": "independent" if custom else "raw_digest_match",
        "summary": (
            "Custom item payloads and raw files were verified independently. "
            "The packed read matches every manifest packed_checksum, and the raw read matches every raw file hash."
            if custom else "Verified matching raw-file digests over every item."
        ),
    })
    markdown = _markdown(record)

    def write_reports(receipt: dict) -> None:
        run = receipt["run"]
        export_files(report_dir, {
            f"{run}/run.json": encode_json(receipt, indent=2) + b"\n",
            f"{run}/benchmark.md": markdown,
        })

    receipt = publish_run(catalog, dataset, record, {"benchmark.md": markdown}, before_publish=write_reports)
    return {**receipt, "report_dir": str((report_dir / receipt["run"]).absolute())}
