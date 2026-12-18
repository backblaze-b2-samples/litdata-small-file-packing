"""Stage verified BridgeData frames and write the dataset's raw B2 objects."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from itertools import batched
from pathlib import Path

from app.repo import b2_bulk, bridgedata
from app.types.bridgedata import (
    DEFAULT_SELECTION,
    FRAME_PATH,
    BridgeInventory,
    BridgeManifestItem,
    BridgeSelection,
)


@dataclass(frozen=True)
class BridgeImport:
    selection: BridgeSelection | None = DEFAULT_SELECTION
    frame_budget: int | None = None


@dataclass(frozen=True)
class StageTiming:
    seconds: float
    bytes: int
    objects: int


@dataclass(frozen=True)
class BridgePreparation:
    inventory: BridgeInventory
    download: StageTiming
    upload: StageTiming
    pack: StageTiming


def stage_frames(
    source: bridgedata.BridgeDataSource, inventory: BridgeInventory, raw_prefix: str,
    staging: Path, on_done: Callable[[int], None],
) -> list[dict]:
    manifest: list[dict] = []
    for episode in inventory.episodes:
        task = source.language(episode)
        for batch in batched(episode.frames, bridgedata.CONCURRENCY):
            for frame, body in zip(batch, source.download_batch(batch), strict=True):
                key = raw_prefix + frame.path
                local = staging / key
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(body)
                entry = BridgeManifestItem(
                    index=len(manifest), upstream_path=frame.path, episode=episode.path, step=frame.step,
                    task=task, raw_key=key, byte_size=len(body), sha256=sha256(body).hexdigest(),
                )
                manifest.append(dict(entry))
                on_done(len(manifest))
    return manifest


def verified_frame(entry: dict, staging: Path) -> bytes:
    key, path = entry["raw_key"], entry["upstream_path"]
    frame = FRAME_PATH.fullmatch(path)
    if (
        frame is None or not key.endswith("/" + path) or Path(key).is_absolute()
        or any(part in ("", ".", "..") for part in key.split("/"))
        or entry["episode"] != path.split("/images0/", 1)[0] or entry["step"] != int(frame[1])
    ):
        raise ValueError("BridgeData raw manifest contains an invalid frame path")
    body = (staging / key).read_bytes()
    if len(body) != entry["byte_size"] or sha256(body).hexdigest() != entry["sha256"]:
        raise ValueError(f"BridgeData item {entry['index']} failed SHA-256 verification")
    return body


def measure_upload(
    manifest: list[dict], staging: Path, total_bytes: int, progress: Callable[[float], None],
) -> StageTiming:
    started = time.perf_counter()
    count = len(manifest)
    uploads = ((e["raw_key"], verified_frame(e, staging), "image/jpeg") for e in manifest)
    b2_bulk.put_many(uploads, concurrency=16, on_done=lambda n: progress(0.45 + 0.15 * n / count))
    return StageTiming(time.perf_counter() - started, total_bytes, count)


def manifest_keys(entry: dict, raw_prefix: str | None = None) -> list[str]:
    if "raw_key" not in entry:
        return entry["keys"]
    path = entry["upstream_path"]
    if not raw_prefix or not FRAME_PATH.fullmatch(path) or entry["raw_key"] != raw_prefix + path:
        raise ValueError("BridgeData raw manifest contains an invalid frame key")
    return [entry["raw_key"]]
