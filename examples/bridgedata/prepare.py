"""Decode verified local BridgeData shards into step folders."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import catalog, rlds
from ._cli import emit
from .catalog import BridgeDataError, BridgeShard
from .item import CAMERA_FILES, STEP_FLAGS, canonical_step_json

PLACEHOLDER_JPEG_BYTES = 1651
PLACEHOLDER_JPEG_SHA256 = "4e207474f920185432bbf3c9a1701c25fba703ebbaabc4aabf4c7c2ca0609309"


def _write_step(folder: Path, shard: BridgeShard, record: int, step: rlds.RldsStep) -> None:
    folder.mkdir()
    slots = []
    for slot, body in enumerate((step.image_0, step.image_1, step.image_2, step.image_3)):
        if len(body) == PLACEHOLDER_JPEG_BYTES and sha256(body).hexdigest() == PLACEHOLDER_JPEG_SHA256:
            continue
        (folder / CAMERA_FILES[slot]).write_bytes(body)
        slots.append(slot)
    metadata = {
        "episode": f"{shard.name}#{record}", "step": step.index, "shard": shard.name, "record": record,
        "instruction": step.instruction, "state": step.state, "action": step.action,
        **{flag: getattr(step, flag) for flag in STEP_FLAGS}, "camera_slots": slots,
    }
    (folder / "step.json").write_bytes(canonical_step_json(metadata))


def prepare_shards(shards: tuple[BridgeShard, ...], output_dir: Path, *, cache_dir: Path | None = None) -> int:
    """Publish a complete directory after verifying and decoding every selected shard."""
    if output_dir.is_symlink() or (
        output_dir.exists() and (not output_dir.is_dir() or next(output_dir.iterdir(), None) is not None)
    ):
        raise BridgeDataError("The output directory must be empty or absent")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    index = 0
    width = max(6, len(str(sum(shard.steps for shard in shards) - 1)))
    # Build beside the destination so publishing the complete directory is one rename.
    with TemporaryDirectory(prefix=".bridgedata-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        for number, shard in enumerate(shards, start=1):
            emit(f"[{number}/{len(shards)}] Verifying and decoding {shard.name}", progress=True)
            path = catalog.shard_path(cache_dir if cache_dir is not None else catalog.CACHE_DIR, shard)
            try:
                catalog.verify_shard(path, shard)
            except FileNotFoundError:
                raise BridgeDataError(f"Verified shard is missing: {shard.name}") from None
            start = index
            episodes = 0
            for episode in rlds.iter_shard(path, include_file_path=False):
                episodes += 1
                for step in episode.steps:
                    _write_step(staging / f"{index:0{width}d}", shard, episode.record_ordinal, step)
                    index += 1
            if (episodes, index - start) != (shard.episodes, shard.steps):
                raise BridgeDataError("BridgeData shard differs from its pinned episode or step count")
        staging.rename(output_dir)
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="Empty or new step directory")
    parser.add_argument("--shards", type=int, default=catalog.DEFAULT_SHARD_COUNT, help="Number of catalog shards")
    parser.add_argument("--cache-dir", type=Path, default=catalog.CACHE_DIR, help="Directory for verified shards")
    args = parser.parse_args(argv)
    try:
        shards = catalog.select_shards(args.shards)
        steps = prepare_shards(shards, args.output_dir, cache_dir=args.cache_dir)
    except (BridgeDataError, rlds.RldsFormatError, OSError) as error:
        emit(f"Prepare failed: {error}", progress=True)
        return 1
    except ValueError as error:
        emit(str(error), progress=True)
        return 2
    except KeyboardInterrupt:
        emit("Preparation interrupted", progress=True)
        return 130
    emit(f"Prepared {steps:,} steps in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
