"""Turn one prepared step folder into a flat item for packing."""

import json
from math import isfinite
from pathlib import Path

CAMERA_FILES = tuple(f"image_{slot}.jpg" for slot in range(4))
STEP_FLAGS = ("is_first", "is_last", "is_terminal")
_TEXT_FIELDS = ("episode", "shard", "instruction")
_INT_FIELDS = ("step", "record")
_VECTORS = ("state", "action")
ITEM_TYPES = {
    **dict.fromkeys(_TEXT_FIELDS, str),
    **dict.fromkeys((*_INT_FIELDS, *STEP_FLAGS, "camera_mask"), int),
    **{f"{field}_{i}": float for field in _VECTORS for i in range(7)},
    **{f"image_{i}": bytes for i in range(len(CAMERA_FILES))},
}


def build_item(files: list[Path]) -> dict:
    """Keep original JPEG bytes and flatten the metadata into scalar fields."""
    paths = {path.name: path for path in files}
    if len(paths) != len(files) or "step.json" not in paths or paths.keys() - {"step.json", *CAMERA_FILES}:
        raise ValueError("Expected step.json and at most one file per camera")
    raw_metadata = paths["step.json"].read_bytes()
    metadata = json.loads(raw_metadata)
    item = {}
    for fields, field_type in ((_TEXT_FIELDS, str), (_INT_FIELDS, int), (STEP_FLAGS, bool)):
        for field in fields:
            value = metadata[field]
            if type(value) is not field_type:
                raise ValueError(f"Unexpected type for {field} in step.json")
            item[field] = int(value) if field_type is bool else value
    for field in _VECTORS:
        values = metadata[field]
        if len(values) != 7 or not all(type(value) is float and isfinite(value) for value in values):
            raise ValueError(f"Expected seven finite floats for {field} in step.json")
        item.update((f"{field}_{i}", value) for i, value in enumerate(values))

    slots = [slot for slot, filename in enumerate(CAMERA_FILES) if filename in paths]
    if slots != metadata["camera_slots"]:
        raise ValueError("Step camera slots differ from the files present")
    # The presence bits distinguish a missing camera from a present empty file.
    item["camera_mask"] = sum(1 << slot for slot in slots)
    for slot, filename in enumerate(CAMERA_FILES):
        item[f"image_{slot}"] = paths[filename].read_bytes() if filename in paths else b""

    if reconstruct_step_json(item) != raw_metadata:
        raise ValueError("Expected canonical step.json")
    return item


def packed_metadata(item: dict) -> dict:
    """Restore the metadata dictionary from a packed item."""
    return {
        **{field: item[field] for field in (*_TEXT_FIELDS, *_INT_FIELDS)},
        **{field: bool(item[field]) for field in STEP_FLAGS},
        **{field: [item[f"{field}_{i}"] for i in range(7)] for field in _VECTORS},
        "camera_slots": [slot for slot in range(len(CAMERA_FILES)) if item["camera_mask"] & (1 << slot)],
    }


def canonical_step_json(metadata: dict) -> bytes:
    return json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def reconstruct_step_json(item: dict) -> bytes:
    return canonical_step_json(packed_metadata(item))
