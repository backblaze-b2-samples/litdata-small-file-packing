"""Build a text and label item from files with the same stem."""

import json
from pathlib import Path

LABELS = ("billing", "delivery", "technical")


def build_item(files: list[Path]) -> dict[str, str | int]:
    by_suffix = {path.suffix: path for path in files}
    if len(files) != 2 or by_suffix.keys() != {".txt", ".json"}:
        raise ValueError("Each item needs one .txt message and one .json label.")
    text = by_suffix[".txt"].read_text(encoding="utf-8").strip()
    label = json.loads(by_suffix[".json"].read_bytes())["label"]
    return {"text": text, "label": LABELS.index(label)}
