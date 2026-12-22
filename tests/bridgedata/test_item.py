import importlib.util
from math import isfinite
from pathlib import Path

import pytest


def _module_from_file():
    path = Path(__file__).resolve().parents[2] / "examples" / "bridgedata" / "item.py"
    spec = importlib.util.spec_from_file_location("local_item_function", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_flat_items_reconstruct_canonical_json_and_keep_original_bytes(write_step):
    module = _module_from_file()
    layouts = []
    for name, cameras in [
        ("present", {0: b"\xff\xd8camera 0\xff\xd9", 2: b""}),
        ("missing", {}),
        ("other", {1: b"\xff\xd8camera 1\xff\xd9", 3: b"\xff\xd8camera 3\xff\xd9"}),
    ]:
        raw, paths = write_step(name, cameras)
        packed = module.build_item(paths)
        layouts.append(tuple((key, type(value)) for key, value in packed.items()))
        assert all(
            type(value) in (bytes, str, int, float) and (type(value) is not float or isfinite(value))
            for value in packed.values()
        )
        assert not {"index", "checksum", "packed_checksum"} & packed.keys()
        assert [packed[f"image_{slot}"] for slot in range(4)] == [
            cameras.get(slot, b"") for slot in range(4)
        ]
        assert packed["camera_mask"] == sum(1 << slot for slot in cameras)
        assert packed["instruction"] == "pick up the café cup"
        assert module.reconstruct_step_json(packed) == raw
    assert layouts[0] == layouts[1] == layouts[2]


def test_item_rejects_camera_inventory_that_differs_from_step_json(write_step):
    module = _module_from_file()
    _, paths = write_step("step", {1: b"image"}, camera_slots=[0, 1])
    with pytest.raises(ValueError, match="camera slots"):
        module.build_item(paths)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_item_rejects_nonfinite_vectors(write_step, value):
    module = _module_from_file()
    _, paths = write_step("step", {}, state=[value] * 7)
    with pytest.raises(ValueError, match="finite"):
        module.build_item(paths)
