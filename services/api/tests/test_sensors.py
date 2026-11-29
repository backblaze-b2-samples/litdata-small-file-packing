"""The synthetic generator is deterministic, learnable and checksum-stable."""

import numpy as np

from app.service.sensors import (
    TELEMETRY_FIELDS,
    decode_files,
    generate_item,
    item_sha256,
    item_stem,
    robot_session,
)


def test_same_seed_and_index_give_identical_bytes():
    a, b = generate_item(7, 42), generate_item(7, 42)
    assert a.files() == b.files()
    assert a.sha256 == b.sha256
    assert generate_item(8, 42).sha256 != a.sha256


def test_files_are_small_and_decode():
    item = generate_item(7, 3)
    sizes = [len(f) for f in item.files()]
    assert all(s < 8_000 for s in sizes)
    decoded = decode_files(*item.files())
    assert decoded["frame"].shape == (32, 32, 3) and decoded["frame"].dtype == np.uint8
    assert decoded["lidar"].shape == (256, 4) and decoded["lidar"].dtype == np.float32
    assert decoded["telemetry"].shape == (len(TELEMETRY_FIELDS),)
    assert decoded["label"] == item.label


def test_checksum_covers_all_three_files_in_order():
    item = generate_item(7, 5)
    assert item.sha256 == item_sha256(*item.files())
    assert item.sha256 != item_sha256(item.lidar_npy, item.frame_png, item.telemetry_json)


def _blob_column(frame: np.ndarray) -> float:
    yellow = (frame[..., 0] > 200) & (frame[..., 2] < 100)
    return float(np.nonzero(yellow)[1].mean())


def test_label_is_learnable_from_frame_and_lidar():
    for i in range(80):
        item = generate_item(11, i)
        d = decode_files(*item.files())
        col = _blob_column(d["frame"])
        near = d["lidar"][np.hypot(d["lidar"][:, 0], d["lidar"][:, 1]) < 4.0]
        if item.label == 0:  # clear: no near lidar cluster
            assert len(near) == 0
            continue
        bearing = np.degrees(np.arctan2(near[:, 1], near[:, 0]).mean())
        if item.label == 1:
            assert col < 12 and bearing > 30
        elif item.label == 2:
            assert 12 <= col <= 20 and abs(bearing) < 30
        else:
            assert col > 20 and bearing < -30


def test_keys_follow_robot_session_layout():
    stem = item_stem("litdata/raw/", "fleet-a", 999, 1000, 2, 2)
    assert stem == "litdata/raw/fleet-a-r02/s002/0000999"
    assert robot_session(0, 1000, 2, 2) == (1, 1)
    assert robot_session(250, 1000, 2, 2) == (1, 2)
