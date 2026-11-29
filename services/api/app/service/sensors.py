"""Deterministic synthetic robot sensor data: one item = one timestep = three small files.

- `frame.png`: 32x32 RGB camera frame, a bright blob whose position encodes the label
- `lidar.npy`: 256x4 float32 sweep (x, y, z, intensity), a point cluster at the label's bearing
- `telemetry.json`: speed, yaw rate, battery and 8 IMU values, with label-correlated yaw

Each item draws from its own RNG seeded by (dataset seed, item index), so any
item can be regenerated alone and generation order never changes the bytes.
No I/O here: callers decide where the bytes go.
"""

import hashlib
import io
import json
from dataclasses import dataclass

import numpy as np
from PIL import Image

from app.types.datasets import LABELS

FRAME_SIZE = 32
LIDAR_POINTS = 256
TELEMETRY_FIELDS = (
    "speed", "yaw_rate", "battery",
    "imu_ax", "imu_ay", "imu_az", "imu_gx", "imu_gy", "imu_gz", "imu_mx", "imu_my",
)
EXTENSIONS = ("png", "npy", "json")

# Where the obstacle sits for each label: blob column in the frame and lidar bearing.
_BLOB_X = {0: 16, 1: 7, 2: 16, 3: 25}
_BLOB_Y = {0: 5, 1: 20, 2: 22, 3: 20}
_BEARING_DEG = {1: 60.0, 2: 0.0, 3: -60.0}
_YAW = {0: 0.0, 1: -0.6, 2: 0.0, 3: 0.6}
_SPEED = {0: 1.6, 1: 1.0, 2: 0.3, 3: 1.0}


@dataclass(frozen=True)
class SensorItem:
    index: int
    label: int
    frame_png: bytes
    lidar_npy: bytes
    telemetry_json: bytes

    @property
    def sha256(self) -> str:
        return item_sha256(self.frame_png, self.lidar_npy, self.telemetry_json)

    def files(self) -> tuple[bytes, bytes, bytes]:
        return self.frame_png, self.lidar_npy, self.telemetry_json


def item_sha256(frame_png: bytes, lidar_npy: bytes, telemetry_json: bytes) -> str:
    """sha256 over the three files' bytes in fixed order (png, npy, json)."""
    h = hashlib.sha256()
    for part in (frame_png, lidar_npy, telemetry_json):
        h.update(bytes(part))
    return h.hexdigest()


def _frame(rng: np.random.Generator, label: int) -> bytes:
    img = rng.integers(10, 50, size=(FRAME_SIZE, FRAME_SIZE, 3), dtype=np.int32)
    img[: FRAME_SIZE // 3] += 30  # sky band
    cx = _BLOB_X[label] + int(rng.integers(-2, 3))
    cy = _BLOB_Y[label] + int(rng.integers(-2, 3))
    radius = 2.5 if label == 0 else 5.0
    yy, xx = np.mgrid[0:FRAME_SIZE, 0:FRAME_SIZE]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
    img[mask] = (230, 200 if label else 230, 60)
    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _lidar(rng: np.random.Generator, label: int) -> bytes:
    n_cluster = 0 if label == 0 else 64
    n_bg = LIDAR_POINTS - n_cluster
    ang = rng.uniform(-np.pi, np.pi, n_bg)
    rng_m = rng.uniform(8.0, 15.0, n_bg)
    pts = [np.stack([rng_m * np.cos(ang), rng_m * np.sin(ang)], axis=1)]
    if n_cluster:
        bearing = np.deg2rad(_BEARING_DEG[label]) + rng.normal(0, 0.08, n_cluster)
        dist = rng.uniform(1.5, 3.0, n_cluster)
        pts.append(np.stack([dist * np.cos(bearing), dist * np.sin(bearing)], axis=1))
    xy = np.concatenate(pts).astype(np.float32)
    z = rng.normal(0.3, 0.1, LIDAR_POINTS).astype(np.float32)
    intensity = rng.uniform(0, 1, LIDAR_POINTS).astype(np.float32)
    sweep = np.column_stack([xy, z, intensity]).astype(np.float32)
    buf = io.BytesIO()
    np.save(buf, sweep, allow_pickle=False)
    return buf.getvalue()


def _telemetry(rng: np.random.Generator, label: int, meta: dict) -> bytes:
    values = {
        "speed": _SPEED[label] + rng.normal(0, 0.1),
        "yaw_rate": _YAW[label] + rng.normal(0, 0.1),
        "battery": rng.uniform(0.3, 1.0),
    }
    imu = rng.normal(0, 0.2, 8)
    values.update({name: float(imu[i]) for i, name in enumerate(TELEMETRY_FIELDS[3:])})
    payload = {
        **meta,
        "label": LABELS[label],
        **{k: round(float(v), 5) for k, v in values.items()},
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def generate_item(seed: int, index: int, meta: dict | None = None) -> SensorItem:
    rng = np.random.default_rng([seed, index])
    label = int(rng.integers(0, len(LABELS)))
    return SensorItem(
        index=index,
        label=label,
        frame_png=_frame(rng, label),
        lidar_npy=_lidar(rng, label),
        telemetry_json=_telemetry(rng, label, meta or {"item": index}),
    )


def robot_session(index: int, item_count: int, robots: int, sessions: int) -> tuple[int, int]:
    """1-based (robot, session) for an item: contiguous runs, like a real recording."""
    groups = robots * sessions
    group = index * groups // max(item_count, 1)
    return group // sessions + 1, group % sessions + 1


def item_stem(raw_root: str, dataset_id: str, index: int, item_count: int, robots: int, sessions: int) -> str:
    """`<raw_root><dataset_id>-r01/s001/0000042` (add `.png|.npy|.json`)."""
    robot, session = robot_session(index, item_count, robots, sessions)
    return f"{raw_root}{dataset_id}-r{robot:02d}/s{session:03d}/{index:07d}"


def decode_files(frame_png: bytes, lidar_npy: bytes, telemetry_json: bytes) -> dict:
    """Decode the three files into arrays a model consumes."""
    frame = np.array(Image.open(io.BytesIO(bytes(frame_png))).convert("RGB"), dtype=np.uint8)
    lidar = np.load(io.BytesIO(bytes(lidar_npy)), allow_pickle=False).astype(np.float32)
    tele = json.loads(bytes(telemetry_json))
    vector = np.asarray([tele[k] for k in TELEMETRY_FIELDS], dtype=np.float32)
    return {
        "frame": frame,
        "lidar": lidar,
        "telemetry": vector,
        "telemetry_dict": {k: float(tele[k]) for k in TELEMETRY_FIELDS},
        "label": LABELS.index(tele["label"]),
    }
