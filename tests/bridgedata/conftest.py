import json
from hashlib import sha256
from http.client import HTTPSConnection
from io import BytesIO
from struct import pack

import pytest
from PIL import Image


def rlds_jpeg(value):
    data = BytesIO()
    Image.new("RGB", (256, 256), (value, 0, 0)).save(data, "JPEG")
    return data.getvalue()


def rlds_features(episode=0):
    black = rlds_jpeg(0)
    return {
        "steps/observation/image_0": (1, [rlds_jpeg(32), rlds_jpeg(64)]),
        "steps/observation/image_1": (1, [black, rlds_jpeg(96)]),
        "steps/observation/image_2": (1, [rlds_jpeg(128), black]),
        "steps/observation/image_3": (1, [black, black]),
        "steps/observation/state": (2, [0.25, 1, 2, 3, 4, 5, 6, -0.25, 6, 5, 4, 3, 2, 1]),
        "steps/action": (2, [0, 1, 2, 3, 4, 5, 1, 6, 5, 4, 3, 2, 1, 0]),
        "steps/language_instruction": (1, [(b"fold the cloth", "pick up the caf\u00e9 cup".encode())[episode]] * 2),
        "steps/language_embedding": (2, [0.25] * 1024),
        "steps/is_first": (3, [1, 0]),
        "steps/is_last": (3, [0, 1]),
        "steps/is_terminal": (3, [0, 1 - episode]),
        "steps/reward": (2, [0, 1]),
        "steps/discount": (2, [1, 0.5]),
        "episode_metadata/file_path": (1, [b"fixture/repeated/path"]),
        "episode_metadata/episode_id": (3, [17 + episode]),
        "episode_metadata/has_image_0": (3, [1]),
        "episode_metadata/has_image_1": (3, [1]),
        "episode_metadata/has_image_2": (3, [0]),
        "episode_metadata/has_image_3": (3, [0]),
        "episode_metadata/has_language": (3, [1]),
    }


def _varint(value):
    value &= (1 << 64) - 1
    result = bytearray()
    while value > 127:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def _delimited(number, body):
    return _varint((number << 3) | 2) + _varint(len(body)) + body


def encode_rlds_example(features, *, unpacked_ints=False):
    entries = []
    for key, (kind, values) in features:
        if kind == 1:
            body = b"".join(_delimited(1, value) for value in values)
        elif kind == 2:
            body = _delimited(1, pack(f"<{len(values)}f", *values))
        elif unpacked_ints:
            body = b"".join(b"\x08" + _varint(value) for value in values)
        else:
            body = _delimited(1, b"".join(map(_varint, values)))
        entry = _delimited(1, key.encode()) + _delimited(2, _delimited(kind, body))
        entries.append(_delimited(1, entry))
    return _delimited(1, b"".join(entries))


def _fixture_crc(data):
    # Independent bitwise reference for the fixture writer.
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
    crc ^= 0xFFFFFFFF
    return pack("<I", (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF)


def rlds_record(payload):
    length = pack("<Q", len(payload))
    return length + _fixture_crc(length) + payload + _fixture_crc(payload)


def write_rlds_fixture(path):
    path.write_bytes(b"".join(
        rlds_record(encode_rlds_example(rlds_features(episode).items(), unpacked_ints=bool(episode)))
        for episode in range(2)
    ))
    return path


def pinned_step_shard(path, *, ordinal=7, file_path=b"fixture/repeated/path"):
    from examples.bridgedata.catalog import BridgeShard

    episodes = [rlds_features(episode) for episode in range(2)]
    episodes[1]["steps/observation/image_1"][1][0] = rlds_jpeg(96)
    episodes[1]["steps/observation/image_3"][1][0] = rlds_jpeg(224)
    episodes[1]["steps/observation/image_1"][1][1] = rlds_jpeg(0)
    for episode in episodes:
        episode["steps/observation/image_0"][1][0] = rlds_jpeg(16)
        episode["episode_metadata/file_path"] = (1, [file_path])
        episode["steps/observation/state"][1][0] = 0.1
        episode["steps/action"][1][7] = -0.3
    body = b"".join(rlds_record(encode_rlds_example(episode.items())) for episode in episodes)
    path.write_bytes(body)
    return BridgeShard(
        f"bridge_dataset-train.tfrecord-{ordinal:05d}-of-01024", len(body), sha256(body).hexdigest(), 2, 4,
    )


@pytest.fixture
def configure_catalog(monkeypatch, tmp_path):
    def configure(pins):
        from examples.bridgedata import catalog

        pins_file = tmp_path / "pins.tsv"
        rows = ["name\tbytes\tsha256\tepisodes\tsteps\n"]
        rows.extend(f"{pin.name}\t{pin.size_bytes}\t{pin.sha256}\t{pin.episodes}\t{pin.steps}\n" for pin in pins)
        pins_file.write_text("".join(rows), encoding="ascii")
        cache = tmp_path / "cache"
        cache.mkdir(exist_ok=True)
        monkeypatch.setattr(catalog, "CATALOG_PATH", pins_file)
        monkeypatch.setattr(catalog, "CACHE_DIR", cache)
        return cache

    return configure


@pytest.fixture
def placeholder(monkeypatch):
    def install():
        from examples.bridgedata import prepare

        body = rlds_jpeg(0)
        assert len(body) == 1651
        monkeypatch.setattr(prepare, "PLACEHOLDER_JPEG_SHA256", sha256(body).hexdigest())
        return body

    return install


@pytest.fixture
def archive(monkeypatch):
    requests = []
    responses = iter(())

    class Socket:
        def __init__(self, body):
            self.stream = BytesIO(body)

        def sendall(self, data):
            requests[-1] += data

        def makefile(self, mode):
            assert mode == "rb"
            return self.stream

        def close(self):
            pass

    def connect(connection):
        assert connection.host == "rail.eecs.berkeley.edu"
        assert connection.port == 443
        requests.append(b"")
        connection.sock = Socket(next(responses))

    def serve(*wire_responses):
        nonlocal responses
        responses = iter(wire_responses)
        monkeypatch.setattr(HTTPSConnection, "connect", connect)
        return requests

    return serve


@pytest.fixture
def advance_reader_clock(monkeypatch):
    from examples.bridgedata import rlds

    now = 0.0
    masked_crc32c = rlds.masked_crc32c
    decode_episode = rlds.decode_episode

    def advance(seconds):
        nonlocal now
        now += seconds

    def timed_crc(data):
        advance(2 if len(data) == 8 else 5)
        return masked_crc32c(data)

    def timed_decode(*args, **kwargs):
        advance(11)
        return decode_episode(*args, **kwargs)

    monkeypatch.setattr(rlds, "perf_counter", lambda: now)
    monkeypatch.setattr(rlds, "masked_crc32c", timed_crc)
    monkeypatch.setattr(rlds, "decode_episode", timed_decode)
    return advance


@pytest.fixture
def write_step(tmp_path):
    def write(name, cameras, **overrides):
        folder = tmp_path / name
        folder.mkdir()
        metadata = {
            "episode": "shard#2",
            "step": 3,
            "shard": "shard",
            "record": 2,
            "instruction": "pick up the café cup",
            "state": [-0.0, 0.10000000149011612, 2.0, 3.0, 4.0, 5.0, 6.0],
            "action": [-0.30000001192092896, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "is_first": False,
            "is_last": True,
            "is_terminal": False,
            "camera_slots": sorted(cameras),
        } | overrides
        raw = json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        (folder / "step.json").write_bytes(raw)
        for slot, body in cameras.items():
            (folder / f"image_{slot}.jpg").write_bytes(body)
        return raw, sorted(folder.iterdir(), reverse=True)

    return write


@pytest.fixture
def cpu_training():
    import torch

    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.use_deterministic_algorithms(deterministic)
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def training_items(tmp_path_factory):
    from examples.bridgedata.item import build_item

    root = tmp_path_factory.mktemp("training-steps")
    images = [rlds_jpeg(32 + 64 * brightness) for brightness in range(4)]
    items = []
    for episode in range(10):
        for step in range(17):
            level = (step + episode) % 16
            state, brightness = level // 4 - 1.5, level % 4
            instruction = ("" if step == 0 else ("fold the cloth", "pick up the café cup")[episode % 2])
            if step == 16:
                state, brightness, instruction = 100.0, 100, "excluded image"
            camera = images[brightness] if brightness < len(images) else None
            metadata = {
                "episode": f"shard#{episode}", "shard": "shard", "record": episode, "step": step,
                "instruction": instruction,
                "state": [state, 1., 2., 3., 4., 5., 6.],
                "action": [state + brightness, state - brightness, state, float(brightness),
                           2 * state, 2., float(brightness >= 2)],
                "camera_slots": [0] if camera is not None else [],
                "is_first": step == 0, "is_last": step == 16, "is_terminal": step == 16,
            }
            folder = root / str(len(items))
            folder.mkdir()
            body = json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
            (folder / "step.json").write_bytes(body)
            if camera is not None:
                (folder / "image_0.jpg").write_bytes(camera)
            items.append(build_item(list(folder.iterdir())) | {
                "index": len(items), "checksum": sha256(body + (camera or b"")).hexdigest(),
            })
    return items
