from hashlib import sha256
from io import BytesIO
from struct import pack

import httpx
from PIL import Image

from app.types.bridgedata import BridgeShard

BASE_URL = "https://rail.eecs.berkeley.edu/datasets/bridge_release/raw/bridge_data_v2/"
TASK = "datacol2_robot_desk/fold_cloth"
DATE = f"{TASK}/25/2023-02-13_14-51-28"
EPISODE = f"{DATE}/raw/traj_group2/traj2"
OTHER_EPISODE = f"{DATE}/raw/traj_group2/traj10"


def jpeg(value):
    data = BytesIO()
    Image.new("RGB", (8, 8), (value, 0, 0)).save(data, "JPEG")
    return data.getvalue()


def listing(*children):
    links = "".join(f'<tr><td><a href="{name}">entry</a></td></tr>' for name in children)
    return f'<html><table><a href="?C=N;O=D">Name</a><a href="/parent/">Parent Directory</a>{links}</table></html>'.encode()


class BridgeFixture:
    def __init__(self, manifest_path, *, sizes=(3, 2), brightness_step=1):
        self.manifest_path = manifest_path
        self.requests = []
        self.statuses = {}
        extra = tuple(f"{DATE}/raw/traj_group2/traj{n}" for n in range(11, 11 + len(sizes) - 2))
        episodes = (EPISODE, OTHER_EPISODE, *extra)
        offsets = (0, 100) if brightness_step == 1 else tuple(5 * i for i in range(len(sizes)))
        self.frames = {
            f"{episode}/images0/im_{step}.jpg": jpeg(step * brightness_step + offset)
            for episode, count, offset in zip(episodes, sizes, offsets, strict=True)
            for step in range(count)
        }
        self.pages = {
            "": listing("datacol2_robot_desk/", "a_archive.tar.gz"),
            "datacol2_robot_desk/": listing("fold_cloth/"),
            f"{TASK}/": listing("25/"),
            f"{TASK}/25/": listing("2023-02-13_14-51-28/"),
            f"{DATE}/": listing("raw/"),
            f"{DATE}/raw/": listing("traj_group2/"),
            f"{DATE}/raw/traj_group2/": listing(*(path.rsplit("/", 1)[1] + "/" for path in reversed(episodes))),
        }
        for episode in episodes:
            self.pages[f"{episode}/"] = listing("images0/", "lang.txt", "obs_dict.pkl", "policy_out.pkl", "images1/")
            self.pages[f"{episode}/images0/"] = listing(
                *(path.rsplit("/", 1)[1] for path in reversed(self.frames) if path.startswith(episode + "/")),
                "../im_99.jpg", "//other.example/im_88.jpg", "https://other.example/im_77.jpg",
                "im_66.jpg?query", "%69m_55.jpg", "im_000.jpg", "im_44.JPG",
            )
        manifest_path.write_text("".join(f"{sha256(body).hexdigest()}  {path}\n" for path, body in self.frames.items()))

    def respond(self, request):
        assert str(request.url).startswith(BASE_URL)
        path = str(request.url).removeprefix(BASE_URL)
        self.requests.append(request)
        statuses = self.statuses.get(path)
        if statuses:
            return httpx.Response(statuses.pop(0), content=b"private upstream text", headers={"Location": "https://other.example/"})
        if path in self.frames:
            return httpx.Response(200, content=self.frames[path], headers={"Content-Type": "image/jpeg"})
        if path.endswith("/lang.txt"):
            return httpx.Response(200, content=b"fold the cloth\nconfidence: 0.8\n")
        assert path in self.pages, path
        return httpx.Response(200, content=self.pages[path], headers={"Content-Type": "text/html"})

    @property
    def transport(self):
        return httpx.MockTransport(self.respond)

    def install(self, monkeypatch):
        from app.repo import bridgedata

        factory = bridgedata.BridgeDataSource
        monkeypatch.setattr(
            bridgedata, "BridgeDataSource",
            lambda: factory(transport=self.transport, manifest_path=self.manifest_path),
        )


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


def patch_placeholder(monkeypatch):
    from app.service import bridge_steps

    black = rlds_jpeg(0)
    assert len(black) == 1651
    monkeypatch.setattr(bridge_steps, "PLACEHOLDER_JPEG_SHA256", sha256(black).hexdigest())


def install_rlds_catalog(monkeypatch, directory, *, shard_count=3, training=False):
    """Use real verified cache reads for complete synthetic RLDS shards."""
    from app.repo import bridgedata

    patch_placeholder(monkeypatch)
    pins = []
    for ordinal in range(shard_count):
        path = directory / f"fixture-{ordinal}.tfrecord"
        if training:
            steps = 17
            episodes = []
            for episode in range(10):
                features = rlds_features(episode % 2)
                for key, (kind, values) in features.items():
                    if key.startswith("steps/"):
                        features[key] = kind, values[:len(values) // 2] * steps
                levels = [(step + episode) % 16 for step in range(16)]
                state = [level // 4 - 1.5 for level in levels]
                brightness = [level % 4 for level in levels]
                features["steps/observation/image_0"] = 1, [rlds_jpeg(32 + 64 * b) for b in brightness] + [rlds_jpeg(0)]
                features["steps/observation/image_1"] = 1, [rlds_jpeg(96)] * steps
                features["steps/observation/image_2"] = 1, [rlds_jpeg(0)] * steps
                features["steps/observation/state"] = 2, [
                    v for x in [*state, 100.0] for v in (x, 1, 2, 3, 4, 5, 6)
                ]
                features["steps/action"] = 2, [
                    v for x, b in zip([*state, 100.0], [*brightness, 100], strict=True)
                    for v in (x + b, x - b, x, b, 2 * x, 2, int(b >= 2))
                ]
                features["steps/is_first"] = 3, [1] + [0] * (steps - 1)
                features["steps/is_last"] = features["steps/is_terminal"] = 3, [0] * (steps - 1) + [1]
                episodes.append(rlds_record(encode_rlds_example(features.items())))
            body = b"".join(episodes)
            path.write_bytes(body)
            pin = BridgeShard(
                f"bridge_dataset-train.tfrecord-{ordinal:05d}-of-01024",
                len(body), sha256(body).hexdigest(), len(episodes), steps * len(episodes),
            )
        else:
            pin = pinned_step_shard(path, ordinal=ordinal, file_path=f"fixture/{ordinal}".encode())
        path.replace(directory / f"{pin.sha256}.tfrecord")
        pins.append(pin)
    download = bridgedata.download_shard
    monkeypatch.setattr(bridgedata, "load_shard_catalog", lambda: tuple(pins))
    monkeypatch.setattr(bridgedata, "download_shard", lambda pin, **kw: download(pin, cache_dir=directory, **kw))
    return tuple(pins)
