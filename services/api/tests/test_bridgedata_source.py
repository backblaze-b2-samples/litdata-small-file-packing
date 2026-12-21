import json
import random
from hashlib import sha256
from io import BytesIO
from struct import pack, unpack
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from tests.bridge_fixture import (
    encode_rlds_example,
    patch_placeholder,
    pinned_step_shard,
    rlds_features,
    rlds_jpeg,
    rlds_record,
    write_rlds_fixture,
)


def test_rlds_crc32c_and_tfrecord_mask():
    from app.repo import rlds

    assert rlds.crc32c(b"123456789") == 0xE3069283
    assert rlds.masked_crc32c(b"123456789") == 0xC78AB0E5


@pytest.fixture
def advance_reader_clock(monkeypatch):
    from app.repo import rlds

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


def test_rlds_decode_timing_includes_record_reads_and_both_crcs(tmp_path, advance_reader_clock):
    from app.repo import rlds

    class TimedStream(BytesIO):
        def read(self, size=-1):
            advance_reader_clock(1)
            return super().read(size)

    path = write_rlds_fixture(tmp_path / "timed.tfrecord")
    stream = TimedStream(path.read_bytes())
    durations = []
    episodes = list(rlds.iter_shard(SimpleNamespace(open=lambda _mode: stream), on_decode=durations.append))
    assert [episode.record_ordinal for episode in episodes] == [0, 1]
    # Header, payload and trailer reads (3), both CRC checks (7), and Example decoding (11).
    assert durations == [21, 21]


def test_rlds_example_from_independent_wire_hex():
    from app.repo import rlds

    # Example -> Features -> map entry with key steps/reward and a FloatList.
    # The list uses wire type 5 for 1.0 and wire type 2 for packed 2.0.
    payload = bytes.fromhex(
        "0a 1f 0a 1d 0a 0c 73 74 65 70 73 2f 72 65 77 61 72 64 "
        "12 0d 12 0b 0d 00 00 80 3f 0a 04 00 00 00 40"
    )
    assert rlds.decode_example(payload) == {"steps/reward": (1.0, 2.0)}


def test_rlds_fixture_decodes_exact_steps_and_provenance(tmp_path):
    from app.repo import rlds

    path = write_rlds_fixture(tmp_path / "bridge.tfrecord")
    episodes = tuple(rlds.iter_shard(path))
    assert rlds.summarize_shard(path) == (2, 4)
    assert [ep.record_ordinal for ep in episodes] == [0, 1]
    assert [ep.metadata.episode_id for ep in episodes] == [17, 18]
    assert all(ep.metadata.file_path == "fixture/repeated/path" for ep in episodes)
    assert all(ep.metadata.has_image == (True, True, False, False) for ep in episodes)
    assert all(ep.metadata.has_language is True for ep in episodes)

    black = rlds_jpeg(0)
    assert len(black) == 1651
    for episode, instruction in zip(episodes, ("fold the cloth", "pick up the caf\u00e9 cup"), strict=True):
        assert episode.steps == (
            rlds.RldsStep(
                0, rlds_jpeg(32), black, rlds_jpeg(128), black,
                (0.25, 1, 2, 3, 4, 5, 6), (0, 1, 2, 3, 4, 5, 1),
                instruction, True, False, False, 0.0, 1.0,
            ),
            rlds.RldsStep(
                1, rlds_jpeg(64), rlds_jpeg(96), black, black,
                (-0.25, 6, 5, 4, 3, 2, 1), (6, 5, 4, 3, 2, 1, 0),
                instruction, False, True, episode.record_ordinal == 0, 1.0, 0.5,
            ),
        )


@pytest.mark.parametrize("valid_crc,reason", [(False, "length CRC"), (True, "record size limit")])
def test_rlds_rejects_large_length_before_reading_payload(valid_crc, reason):
    from app.repo import rlds

    header = bytearray(rlds_record(b"")[:12])
    header[:8] = pack("<Q", 1 << 63)
    if valid_crc:
        header[8:12] = pack("<I", rlds.masked_crc32c(header[:8]))

    class HeaderOnly(BytesIO):
        def read(self, size=-1):
            assert self.tell() + size <= 12 and size > 0, "payload read before header validation"
            return super().read(size)

    with pytest.raises(rlds.RldsFormatError, match=reason):
        next(rlds.iter_records(HeaderOnly(header)))


def test_rlds_rejects_bad_payload_crc():
    from app.repo import rlds

    record = bytearray(rlds_record(b"a"))
    record[12] ^= 1
    with pytest.raises(rlds.RldsFormatError, match="payload CRC"):
        next(rlds.iter_records(BytesIO(record)))


@pytest.mark.parametrize("offset", [0, 1, 8, 11, 12, 15, 16])
def test_rlds_rejects_truncated_record(offset):
    from app.repo import rlds

    with pytest.raises(rlds.RldsFormatError, match=r"empty|truncated"):
        tuple(rlds.iter_records(BytesIO(rlds_record(b"a")[:offset])))


@pytest.mark.parametrize(
    "payload,reason",
    [
        ("0e", "wire type"),
        ("08 00", "wrong wire type"),
        ("00", "field number"),
        ("80 " * 10 + "00", "varint"),
        ("ff " * 9 + "02", "varint"),
        ("0a 01", "truncated"),
        (
            "0a 17 0a 15 0a 0c 73 74 65 70 73 2f 72 65 77 61 72 64 12 05 12 03 0a 01 00",
            "packed float",
        ),
    ],
)
def test_rlds_rejects_invalid_protobuf(payload, reason):
    from app.repo import rlds

    with pytest.raises(rlds.RldsFormatError, match=reason):
        rlds.decode_example(bytes.fromhex(payload))


def test_rlds_rejects_duplicate_feature_keys():
    from app.repo import rlds

    field = ("steps/reward", (2, [1]))
    with pytest.raises(rlds.RldsFormatError, match="duplicate feature"):
        rlds.decode_example(encode_rlds_example([field, field]))


def test_rlds_unpacked_int64_preserves_negative_value():
    from app.repo import rlds

    feature = ("episode_metadata/episode_id", (3, [-1]))
    for unpacked_ints in (False, True):
        assert rlds.decode_example(encode_rlds_example([feature], unpacked_ints=unpacked_ints)) == {
            feature[0]: (-1,),
        }


@pytest.mark.parametrize(
    "key,replacement,reason",
    [
        ("steps/observation/state", (2, [float("nan")] + [0] * 13), "finite"),
        ("steps/action", (2, [float("inf")] + [0] * 13), "finite"),
        ("steps/language_instruction", (1, [b"\xff", b"valid"]), "UTF-8"),
        ("steps/language_instruction", (1, [b"x" * 1025, b"valid"]), "byte limit"),
        ("steps/observation/state", (2, [0] * 7), "cardinality"),
        ("steps/language_embedding", (2, [0] * 1023), "cardinality"),
        ("steps/is_terminal", (3, [0, 2]), "boolean"),
        ("episode_metadata/has_image_1", (3, [-1]), "boolean"),
        ("episode_metadata/episode_id", (3, [1 << 31]), "int32"),
        ("episode_metadata/file_path", (1, [b"x" * 4097]), "byte limit"),
        ("steps/observation/image_0", (1, [b"PNG"]), "JPEG"),
        ("steps/observation/image_0", (1, [b"\xff\xd8" + b"x" * (2 * 1024 * 1024)]), "byte limit"),
        ("steps/observation/image_0", (1, [b"\xff\xd8"] * 513), "value limit"),
        ("steps/reward", (3, [0, 1]), "feature type"),
        ("steps/unknown", (3, [0]), "unknown feature"),
        ("steps/action", None, "missing feature"),
    ],
)
def test_rlds_rejects_invalid_episode_features(key, replacement, reason):
    from app.repo import rlds

    features = rlds_features()
    if replacement is None:
        del features[key]
    else:
        features[key] = replacement
    with pytest.raises(rlds.RldsFormatError, match=reason):
        rlds.decode_episode(encode_rlds_example(features.items()), 0)


def test_rlds_seeded_record_bit_flips_and_truncations_raise_only_format_error():
    from app.repo import rlds

    record = rlds_record(encode_rlds_example(rlds_features().items()))
    rng = random.Random(9001)
    for _ in range(100):
        offset = rng.randrange(len(record))
        flipped = bytearray(record)
        flipped[offset] ^= 1 << rng.randrange(8)
        samples = (flipped, record[:rng.randrange(len(record))])
        for sample in samples:
            with pytest.raises(rlds.RldsFormatError):
                for ordinal, payload in enumerate(rlds.iter_records(BytesIO(sample))):
                    rlds.decode_episode(payload, ordinal)


def test_rlds_accepts_empty_packed_segments_at_value_limit():
    from app.repo import rlds

    payload = bytes.fromhex("0a 28 0a 26 0a 1b") + b"episode_metadata/episode_id" + bytes.fromhex(
        "12 07 1a 05 0a 01 11 0a 00"
    )
    assert rlds.decode_example(payload) == {"episode_metadata/episode_id": (17,)}


_CATALOG_HEADER = "name\tbytes\tsha256\tepisodes\tsteps\n"
_SHARD_NAME = "bridge_dataset-train.tfrecord-00000-of-01024"
_RLDS_BASE_URL = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/"


def _catalog(path, *rows):
    path.write_text(_CATALOG_HEADER + "".join("\t".join(map(str, row)) + "\n" for row in rows))
    return path


def _shard_row(ordinal=0):
    return (f"bridge_dataset-train.tfrecord-{ordinal:05d}-of-01024", 123, "a" * 64, 2, 4)


def test_shard_catalog_loads_train_rows_in_order_and_accepts_empty_catalog(tmp_path):
    from app.repo import bridgedata

    path = _catalog(tmp_path / "shards.tsv", *(_shard_row(n) for n in (0, 2, 20, 1023)))
    assert callable(getattr(bridgedata, "load_shard_catalog", None)), "catalog loader is missing"
    rows = bridgedata.load_shard_catalog(path)
    assert [row.ordinal for row in rows] == [0, 2, 20, 1023]
    assert (rows[0].name, rows[0].size_bytes, rows[0].sha256, rows[0].episodes, rows[0].steps) == _shard_row()
    assert bridgedata.DEFAULT_SHARD_COUNT == 3
    assert bridgedata.load_shard_catalog(_catalog(path)) == ()


@pytest.mark.parametrize(
    "column,value",
    [
        (0, "bridge_dataset-val.tfrecord-00000-of-01024"),
        (0, "bridge_dataset-train.tfrecord-01024-of-01024"),
        (0, "bridge_dataset-train.tfrecord-00000-of-01024?redirect=1"),
        (0, "../bridge_dataset-train.tfrecord-00000-of-01024"),
        (0, "bridge_dataset-train.tfrecord-00000-of-00128"),
        (1, 0),
        (1, "1.5"),
        (2, "z" * 64),
        (2, "a" * 63),
        (3, -1),
        (4, 0),
    ],
)
def test_shard_catalog_rejects_invalid_rows(tmp_path, column, value):
    from app.repo import bridgedata

    row = list(_shard_row())
    row[column] = value
    path = _catalog(tmp_path / "shards.tsv", row)
    assert callable(getattr(bridgedata, "load_shard_catalog", None)), "catalog loader is missing"
    with pytest.raises(bridgedata.BridgeDataError, match="invalid shard catalog row"):
        bridgedata.load_shard_catalog(path)


@pytest.mark.parametrize("ordinals", [(0, 0), (2, 0)])
def test_shard_catalog_rejects_duplicate_and_unordered_ordinals(tmp_path, ordinals):
    from app.repo import bridgedata

    path = _catalog(tmp_path / "shards.tsv", *map(_shard_row, ordinals))
    assert callable(getattr(bridgedata, "load_shard_catalog", None)), "catalog loader is missing"
    with pytest.raises(bridgedata.BridgeDataError, match="strictly increasing"):
        bridgedata.load_shard_catalog(path)


@pytest.mark.parametrize("content", ["bad header\n", _CATALOG_HEADER + "missing\tcolumns\n"])
def test_shard_catalog_rejects_invalid_table_structure(tmp_path, content):
    from app.repo import bridgedata

    path = tmp_path / "shards.tsv"
    path.write_text(content)
    assert callable(getattr(bridgedata, "load_shard_catalog", None)), "catalog loader is missing"
    with pytest.raises(bridgedata.BridgeDataError, match="invalid shard catalog"):
        bridgedata.load_shard_catalog(path)


@pytest.fixture
def shard_download(tmp_path):
    body = write_rlds_fixture(tmp_path / "fixture.tfrecord").read_bytes()
    catalog = _catalog(
        tmp_path / "shards.tsv", (_SHARD_NAME, len(body), sha256(body).hexdigest(), 2, 4),
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    return SimpleNamespace(
        body=body, catalog=catalog, cache=cache, destination=cache / f"{sha256(body).hexdigest()}.tfrecord",
    )


class _ShardStream(httpx.AsyncByteStream):
    def __init__(self, *chunks):
        self.chunks = chunks
        self.read_count = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            self.read_count += 1
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    async def aclose(self):
        self.closed = True


def _fetch_test_shard(fixture, respond, **options):
    from app.repo import bridgedata

    assert callable(getattr(bridgedata, "download_shard", None)), "whole-shard downloader is missing"
    (shard,) = bridgedata.load_shard_catalog(fixture.catalog)
    return bridgedata.download_shard(
        shard, cache_dir=fixture.cache, transport=httpx.MockTransport(respond), **options,
    )


def _unexpected_shard_request(_request):
    pytest.fail("verified cache must not request the shard")


def test_shard_download_rejects_content_length_before_streaming(shard_download):
    from app.repo.bridgedata import BridgeDataError

    stream = _ShardStream(shard_download.body)
    headers = {"Content-Length": str(len(shard_download.body) - 1)}
    with pytest.raises(BridgeDataError, match="Content-Length"):
        _fetch_test_shard(shard_download, lambda _: httpx.Response(200, headers=headers, stream=stream))
    assert stream.read_count == 0
    assert stream.closed
    assert list(shard_download.cache.iterdir()) == []


def test_shard_download_aborts_oversize_stream_without_content_length(shard_download):
    from app.repo.bridgedata import BridgeDataError

    stream = _ShardStream(shard_download.body, b"overflow", b"must not be read")
    with pytest.raises(BridgeDataError, match="exceeds its pinned size"):
        _fetch_test_shard(shard_download, lambda _: httpx.Response(200, stream=stream))
    assert stream.read_count == 2
    assert stream.closed
    assert list(shard_download.cache.iterdir()) == []


@pytest.mark.parametrize("pin,reason", [("size", "pinned size"), ("digest", "SHA-256")])
def test_shard_download_rejects_bad_pins_and_removes_staging(shard_download, pin, reason):
    from app.repo.bridgedata import BridgeDataError

    body = shard_download.body[:-1]
    body += b"x" if pin == "digest" else b""
    if pin == "digest" and body == shard_download.body:
        body = body[:-1] + b"y"
    with pytest.raises(BridgeDataError, match=reason):
        _fetch_test_shard(shard_download, lambda _: httpx.Response(200, stream=_ShardStream(body)))
    assert list(shard_download.cache.iterdir()) == []


def test_shard_download_reverifies_cache_and_refuses_corruption_offline(shard_download):
    from app.repo.bridgedata import BridgeDataError

    path = shard_download.destination
    path.write_bytes(shard_download.body)
    assert _fetch_test_shard(shard_download, _unexpected_shard_request) == path
    path.write_bytes(bytes([shard_download.body[0] ^ 1]) + shard_download.body[1:])
    with pytest.raises(BridgeDataError, match="SHA-256"):
        _fetch_test_shard(shard_download, _unexpected_shard_request, allow_download=False)
    assert not path.exists()
    with pytest.raises(BridgeDataError, match="download is disabled"):
        _fetch_test_shard(shard_download, _unexpected_shard_request, allow_download=False)


def test_shard_download_replaces_corrupt_cache_after_verified_stream(shard_download):
    path = shard_download.destination
    path.write_bytes(shard_download.body[:-1])

    def respond(request):
        assert str(request.url) == _RLDS_BASE_URL + _SHARD_NAME
        assert request.headers["accept-encoding"] == "identity"
        assert request.headers["user-agent"] == "litdata-small-file-packing-sample/1.0"
        assert not path.exists()
        return httpx.Response(200, stream=_ShardStream(shard_download.body))

    assert _fetch_test_shard(shard_download, respond) == path
    assert path.read_bytes() == shard_download.body
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("response,reason", [(302, "refused"), (200, "transfer encoding")])
def test_shard_download_refuses_redirects_and_nonidentity_encoding(shard_download, response, reason):
    from app.repo.bridgedata import BridgeDataError

    stream = _ShardStream(shard_download.body)
    requests = []

    def respond(request):
        requests.append(request)
        headers = {"Location": _RLDS_BASE_URL + "redirect", "Content-Encoding": "gzip"}
        return httpx.Response(response, headers=headers, stream=stream)

    with pytest.raises(BridgeDataError, match=reason):
        _fetch_test_shard(shard_download, respond)
    assert len(requests) == 1
    assert stream.read_count == 0
    assert list(shard_download.cache.iterdir()) == []


def test_shard_download_retries_throttling_and_partial_transport_failure(shard_download, monkeypatch):
    monkeypatch.setattr(random, "uniform", lambda *_: 0)
    partial = _ShardStream(b"partial", httpx.ReadError("interrupted response"))
    statuses = iter((429, 503, 200, 200))

    def respond(_request):
        assert list(shard_download.cache.iterdir()) == []
        status = next(statuses)
        stream = partial if not partial.closed else _ShardStream(shard_download.body)
        if status != 200:
            return httpx.Response(status, headers={"Retry-After": "0"})
        return httpx.Response(status, stream=stream)

    assert _fetch_test_shard(shard_download, respond).read_bytes() == shard_download.body
    assert partial.closed and partial.read_count == 2
    assert next(statuses, None) is None


def test_shard_download_deadline_stops_before_retry_delay(shard_download):
    from app.repo.bridgedata import BridgeDataError

    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(503, headers={"Retry-After": "120"})

    with pytest.raises(BridgeDataError, match="timed out"):
        _fetch_test_shard(shard_download, respond, total_seconds=10)
    assert len(requests) == 1
    assert list(shard_download.cache.iterdir()) == []


def test_rlds_placeholder_pin_matches_release():
    from app.repo import bridgedata

    assert bridgedata.PLACEHOLDER_JPEG_BYTES == 1651
    assert bridgedata.PLACEHOLDER_JPEG_SHA256 == (
        "4e207474f920185432bbf3c9a1701c25fba703ebbaabc4aabf4c7c2ca0609309"
    )


def _stage_steps(shards, dataset_id, staging, on_done=lambda _: None):
    from app.service import bridge_import

    stage = getattr(bridge_import, "stage_rlds_steps", None)
    assert callable(stage), "per-step RLDS staging is missing"
    return stage(shards, dataset_id, staging, on_done)


def test_rlds_decode_timing_excludes_staging_writes(tmp_path, monkeypatch, advance_reader_clock):
    from app.service import bridge_import

    patch_placeholder(monkeypatch)
    path = tmp_path / "timed.tfrecord"
    pin = pinned_step_shard(path)
    stage_object = bridge_import._stage_object
    writes = []

    def timed_write(staging, key, body):
        writes.append(key)
        advance_reader_clock(100)
        return stage_object(staging, key, body)

    monkeypatch.setattr(bridge_import, "_stage_object", timed_write)
    durations = []
    manifest = bridge_import.stage_rlds_steps(
        ((pin, path),), "test-rlds", tmp_path / "stage", lambda _: None, on_decode=durations.append,
    )
    assert len(manifest) == 4 and len(writes) > len(manifest)
    assert durations == [18, 18]


def test_rlds_stage_inventory_and_canonical_step_objects(tmp_path, monkeypatch):
    from app.service import records

    patch_placeholder(monkeypatch)
    path = tmp_path / "fixture.tfrecord"
    shards = (pinned_step_shard(path), pinned_step_shard(path, ordinal=12))
    staging = tmp_path / "stage"
    done = []
    manifest = _stage_steps(tuple((shard, path) for shard in shards), "test-rlds", staging, done.append)
    assert done == list(range(1, 9))
    expected_cameras = [
        [(0, 16), (2, 128)], [(0, 64), (1, 96)],
        [(0, 16), (1, 96), (2, 128), (3, 224)], [(0, 64)],
    ]
    genuine = rlds_jpeg(16)
    assert len(genuine) == 1651 and sha256(genuine).digest() != sha256(rlds_jpeg(0)).digest()
    Image.open(BytesIO(genuine)).verify()
    raw_prefix = records.bridge_raw_prefix("test-rlds")
    expected_keys = set()
    for index, entry in enumerate(manifest):
        shard = shards[index // 4]
        record, step = divmod(index % 4, 2)
        episode = f"{shard.name}#{record}"
        key = f"{raw_prefix}{shard.ordinal:05d}/{record:05d}/{step:04d}/"
        instruction = ("fold the cloth", "pick up the caf\u00e9 cup")[record]
        cameras = expected_cameras[index % 4]
        expected_slots = [slot for slot, _ in cameras]
        state = ((0.1, 1, 2, 3, 4, 5, 6), (-0.25, 6, 5, 4, 3, 2, 1))[step]
        action = ((0, 1, 2, 3, 4, 5, 1), (-0.3, 5, 4, 3, 2, 1, 0))[step]
        expected = {
            "episode": episode, "step": step, "shard": shard.name, "record": record,
            "instruction": instruction, "camera_slots": expected_slots,
            "state": unpack("<7f", pack("<7f", *state)), "action": unpack("<7f", pack("<7f", *action)),
            "is_first": step == 0, "is_last": step == 1, "is_terminal": (record, step) == (0, 1),
        }
        step_json = json.dumps(expected, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        json_key = key + "step.json"
        assert (staging / json_key).read_bytes() == step_json
        camera_entries = []
        for slot, value in cameras:
            camera_key = key + f"image_{slot}.jpg"
            body = rlds_jpeg(value)
            assert (staging / camera_key).read_bytes() == body
            camera_entries.append({"slot": slot, "key": camera_key, "size": len(body), "sha256": sha256(body).hexdigest()})
        roles = [f"step.json:{sha256(step_json).hexdigest()}\n"]
        roles.extend(f"image_{camera['slot']}:{camera['sha256']}\n" for camera in camera_entries)
        assert entry == {
            "checksum": sha256("".join(roles).encode()).hexdigest(),
            **{field: expected[field] for field in ("episode", "step", "shard", "record", "instruction")},
            "index": index, "step_json": {"key": json_key, "size": len(step_json), "sha256": sha256(step_json).hexdigest()},
            "cameras": camera_entries,
        }
        expected_keys.update([json_key, *(camera["key"] for camera in camera_entries)])
    assert {p.relative_to(staging).as_posix() for p in staging.rglob("*") if p.is_file()} == expected_keys
    assert len(manifest) == 8 and len(expected_keys) == 26


@pytest.mark.parametrize("hostile", [b"../sibling", b"some%2Fpath", b"before\x00after", b"x" * 8192])
def test_rlds_stage_discards_untrusted_file_path(tmp_path, monkeypatch, hostile):
    from app.service import records

    patch_placeholder(monkeypatch)
    inventories = []
    for index, file_path in enumerate((b"benign/path", hostile)):
        path = tmp_path / f"fixture-{index}.tfrecord"
        shard = pinned_step_shard(path, file_path=file_path)
        staging = tmp_path / f"stage-{index}"
        manifest = _stage_steps(((shard, path),), "test-rlds", staging)
        objects = {p.relative_to(staging).as_posix(): p.read_bytes() for p in staging.rglob("*") if p.is_file()}
        assert objects and all(key.startswith(records.bridge_raw_prefix("test-rlds")) for key in objects)
        inventories.append((manifest, objects))
    assert inventories[0] == inventories[1]


@pytest.mark.parametrize("dataset_id", ["../sibling", "some%2Fpath", "before\x00after", "test-rlds\n"])
def test_rlds_stage_rejects_invalid_dataset_id(tmp_path, dataset_id):
    staging = tmp_path / "stage"
    with pytest.raises(ValueError, match="dataset ID"):
        _stage_steps((), dataset_id, staging)
    assert not staging.exists()


def test_rlds_stage_rejects_shard_count_mismatch(tmp_path, monkeypatch):
    from dataclasses import replace

    from app.repo.bridgedata import BridgeDataError

    patch_placeholder(monkeypatch)
    path = tmp_path / "fixture.tfrecord"
    shard = replace(pinned_step_shard(path), steps=5)
    with pytest.raises(BridgeDataError, match="pinned episode or step count"):
        _stage_steps(((shard, path),), "test-rlds", tmp_path / "stage")
