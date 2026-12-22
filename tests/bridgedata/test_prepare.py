import json
import random
import signal
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import pack, unpack

import pytest

from .conftest import encode_rlds_example, pinned_step_shard, rlds_features, rlds_jpeg, rlds_record


def test_prepare_defaults_to_three_shards_and_writes_every_step_in_order(
    tmp_path, configure_catalog, placeholder, capsys,
):
    from examples.bridgedata import prepare

    placeholder()
    output = tmp_path / "steps"
    output.mkdir()
    sources = [tmp_path / f"source-{i}" for i in range(4)]
    pins = [
        pinned_step_shard(path, ordinal=ordinal, file_path=hostile)
        for path, ordinal, hostile in zip(
            sources, (0, 2, 20, 29), (b"../other", b"before\x00after", b"x" * 8192, b"unused"), strict=True,
        )
    ]
    cache = configure_catalog(pins)
    for path, pin in zip(sources[:3], pins[:3], strict=True):
        path.rename(cache / f"{pin.sha256}.tfrecord")

    assert prepare.main(["--output-dir", str(output)]) == 0
    folders = sorted(output.iterdir())
    assert len(folders) == 12
    width = len(folders[0].name)
    assert width > 2
    assert [folder.name for folder in folders] == [f"{i:0{width}d}" for i in range(12)]
    cameras_by_step = [
        [(0, 16), (2, 128)], [(0, 64), (1, 96)],
        [(0, 16), (1, 96), (2, 128), (3, 224)], [(0, 64)],
    ]
    assert len(rlds_jpeg(16)) == len(rlds_jpeg(0))
    for i, folder in enumerate(folders):
        shard_index, step_in_shard = divmod(i, 4)
        record, step = divmod(step_in_shard, 2)
        cameras = cameras_by_step[step_in_shard]
        shard = pins[shard_index].name
        state = ((0.1, 1, 2, 3, 4, 5, 6), (-0.25, 6, 5, 4, 3, 2, 1))[step]
        action = ((0, 1, 2, 3, 4, 5, 1), (-0.3, 5, 4, 3, 2, 1, 0))[step]
        metadata = {
            "episode": f"{shard}#{record}", "step": step, "shard": shard, "record": record,
            "instruction": ("fold the cloth", "pick up the café cup")[record],
            "camera_slots": [slot for slot, _ in cameras],
            "state": unpack("<7f", pack("<7f", *state)), "action": unpack("<7f", pack("<7f", *action)),
            "is_first": step == 0, "is_last": step == 1, "is_terminal": (record, step) == (0, 1),
        }
        expected = {"step.json": json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()}
        expected.update((f"image_{slot}.jpg", rlds_jpeg(value)) for slot, value in cameras)
        assert {path.name: path.read_bytes() for path in folder.iterdir()} == expected
    result = capsys.readouterr()
    assert "Prepared 12 steps" in result.out
    assert all(pin.name in result.err for pin in pins[:3])


@pytest.mark.parametrize("fault,reason", [("missing", "missing"), ("digest", "SHA-256"), ("count", "pinned episode or step count")])
def test_prepare_refuses_unverified_shards_without_leaving_output(
    tmp_path, configure_catalog, placeholder, archive, capsys, fault, reason,
):
    from examples.bridgedata import prepare

    placeholder()
    original = tmp_path / "shard"
    pin = pinned_step_shard(original)
    cached = configure_catalog([replace(pin, steps=5) if fault == "count" else pin]) / f"{pin.sha256}.tfrecord"
    if fault != "missing":
        body = original.read_bytes()
        cached.write_bytes(body[:-1] + bytes([body[-1] ^ 1]) if fault == "digest" else body)
    requests = archive()
    output = tmp_path / "out"
    assert prepare.main(["--shards", "1", "--output-dir", str(output)]) == 1
    assert reason in capsys.readouterr().err
    assert requests == []
    assert not output.exists()
    assert not list(tmp_path.glob(".bridgedata-*"))
    if fault != "missing":
        assert cached.read_bytes() == (original.read_bytes() if fault == "count" else body[:-1] + bytes([body[-1] ^ 1]))


def test_prepare_refuses_nonempty_output(tmp_path, configure_catalog, capsys):
    from examples.bridgedata import prepare

    pin = pinned_step_shard(tmp_path / "shard")
    configure_catalog([pin])
    output = tmp_path / "out"
    output.mkdir()
    sentinel = output / ".keep"
    sentinel.write_bytes(b"existing")
    assert prepare.main(["--output-dir", str(output), "--shards", "1"]) == 1
    assert "empty" in capsys.readouterr().err
    assert list(output.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"existing"


def test_prepare_reports_a_missing_catalog(tmp_path, configure_catalog, capsys):
    from examples.bridgedata import catalog, prepare

    configure_catalog([])
    catalog.CATALOG_PATH.unlink()
    output = tmp_path / "out"
    assert prepare.main(["--output-dir", str(output)]) == 1
    assert "missing or invalid shard catalog" in capsys.readouterr().err
    assert not output.exists()


def test_interrupted_prepare_keeps_destination_empty_and_can_be_retried(
    tmp_path, configure_catalog, placeholder, monkeypatch, capsys,
):
    from examples.bridgedata import prepare

    placeholder()
    source = tmp_path / "shard"
    pin = pinned_step_shard(source)
    source.rename(configure_catalog([pin]) / f"{pin.sha256}.tfrecord")
    output = tmp_path / "out"
    output.mkdir()
    args = ["--shards", "1", "--output-dir", str(output)]
    write_bytes = Path.write_bytes
    json_writes = []

    def interrupt(path, body):
        if path.name == "step.json":
            json_writes.append(path)
            if len(json_writes) == 2:
                assert json_writes[0].is_file()
                assert list(output.iterdir()) == []
                signal.raise_signal(signal.SIGINT)
        return write_bytes(path, body)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", interrupt)
        assert prepare.main(args) == 130
    assert len(json_writes) == 2
    result = capsys.readouterr()
    assert not result.out and "interrupted" in result.err
    assert list(output.iterdir()) == []
    assert not list(tmp_path.glob(".bridgedata-*"))
    assert prepare.main(args) == 0
    assert len(list(output.iterdir())) == pin.steps


def test_prepare_retains_a_step_with_only_placeholder_cameras(tmp_path, configure_catalog, placeholder):
    from examples.bridgedata import prepare
    from examples.bridgedata.catalog import BridgeShard
    from examples.bridgedata.item import build_item

    black = placeholder()
    features = rlds_features()
    for slot in range(4):
        features[f"steps/observation/image_{slot}"][1][0] = black
    body = rlds_record(encode_rlds_example(features.items()))
    pin = BridgeShard("bridge_dataset-train.tfrecord-00000-of-01024", len(body), sha256(body).hexdigest(), 1, 2)
    (configure_catalog([pin]) / f"{pin.sha256}.tfrecord").write_bytes(body)
    output = tmp_path / "out"
    assert prepare.main(["--shards", "1", "--output-dir", str(output)]) == 0
    first, second = sorted(output.iterdir())
    files = list(first.iterdir())
    assert [path.name for path in files] == ["step.json"]
    assert build_item(files)["camera_mask"] == 0
    assert (second / "image_0.jpg").read_bytes() == rlds_jpeg(64)


@pytest.mark.parametrize("offset", [0, 1, 8, 11, 12, 15, 16])
def test_rlds_rejects_truncated_record(offset):
    from examples.bridgedata import rlds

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
    from examples.bridgedata import rlds

    with pytest.raises(rlds.RldsFormatError, match=reason):
        rlds.decode_example(bytes.fromhex(payload))


def test_rlds_rejects_duplicate_feature_keys():
    from examples.bridgedata import rlds

    field = ("steps/reward", (2, [1]))
    with pytest.raises(rlds.RldsFormatError, match="duplicate feature"):
        rlds.decode_example(encode_rlds_example([field, field]))


def test_rlds_unpacked_int64_preserves_negative_value():
    from examples.bridgedata import rlds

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
    from examples.bridgedata import rlds

    features = rlds_features()
    if replacement is None:
        del features[key]
    else:
        features[key] = replacement
    with pytest.raises(rlds.RldsFormatError, match=reason):
        rlds.decode_episode(encode_rlds_example(features.items()), 0)


def test_rlds_seeded_record_bit_flips_and_truncations_raise_only_format_error():
    from examples.bridgedata import rlds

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
    from examples.bridgedata import rlds

    payload = bytes.fromhex("0a 28 0a 26 0a 1b") + b"episode_metadata/episode_id" + bytes.fromhex(
        "12 07 1a 05 0a 01 11 0a 00"
    )
    assert rlds.decode_example(payload) == {"episode_metadata/episode_id": (17,)}
