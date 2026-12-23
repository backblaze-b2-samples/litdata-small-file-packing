import subprocess
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import pack

import pytest

from .conftest import (
    rlds_jpeg,
    rlds_record,
    write_rlds_fixture,
)


def test_rlds_crc32c_and_tfrecord_mask():
    from examples.bridgedata import rlds

    assert rlds.crc32c(b"123456789") == 0xE3069283
    assert rlds.masked_crc32c(b"123456789") == 0xC78AB0E5


def test_rlds_example_from_independent_wire_hex():
    from examples.bridgedata import rlds

    # Example -> Features -> map entry with key steps/reward and a FloatList.
    # The list uses wire type 5 for 1.0 and wire type 2 for packed 2.0.
    payload = bytes.fromhex(
        "0a 1f 0a 1d 0a 0c 73 74 65 70 73 2f 72 65 77 61 72 64 "
        "12 0d 12 0b 0d 00 00 80 3f 0a 04 00 00 00 40"
    )
    assert rlds.decode_example(payload) == {"steps/reward": (1.0, 2.0)}


def test_rlds_fixture_decodes_exact_steps_and_provenance(tmp_path):
    from examples.bridgedata import rlds

    path = write_rlds_fixture(tmp_path / "bridge.tfrecord")
    episodes = tuple(rlds.iter_shard(path))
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
    from examples.bridgedata import rlds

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
    from examples.bridgedata import rlds

    record = bytearray(rlds_record(b"a"))
    record[12] ^= 1
    with pytest.raises(rlds.RldsFormatError, match="payload CRC"):
        next(rlds.iter_records(BytesIO(record)))


_CATALOG_HEADER = "name\tbytes\tsha256\tepisodes\tsteps\n"
_SHARD_NAME = "bridge_dataset-train.tfrecord-00000-of-01024"


def _catalog(path, *rows):
    path.write_text(_CATALOG_HEADER + "".join("\t".join(map(str, row)) + "\n" for row in rows))
    return path


def _shard_row(ordinal=0):
    return (f"bridge_dataset-train.tfrecord-{ordinal:05d}-of-01024", 123, "a" * 64, 2, 4)


def test_shard_catalog_loads_train_rows_in_order_and_accepts_empty_catalog(tmp_path):
    from examples.bridgedata import catalog as bridgedata

    path = _catalog(tmp_path / "shards.tsv", *(_shard_row(n) for n in (0, 2, 20, 1023)))
    assert callable(getattr(bridgedata, "load_shard_catalog", None)), "catalog loader is missing"
    rows = bridgedata.load_shard_catalog(path)
    assert [row.ordinal for row in rows] == [0, 2, 20, 1023]
    assert (rows[0].name, rows[0].size_bytes, rows[0].sha256, rows[0].episodes, rows[0].steps) == _shard_row()
    assert bridgedata.load_shard_catalog(_catalog(path)) == ()


def test_default_catalog_contains_the_twelve_pinned_shards():
    from examples.bridgedata import catalog

    assert catalog.DEFAULT_SHARD_COUNT == 12
    shards = catalog.select_shards(catalog.DEFAULT_SHARD_COUNT)
    assert [shard.ordinal for shard in shards] == list(range(12))
    assert sha256(catalog.CATALOG_PATH.read_bytes()).hexdigest() == (
        "3c547bdc28c3162ef523da93f246b1a61ee67a864128a46df6d554e46c2f8e63"
    )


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
    from examples.bridgedata import catalog as bridgedata

    row = list(_shard_row())
    row[column] = value
    path = _catalog(tmp_path / "shards.tsv", row)
    assert callable(getattr(bridgedata, "load_shard_catalog", None)), "catalog loader is missing"
    with pytest.raises(bridgedata.BridgeDataError, match="invalid shard catalog row"):
        bridgedata.load_shard_catalog(path)


@pytest.mark.parametrize("ordinals", [(0, 0), (2, 0)])
def test_shard_catalog_rejects_duplicate_and_unordered_ordinals(tmp_path, ordinals):
    from examples.bridgedata import catalog as bridgedata

    path = _catalog(tmp_path / "shards.tsv", *map(_shard_row, ordinals))
    assert callable(getattr(bridgedata, "load_shard_catalog", None)), "catalog loader is missing"
    with pytest.raises(bridgedata.BridgeDataError, match="strictly increasing"):
        bridgedata.load_shard_catalog(path)


@pytest.mark.parametrize("content", ["bad header\n", _CATALOG_HEADER + "missing\tcolumns\n"])
def test_shard_catalog_rejects_invalid_table_structure(tmp_path, content):
    from examples.bridgedata import catalog as bridgedata

    path = tmp_path / "shards.tsv"
    path.write_text(content)
    assert callable(getattr(bridgedata, "load_shard_catalog", None)), "catalog loader is missing"
    with pytest.raises(bridgedata.BridgeDataError, match="invalid shard catalog"):
        bridgedata.load_shard_catalog(path)


def _response(status=200, body=b"", **headers):
    head = f"HTTP/1.1 {status} Fixture\r\n"
    head += "".join(f"{key.replace('_', '-')}: {value}\r\n" for key, value in headers.items())
    return head.encode("ascii") + b"\r\n" + body


def _pin(body, ordinal=0):
    from examples.bridgedata.catalog import BridgeShard

    return BridgeShard(_shard_row(ordinal)[0], len(body), sha256(body).hexdigest(), 1, 1)


def test_fetch_defaults_to_twelve_pinned_shards_and_reuses_verified_cache(archive, configure_catalog, capsys):
    from examples.bridgedata import fetch

    bodies = [f"shard {ordinal}".encode() for ordinal in range(13)]
    pins = [_pin(body, ordinal) for ordinal, body in enumerate(bodies)]
    cache = configure_catalog(pins)
    (cache / f"{pins[1].sha256}.tfrecord").write_bytes(bodies[1])
    requests = archive(
        _response(body=bodies[0], Content_Length=len(bodies[0]), Set_Cookie="archive_session=test"),
        *(_response(body=body) for body in bodies[2:12]),
    )

    assert fetch.main([]) == 0
    output = capsys.readouterr()
    first, *progress = output.err.splitlines()
    assert "12 BridgeData shards" in first and f"{sum(map(len, bodies[:12])):,} bytes" in first
    assert all(any(pin.name in line for line in progress) for pin in pins[:12])
    assert str(cache) in output.out
    assert len(requests) == 11
    for request, pin in zip(requests, (pins[0], *pins[2:12]), strict=True):
        assert request.startswith(
            b"GET /datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/" + pin.name.encode() + b" HTTP/1.1\r\n"
        )
        headers = request.lower()
        assert b"accept-encoding: identity\r\n" in headers
        assert b"user-agent: litdata-small-file-packing-sample/1.0\r\n" in headers
        assert all(header not in headers for header in (b"authorization:", b"cookie:", b"range:"))
    assert {
        path.name: path.read_bytes() for path in cache.iterdir()
    } == {f"{pin.sha256}.tfrecord": body for pin, body in zip(pins[:12], bodies[:12], strict=True)}


def test_default_catalog_contains_release_pins():
    from examples.bridgedata.catalog import load_shard_catalog

    pins = load_shard_catalog()[:3]
    assert [pin.ordinal for pin in pins] == [0, 1, 2]
    assert [pin.size_bytes for pin in pins] == [108381239, 109294165, 117475363]
    assert [pin.sha256 for pin in pins] == [
        "04e67b7ba8c66a1990d72f9fb2d0861d1203623c74d9d2c4d4678f928ba4f579",
        "529f2340db9bb5ada057f6740e0bf8bf3c2d40b956bfadb3b39bb5bdd4e09728",
        "cf73deb5515955735ea344834a93ef914fd2799dd3af4ed02c158b75787305d2",
    ]


def test_released_placeholder_fingerprint():
    from examples.bridgedata.prepare import PLACEHOLDER_JPEG_BYTES, PLACEHOLDER_JPEG_SHA256

    assert PLACEHOLDER_JPEG_BYTES == 1651
    assert PLACEHOLDER_JPEG_SHA256 == "4e207474f920185432bbf3c9a1701c25fba703ebbaabc4aabf4c7c2ca0609309"


@pytest.mark.parametrize("headers,match", [({"Content_Length": 4}, "Content-Length"),
                                           ({"Content_Encoding": "gzip"}, "encoding")])
def test_fetch_validates_headers_before_reading_the_body(archive, tmp_path, monkeypatch, headers, match):
    from http.client import HTTPResponse

    from examples.bridgedata import fetch
    from examples.bridgedata.catalog import BridgeDataError

    archive(_response(body=b"shard", **headers))
    monkeypatch.setattr(HTTPResponse, "read1", lambda *_: pytest.fail("read body before validating headers"))
    with pytest.raises(BridgeDataError, match=match):
        fetch.download_shard(_pin(b"shard"), cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "wire,reason",
    [
        (_response(body=b"shard", Content_Length=4), "Content-Length"),
        (_response(body=b"shard plus extra"), "exceeds its pinned size"),
        (_response(body=b"shar"), "pinned size"),
        (_response(body=b"SHARD"), "SHA-256"),
        (_response(206, body=b"shard"), "HTTP 206"),
        (_response(302, Location="https://other.invalid/shard"), "HTTP 302"),
        (_response(body=b"shard", Content_Encoding="gzip"), "encoding"),
    ],
)
def test_fetch_never_publishes_an_invalid_response(archive, tmp_path, wire, reason):
    from examples.bridgedata import fetch
    from examples.bridgedata.catalog import BridgeDataError

    requests = archive(wire)
    with pytest.raises(BridgeDataError, match=reason):
        fetch.download_shard(_pin(b"shard"), cache_dir=tmp_path)
    assert len(requests) == 1
    assert list(tmp_path.iterdir()) == []


def test_fetch_retries_throttling_and_interrupted_transfer(archive, monkeypatch, tmp_path):
    from examples.bridgedata import fetch

    monkeypatch.setattr(fetch, "sleep", lambda _: None)
    requests = archive(
        _response(429, Retry_After=0),
        _response(503, Retry_After=0),
        _response(body=b"sh", Content_Length=5),
        _response(body=b"shard", Content_Length=5),
    )
    destination = fetch.download_shard(_pin(b"shard"), cache_dir=tmp_path)
    assert len(requests) == 4
    assert destination.read_bytes() == b"shard"
    assert list(tmp_path.iterdir()) == [destination]


def test_fetch_deadline_stops_before_long_retry_delay(archive, tmp_path):
    from examples.bridgedata import fetch
    from examples.bridgedata.catalog import BridgeDataError

    requests = archive(_response(503, Retry_After=120))
    with pytest.raises(BridgeDataError, match="timed out"):
        fetch.download_shard(_pin(b"shard"), cache_dir=tmp_path, total_seconds=10)
    assert len(requests) == 1
    assert list(tmp_path.iterdir()) == []


def test_fetch_replaces_a_corrupt_cached_shard(archive, tmp_path):
    from examples.bridgedata import fetch

    pin = _pin(b"shard")
    path = tmp_path / f"{pin.sha256}.tfrecord"
    path.write_bytes(b"SHARD")
    requests = archive(_response(body=b"shard"))
    assert fetch.download_shard(pin, cache_dir=tmp_path) == path
    assert path.read_bytes() == b"shard"
    assert len(requests) == 1
    assert list(tmp_path.iterdir()) == [path]


def test_fetch_with_explicit_shard_count(archive, configure_catalog):
    from examples.bridgedata import fetch

    cache = configure_catalog([_pin(b"shard"), _pin(b"other", 1)])
    requests = archive(_response(body=b"shard"))
    assert fetch.main(["--shards", "1"]) == 0
    assert len(requests) == 1
    assert len(list(cache.iterdir())) == 1
    assert fetch.main(["--shards", "3"]) == 2
    assert len(requests) == 1


def test_fetch_shell_wrapper_runs_from_another_directory(tmp_path):
    shell = Path(__file__).resolve().parents[2] / "examples" / "bridgedata" / "fetch.sh"
    outcome = subprocess.run(["bash", shell, "--help"], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert outcome.returncode == 0, outcome.stderr
    assert "--shards" in outcome.stdout
