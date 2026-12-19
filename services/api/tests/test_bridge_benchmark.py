from collections import Counter
from hashlib import sha256

import pytest

from app.service import benchmark, records, runs


def test_bridge_benchmark_compares_same_steps_and_counts_cold_reads(packed_bridge):
    fixture = packed_bridge
    first = benchmark.run_benchmark(fixture.dataset, 1, fixture.manifest, items=None, num_workers=0)
    requests = fixture.requests[:]
    fixture.requests.clear()
    second = benchmark.run_benchmark(fixture.dataset, 1, fixture.manifest, items=None, num_workers=0)

    assert Counter(fixture.requests) == Counter(requests)
    packed, raw = first["packed"], first["per_object"]
    expected = sha256(b"".join(bytes.fromhex(entry["checksum"]) for entry in fixture.manifest)).hexdigest()
    assert packed.sha256 == raw.sha256 == second["packed"].sha256 == expected
    assert packed.checksum_mismatches == raw.checksum_mismatches == 0
    assert packed.items == raw.items == len(fixture.manifest)
    assert first["exactly_once"].passed
    assert packed.requests == 3
    assert raw.requests == sum(1 + len(entry["cameras"]) for entry in fixture.manifest)
    assert "cold cache" in packed.request_count_method
    assert requests.count(("GET", fixture.index_key)) == 1
    assert sorted(key for method, key in requests if method == "GET" and key.startswith(fixture.raw_prefix)) == sorted(
        obj["key"] for entry in fixture.manifest for obj in [entry["step_json"], *entry["cameras"]]
    )


@pytest.mark.parametrize("damaged_side", ["raw-jpeg", "raw-json", "packed"])
def test_bridge_run_report_records_digest_damage(packed_bridge, damaged_side):
    fixture = packed_bridge
    entry = fixture.manifest[-1]
    obj = entry["step_json"] if damaged_side == "raw-json" else entry["cameras"][0]
    frame = fixture.bucket.objects[obj["key"]]
    damaged = bytes([frame[0] ^ 1]) + frame[1:]
    if damaged_side.startswith("raw-"):
        fixture.bucket.put_bytes(obj["key"], damaged)
    else:
        chunk_key = next(key for key in fixture.bucket.objects if key.endswith(".bin"))
        chunk = fixture.bucket.objects[chunk_key]
        assert frame in chunk
        fixture.bucket.put_bytes(chunk_key, chunk.replace(frame, damaged, 1))

    run_id = "bridge-check"
    runs.run_job({
        "run_id": run_id, "dataset_id": fixture.dataset, "version": 1, "kind": "benchmark",
        "host": "test", "created_at": records.now().isoformat(),
        "config": {"benchmark_items": "all", "batch_size": 32, "num_workers": 0, "per_object_concurrency": 2},
    })
    report = runs.get_run(run_id)
    assert report.status.state == "succeeded"
    assert report.packed.sha256 != report.per_object.sha256
    assert report.packed.checksum_mismatches == int(damaged_side == "packed")
    assert report.per_object.checksum_mismatches == int(damaged_side.startswith("raw-"))
    assert not report.exactly_once.passed
    assert report.exactly_once.checksum_mismatches == 1


def test_partial_benchmark_reads_each_selected_rlds_object_once(packed_bridge):
    result = benchmark.run_benchmark(packed_bridge.dataset, 1, packed_bridge.manifest, items=2, num_workers=0)
    assert result["exactly_once"].passed
    assert result["per_object"].requests > result["per_object"].items == 2
    entries = packed_bridge.manifest[-2:]
    expected = [obj["key"] for entry in entries for obj in [entry["step_json"], *entry["cameras"]]]
    assert Counter(key for method, key in packed_bridge.requests
                   if method == "GET" and key.startswith(packed_bridge.raw_prefix)) == Counter(expected)
