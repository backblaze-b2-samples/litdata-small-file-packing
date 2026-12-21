import ipaddress
import socket
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from main import app


@pytest.fixture(autouse=True)
def deny_external_network(monkeypatch):
    """Block external connections in normal API tests and permit local IPC."""
    install_network_guard(monkeypatch)


def install_network_guard(monkeypatch):
    message = "External network access is forbidden in normal API tests; mock the repo boundary"

    def is_loopback(host):
        if host in (None, "", "localhost", b"localhost"):
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def guard_connect(connect):
        def blocked_connect(sock, address, *args, **kwargs):
            if sock.family != socket.AF_UNIX and not is_loopback(address[0]):
                raise AssertionError(message)
            return connect(sock, address, *args, **kwargs)
        return blocked_connect

    real_lookup = socket.getaddrinfo

    def blocked_lookup(host, *args, **kwargs):
        if not is_loopback(host):
            raise AssertionError(message)
        return real_lookup(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guard_connect(socket.socket.connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guard_connect(socket.socket.connect_ex))
    monkeypatch.setattr(socket, "getaddrinfo", blocked_lookup)


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
def packed_bridge(monkeypatch, tmp_path, request):
    """Run the production BridgeData pack against fixture RLDS shards and an in-memory B2."""
    from app.config import settings
    from app.repo import bridgedata
    from app.service import bridge_import, bridge_steps, packing, records, streaming
    from tests.bridge_fixture import install_rlds_catalog
    from tests.fake_b2 import FakeBucket, install_litdata_bucket

    monkeypatch.setattr(settings, "sample_root_prefix", "litdata/private-run/phase/")
    monkeypatch.setattr(settings, "b2_bucket_name", "fixture-bucket")
    monkeypatch.setattr(settings, "litdata_cache_dir", str(tmp_path / "cache"))
    bucket = FakeBucket().install(monkeypatch)
    mode = getattr(request, "param", None)
    training = mode == "training"
    if mode == "workers":
        monkeypatch.setitem(packing.CHUNK_BYTES, "4MB", 7100)
    pins = install_rlds_catalog(monkeypatch, tmp_path, shard_count=1, training=training)
    dataset = "bridge-fixture"
    raw_prefix = records.bridge_raw_prefix(dataset)
    staging = tmp_path / "staging"
    manifest = bridge_import.stage_rlds_steps(
        ((pin, bridgedata.download_shard(pin, allow_download=False)) for pin in pins), dataset, staging, lambda _: None,
    )
    for entry in manifest:
        for _, obj in bridge_steps.step_objects(entry):
            bucket.put_bytes(obj["key"], (staging / obj["key"]).read_bytes())
    version = packing.optimize_version(
        dataset, 1, manifest if training else list(reversed(manifest)), staging=staging,
        chunk_bytes="4MB", num_workers=1,
    )
    records.write_dataset({
        "dataset_id": dataset, "source": "bridgedata", "raw_prefix": raw_prefix, "versions": [version],
    })
    records.write_manifest(dataset, manifest)
    index_key = records.index_key(dataset, 1)
    requests = install_litdata_bucket(bucket, monkeypatch)
    yield SimpleNamespace(
        bucket=bucket, dataset=dataset, manifest=manifest, requests=requests, index_key=index_key,
        raw_prefix=raw_prefix,
    )
    streaming.forget_dataset(dataset)
    records.read_manifest.cache_clear()


@pytest.fixture(autouse=True)
def clear_list_cache():
    """Clear the repo's bucket-listing cache before each test so cached
    listings never leak across tests (keeps the pagination tests hermetic).

    Uses `_reset_state()` rather than `invalidate()` so a background
    stale-while-revalidate refresh from an earlier test can't leave the prefix
    marked as "refreshing" and suppress the next test's refresh."""
    from app.repo import list_cache

    list_cache._reset_state()
    yield


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    """Reset the per-IP rate-limit counters before each test , otherwise the
    whole suite shares one client IP and accumulates hits across tests."""
    from app.runtime import ratelimit

    ratelimit._reset_state()
    yield


@pytest.fixture(autouse=True)
def reset_shared_module_state():
    """Reset the remaining shared module state (B2 connectivity cache and the
    in-process metrics counters) so absolute-value assertions can't become
    order-dependent across the suite."""
    from app.repo import b2_client
    from app.runtime import metrics

    cached_get_s3_client = b2_client.get_s3_client
    cached_get_s3_client.cache_clear()
    b2_client._health_cache = None
    with metrics._lock:
        metrics._request_count.clear()
        metrics._request_duration_sum.clear()
        metrics._upload_count = 0
        metrics._upload_errors = 0
    yield
    cached_get_s3_client.cache_clear()


@pytest.fixture(autouse=True)
def default_key_prefix(monkeypatch):
    """Run every test with ALLOWED_KEY_PREFIX unset, whatever the developer's
    env file holds (the README recommends setting it with a scoped key). Tests
    about the prefix set it themselves."""
    from app.config import settings

    monkeypatch.setattr(settings, "allowed_key_prefix", "")


@pytest.fixture(autouse=True)
def isolate_download_counter(tmp_path, monkeypatch):
    """Redirect the persisted download counter to a temp file per test and
    reset the in-memory counter to 0. Keeps tests hermetic and prevents
    stray writes to services/api/data/."""
    from app.config import settings
    from app.repo import counter

    counter_path = tmp_path / "download_count.json"
    monkeypatch.setattr(settings, "download_count_file", str(counter_path))
    monkeypatch.setattr(counter, "_count", 0)
    yield


@pytest.fixture
def staged_rlds(monkeypatch, tmp_path):
    from app.service import bridge_import
    from tests.bridge_fixture import patch_placeholder, pinned_step_shard

    patch_placeholder(monkeypatch)
    path = tmp_path / "sample.tfrecord"
    shard = pinned_step_shard(path)
    staging = tmp_path / "raw-staging"
    manifest = bridge_import.stage_rlds_steps(((shard, path),), "rlds-sample", staging, lambda _: None)
    return SimpleNamespace(staging=staging, manifest=manifest, shard=shard, path=path)
