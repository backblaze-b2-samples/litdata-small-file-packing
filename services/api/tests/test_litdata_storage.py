"""The B2 <-> LitData boundary: endpoint, user agent and transport reach LitData's own client."""

from app.config import settings
from app.repo import litdata_storage


def test_storage_options_derive_endpoint_from_region(monkeypatch):
    monkeypatch.setattr(settings, "b2_region", "region-under-test")
    opts = litdata_storage.storage_options()
    assert opts["endpoint_url"] == "https://s3.region-under-test.backblazeb2.com"
    assert opts["region_name"] == "region-under-test"
    assert opts["config"].user_agent_extra == "b2ai-litdata-small-file-packing"


def test_litdata_builds_its_client_with_our_endpoint_and_user_agent(monkeypatch):
    """Constructs litdata.streaming.client.S3Client exactly as optimize/StreamingDataset do."""
    monkeypatch.setattr(settings, "b2_region", "other-test-region")
    monkeypatch.setattr(settings, "b2_application_key_id", "test-key-id")
    monkeypatch.setattr(settings, "b2_application_key", "test-key")
    client = litdata_storage.litdata_client()
    assert client.meta.endpoint_url == "https://s3.other-test-region.backblazeb2.com"
    assert client.meta.config.user_agent_extra == "b2ai-litdata-small-file-packing"
    assert "b2ai-litdata-small-file-packing" in client.meta.config.user_agent_extra


def test_obstore_transport_is_disabled():
    """obstore would bypass user_agent_extra; every LitData request must use boto3."""
    from litdata.streaming import downloader
    from litdata.streaming.async_prefetch import downloader_supports_aupload

    assert litdata_storage.boto3_transport_forced()
    s3 = downloader.S3Downloader("s3://bucket/x", "/tmp/litdata-test-cache", [], litdata_storage.storage_options())
    assert not downloader_supports_aupload(s3)


def test_dataset_uri_layout(monkeypatch):
    monkeypatch.setattr(settings, "b2_bucket_name", "my-bucket")
    monkeypatch.setattr(settings, "sample_root_prefix", "litdata")
    assert litdata_storage.dataset_uri("fleet-a", 2) == "s3://my-bucket/litdata/optimized/fleet-a/v2"


def test_optimize_can_run_on_a_worker_thread():
    """LitData registers a SIGINT handler in DataProcessor.run; off the main thread
    that must not raise, because the API runs optimize on its job worker."""
    import threading

    from litdata.processing import data_processor

    errors = []

    def register():
        try:
            data_processor.signal.signal(data_processor.signal.SIGINT, lambda *_: None)
        except ValueError as e:
            errors.append(e)

    t = threading.Thread(target=register)
    t.start()
    t.join()
    assert errors == []
