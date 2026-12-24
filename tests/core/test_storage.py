import socket

import pytest
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import ClientError

BUCKET = "fixture-bucket"
ROOT = "sample/fixture/"


def test_environment_overrides_local_file_and_prefix(monkeypatch, tmp_path):
    from b2_dataset_chunks.storage import load_config

    monkeypatch.delenv("PYTHON_DOTENV_DISABLED")
    monkeypatch.setenv("B2_APPLICATION_KEY_ID", "from-environment")
    (tmp_path / ".env").write_text(
        "B2_APPLICATION_KEY_ID=from-file\nB2_APPLICATION_KEY=fake-key\n"
        "B2_BUCKET_NAME=fixture-bucket\nB2_REGION=fixture-region\n"
        "B2_SAMPLE_ROOT=local/root\nB2_PUBLIC_URL_BASE=https://example.test\n"
    )
    assert load_config().root == "local/root/"
    config = load_config("explicit/root/")
    assert config.root == "explicit/root/"
    assert config.key_id == "from-environment"
    assert config.application_key == "fake-key"
    assert config.bucket == BUCKET
    assert config.region == "fixture-region"
    assert config.endpoint_url == "https://s3.fixture-region.backblazeb2.com"
    assert config.public_url_base == "https://example.test"
    assert "fake-key" not in repr(config)
    assert BUCKET not in repr(config)


def test_environment_file_is_only_loaded_from_current_directory(monkeypatch, tmp_path):
    from b2_dataset_chunks.storage import InputError, load_config

    monkeypatch.delenv("PYTHON_DOTENV_DISABLED")
    (tmp_path / ".env").write_text("B2_SAMPLE_ROOT=parent/root/\n")
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    with pytest.raises(InputError, match="B2_SAMPLE_ROOT"):
        load_config()


@pytest.mark.parametrize("prefix", ["", "/", "/root", "root//", "root//nested", "root/../nested", "root/./nested"])
def test_invalid_root_is_refused(configured, prefix):
    from b2_dataset_chunks.storage import InputError, load_config

    with pytest.raises(InputError, match="prefix"):
        load_config(prefix)


@pytest.mark.parametrize("prefix", [" sample/root", "sample/root "])
@pytest.mark.parametrize("from_env", [False, True])
def test_root_with_surrounding_spaces_is_refused(configured, monkeypatch, prefix, from_env):
    from b2_dataset_chunks.storage import InputError, load_config

    if from_env:
        monkeypatch.setenv("B2_SAMPLE_ROOT", prefix)
    with pytest.raises(InputError, match="leading or trailing spaces"):
        load_config(None if from_env else prefix)


def test_missing_root_is_refused(configured, monkeypatch):
    from b2_dataset_chunks.storage import InputError, load_config

    monkeypatch.delenv("B2_SAMPLE_ROOT")
    with pytest.raises(InputError, match="B2_SAMPLE_ROOT"):
        load_config()


@pytest.mark.parametrize(("name", "placeholder"), [
    ("B2_APPLICATION_KEY_ID", "your_key_id"),
    ("B2_APPLICATION_KEY", "your_application_key"),
    ("B2_BUCKET_NAME", "your-bucket-name"),
    ("B2_REGION", "your-b2-region"),
    ("B2_SAMPLE_ROOT", "your-sample-root/"),
])
def test_placeholder_is_reported_by_variable_name(configured, monkeypatch, name, placeholder):
    from b2_dataset_chunks.storage import InputError, load_config

    monkeypatch.setenv(name, placeholder)
    with pytest.raises(InputError, match=name) as error:
        load_config()
    assert placeholder not in str(error.value)


def test_attributed_client_uses_explicit_transport_settings(configured, monkeypatch):
    from b2_dataset_chunks import storage

    def client(service, **options):
        assert service == "s3"
        return options

    monkeypatch.setattr(storage.boto3, "client", client)
    options = storage.make_s3_client(storage.load_config())
    config = options["config"]
    assert options["endpoint_url"] == "https://s3.fixture-region.backblazeb2.com"
    assert config.user_agent_extra == "b2ai-litdata-small-file-packing"
    assert config.connect_timeout == 5
    assert config.read_timeout == 30
    assert config.retries == {"mode": "standard", "total_max_attempts": 8}
    assert config.max_pool_connections == 32


@pytest.mark.parametrize("code", ["SlowDown", "ServiceUnavailable", "InternalError", "RequestTimeout"])
def test_bulk_delete_retries_only_failed_exact_versions(s3, monkeypatch, code):
    from b2_dataset_chunks import storage

    b2 = storage.B2Storage(storage.load_config())
    key = ROOT + "data"
    keep_success = s3.put_object(Bucket=BUCKET, Key=key, Body=b"old")["VersionId"]
    retry = s3.put_object(Bucket=BUCKET, Key=key, Body=b"new")["VersionId"]
    calls, pauses = [], []
    delete = s3.delete_objects

    def temporarily_fails(*, Bucket, Delete):
        ids = [entry["VersionId"] for entry in Delete["Objects"]]
        calls.append(ids)
        if len(calls) <= 2:
            successes = [{"Key": key, "VersionId": keep_success}] if len(calls) == 1 else []
            response = delete(Bucket=Bucket, Delete={"Quiet": False, "Objects": successes})
            response["Errors"] = [{"Key": key, "VersionId": retry, "Code": code}]
            return response
        return delete(Bucket=Bucket, Delete=Delete)

    monkeypatch.setattr(storage, "sleep", pauses.append, raising=False)
    monkeypatch.setattr(s3, "delete_objects", temporarily_fails)
    b2.delete_versions(ROOT, [storage.ObjectVersion(key, keep_success, 3), storage.ObjectVersion(key, retry, 3)])
    assert calls == [[keep_success, retry], [retry], [retry]]
    assert 0 < pauses[0] < pauses[1]
    assert key not in s3.objects


def test_temporary_bulk_delete_failure_has_a_bounded_retry_budget(s3, monkeypatch):
    from b2_dataset_chunks import storage

    b2 = storage.B2Storage(storage.load_config())
    key = ROOT + "data"
    calls, pauses = [], []

    def unavailable(**kwargs):
        calls.append(kwargs["Delete"]["Objects"])
        return {"Errors": [{"Key": key, "VersionId": "1", "Code": "SlowDown"}]}

    monkeypatch.setattr(storage, "sleep", pauses.append, raising=False)
    monkeypatch.setattr(s3, "delete_objects", unavailable)
    with pytest.raises(storage.StorageError, match=r"Delete response reported errors .* \(1\)"):
        b2.delete_versions(ROOT, [storage.ObjectVersion(key, "1", 0)])
    assert len(calls) == 4
    assert pauses == [1, 2, 4]


def test_bulk_delete_fails_on_permanent_error_even_with_temporary_errors(s3, monkeypatch):
    from b2_dataset_chunks import storage

    b2 = storage.B2Storage(storage.load_config())
    key = ROOT + "data"
    calls, pauses = [], []

    def mixed_errors(**kwargs):
        calls.append(kwargs["Delete"]["Objects"])
        return {"Errors": [
            {"Key": key, "VersionId": "1", "Code": "SlowDown"},
            {"Key": key, "VersionId": "2", "Code": "InvalidRequest", "Message": BUCKET},
        ]}

    monkeypatch.setattr(storage, "sleep", pauses.append, raising=False)
    monkeypatch.setattr(s3, "delete_objects", mixed_errors)
    with pytest.raises(storage.StorageError, match=r"Delete response reported errors .* \(2\)") as error:
        b2.delete_versions(ROOT, [storage.ObjectVersion(key, str(i), 0) for i in (1, 2)])
    assert len(calls) == 1
    assert not pauses
    assert BUCKET not in str(error.value)


@pytest.mark.parametrize("key", ["sample/fixture-other/a", "sample/fixture/", "sample/fixture/../outside"])
def test_write_and_delete_are_scoped(s3, key):
    from b2_dataset_chunks.storage import B2Storage, InputError, ObjectVersion, load_config

    storage = B2Storage(load_config())
    with pytest.raises(InputError, match="outside"):
        storage.put_json(key, {})
    with pytest.raises(InputError, match="outside"):
        storage.delete_versions(ROOT, [ObjectVersion(key, "1", 0)])
    assert s3.objects == {}
    assert s3.delete_calls == []


@pytest.mark.parametrize(("code", "wrapped", "denied"), [
    ("AccessDenied", True, True), ("403", False, True), ("Unexpected provider title", False, False),
])
def test_storage_errors_remove_provider_details(code, wrapped, denied):
    from b2_dataset_chunks.storage import StorageError, storage_operation

    with pytest.raises(StorageError) as caught, storage_operation("upload", ROOT):
        try:
            raise ClientError({"Error": {"Code": code, "Message": "fixture-secret fixture-bucket"}}, "PutObject")
        except ClientError:
            if wrapped:
                raise S3UploadFailedError("fixture-secret fixture-bucket") from None
            raise
    message = str(caught.value)
    assert ROOT in message
    assert ("docs/setup-b2.md#if-it-does-not-work" in message) is denied
    for secret in ("fixture-secret", BUCKET, "Unexpected provider title"):
        assert secret not in message
    assert caught.value.__context__ is None


@pytest.mark.parametrize("code", ["403", "Forbidden"])
def test_head_reports_the_refused_prefix_without_provider_details(s3, monkeypatch, code):
    from b2_dataset_chunks.storage import B2Storage, StorageError, load_config

    prefix = ROOT + "sample/raw/"
    key = prefix + "sample.txt"
    storage = B2Storage(load_config())
    assert storage.head(key, scope=prefix) is None

    def deny(**kwargs):
        assert kwargs["Key"] == key
        raise ClientError(
            {"Error": {"Code": code, "Message": "private diagnostics fixture-bucket"}},
            "HeadObject",
        )

    monkeypatch.setattr(s3, "head_object", deny)
    with pytest.raises(StorageError, match="B2 access denied") as caught:
        storage.head(key, scope=prefix)
    message = str(caught.value)
    assert prefix in message and "docs/setup-b2.md" in message
    assert "private diagnostics" not in message and BUCKET not in message
    assert caught.value.__cause__ is None and caught.value.__context__ is None


def test_network_guard_refuses_external_dns_and_connect():
    with pytest.raises(AssertionError, match="External network"):
        socket.getaddrinfo("example.test", 443)
    with socket.socket() as client, pytest.raises(AssertionError, match="External network"):
        client.connect(("192.0.2.1", 443))
