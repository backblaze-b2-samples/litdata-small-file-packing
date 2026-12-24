import json
from io import BytesIO

import pytest
from botocore.exceptions import ClientError, ReadTimeoutError
from botocore.response import StreamingBody

ROOT = "sample/fixture/"
BUCKET = "fixture-bucket"


@pytest.fixture
def catalog(s3):
    from b2_dataset_chunks.catalog import Catalog
    from b2_dataset_chunks.storage import B2Storage, load_config

    return Catalog(B2Storage(load_config()))


def put(s3, key, body=b"data"):
    return s3.put_object(Bucket=BUCKET, Key=key, Body=body)["VersionId"]


def publish_version(catalog, dataset, version, *, source=None, ready=True):
    scope = catalog.version_scope(dataset, version)
    store = catalog.storage
    catalog.write_owner(scope, ["manifest.json", "version.json", "index.json", "chunk-0.bin"])
    store.put_json(scope.prefix + "manifest.json", {"source": source})
    store.put_json(scope.prefix + "version.json", {"item_count": 1})
    if ready:
        store.put_json(scope.prefix + "chunk-0.bin", {})
        store.put_json(scope.prefix + "index.json", {"chunks": []})
    return scope


def test_ready_version_resolution_and_next_allocation(catalog, s3):
    from b2_dataset_chunks.storage import InputError

    s3.page_size = 2
    v1 = publish_version(catalog, "sample", "v1")
    v9 = publish_version(catalog, "sample", "v9")
    v10 = publish_version(catalog, "sample", "v10")
    publish_version(catalog, "sample", "v11", ready=False)
    s3.delete_object(Bucket=BUCKET, Key=ROOT + "sample/v12/foreign")
    put(s3, ROOT + "sample-2/v99/owner.json")
    assert catalog.next_version("sample") == "v13"
    assert catalog.resolve_version_record("sample")[0] == v10
    assert catalog.resolve_version_record("sample", "v9")[0] == v9
    with pytest.raises(InputError, match="ready"):
        catalog.resolve_version_record("sample", "v11")
    assert [item["prefix"] for item in catalog.list_completed("sample")] == [
        v1.prefix, v9.prefix, v10.prefix,
    ]


@pytest.mark.parametrize("failure", ["truncated", "503"])
def test_latest_version_propagates_storage_read_failure(catalog, s3, monkeypatch, failure):
    from b2_dataset_chunks.storage import InvalidRecord, StorageError

    publish_version(catalog, "sample", "v1")
    latest = publish_version(catalog, "sample", "v2")
    key = latest.prefix + "version.json"
    get_object = s3.get_object

    def fail_latest_read(**kwargs):
        if kwargs["Key"] != key:
            return get_object(**kwargs)
        if failure == "503":
            raise ClientError({"Error": {"Code": "ServiceUnavailable"}}, "GetObject")
        response = get_object(**kwargs)
        response["Body"] = StreamingBody(BytesIO(response["Body"].read()[:1]), response["ContentLength"])
        return response

    monkeypatch.setattr(s3, "get_object", fail_latest_read)
    with pytest.raises(StorageError, match=r"version\.json") as caught:
        catalog.storage.read_json(key, scope=latest.prefix)
    assert not isinstance(caught.value, InvalidRecord)
    with pytest.raises(type(caught.value), match=r"version\.json"):
        catalog.resolve_version_record("sample")


def test_latest_version_skips_invalid_record_but_explicit_version_reports_it(catalog, s3):
    from b2_dataset_chunks.storage import InvalidRecord

    older = publish_version(catalog, "sample", "v1")
    latest = publish_version(catalog, "sample", "v2")
    put(s3, latest.prefix + "version.json", b"{")

    assert catalog.resolve_version_record("sample")[0] == older
    with pytest.raises(InvalidRecord):
        catalog.resolve_version_record("sample", "v2")


def test_list_requires_matching_owner_and_completion(catalog, s3):
    raw = catalog.raw_scope("sample")
    ready = catalog.run_scope("sample", "benchmark-20261221T123456Z")
    partial = catalog.run_scope("sample", "benchmark-20261221T123457Z")
    catalog.write_owner(raw, ["upload.json", "file"])
    catalog.write_owner(ready, ["run.json", "report.md"])
    catalog.write_owner(partial, ["run.json"])
    catalog.storage.put_json(ready.prefix + "run.json", {"kind": "benchmark"})
    put(s3, ready.prefix + "report.md", b"run report")
    put(s3, ROOT + "other/raw/upload.json", b"{}")
    put(s3, ROOT + "other/runs/benchmark-20261221T123456Z/run.json", b"{}")
    assert [row["prefix"] for row in catalog.list_completed()] == [ready.prefix]
    put(s3, raw.prefix + "file")
    catalog.storage.put_json(raw.prefix + "upload.json", {"files": []})
    assert [row["kind"] for row in catalog.list_completed()] == ["raw", "run"]


def test_list_flags_a_damaged_receipt_and_keeps_healthy_rows(catalog, s3, capsys):
    from b2_dataset_chunks.cli import main

    healthy = publish_version(catalog, "demo", "v1")
    damaged = publish_version(catalog, "demo", "v2")
    put(s3, damaged.prefix + "version.json", b"{invalid")

    assert main(["list", "demo", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert [row["prefix"] for row in listing["items"]] == [healthy.prefix]
    [row] = listing["unfinished"]
    assert (row["prefix"], row["status"]) == (damaged.prefix, "damaged")
    assert row["delete_command"] == f"b2-dataset-chunks delete demo --version v2 --prefix {ROOT}"

    assert main(["list", "demo"]) == 0
    assert f"version {damaged.prefix!r} (damaged," in capsys.readouterr().out


def test_owner_requires_empty_destination_and_declares_inventory(catalog, s3):
    from b2_dataset_chunks.storage import InputError

    scope = catalog.version_scope("sample", "v1")
    s3.delete_object(Bucket=BUCKET, Key=scope.prefix + "foreign")
    names = ["manifest.json", "version.json", "index.json"]
    with pytest.raises(InputError, match="populated"):
        catalog.write_owner(scope, names)
    assert scope.prefix + "owner.json" not in s3.objects

    scope = catalog.version_scope("sample", "v2")
    catalog.write_owner(scope, names)
    body = s3.get_object(Bucket=BUCKET, Key=scope.prefix + "owner.json")["Body"]
    owner = json.load(body)
    assert owner["prefix"] == scope.prefix
    assert owner["dataset"] == "sample"
    assert set(owner["objects"]) == set(names)


def test_deletes_exact_versions_and_markers_keeps_foreign_and_siblings(catalog, s3):
    s3.page_size = 2
    raw = catalog.raw_scope("demo")
    catalog.write_owner(raw, ["upload.json", "nested/a # %é.bin"])
    key = raw.prefix + "nested/a # %é.bin"
    first = put(s3, key, b"one")
    second = put(s3, key, b"two")
    tombstone = s3.delete_object(Bucket=BUCKET, Key=key)["VersionId"]
    foreign = raw.prefix + "other.bin"
    put(s3, foreign)
    sibling = ROOT + "demo-2/raw/owner.json"
    put(s3, sibling)
    unmarked = ROOT + "demo/v1/chunk.bin"
    put(s3, unmarked)
    mismatch = catalog.version_scope("demo", "v2")
    expected = ["manifest.json", "index.json", "version.json"]
    catalog.write_owner(mismatch, expected)
    other = catalog.version_scope("demo-2", "v2")
    catalog.write_owner(other, expected)
    marker = catalog.storage.read_json(other.prefix + "owner.json", scope=other.prefix)
    put(s3, mismatch.prefix + "owner.json", json.dumps(marker).encode())

    deletion = catalog.plan_delete("demo")
    assert {(item.target, item.reason) for item in deletion.kept} == {
        (foreign, "unexpected key"),
        (ROOT + "demo/v1/", "missing owner marker"),
        (mismatch.prefix, "mismatched owner marker"),
    }
    assert {entry.identity for entry in deletion.entries if entry.key == key} == {
        (key, first), (key, second), (key, tombstone),
    }
    assert deletion.count == 4
    catalog.execute_delete(deletion)
    assert set(s3.objects) == {
        foreign, sibling, unmarked, mismatch.prefix + "owner.json", other.prefix + "owner.json",
    }
    assert [entry["Key"] for entry in s3.delete_calls[-1]] == [raw.prefix + "owner.json"]


def test_malformed_owner_marker_is_kept(catalog, s3):
    scope = catalog.raw_scope("demo")
    marker = scope.prefix + "owner.json"
    put(s3, marker, b'{"objects":["safe"],"objects":["foreign"]}')
    put(s3, scope.prefix + "foreign")
    deletion = catalog.plan_delete("demo")
    assert deletion.count == 0
    assert [(item.target, item.reason) for item in deletion.kept] == [
        (scope.prefix, "mismatched owner marker")
    ]
    catalog.execute_delete(deletion)
    assert len(s3.objects) == 2
    assert not s3.delete_calls


@pytest.mark.parametrize("failure", ["per-key", "denied", "unconfirmed", "residual"])
def test_failed_delete_preserves_owner(catalog, s3, monkeypatch, failure):
    from b2_dataset_chunks.storage import StorageError

    scope = catalog.raw_scope("demo")
    catalog.write_owner(scope, ["upload.json", "file"])
    key = scope.prefix + "file"
    version_id = put(s3, key)

    def partial(**kwargs):
        entry = {"Key": key, "VersionId": version_id}
        if failure in {"per-key", "denied"}:
            code = "403" if failure == "denied" else "unsafe-provider-code"
            return {"Deleted": [entry], "Errors": [{**entry, "Code": code, "Message": BUCKET}]}
        if failure == "unconfirmed":
            return {"Deleted": [{"Key": key, "VersionId": "a-different-version"}]}
        return {"Deleted": [entry]}

    monkeypatch.setattr(s3, "delete_objects", partial)
    messages = {
        "per-key": "Delete response reported errors", "denied": "docs/setup-b2.md#if-it-does-not-work",
        "unconfirmed": "Could not confirm deletion under prefix", "residual": "remain",
    }
    with pytest.raises(StorageError, match=messages[failure]) as error:
        catalog.execute_delete(catalog.plan_delete("demo"))
    assert BUCKET not in str(error.value)
    assert "unsafe-provider-code" not in str(error.value)
    assert scope.prefix + "owner.json" in s3.objects
    assert key in s3.objects


def test_deletion_relists_after_deleting_marker(catalog, s3, monkeypatch):
    from b2_dataset_chunks.storage import StorageError

    scope = catalog.raw_scope("demo")
    catalog.write_owner(scope, ["upload.json"])
    monkeypatch.setattr(s3, "delete_objects", lambda **kwargs: {"Deleted": kwargs["Delete"]["Objects"]})
    with pytest.raises(StorageError, match="remain"):
        catalog.execute_delete(catalog.plan_delete("demo"))


def test_final_verification_checks_all_planned_versions(catalog, s3, monkeypatch):
    from b2_dataset_chunks.storage import StorageError

    scope = catalog.raw_scope("demo")
    catalog.write_owner(scope, ["upload.json", "file"])
    key = scope.prefix + "file"
    put(s3, key)
    original = s3.objects[key]
    delete = s3.delete_objects

    def restore_unseen_version(**kwargs):
        result = delete(**kwargs)
        if any(item["Key"] == scope.owner_key for item in result["Deleted"]):
            s3.objects[key] = original
        return result

    monkeypatch.setattr(s3, "delete_objects", restore_unseen_version)
    with pytest.raises(StorageError, match="remain"):
        catalog.execute_delete(catalog.plan_delete("demo"))


def test_delete_previews_ready_dependents_across_datasets(catalog, s3):
    raw = catalog.raw_scope("demo")
    catalog.write_owner(raw, ["upload.json", "nested/file"])
    put(s3, raw.prefix + "nested/file")
    source = {"kind": "raw", "prefix": raw.prefix}
    direct = publish_version(catalog, "demo", "v1", source=source)
    sibling = publish_version(catalog, "demo-2", "v10", source=source)
    publish_version(catalog, "demo-2", "v11", source=source, ready=False)
    publish_version(catalog, "demo-2", "v12", source={"kind": "raw", "prefix": raw.prefix + "other/"})
    nested = publish_version(catalog, "demo-2", "v13", source={"kind": "prefix", "prefix": raw.prefix + "nested/"})
    publish_version(catalog, "demo-2", "v14", source={"kind": "prefix", "prefix": direct.prefix})
    publish_version(catalog, "other", "v1", source={"kind": "raw", "prefix": ROOT + "demo-3/raw/"})
    target = catalog.plan_delete("demo")
    assert target.dependencies == (direct.prefix, sibling.prefix, nested.prefix)
    catalog.execute_delete(target)
    assert raw.prefix + "nested/file" not in s3.objects
    assert sibling.prefix + "index.json" in s3.objects


@pytest.mark.parametrize(("record", "body"), [
    ("version.json", b"{invalid"),
    ("manifest.json", b"{invalid"),
    ("version.json", b'{"source":{"kind":"raw"}}'),
    ("version.json", None),
    ("manifest.json", None),
])
def test_delete_blocks_unknown_raw_dependencies_until_damaged_version_is_removed(
    catalog, s3, monkeypatch, record, body,
):
    from b2_dataset_chunks.storage import InvalidRecord

    raw = catalog.raw_scope("demo")
    catalog.write_owner(raw, ["upload.json", "file"])
    raw_file = raw.prefix + "file"
    put(s3, raw_file)
    damaged = publish_version(catalog, "other", "v1", source={"kind": "raw", "prefix": raw.prefix})
    if body is None:
        get_object = s3.get_object

        def miss_record(**kwargs):
            if kwargs["Key"] == damaged.prefix + record:
                raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            return get_object(**kwargs)

        monkeypatch.setattr(s3, "get_object", miss_record)
    else:
        put(s3, damaged.prefix + record, body)

    with pytest.raises(InvalidRecord, match="Cannot determine the raw source") as error:
        catalog.plan_delete("demo")
    assert damaged.prefix in str(error.value)
    assert f"b2-dataset-chunks delete other --version v1 --prefix {ROOT}" in str(error.value)
    assert raw_file in s3.objects and not s3.delete_calls

    catalog.execute_delete(catalog.plan_delete("other", version="v1"))
    assert raw_file in s3.objects
    assert not any(key.startswith(damaged.prefix) for key in s3.objects)
    catalog.execute_delete(catalog.plan_delete("demo"))
    assert raw_file not in s3.objects


@pytest.mark.parametrize("dataset", ["demo", "other"])
@pytest.mark.parametrize("failure", ["timeout", "denied"])
def test_delete_preserves_dependency_read_errors(catalog, s3, monkeypatch, dataset, failure):
    from b2_dataset_chunks.storage import StorageError

    raw = catalog.raw_scope("demo")
    catalog.write_owner(raw, ["upload.json", "file"])
    raw_file = raw.prefix + "file"
    put(s3, raw_file)
    version = publish_version(catalog, dataset, "v1", source={"kind": "raw", "prefix": raw.prefix})
    key = version.prefix + "version.json"
    get_object = s3.get_object

    def fail_read(**kwargs):
        if kwargs["Key"] == key:
            if failure == "timeout":
                raise ReadTimeoutError(endpoint_url="https://example.test")
            raise ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject")
        return get_object(**kwargs)

    monkeypatch.setattr(s3, "get_object", fail_read)
    with pytest.raises(StorageError) as original:
        catalog.storage.read_json(key, scope=version.prefix)
    with pytest.raises(type(original.value)) as error:
        catalog.plan_delete("demo")
    assert str(error.value) == str(original.value)
    assert raw_file in s3.objects and not s3.delete_calls


@pytest.mark.parametrize("kept", [False, True], ids=["planned", "kept"])
def test_delete_dataset_with_a_damaged_version(catalog, s3, kept):
    from b2_dataset_chunks.storage import StorageError

    raw = catalog.raw_scope("demo")
    catalog.write_owner(raw, ["upload.json", "file"])
    put(s3, raw.prefix + "file")
    damaged = publish_version(catalog, "demo", "v1", source={"kind": "raw", "prefix": raw.prefix})
    put(s3, damaged.prefix + "version.json", b"{invalid")

    if kept:
        owner = catalog.read_owner(damaged)
        put(s3, damaged.owner_key, b"{}")
        catalog.storage.put_json(damaged.owner_key, owner)
        with pytest.raises(StorageError, match="Cannot determine the raw source"):
            catalog.plan_delete("demo")
        assert raw.prefix + "file" in s3.objects and not s3.delete_calls
    else:
        catalog.execute_delete(catalog.plan_delete("demo"))
        assert not any(key.startswith(catalog.dataset_prefix("demo")) for key in s3.objects)


def test_delete_incomplete_version_and_exact_run(catalog, s3):
    incomplete = publish_version(catalog, "demo", "v1", ready=False)
    complete = publish_version(catalog, "demo", "v10")
    run = catalog.run_scope("demo", "benchmark-20261221T123456Z")
    catalog.write_owner(run, ["run.json"])
    catalog.storage.put_json(run.prefix + "run.json", {})
    catalog.execute_delete(catalog.plan_delete("demo", version="v1"))
    assert all(not key.startswith(incomplete.prefix) for key in s3.objects)
    assert complete.prefix + "index.json" in s3.objects
    catalog.execute_delete(catalog.plan_delete("demo", run=run.name))
    assert all(not key.startswith(run.prefix) for key in s3.objects)
    assert complete.prefix + "index.json" in s3.objects


@pytest.mark.parametrize("explicit", [False, True])
def test_resolving_a_version_isolated_from_an_unreadable_newer_receipt(catalog, s3, monkeypatch, explicit):
    v1 = publish_version(catalog, "sample", "v1")
    v2 = publish_version(catalog, "sample", "v2")
    put(s3, v2.prefix + "version.json", b"{invalid")
    get_object = s3.get_object
    reads = []

    def record(**kwargs):
        reads.append(kwargs["Key"])
        return get_object(**kwargs)

    monkeypatch.setattr(s3, "get_object", record)
    assert catalog.resolve_version_record("sample", "v1" if explicit else None) == (v1, {"item_count": 1})
    if explicit:
        assert reads == [v1.owner_key, v1.prefix + "version.json"]
    else:
        assert v2.prefix + "version.json" in reads
