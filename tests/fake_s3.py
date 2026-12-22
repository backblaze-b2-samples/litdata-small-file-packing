import json
from dataclasses import dataclass, field
from io import BytesIO
from itertools import count
from pathlib import Path
from threading import Lock

from botocore.exceptions import ClientError

from b2_dataset_chunks.storage import key_problem


@dataclass
class ObjectVersion:
    version_id: str
    body: bytes | None
    metadata: dict = field(default_factory=dict)

    @property
    def etag(self):
        return f'"{self.version_id}"'


class FakeS3:
    """Versioned S3 transport double with current-object visibility and pagination."""

    def __init__(self, page_size=1000):
        self.objects = {}
        self.page_size = page_size
        self.ids = count(1)
        self.delete_calls = []
        self._write_lock = Lock()

    def put_object(self, *, Bucket, Key, Body, Metadata=None, **kwargs):
        if problem := key_problem(Key):
            raise ClientError({"Error": {"Code": "InvalidArgument", "Message": problem}}, "PutObject")
        body = Body if isinstance(Body, bytes) else Body.read()
        with self._write_lock:
            version = ObjectVersion(str(next(self.ids)), body, Metadata or {})
            self.objects.setdefault(Key, []).insert(0, version)
        return {"VersionId": version.version_id}

    def upload_fileobj(self, Fileobj, Bucket, Key, ExtraArgs=None, Callback=None, Config=None):
        body = bytearray()
        while block := Fileobj.read(64 * 1024):
            body.extend(block)
            if Callback is not None:
                Callback(len(block))
        self.put_object(Bucket=Bucket, Key=Key, Body=bytes(body), **(ExtraArgs or {}))

    def get_object(self, *, Bucket, Key, VersionId=None, IfMatch=None):
        version = self._get(Key, VersionId)
        if IfMatch is not None and version.etag != IfMatch:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "GetObject")
        return {
            "Body": BytesIO(version.body),
            "ContentLength": len(version.body),
            "Metadata": version.metadata,
            "VersionId": version.version_id,
            "ETag": version.etag,
        }

    def head_object(self, *, Bucket, Key):
        version = self._get(Key, None)
        return {"ContentLength": len(version.body), "Metadata": version.metadata}

    def _get(self, key, version_id):
        versions = self.objects.get(key, [])
        if version_id is None:
            versions = versions[:1]
        for version in versions:
            if version.body is not None and (version_id is None or version.version_id == version_id):
                return version
        raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")

    def delete_object(self, *, Bucket, Key):
        version = ObjectVersion(str(next(self.ids)), None)
        self.objects.setdefault(Key, []).insert(0, version)
        return {"VersionId": version.version_id, "DeleteMarker": True}

    def delete_objects(self, *, Bucket, Delete):
        assert Delete["Quiet"] is False
        entries = Delete["Objects"]
        assert len(entries) <= 1000
        self.delete_calls.append(entries)
        for entry in entries:
            key, version_id = entry["Key"], entry["VersionId"]
            remaining = [v for v in self.objects.get(key, []) if v.version_id != version_id]
            if remaining:
                self.objects[key] = remaining
            else:
                self.objects.pop(key, None)
        return {"Deleted": list(entries)}

    def get_paginator(self, operation):
        assert operation in {"list_objects_v2", "list_object_versions"}
        return _Paginator(self, operation)


class _Paginator:
    def __init__(self, fake, operation):
        self.fake = fake
        self.operation = operation

    def paginate(self, *, Bucket, Prefix):
        rows = []
        for key, versions in sorted(self.fake.objects.items()):
            if not key.startswith(Prefix):
                continue
            if self.operation == "list_objects_v2":
                if versions[0].body is not None:
                    rows.append(("Contents", {
                        "Key": key, "Size": len(versions[0].body), "ETag": versions[0].etag,
                    }))
                continue
            for index, version in enumerate(versions):
                row = {"Key": key, "VersionId": version.version_id, "IsLatest": index == 0}
                if version.body is None:
                    rows.append(("DeleteMarkers", row))
                else:
                    rows.append(("Versions", {**row, "Size": len(version.body)}))
        for start in range(0, len(rows), self.fake.page_size):
            page = {}
            for group, row in rows[start : start + self.fake.page_size]:
                page.setdefault(group, []).append(row)
            yield page


class FileBackedS3(FakeS3):
    """Persist PUTs so CLI subprocesses share published objects."""

    def __init__(self, state: Path):
        super().__init__()
        self.state = state
        self._persist_lock = Lock()
        if state.exists():
            for key, history in json.loads(state.read_bytes()).items():
                self.objects[key] = [
                    ObjectVersion(version, bytes.fromhex(body), metadata)
                    for version, body, metadata in history
                ]
            highest = max(int(item.version_id) for history in self.objects.values() for item in history)
            self.ids = count(highest + 1)

    def put_object(self, **kwargs):
        with self._persist_lock:
            result = super().put_object(**kwargs)
            data = {
                key: [(item.version_id, item.body.hex(), item.metadata) for item in history]
                for key, history in self.objects.items()
            }
            pending = self.state.with_suffix(".pending")
            pending.write_text(json.dumps(data))
            pending.replace(self.state)
            return result
