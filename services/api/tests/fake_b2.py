"""In-memory stand-in for `app.repo.b2_bulk`, so service tests never touch the network."""

import json
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from app.repo import b2_bulk


class FakeBucket:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def put_bytes(self, key, body, content_type="application/octet-stream"):
        self.objects[key] = bytes(body)

    def put_json(self, key, payload):
        self.objects[key] = json.dumps(payload, default=str).encode()

    def get_bytes(self, key):
        return self.objects.get(key)

    def get_json(self, key):
        body = self.objects.get(key)
        return None if body is None else json.loads(body)

    def _obj(self, key):
        return {"Key": key, "Size": len(self.objects[key]), "LastModified": datetime(2026, 11, 1, tzinfo=UTC)}

    def list_prefix(self, prefix):
        return [self._obj(k) for k in sorted(self.objects) if k.startswith(prefix)]

    def list_child_prefixes(self, prefix):
        names = {k[len(prefix) :].split("/", 1)[0] for k in self.objects if k.startswith(prefix) and "/" in k[len(prefix) :]}
        return sorted(names)

    def list_page(self, prefix, cursor, limit):
        keys = [k for k in sorted(self.objects) if k.startswith(prefix)]
        start = int(cursor or 0)
        page = keys[start : start + limit]
        nxt = str(start + limit) if start + limit < len(keys) else None
        return [self._obj(k) for k in page], nxt

    def delete_prefix(self, prefix):
        doomed = [k for k in self.objects if k.startswith(prefix)]
        for k in doomed:
            del self.objects[k]
        return len(doomed)

    def install(self, monkeypatch):
        for name in (
            "put_bytes", "put_json", "get_bytes", "get_json", "list_prefix",
            "list_child_prefixes", "list_page", "delete_prefix",
        ):
            monkeypatch.setattr(b2_bulk, name, getattr(self, name))
        monkeypatch.setattr(b2_bulk, "stored_bytes", lambda prefix: sum(o["Size"] for o in self.list_prefix(prefix)))
        monkeypatch.setattr(b2_bulk, "invalidate_listing", lambda: None)
        return self


def install_litdata_bucket(bucket, monkeypatch):
    """Use the real LitData reader with offline ranged GETs and whole-chunk downloads."""
    from litdata.streaming import downloader

    from app.config import settings

    requests = []

    def get_object(*, Bucket, Key, Range=None):
        assert Bucket == settings.b2_bucket_name
        requests.append(("GET", Key))
        b2_bulk._on_before_send()
        body = bucket.objects[Key]
        if Range is not None:
            start, end = map(int, Range.removeprefix("bytes=").split("-"))
            body = body[start : end + 1]
        return {"Body": BytesIO(body), "ContentLength": len(body)}

    def download_file(bucket_name, key, filename, Config):
        assert not Config.use_threads
        requests.append(("HEAD", key))
        with get_object(Bucket=bucket_name, Key=key)["Body"] as body:
            Path(filename).write_bytes(body.read())

    monkeypatch.setattr(downloader, "S3Client", lambda **_: SimpleNamespace(
        client=SimpleNamespace(get_object=get_object, download_file=download_file),
    ))

    def get_bytes(key, *, max_bytes=None):
        if key not in bucket.objects:
            return None
        with get_object(Bucket=settings.b2_bucket_name, Key=key)["Body"] as body:
            return body.read() if max_bytes is None else body.read(max_bytes + 1)

    monkeypatch.setattr(b2_bulk, "get_bytes", get_bytes)
    monkeypatch.setattr(b2_bulk, "_ensure_hook", lambda: None)
    return requests
