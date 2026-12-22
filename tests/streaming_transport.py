import io
import json
import os
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit
from xml.etree import ElementTree

import boto3
from botocore.awsrequest import AWSResponse


class _Raw(io.BytesIO):
    def stream(self, amt=1024, decode_content=False):
        while block := self.read(amt):
            yield block


def store_objects(directory, objects):
    for key, data in objects.items():
        path = directory / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def install_transport(patch, directory: Path, log: Path):
    from b2_dataset_chunks.storage import B2Config

    client = boto3.Session.client

    def respond(request, **kwargs):
        url = urlsplit(request.url)
        query = parse_qs(url.query)
        key = unquote(url.path).removeprefix("/").removeprefix("fixture-bucket/")
        agent = request.headers.get("User-Agent", b"")
        row = {"key": key, "method": request.method, "pid": os.getpid(), "agent": agent.decode()}
        with log.open("a") as file:
            file.write(json.dumps(row) + "\n")
        if query.get("list-type") == ["2"]:
            prefix = query.get("prefix", [""])[0]
            encoded = query.get("encoding-type") == ["url"]
            tree = ElementTree.Element("ListBucketResult")
            ElementTree.SubElement(tree, "IsTruncated").text = "false"
            if encoded:
                ElementTree.SubElement(tree, "EncodingType").text = "url"
            for path in sorted(directory.rglob("*")):
                name = path.relative_to(directory).as_posix()
                if name.startswith(prefix) and path.is_file():
                    entry = ElementTree.SubElement(tree, "Contents")
                    ElementTree.SubElement(entry, "Key").text = quote(name) if encoded else name
                    ElementTree.SubElement(entry, "Size").text = str(path.stat().st_size)
            return AWSResponse(request.url, 200, {}, _Raw(ElementTree.tostring(tree)))
        path = directory / key
        size = path.stat().st_size
        headers = {"Content-Length": str(size), "ETag": '"fixture-etag"'}
        if request.method == "HEAD":
            return AWSResponse(request.url, 200, headers, _Raw())
        with path.open("rb") as file:
            if "Range" not in request.headers:
                return AWSResponse(request.url, 200, headers, _Raw(file.read()))
            start, _, stop = request.headers["Range"].decode().removeprefix("bytes=").partition("-")
            begin = int(start)
            end = min(int(stop), size - 1) if stop else size - 1
            file.seek(begin)
            data = file.read(end - begin + 1)
        headers.update({"Content-Length": str(len(data)), "Content-Range": f"bytes {begin}-{end}/{size}"})
        return AWSResponse(request.url, 206, headers, _Raw(data))

    def attach(self, service_name, *args, **kwargs):
        result = client(self, service_name, *args, **kwargs)
        if service_name == "s3":
            result.meta.events.register("before-send.s3", respond)
        return result

    patch.setattr(boto3.Session, "client", attach)
    patch.setattr(B2Config, "endpoint_url", property(lambda self: "http://127.0.0.1:1"))


def install_spawn_transport(directory: Path, log: Path):
    import pytest
    from conftest import install_network_guard

    patch = pytest.MonkeyPatch()
    install_network_guard(patch)
    install_transport(patch, directory, log)
