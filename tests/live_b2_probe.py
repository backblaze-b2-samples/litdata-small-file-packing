import hashlib
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit

from botocore.httpsession import URLLib3Session


class RequestRecorder:
    """Capture botocore sends in a CLI subprocess and its spawned readers."""

    def __init__(self, work: Path):
        self.work = work.resolve()
        self.startup = self.work / "startup"
        self.startup.mkdir()
        (self.startup / "sitecustomize.py").write_text(
            f"import sys\nsys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
            "from live_b2_probe import install\nsys.path.pop(0)\ninstall()\n",
            encoding="utf-8",
        )

    def options(self, name, **settings):
        return {
            "cwd": self.work,
            "env": {
                **os.environ, "PYTHONPATH": str(self.startup), "PYTHON_DOTENV_DISABLED": "1",
                "TMPDIR": ".", "LIVE_B2_REQUEST_LOG": str(self.work / f"{name}.jsonl"), **settings,
            },
        }

    def requests(self, name):
        path = self.work / f"{name}.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="ascii").splitlines()]


def request_entry(request, root, bucket):
    url = urlsplit(request.url)
    path = unquote(url.path.removeprefix("/"))
    if not url.hostname.startswith(f"{bucket}."):
        path = path.removeprefix(f"{bucket}/")
    relative = path[len(root):] if path.startswith(root) else None
    user_agent = request.headers.get("User-Agent", "")
    if isinstance(user_agent, bytes):
        user_agent = user_agent.decode("ascii", errors="replace")
    return {"method": request.method, "key": relative, "user_agent": user_agent, "pid": os.getpid()}


def install():
    root, bucket = os.environ["B2_SAMPLE_ROOT"], os.environ["B2_BUCKET_NAME"]
    log = Path(os.environ["LIVE_B2_REQUEST_LOG"])
    pause = os.getenv("LIVE_B2_PAUSE_AFTER_CHUNK")
    send = URLLib3Session.send

    def record(session, request):
        row = request_entry(request, root, bucket)
        with log.open("ab", buffering=0) as file:
            file.write(json.dumps(row).encode("ascii") + b"\n")
        response = send(session, request)
        if (
            pause and row["method"] == "PUT" and (row["key"] or "").startswith("interrupted/v1/chunk-")
            and 200 <= response.status_code < 300
        ):
            # B2 has stored the chunk while the CLI still waits for its PUT to return.
            Path(pause).touch()
            time.sleep(120)
        return response

    URLLib3Session.send = record


def read_items(dataset, source, output):
    from b2_dataset_chunks import open_dataset

    reader = open_dataset(dataset, shuffle=False)
    rows = []
    if source:
        for index in range(len(reader)):
            item = reader[index]
            assert item["index"] == index
            assert item["data"] == (Path(source) / item["path"]).read_bytes()
            rows.append({
                "index": index, "path": item["path"], "size": len(item["data"]),
                "sha256": hashlib.sha256(item["data"]).hexdigest(), "checksum": item["checksum"],
            })
    else:
        from litdata import StreamingDataLoader

        loader = StreamingDataLoader(
            reader, batch_size=4, num_workers=2, multiprocessing_context="spawn",
        )
        for batch in loader:
            assert batch.keys() == {"index", "checksum", "packed_checksum", "payload", "label", "score"}
            for index, payload, label, score, raw, packed in zip(
                batch["index"].tolist(), batch["payload"], batch["label"], batch["score"].tolist(),
                batch["checksum"], batch["packed_checksum"], strict=True,
            ):
                rows.append({
                    "index": index, "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload),
                    "label": label, "score": score, "checksum": raw, "packed_checksum": packed,
                })
    Path(output).write_text(json.dumps({"pid": os.getpid(), "items": rows}), encoding="utf-8")


if __name__ == "__main__":
    read_items(*sys.argv[1:])
