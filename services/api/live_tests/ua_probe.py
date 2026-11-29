"""Record the User-Agent of every boto3 request, in every LitData process.

`ProbeConfig` replaces the `config` in `storage_options()` for a live test.
Pickle stores it by reference, so each spawned child that receives
storage_options (optimize workers, the `_upload_fn` uploader) imports this
module, which wraps botocore's `Endpoint._send` to append one JSON line per
request to the file named by `LITDATA_UA_PROBE_FILE`. Requests sent by obstore
never pass through botocore, so they would be missing from the log: a chunk
upload counts as covered only when its PutObject line is there.
"""

import json
import os

from botocore import endpoint

from app.repo.litdata_storage import B2Config, boto3_transport_forced

PROBE_ENV = "LITDATA_UA_PROBE_FILE"
_original_send = endpoint.Endpoint._send


def _record(request) -> None:
    path = os.environ.get(PROBE_ENV)
    if not path:
        return
    agent = request.headers.get("User-Agent", b"")
    line = {
        "pid": os.getpid(),
        "method": request.method,
        "url": request.url.split("?", 1)[0],
        "user_agent": agent.decode() if isinstance(agent, bytes) else str(agent),
        "boto3_transport_forced": boto3_transport_forced(),
    }
    with open(path, "a") as f:
        f.write(json.dumps(line) + "\n")


def _send(self, request):
    _record(request)
    return _original_send(self, request)


endpoint.Endpoint._send = _send


class ProbeConfig(B2Config):
    """B2Config whose unpickling also installs the request recorder."""


def probe_options(options: dict) -> dict:
    return {**options, "config": ProbeConfig(**options["config"]._user_provided_options)}


def read_log(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
