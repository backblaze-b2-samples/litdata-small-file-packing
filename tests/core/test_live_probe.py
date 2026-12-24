import json
from types import SimpleNamespace

from botocore.httpsession import URLLib3Session
from live_b2_probe import install


def test_live_recorder_passes_through_mocked_responses_and_keeps_only_safe_metadata(monkeypatch, tmp_path):
    path = tmp_path / "requests.jsonl"
    monkeypatch.setenv("B2_SAMPLE_ROOT", "sample/fixture/")
    monkeypatch.setenv("B2_BUCKET_NAME", "fixture-bucket")
    monkeypatch.setenv("LIVE_B2_REQUEST_LOG", str(path))
    monkeypatch.delenv("LIVE_B2_PAUSE_AFTER_CHUNK", raising=False)
    responses = [SimpleNamespace(status_code=status) for status in (503, 200, 200)]
    response_iter = iter(responses)
    with monkeypatch.context() as patch:
        patch.setattr(URLLib3Session, "send", lambda session, request: next(response_iter))
        install()
        session = URLLib3Session()
        headers = {"User-Agent": b"boto3 b2ai-litdata-small-file-packing", "Authorization": b"fixture-secret"}
        uri = "sample/fixture/nested/%23%25%20caf%C3%A9%5C.bin?versionId=fixture-version"
        request = SimpleNamespace(method="GET", url="https://fixture-bucket.fixture.invalid/" + uri, headers=headers)
        assert session.send(request) is responses[0]
        assert session.send(request) is responses[1]
        request.url = "https://fixture.invalid/fixture-bucket/" + uri
        request.method = "HEAD"
        assert session.send(request) is responses[2]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["method"] for row in rows] == ["GET", "GET", "HEAD"]
    assert all(row.keys() == {"method", "key", "user_agent", "pid"} for row in rows)
    assert {row["key"] for row in rows} == {"nested/#% café\\.bin"}
    assert {row["user_agent"] for row in rows} == {headers["User-Agent"].decode()}


def test_request_recorder_sets_up_a_subprocess_log(configured, tmp_path):
    import subprocess
    import sys

    from live_b2_probe import RequestRecorder

    recorder = RequestRecorder(tmp_path)
    run = subprocess.run([sys.executable, "-c", """
from pathlib import Path
import os
from botocore.httpsession import URLLib3Session

assert URLLib3Session.send.__module__ == "live_b2_probe"
Path(os.environ["LIVE_B2_REQUEST_LOG"]).write_text('{"method": "GET"}\\n')
"""], **recorder.options("observe"), capture_output=True, text=True, check=False, timeout=10)
    assert run.returncode == 0, run.stderr
    assert recorder.requests("observe") == [{"method": "GET"}]
