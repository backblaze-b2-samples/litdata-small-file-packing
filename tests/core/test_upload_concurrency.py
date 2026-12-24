import errno
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, BrokenBarrierError, Event, Lock

import pytest
from botocore.exceptions import ClientError

ROOT = "sample/fixture/demo/raw/"


def upload(folder: Path):
    from b2_dataset_chunks.cli import main

    return main(["upload", "demo", str(folder), "--json"])


@pytest.fixture
def input_folder(tmp_path):
    folder = tmp_path / "input"
    folder.mkdir()
    return folder


@pytest.mark.parametrize("remaining", [1, 0])
def test_resume_reports_stored_checks_and_remaining_upload(
    s3, input_folder, monkeypatch, capsys, upload_backoff, remaining,
):
    (input_folder / "a.txt").write_bytes(b"aa")
    (input_folder / "b.txt").write_bytes(b"bbb")
    put = s3.put_object

    def interrupt(**kwargs):
        if kwargs["Key"] == ROOT + ("b.txt" if remaining else "upload.json"):
            if remaining:
                assert stored.wait(2)
            raise KeyboardInterrupt
        result = put(**kwargs)
        if kwargs["Key"] == ROOT + "a.txt":
            stored.set()
        return result

    stored = Event()
    with monkeypatch.context() as interrupted:
        interrupted.setattr(s3, "put_object", interrupt)
        assert upload(input_folder) == 130
    first = capsys.readouterr()
    assert f"Uploading 2 files, 5 bytes under prefix {ROOT!r}." in first.err
    assert "Uploading 0 of 2, 0 of 5 bytes" in first.err

    head = s3.head_object
    attempts = []

    def transient_head(**kwargs):
        if kwargs["Key"] == ROOT + "a.txt":
            attempts.append(None)
            if len(attempts) == 1:
                raise ClientError({"Error": {"Code": "RequestTimeout"}}, "HeadObject")
        return head(**kwargs)

    monkeypatch.setattr(s3, "head_object", transient_head)
    assert upload(input_folder) == 0
    resumed = capsys.readouterr()
    assert json.loads(resumed.out) == {
        "prefix": ROOT, "dataset": "demo", "count": 2, "bytes": 5, "hidden": 0,
    }
    intermediate = ("Hashing 1 of", "Checking stored files 1 of 2")
    assert [line for line in resumed.err.splitlines() if not line.startswith(intermediate)] == [
        "Hashing 0 of 2, 0 bytes",
        "Hashing 2 of 2, 5 bytes",
        f"Resuming upload under prefix {ROOT!r}. " + (
            "1 file stored, 1 to upload (3 bytes)." if remaining else "2 files stored, 0 to upload (0 bytes)."
        ),
        f"Checking stored files 0 of {2 - remaining}, 0 bytes",
        f"Checking stored files {2 - remaining} of {2 - remaining}, {5 - 3 * remaining} bytes",
        *(["Uploading 1 of 2, 2 of 5 bytes", "Uploading 2 of 2, 5 of 5 bytes"] if remaining else []),
    ]
    assert len(attempts) == 2 and len(upload_backoff) == 1
    assert len(s3.objects[ROOT + "a.txt"]) == len(s3.objects[ROOT + "b.txt"]) == 1


@pytest.mark.parametrize("stored_state", ["wrong size", "wrong sha256", "missing"])
def test_resume_checks_listed_objects_before_uploading(s3, input_folder, monkeypatch, capsys, stored_state):
    (input_folder / "a.txt").write_bytes(b"a")
    (input_folder / "b.txt").write_bytes(b"bb")
    put = s3.put_object

    def interrupt_receipt(**kwargs):
        if kwargs["Key"] == ROOT + "upload.json":
            raise KeyboardInterrupt
        return put(**kwargs)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(s3, "put_object", interrupt_receipt)
        assert upload(input_folder) == 130
    capsys.readouterr()
    a_key, b_key = ROOT + "a.txt", ROOT + "b.txt"
    del s3.objects[b_key]
    if stored_state == "wrong size":
        s3.objects[a_key][0].body = b"longer"
    elif stored_state == "wrong sha256":
        s3.objects[a_key][0].metadata["sha256"] = "different"
    else:
        head = s3.head_object

        def vanish(**kwargs):
            del s3.objects[kwargs["Key"]]
            return head(**kwargs)

        monkeypatch.setattr(s3, "head_object", vanish)

    if stored_state == "missing":
        assert upload(input_folder) == 0
        assert "Uploading 0 of 2, 0 of 3 bytes" in capsys.readouterr().err
        assert s3.objects[a_key][0].body == b"a"
        assert s3.objects[b_key][0].body == b"bb"
    else:
        assert upload(input_folder) == 1
        result = capsys.readouterr()
        assert "Stored file does not match the upload inventory at 'a.txt'." in result.err
        assert "Uploading" not in result.err and not result.out
        assert set(s3.objects) == {ROOT + "owner.json", a_key}


@pytest.mark.parametrize("resuming", [False, True])
def test_upload_and_resume_overlap_and_report_in_completion_order(s3, input_folder, monkeypatch, capsys, resuming):
    (input_folder / "a.txt").write_bytes(b"a")
    (input_folder / "b.txt").write_bytes(b"bb")
    if resuming:
        put = s3.put_object

        def interrupted_completion(**kwargs):
            if kwargs["Key"].endswith("/upload.json"):
                raise KeyboardInterrupt
            return put(**kwargs)

        with monkeypatch.context() as interrupted:
            interrupted.setattr(s3, "put_object", interrupted_completion)
            assert upload(input_folder) == 130
        capsys.readouterr()

    both_started = Barrier(2, timeout=2)
    second_reported = Event()
    from b2_dataset_chunks.cli import Reporter

    progress = Reporter.progress
    label_to_check = "Checking stored files" if resuming else "Uploading"

    def report(self, label, position, total, size, total_bytes=None):
        if label == label_to_check and position == 1 and size == 2:
            second_reported.set()
        progress(self, label, position, total, size, total_bytes)

    def check_overlap(key):
        try:
            both_started.wait()
        except BrokenBarrierError:
            pytest.fail("The two requests never overlapped")
        if key.endswith("/a.txt"):
            assert second_reported.wait(2), "The completed second request was not reported first"

    if resuming:
        head = s3.head_object

        def coordinated_head(**kwargs):
            check_overlap(kwargs["Key"])
            return head(**kwargs)

        monkeypatch.setattr(s3, "head_object", coordinated_head)
    else:
        send = s3.upload_fileobj

        def coordinated_upload(file, bucket, key, **kwargs):
            check_overlap(key)
            send(file, bucket, key, **kwargs)

        monkeypatch.setattr(s3, "upload_fileobj", coordinated_upload)
    monkeypatch.setattr(Reporter, "progress", report)

    assert upload(input_folder) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 2
    assert len(s3.objects[ROOT + "a.txt"]) == 1
    assert len(s3.objects[ROOT + "b.txt"]) == 1


@pytest.mark.parametrize(("problem", "status"), [("failure", 1), ("interrupt", 130)])
def test_upload_stops_submitting_after_failure_or_interrupt(s3, input_folder, monkeypatch, capsys, problem, status):
    from b2_dataset_chunks import storage
    from b2_dataset_chunks.cli import Reporter

    for number in range(40):
        (input_folder / f"{number:02d}.txt").touch()

    started = []
    submitted = []
    lock = Lock()
    both_started = Barrier(2, timeout=2)
    finished_stopping = Event()
    backing_off = Event()
    backoff_stopped = Event()

    class CoordinatedEvent(Event):
        def wait(self, timeout=None):
            backing_off.set()
            if super().wait(2):
                backoff_stopped.set()
                return True
            pytest.fail("Stopping the transfer did not wake the retry wait")

    shutdown = ThreadPoolExecutor.shutdown
    submit = ThreadPoolExecutor.submit
    progress = Reporter.progress
    upload_object = s3.upload_fileobj

    def track_submit(self, *args, **kwargs):
        submitted.append(None)
        return submit(self, *args, **kwargs)

    def stop(self, *args, **kwargs):
        if kwargs.get("cancel_futures"):
            finished_stopping.set()
        return shutdown(self, *args, **kwargs)

    def send(file, bucket, key, **kwargs):
        with lock:
            started.append(key)
        if key.endswith(("/00.txt", "/01.txt")):
            try:
                both_started.wait()
            except BrokenBarrierError:
                pytest.fail("The requests did not overlap before the failure")
        if key.endswith("/00.txt"):
            assert backing_off.wait(2), "The other worker never began waiting to retry"
            if problem == "interrupt":
                upload_object(file, bucket, key, **kwargs)
                return
            raise ClientError({"Error": {"Code": "NoSuchBucket"}}, "PutObject")
        if key.endswith("/01.txt"):
            raise ClientError({"Error": {"Code": "RequestTimeout"}}, "PutObject")
        assert finished_stopping.wait(5), "An active request was not released during cancellation"

    def interrupt_after_progress(self, label, position, total, size, total_bytes=None):
        if problem == "interrupt" and label == "Uploading" and position == 1:
            raise KeyboardInterrupt
        progress(self, label, position, total, size, total_bytes)

    monkeypatch.setattr(Reporter, "progress", interrupt_after_progress)
    monkeypatch.setattr(storage, "Event", CoordinatedEvent)
    monkeypatch.setattr(ThreadPoolExecutor, "submit", track_submit)
    monkeypatch.setattr(ThreadPoolExecutor, "shutdown", stop)
    monkeypatch.setattr(s3, "upload_fileobj", send)
    assert upload(input_folder) == status
    assert 2 <= len(started) <= 32
    assert len(started) <= len(submitted) <= 32
    assert ROOT + "32.txt" not in started
    assert ROOT + "upload.json" not in s3.objects
    result = capsys.readouterr()
    assert not result.out
    assert ("Interrupted" if problem == "interrupt" else "Could not complete upload") in result.err
    assert backoff_stopped.is_set()


@pytest.mark.parametrize("source_error", [True, False])
def test_local_os_error_reports_reason_and_only_the_input_path(s3, input_folder, monkeypatch, capsys, source_error):
    source = input_folder / ("source\nname.txt" if source_error else "source.txt")
    source.touch()
    if source_error:
        lstat = Path.lstat

        def inaccessible(path):
            if path == source:
                raise PermissionError(errno.EACCES, "Permission denied", path)
            return lstat(path)

        monkeypatch.setattr(Path, "lstat", inaccessible)
    else:
        def full_disk(*args, **kwargs):
            raise OSError(errno.ENOSPC, "No space left on device", "/private/scratch")

        from b2_dataset_chunks import cli

        monkeypatch.setattr(cli, "TemporaryFile", full_disk)

    assert upload(input_folder) == 1
    result = capsys.readouterr()
    errors = [line for line in result.err.splitlines() if line.startswith("Error")]
    assert len(errors) == 1 and not result.out
    if source_error:
        assert "Permission denied" in errors[0] and repr(str(source)) in errors[0]
    else:
        assert "No space left on device" in errors[0] and "/private/scratch" not in result.err


def test_upload_reports_missing_user_path(s3, input_folder, capsys):
    missing = input_folder / "missing"
    assert upload(missing) == 2
    result = capsys.readouterr()
    assert "No such file or directory" in result.err and "Check the path" in result.err
    assert str(missing) in result.err
    assert not result.out


def test_large_progress_uses_readable_counts(capsys):
    from b2_dataset_chunks.cli import Reporter

    Reporter().progress("Uploading", 17_224, 17_224, 303_435_123, 303_435_123)
    assert "17,224 of 17,224, 303,435,123 of 303,435,123 bytes" in capsys.readouterr().err
