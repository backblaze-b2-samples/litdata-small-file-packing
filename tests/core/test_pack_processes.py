import errno
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest
from fake_s3 import FileBackedS3

ROOT = "sample/fixture/"


@pytest.fixture
def folder(tmp_path):
    directory = tmp_path / "input"
    directory.mkdir()
    (directory / "file").write_bytes(b"dataset input")
    return directory


def test_pack_sigint_stops_the_process_group_and_preserves_input(configured, folder, tmp_path):
    data = tmp_path / "data"
    folder.rename(data)
    (data / "second").write_bytes(b"preserve")
    control = tmp_path / "control"
    control.mkdir()
    process = _start_cli(
        tmp_path / "bucket.json", tmp_path, "pack", "demo", "--folder", str(data), "--workers", "2", "--json",
        interrupt=control,
    )

    def open_when_worker_reads():
        if not (control / "group").exists():
            return None
        fifo = (control / "fifo").read_text()
        try:
            return os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as error:
            if error.errno != errno.ENXIO:
                raise
            return None

    try:
        writer = _until(open_when_worker_reads, process)
        group = int((control / "group").read_text())
        with os.fdopen(writer, "wb"):
            process.send_signal(signal.SIGINT)
            stdout, stderr = process.communicate(timeout=25)
        assert process.returncode == 130, stderr
        assert not stdout and "Interrupted" in stderr
        deadline = time.monotonic() + 5
        while _group_exists(group) and time.monotonic() < deadline:
            time.sleep(0.03)
        assert not _group_exists(group), "Packing left a process in the optimizer's session"
        assert (data / "file").read_bytes() == b"dataset input"
        assert (data / "second").read_bytes() == b"preserve"
    finally:
        if (control / "group").exists():
            group = int((control / "group").read_text())
            with suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)
        _kill(process)


def test_sigkill_before_index_keeps_partial_version_unlisted_and_allocates_next(configured, folder, tmp_path):
    state = tmp_path / "bucket.json"
    paused = tmp_path / "paused"
    args = ("pack", "demo", "--folder", str(folder), "--workers", "1", "--json")
    process = _start_cli(state, tmp_path, *args, pause=paused)
    try:
        _until(paused.exists, process)
        process.kill()
        process.communicate(timeout=15)
        assert process.returncode == -signal.SIGKILL
    finally:
        _kill(process)
    stored = FileBackedS3(state)
    prefix = ROOT + "demo/v1/"
    assert prefix + "owner.json" in stored.objects and prefix + "version.json" in stored.objects
    assert any(key.startswith(prefix + "chunk-") for key in stored.objects)
    assert prefix + "index.json" not in stored.objects
    listing = _start_cli(state, tmp_path, "list", "demo", "--json")
    output, stderr = listing.communicate(timeout=15)
    assert listing.returncode == 0, stderr
    assert json.loads(output)["items"] == []
    again = _start_cli(state, tmp_path, *args)
    try:
        output, stderr = again.communicate(timeout=30)
        assert again.returncode == 0, stderr
        assert json.loads(output)["version"] == "v2"
    finally:
        _kill(again)


def _group_exists(group):
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def _until(condition, process):
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline and process.poll() is None:
        if ready := condition():
            return ready
        time.sleep(0.03)
    if process.poll() is not None:
        _, stderr = process.communicate()
        pytest.fail(f"CLI exited before reaching the expected process state: {stderr}")
    pytest.fail("CLI never reached the expected process state")


def _kill(process):
    if process.poll() is None:
        process.kill()
        process.communicate(timeout=10)


def _start_cli(state, temp, *args, pause=None, interrupt=None):
    script = """
from pathlib import Path
import os
import sys
import threading

sys.path.insert(0, sys.argv[1])
from fake_s3 import FileBackedS3
from b2_dataset_chunks import cli, storage
fake = FileBackedS3(Path(sys.argv[2]))
storage.make_s3_client = lambda config: fake
if sys.argv[3]:
    put = fake.put_object
    def delay_index(**kwargs):
        if kwargs['Key'].endswith('/index.json'):
            Path(sys.argv[3]).touch()
            threading.Event().wait(90)
        return put(**kwargs)
    fake.put_object = delay_index
if sys.argv[4]:
    from b2_dataset_chunks import litdata_io, packing
    control = Path(sys.argv[4])
    optimize = packing.run_optimizer
    start = litdata_io.subprocess.Popen
    def block_one_worker(work, **kwargs):
        # A real optimizer worker blocks reading this input until the test sends SIGINT.
        fifo = work / 'inputs' / '00000000'
        fifo.unlink()
        os.mkfifo(fifo)
        (control / 'fifo').write_text(str(fifo))
        return optimize(work, **kwargs)
    def record_group(*args, **kwargs):
        child = start(*args, **kwargs)
        pending = control / 'pending'
        pending.write_text(str(child.pid))
        pending.replace(control / 'group')
        return child
    packing.run_optimizer = block_one_worker
    litdata_io.subprocess.Popen = record_group
raise SystemExit(cli.main(sys.argv[5:]))
"""
    return subprocess.Popen(
        [sys.executable, "-c", script, str(Path(__file__).resolve().parents[1]),
         str(state), str(pause or ""), str(interrupt or ""), *args],
        env={**os.environ, "TMPDIR": str(temp)},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
