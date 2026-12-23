import errno
import multiprocessing
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from contextlib import nullcontext, suppress
from functools import partial
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

from .items import BUILT_ITEMS, DEFAULT_FIELDS, USER_OUTPUT, finish_custom_records, worker_failure
from .litdata_io import read_index
from .storage import StorageError

_WORKER_LOST = 3
_DISK_FULL = 4


def _group_exists(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except (ProcessLookupError, PermissionError):
        # macOS can deny the probe when only unreaped processes remain.
        return False
    return True


def _stop_group(child: subprocess.Popen) -> None:
    child.poll()
    if not _group_exists(child.pid):
        child.wait()
        return
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(child.pid, signal.SIGTERM)
    deadline = monotonic() + 2
    while monotonic() < deadline:
        child.poll()
        if not _group_exists(child.pid):
            break
        sleep(0.03)
    else:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(child.pid, signal.SIGKILL)
    child.wait()


def run_optimizer(
    work: Path, *, items: int, chunk_bytes: int, workers: int, custom_entries: list[dict] | None = None,
    raw_bytes: int, report: Callable[[str, int, int, int, int], None], note: Callable[[str], None],
) -> tuple[bytes, dict, dict]:
    """Run one ordered optimizer in its own session and verify exit completeness."""
    env = {
        **os.environ,
        "PYTHONSAFEPATH": "1",
        "DATA_OPTIMIZER_CACHE_FOLDER": str(work / "optimizer-chunks"),
        "DATA_OPTIMIZER_DATA_CACHE_FOLDER": str(work / "optimizer-data"),
    }
    report("Building items", 0, items, 0, raw_bytes)
    quiet = custom_entries is not None
    interrupted = None

    def defer_interrupt(signum, frame):
        nonlocal interrupted
        if interrupted is None:
            interrupted = signum

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    if handlers[signal.SIGHUP] == signal.SIG_IGN:
        del handlers[signal.SIGHUP]
    child = None
    with (
        (work / BUILT_ITEMS).open("a+", encoding="ascii") as built,
        ((work / USER_OUTPUT).open("a+", encoding="utf-8") if quiet else nullcontext(())) as messages,
    ):
        try:
            # Defer signals until Popen has returned and teardown can reach the new session.
            for sig in handlers:
                signal.signal(sig, defer_interrupt)
            child = subprocess.Popen(
                [sys.executable, "-m", "b2_dataset_chunks.optimizer", str(work),
                 str(items), str(chunk_bytes), str(min(workers, items))],
                env=env, stdout=subprocess.DEVNULL if quiet else 2,
                stderr=subprocess.DEVNULL if quiet else None, start_new_session=True,
            )
            count = size = 0
            code = None
            while interrupted is None:
                for line in messages:
                    note(line.rstrip("\n"))
                previous = count
                for line in built:
                    _, item_size, _ = line.split()
                    count += 1
                    size += int(item_size)
                if count != previous:
                    report("Building items", count, items, size, raw_bytes)
                if code is not None:
                    break
                with suppress(subprocess.TimeoutExpired):
                    code = child.wait(timeout=0.25)
        finally:
            try:
                if child is not None:
                    _stop_group(child)
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)

    if interrupted is not None:
        raise KeyboardInterrupt(interrupted)
    if failure := worker_failure(work):
        raise StorageError(failure)
    if code == _WORKER_LOST:
        raise StorageError(
            "A packing worker was stopped by the system or crashed. Check the available memory, "
            "or use fewer --workers."
        )
    if code == _DISK_FULL:
        raise StorageError("Packing ran out of disk space. Use a TMPDIR with more available space.")
    fields = finish_custom_records(work, custom_entries) if custom_entries is not None else DEFAULT_FIELDS
    if code:
        raise StorageError("LitData packing failed. Check the input files and available disk space.")
    body, index = read_index(work / "packed", items=items)
    return body, index, fields


def _watch_workers() -> None:
    """End the optimizer when a signal kills one of its workers.

    LitData waits for every worker and never learns about a killed one. Another
    worker can then wait forever on a queue lock that the killed worker held.
    """
    seen = set()
    while True:
        seen.update(multiprocessing.active_children())
        # LitData itself sends SIGTERM to its workers after an error.
        if any(worker.exitcode not in (None, -signal.SIGTERM) and worker.exitcode < 0 for worker in seen):
            os._exit(_WORKER_LOST)
        sleep(0.25)


def _child() -> int:
    from litdata import optimize

    from .items import build_item

    directory, items, size, workers = sys.argv[1:]
    work = Path(directory)
    Thread(target=_watch_workers, daemon=True).start()
    try:
        optimize(
            fn=partial(build_item, work=str(work)),
            inputs=list(range(int(items))),
            output_dir=str(work / "packed"),
            chunk_bytes=int(size),
            num_workers=int(workers),
            keep_data_ordered=True,
            reorder_files=False,
            start_method="spawn",
            verbose=False,
        )
    except (OSError, RuntimeError) as error:
        # LitData forwards worker exceptions as traceback text in a RuntimeError.
        disk_full = (
            error.errno == errno.ENOSPC if isinstance(error, OSError)
            else f"\nOSError: [Errno {errno.ENOSPC}]" in str(error)
        )
        if not disk_full:
            raise
        return _DISK_FULL
    return 0


if __name__ == "__main__":
    raise SystemExit(_child())
