import os
import signal
import subprocess
import sys
from contextlib import suppress
from functools import partial
from pathlib import Path
from time import monotonic, sleep

from .litdata_io import read_index
from .storage import StorageError


def _group_exists(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def _stop_group(child: subprocess.Popen) -> None:
    if not _group_exists(child.pid):
        child.wait()
        return
    with suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    deadline = monotonic() + 2
    while monotonic() < deadline:
        child.poll()
        if not _group_exists(child.pid):
            break
        sleep(0.03)
    else:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
    child.wait()


def run_optimizer(
    work: Path, *, items: int, chunk_bytes: int, workers: int, quiet: bool = False,
) -> tuple[bytes, dict]:
    """Run one ordered optimizer in its own session and verify exit completeness."""
    env = {
        **os.environ,
        "PYTHONSAFEPATH": "1",
        "DATA_OPTIMIZER_CACHE_FOLDER": str(work / "optimizer-chunks"),
        "DATA_OPTIMIZER_DATA_CACHE_FOLDER": str(work / "optimizer-data"),
    }
    child = subprocess.Popen(
        [sys.executable, "-m", "b2_dataset_chunks.optimizer", str(work),
         str(items), str(chunk_bytes), str(min(workers, items))],
        env=env, stdout=subprocess.DEVNULL if quiet else 2,
        stderr=subprocess.DEVNULL if quiet else None, start_new_session=True,
    )
    try:
        code = child.wait()
    finally:
        _stop_group(child)
    from .items import worker_failure

    if failure := worker_failure(work):
        raise StorageError(failure)
    if code:
        raise StorageError("LitData packing failed. Check the input files and available disk space.")
    return read_index(work / "packed", items=items)


def _child() -> int:
    from litdata import optimize

    from .items import build_item

    directory, items, size, workers = sys.argv[1:]
    work = Path(directory)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(_child())
