"""The B2 <-> LitData boundary.

LitData builds its own boto3 client from `storage_options`: in litdata 0.2.76
`litdata/streaming/client.py::S3Client._create_client` calls
`boto3.Session().client("s3", config=<default>, **storage_options)`, so the
`endpoint_url`, credentials, `region_name` and `config` given here replace its
defaults. That one class serves every path this sample uses:

- `optimize` upload: `processing/data_processor.py::_put_files_remote` falls
  back to `streaming/fs_provider.py::S3FsProvider.upload_file`, which wraps
  `S3Client(storage_options)`;
- `StreamingDataset` / `StreamingDataLoader` download:
  `streaming/downloader.py::S3Downloader` wraps the same `S3Client`.

LitData 0.2.76 no longer shells out to `s5cmd` (the code is gone). Its
alternative transport is `obstore` (a Rust S3 client, a hard dependency), used
for chunk GETs and async uploads whenever `downloader.obstore_usable()` is
true. obstore copies endpoint and credentials from the boto3 client but not
its `user_agent_extra`, so `force_boto3_transport()` turns it off. Every
LitData request then goes through boto3 with the config below.

Every module that hands work to LitData imports this module, so the switch is
re-applied inside spawned optimize workers and DataLoader workers too (they
re-import the module that defines the function or dataset class they run).
"""

import signal as _signal
import threading
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from botocore.config import Config

from app.config import settings

USER_AGENT_EXTRA = "b2ai-litdata-small-file-packing"
_REPO_ROOT = Path(__file__).resolve().parents[4]


def force_boto3_transport() -> None:
    """Disable LitData's obstore transport so the custom user agent is on every request.

    litdata reads the module global `_OBSTORE_AVAILABLE` at call time inside
    `obstore_usable()`, which gates every obstore path (sync chunk GETs, async
    prefetch, async upload). There is no environment variable for it in 0.2.76.
    """
    from litdata.streaming import downloader

    downloader._OBSTORE_AVAILABLE = False


class _MainThreadSignal:
    """`signal` module stand-in whose `signal()` is a no-op off the main thread.

    `litdata/processing/data_processor.py::DataProcessor.run` calls
    `signal.signal(SIGINT, ...)` unconditionally, which raises ValueError
    anywhere but the main thread, and this API runs `optimize` on its job
    worker thread. The handler only serves Ctrl-C in a terminal, so skipping it
    there loses nothing; on the main thread (the CLI) it is installed as usual.
    """

    def __getattr__(self, name: str):
        return getattr(_signal, name)

    @staticmethod
    def signal(signalnum, handler):
        if threading.current_thread() is threading.main_thread():
            return _signal.signal(signalnum, handler)
        return _signal.getsignal(signalnum)


def allow_optimize_off_main_thread() -> None:
    from litdata.processing import data_processor

    data_processor.signal = _MainThreadSignal()


def boto3_transport_forced() -> bool:
    from litdata.streaming import downloader

    return not downloader.obstore_usable()


def storage_options() -> dict:
    """Options passed to `optimize`, `StreamingDataset` and LitData's S3 client."""
    return {
        "endpoint_url": settings.endpoint_url,
        "region_name": settings.b2_region,
        "aws_access_key_id": settings.b2_application_key_id,
        "aws_secret_access_key": settings.b2_application_key,
        "config": Config(
            signature_version="s3v4",
            retries={"mode": "standard", "total_max_attempts": 5},
            user_agent_extra=USER_AGENT_EXTRA,
        ),
    }


def litdata_client():
    """The boto3 client LitData itself builds from `storage_options()` (for tests/inspection)."""
    from litdata.streaming.client import S3Client

    return S3Client(storage_options=storage_options()).client


def key_prefix(*parts: str) -> str:
    return settings.sample_root + "/".join(p.strip("/") for p in parts) + "/"


def version_prefix(dataset_id: str, version_no: int) -> str:
    return key_prefix("optimized", dataset_id, f"v{version_no}")


def dataset_uri(dataset_id: str, version_no: int) -> str:
    """`s3://<bucket>/<root>optimized/<dataset_id>/v<n>` (no trailing slash)."""
    return f"s3://{settings.b2_bucket_name}/{version_prefix(dataset_id, version_no).rstrip('/')}"


def cache_root() -> Path:
    base = settings.litdata_cache_dir or str(_REPO_ROOT / ".local" / "litdata-cache")
    path = Path(base).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(maxsize=1)
def litdata_version() -> str:
    return version("litdata")


force_boto3_transport()
allow_optimize_off_main_thread()
