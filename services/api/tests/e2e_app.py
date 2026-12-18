"""Test-only API process for the offline Playwright project."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from pytest import MonkeyPatch

from app.config import settings
from app.repo import b2_bulk
from app.runtime import health
from app.service import files as file_service
from app.service import model, training
from main import app as app
from tests.bridge_fixture import BridgeFixture
from tests.conftest import install_network_guard
from tests.fake_b2 import FakeBucket, install_litdata_bucket

patch = MonkeyPatch()
scratch = TemporaryDirectory(prefix="litpack-playwright-")
root = Path(scratch.name)
install_network_guard(patch)
patch.setattr(settings, "b2_bucket_name", "fixture-bucket")
patch.setattr(settings, "litdata_cache_dir", str(root / "cache"))
patch.setattr(settings, "download_count_file", str(root / "downloads.json"))
bucket = FakeBucket().install(patch)
install_litdata_bucket(bucket, patch)
BridgeFixture(root / "checksums", sizes=(24, 24, 24, 24), brightness_step=10).install(patch)
patch.setattr(b2_bulk, "put_file", lambda key, path: bucket.put_bytes(key, Path(path).read_bytes()))
patch.setattr(health, "check_connectivity", lambda: True)
patch.setattr(file_service, "list_files", lambda *_args, **_kwargs: [])
patch.setattr(file_service, "list_folders", lambda prefix: (prefix, [f"{prefix}{name}/" for name in bucket.list_child_prefixes(prefix)]))
torch.set_num_threads(1)
patch.setattr(model, "pick_device", lambda: torch.device("cpu"))
patch.setattr(training, "pick_device", model.pick_device)
