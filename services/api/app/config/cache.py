"""Local cache paths shared by the launchers and LitData storage."""

import os
from pathlib import Path

from app.config import settings

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _cache_path() -> Path:
    base = settings.litdata_cache_dir or str(_REPO_ROOT / ".local" / "litdata-cache")
    return Path(base).expanduser().resolve()


def cache_root() -> Path:
    path = _cache_path()
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure_torch_cache() -> None:
    """Set the Inductor cache before importing modules that load PyTorch."""
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_cache_path() / "torchinductor"))
