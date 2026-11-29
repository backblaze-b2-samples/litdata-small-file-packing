"""Live tests read the repo-root env file, as the API entrypoint does in main.py.

Loaded here, before any test module imports `app`, because `app.config.settings`
is built at import time.
"""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[3] / ".env")
