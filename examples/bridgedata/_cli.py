"""Output for the local BridgeData example commands."""

import sys


def emit(message: str, *, progress: bool = False) -> None:
    stream = sys.stderr if progress else sys.stdout
    stream.write(message + "\n")
    stream.flush()
