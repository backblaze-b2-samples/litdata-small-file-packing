from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from itertools import chain
from pathlib import Path
from random import uniform
from time import monotonic, sleep

from .storage import B2Config, B2Storage, StorageError, decode_json
from .storage_errors import TransientStorageError


@dataclass(frozen=True)
class WorkerFailure:
    message: str


def _retry_read(read: Callable[[], bytes | None]) -> bytes | None:
    deadline = monotonic() + 120
    while True:
        try:
            return read()
        except TransientStorageError:
            remaining = deadline - monotonic()
            if remaining > 0:
                sleep(min(1 + uniform(0, 0.5), remaining))
                if monotonic() < deadline:
                    continue
        raise StorageError("Raw read retry window expired. Check the connection or increase the cooldown and try again.")


class RawReader:
    def __init__(
        self, config: B2Config, prefix: str, rows_file: Path, count: int, threads: int, transform: Callable,
    ):
        self.config = replace(config, max_pool_connections=threads)
        self.prefix, self.rows_file, self.count = prefix, rows_file, count
        self.threads, self.transform = threads, transform
        self.rows = self.storage = self.pool = None

    def __len__(self) -> int:
        return self.count

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown()
        if self.storage is not None and hasattr(self.storage.client, "close"):
            self.storage.client.close()

    def _read(self, file: dict) -> bytes:
        name = file["path"]
        body = _retry_read(partial(self.storage.read_bytes, self.prefix + name, scope=self.prefix))
        if body is None:
            raise StorageError(f"Raw file {name!r} is missing. Restore it under the recorded source prefix or repack.")
        if len(body) != file["size"]:
            raise StorageError(f"Raw file {name!r} differs from the manifest size. Restore it or repack.")
        return body

    def __getitem__(self, index: int) -> tuple:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[tuple]:
        try:
            if self.storage is None:
                self.rows = decode_json(self.rows_file.read_bytes())["items"]
                self.storage = B2Storage(self.config)
                if self.threads > 1:
                    self.pool = ThreadPoolExecutor(max_workers=self.threads)
            groups = [self.rows[index]["files"] for index in indices]
            files = chain.from_iterable(groups)
            reads = map(self._read, files) if self.pool is None else self.pool.map(self._read, files)
            results = []
            for index, group in zip(indices, groups, strict=True):
                data = {file["path"].rsplit("/", 1)[-1]: next(reads) for file in group}
                try:
                    results.append((index, self.transform(data)))
                except Exception:
                    return [(index, WorkerFailure("Raw sample conversion failed. Check from_raw and try again."))]
            return results
        except StorageError as error:
            return [(indices[0], WorkerFailure(str(error)))]
        except Exception:
            return [(indices[0], WorkerFailure("Could not read a raw batch. Check the source and try again."))]
