import errno
import hashlib
import os
import stat
import unicodedata
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO

from .storage import InputError, StorageError

_TEMPLATES = {"example", "template", "sample", "dist"}


def valid_relative_path(path: str) -> bool:
    try:
        path.encode("utf-8")
    except UnicodeError:
        return False
    return "\x00" not in path and all(part not in {"", ".", ".."} for part in path.split("/"))


def _sensitive(name: str) -> bool:
    name = name.casefold()
    if name == ".git":
        return True
    parts = name.split(".")
    if name in {".env", ".envrc"} or name.startswith((".env.", ".envrc.")):
        return parts[-1] not in _TEMPLATES
    return name.endswith(".env") and parts[-2] not in _TEMPLATES


def _raise_walk_error(error: OSError) -> None:
    raise error


def discover_files(folder: Path, *, include_sensitive: bool = False) -> tuple[list[str], int]:
    """Return ordered relative file paths and the number under hidden names."""
    try:
        mode = folder.lstat().st_mode
    except (FileNotFoundError, NotADirectoryError) as error:
        raise InputError(f"Could not open input folder {str(folder)!r} ({error.strerror}). Check the path.") from None
    if stat.S_ISLNK(mode):
        raise InputError("Input folder is a symlink.")
    if not stat.S_ISDIR(mode):
        raise InputError("Input must be a directory.")

    sensitive = any(part.casefold() == ".git" for part in folder.absolute().parts)
    files, normalized = [], set()
    hidden = 0
    for directory, subdirs, names in os.walk(folder, onerror=_raise_walk_error):
        for name in [*subdirs, *names]:
            path = Path(directory) / name
            relative = path.relative_to(folder)
            key = relative.as_posix()
            if not valid_relative_path(key):
                raise InputError(f"Input contains an unsupported object path {key!r}.")
            canonical = unicodedata.normalize("NFC", key)
            if canonical in normalized:
                raise InputError(f"Input paths collide after Unicode normalization at {key!r}.")
            normalized.add(canonical)
            sensitive |= _sensitive(name)
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise InputError(f"Input contains a symlink at {key!r}.")
            if stat.S_ISREG(mode):
                files.append(key)
                hidden += any(part.startswith(".") for part in relative.parts)
            elif not stat.S_ISDIR(mode):
                raise InputError(f"Input contains a special file at {key!r}.")
    if sensitive and not include_sensitive:
        noun = "file" if hidden == 1 else "files"
        raise InputError(
            f"Found {hidden:,} hidden {noun}. Input contains .git or local environment files. "
            "Use --include-sensitive-files to include them."
        )
    if not files:
        raise InputError("Input folder contains no files.")
    return sorted(files), hidden


@contextmanager
def open_local_file(folder: Path, relative: str) -> Iterator[BinaryIO]:
    """Open one regular file without following links below the selected folder."""
    if not valid_relative_path(relative):
        raise InputError("Use a valid relative file path.")
    # Check the directory chain again at open time because it can change after discovery.
    *directories, name = relative.split("/")
    with _open_directories(folder, directories) as directory:
        try:
            descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        except OSError as error:
            error.filename = folder / relative
            raise
        with os.fdopen(descriptor, "rb") as file:
            if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                raise StorageError(f"Input file changed at {relative!r}.")
            yield file


@contextmanager
def _open_directories(base: Path, parts: Sequence[str], *, create: bool = False) -> Iterator[int]:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.open(base, flags)
    path = base
    try:
        for part in parts:
            path /= part
            try:
                if create:
                    with suppress(FileExistsError):
                        os.mkdir(part, dir_fd=descriptor)
                child = os.open(part, flags, dir_fd=descriptor)
            except OSError as error:
                error.filename = path
                raise
            os.close(descriptor)
            descriptor = child
        yield descriptor
    finally:
        os.close(descriptor)


def export_files(destination: Path, files: Mapping[str, bytes], *, overwrite_hint: str = "") -> None:
    """Write relative paths under the selected directory without following links."""
    for name in files:
        if not valid_relative_path(name):
            raise InputError(f"Unsafe export path {name!r}. Use a relative path without empty, '.' or '..' segments.")
    root = destination.resolve()
    for name, data in files.items():
        *parents, filename = name.split("/")
        try:
            with _open_directories(Path(root.anchor), [*root.parts[1:], *parents], create=True) as directory:
                try:
                    fd = os.open(filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=directory)
                except FileExistsError:
                    raise InputError(f"Refusing to overwrite export path {name!r}.{overwrite_hint}") from None
                with os.fdopen(fd, "wb") as output:
                    output.write(data)
        except OSError as error:
            if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise InputError(f"Cannot export {name!r} through a symlink or non-directory.") from None
            error.filename = root / name
            raise


def file_signature(file: BinaryIO) -> tuple[int, int, int, int, int]:
    info = os.fstat(file.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def hash_file(file: BinaryIO, copy: BinaryIO | None = None) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    while block := file.read(1024 * 1024):
        size += len(block)
        digest.update(block)
        if copy is not None:
            copy.write(block)
    return size, digest.hexdigest()


def inventory(
    folder: Path, paths: Sequence[str], *, progress: Callable[[int, int], None] | None = None,
) -> list[dict]:
    """Record each relative path, byte count and digest in the supplied order."""
    files = []
    bytes_done = 0
    for position, relative in enumerate(paths, start=1):
        with open_local_file(folder, relative) as file:
            before = file_signature(file)
            size, checksum = hash_file(file)
            if before != file_signature(file) or size != before[2]:
                raise StorageError(f"Input file changed while hashing {relative!r}.")
        files.append({"path": relative, "size": size, "sha256": checksum})
        bytes_done += size
        if progress is not None:
            progress(position, bytes_done)
    return files
