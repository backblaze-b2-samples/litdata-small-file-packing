import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import batched
from shlex import quote
from typing import Literal

from .storage import (
    B2Storage,
    InputError,
    InvalidRecord,
    ObjectVersion,
    StorageError,
    valid_key_path,
)

OWNER = "owner.json"
UPLOAD = "upload.json"
VERSION = "version.json"
INDEX = "index.json"
MANIFEST = "manifest.json"
RUN = "run.json"
_COMPLETION = {"raw": UPLOAD, "version": VERSION, "run": RUN}
_REQUIRED = {"raw": {UPLOAD}, "version": {VERSION, MANIFEST, INDEX}, "run": {RUN}}
_DATASET = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}")
_VERSION = re.compile(r"v[1-9][0-9]{0,127}")
_RUN = re.compile(r"[a-z][a-z0-9-]*-[0-9]{8}T[0-9]{6}(?:\.[0-9]{1,6})?Z")


@dataclass(frozen=True)
class Scope:
    prefix: str
    dataset: str
    kind: Literal["raw", "version", "run"]
    name: str

    @property
    def owner_key(self) -> str:
        return self.prefix + OWNER


@dataclass(frozen=True)
class Kept:
    target: str
    reason: str
    count: int
    bytes: int


@dataclass(frozen=True)
class DeletionPlan:
    prefix: str
    content: tuple[ObjectVersion, ...]
    old_markers: tuple[ObjectVersion, ...]
    markers: tuple[ObjectVersion, ...]
    kept: tuple[Kept, ...]
    dependencies: tuple[str, ...]

    @property
    def entries(self) -> tuple[ObjectVersion, ...]:
        return self.content + self.old_markers + self.markers

    @property
    def count(self) -> int:
        return len(self.content) + len(self.old_markers) + len(self.markers)

    @property
    def bytes(self) -> int:
        return sum(entry.size for entry in self.entries)


class Catalog:
    def __init__(self, storage: B2Storage):
        self.storage = storage
        self.root = storage.config.root

    def dataset_prefix(self, dataset: str) -> str:
        if not _DATASET.fullmatch(dataset):
            raise InputError("Use a dataset name with letters, digits, underscores or hyphens, starting with a letter or digit.")
        return f"{self.root}{dataset}/"

    def raw_scope(self, dataset: str) -> Scope:
        return Scope(self.dataset_prefix(dataset) + "raw/", dataset, "raw", "raw")

    def version_scope(self, dataset: str, version: str) -> Scope:
        if not _VERSION.fullmatch(version):
            raise InputError("Use a version such as v1 or v2.")
        return Scope(self.dataset_prefix(dataset) + version + "/", dataset, "version", version)

    def run_scope(self, dataset: str, run: str) -> Scope:
        if not _RUN.fullmatch(run):
            raise InputError("Use a run ID such as benchmark-20261221T123456Z.")
        return Scope(self.dataset_prefix(dataset) + f"runs/{run}/", dataset, "run", run)

    def delete_command(self, scope: Scope) -> str:
        target = f" --{scope.kind} {scope.name}" if scope.kind != "raw" else ""
        return f"b2-dataset-chunks delete {scope.dataset}{target} --prefix {quote(self.root)}"

    def _scope_for_key(self, key: str) -> Scope | None:
        dataset, _, tail = key.removeprefix(self.root).partition("/")
        if not key.startswith(self.root) or not _DATASET.fullmatch(dataset):
            return None
        name, slash, rest = tail.partition("/")
        if slash and name == "raw":
            return self.raw_scope(dataset)
        if slash and _VERSION.fullmatch(name):
            return self.version_scope(dataset, name)
        run, slash, _ = rest.partition("/")
        if name == "runs" and slash and _RUN.fullmatch(run):
            return self.run_scope(dataset, run)
        return None

    @staticmethod
    def _valid_objects(scope: Scope, names: list) -> bool:
        return (
            all(
                isinstance(name, str) and name != OWNER and valid_key_path(name)
                and valid_key_path(scope.prefix + name)
                for name in names
            )
            and len(set(names)) == len(names)
            and _REQUIRED[scope.kind].issubset(names)
        )

    def write_owner(
        self, scope: Scope, objects: Sequence[str], *, inventory: list[dict] | None = None,
    ) -> None:
        names = sorted(objects)
        if self._scope_for_key(scope.owner_key) != scope or not self._valid_objects(scope, names):
            raise InputError("Invalid owner marker scope or object inventory.")
        self.storage.require_write_key(scope.owner_key)
        if next(self.storage.list_versions(scope.prefix), None) is not None:
            raise InputError(f"B2 prefix {scope.prefix!r} is already populated.")
        marker = {
            "schema": 1, "prefix": scope.prefix, "dataset": scope.dataset,
            "kind": scope.kind, "name": scope.name, "objects": names,
        }
        if inventory is not None:
            marker["inventory"] = inventory
        self.storage.put_json(scope.owner_key, marker, scope=scope.prefix)

    def read_owner(self, scope: Scope, *, version_id: str | None = None) -> dict | None:
        try:
            marker = self.storage.read_json(scope.owner_key, scope=scope.prefix, version_id=version_id)
        except InvalidRecord:
            return None
        if not marker:
            return None
        names = marker.get("objects")
        if (
            type(marker.get("schema")) is int and marker["schema"] == 1
            and marker.get("prefix") == scope.prefix and marker.get("dataset") == scope.dataset
            and marker.get("kind") == scope.kind and marker.get("name") == scope.name
            and isinstance(names, list) and self._valid_objects(scope, names)
        ):
            return marker
        return None

    def _owned_objects(
        self, prefix: str, *, kind: str | None = None, newest_first: bool = False,
        include_unfinished: bool = False,
    ) -> Iterator[tuple[Scope, dict[str, int], bool]]:
        groups: dict[Scope, dict[str, int]] = defaultdict(dict)
        for entry in self.storage.list_objects(prefix):
            scope = self._scope_for_key(entry["Key"])
            if scope is not None and (kind is None or scope.kind == kind):
                groups[scope][entry["Key"][len(scope.prefix):]] = entry["Size"]

        def order(scope: Scope) -> tuple:
            name = int(scope.name[1:]) if scope.kind == "version" else scope.name
            return scope.dataset, scope.kind, name

        for scope in sorted(groups, key=order, reverse=newest_first):
            sizes = groups[scope]
            if OWNER not in sizes or (not include_unfinished and not _REQUIRED[scope.kind].issubset(sizes)):
                continue
            owner = self.read_owner(scope)
            if owner is None:
                continue
            complete = set(owner["objects"]).issubset(sizes)
            if complete or include_unfinished:
                yield scope, {name: sizes[name] for name in [OWNER, *owner["objects"]] if name in sizes}, complete

    def list_completed(self, dataset: str | None = None) -> list[dict]:
        return self.list_records(dataset, include_unfinished=False)[0]

    def list_records(
        self, dataset: str | None, *, include_unfinished: bool = True,
    ) -> tuple[list[dict], list[dict]]:
        ready, unfinished = [], []
        prefix = self.root if dataset is None else self.dataset_prefix(dataset)
        for scope, sizes, complete in self._owned_objects(prefix, include_unfinished=include_unfinished):
            status = "unfinished"
            if complete:
                try:
                    if self.storage.read_json(scope.prefix + _COMPLETION[scope.kind], scope=scope.prefix) is not None:
                        status = "ready"
                except InvalidRecord:
                    status = "damaged"
            row = {
                "dataset": scope.dataset, "kind": scope.kind, "name": scope.name,
                "prefix": scope.prefix, "count": len(sizes), "bytes": sum(sizes.values()), "status": status,
            }
            if status == "ready":
                ready.append(row)
            elif include_unfinished:
                unfinished.append({**row, "delete_command": self.delete_command(scope)})
        return ready, unfinished

    def next_version(self, dataset: str) -> str:
        highest = 0
        prefix = self.dataset_prefix(dataset)
        for entry in self.storage.list_versions(prefix):
            scope = self._scope_for_key(entry.key)
            if scope is not None and scope.kind == "version":
                highest = max(highest, int(scope.name[1:]))
        return f"v{highest + 1}"

    def resolve_version_record(self, dataset: str, version: str | None = None) -> tuple[Scope, dict]:
        prefix = self.dataset_prefix(dataset) if version is None else self.version_scope(dataset, version).prefix
        for scope, _, _ in self._owned_objects(prefix, kind="version", newest_first=True):
            try:
                record = self.storage.read_json(scope.prefix + VERSION, scope=scope.prefix)
            except InvalidRecord:
                if version is not None:
                    raise
                continue
            if record is not None:
                return scope, record
        raise InputError(
            f"No ready version found under prefix {prefix!r}. "
            f"Run b2-dataset-chunks list --prefix {quote(self.root)} to see available datasets and versions."
        )

    def plan_delete(
        self, dataset: str, *, version: str | None = None, run: str | None = None,
    ) -> DeletionPlan:
        if version is not None and run is not None:
            raise InputError("Choose one version or run.")
        if version is not None:
            prefix = self.version_scope(dataset, version).prefix
        elif run is not None:
            prefix = self.run_scope(dataset, run).prefix
        else:
            prefix = self.dataset_prefix(dataset)

        groups: dict[Scope, list[ObjectVersion]] = defaultdict(list)
        foreign: dict[str, list[ObjectVersion]] = defaultdict(list)
        for entry in self.storage.list_versions(prefix):
            scope = self._scope_for_key(entry.key)
            if scope is None:
                foreign[entry.key].append(entry)
            else:
                groups[scope].append(entry)

        kept = [_kept(key, "unexpected key", entries) for key, entries in sorted(foreign.items())]
        content, old_markers, markers, raw = [], [], [], []
        for scope, entries in sorted(groups.items(), key=lambda item: item[0].prefix):
            history = [entry for entry in entries if entry.key == scope.owner_key]
            current = next((entry for entry in history if entry.latest and not entry.delete_marker), None)
            if current is None:
                kept.append(_kept(scope.prefix, "missing owner marker", entries))
                continue
            owner = self.read_owner(scope, version_id=current.version_id)
            if owner is None or any(
                self.read_owner(scope, version_id=entry.version_id) != owner
                for entry in history if entry != current and not entry.delete_marker
            ):
                kept.append(_kept(scope.prefix, "mismatched owner marker", entries))
                continue

            expected = {scope.prefix + name for name in owner["objects"]}
            unexpected: dict[str, list[ObjectVersion]] = defaultdict(list)
            for entry in entries:
                if entry.key in expected:
                    content.append(entry)
                elif entry.key != scope.owner_key:
                    unexpected[entry.key].append(entry)
            kept.extend(_kept(key, "unexpected key", rows) for key, rows in sorted(unexpected.items()))
            old_markers.extend(entry for entry in history if entry != current)
            markers.append(current)
            if scope.kind == "raw":
                raw.append(scope.prefix)

        dependencies = self._dependencies(raw, content, markers) if raw else ()
        return DeletionPlan(prefix, tuple(content), tuple(old_markers), tuple(markers), tuple(kept), dependencies)

    def _dependencies(
        self, raw: list[str], content: list[ObjectVersion], markers: list[ObjectVersion],
    ) -> tuple[str, ...]:
        found = []
        raw_prefixes = tuple(raw)
        keys = {entry.key for entry in content if entry.key.startswith(raw_prefixes)}
        planned_owners = {entry.key for entry in markers}
        for scope, _, _ in self._owned_objects(self.root, kind="version"):
            try:
                record = self.storage.read_json(scope.prefix + VERSION, scope=scope.prefix)
                if record is None:
                    raise InvalidRecord(f"Missing {VERSION}.")
                source = record.get("source")
                if source is None:
                    manifest = self.storage.read_json(scope.prefix + MANIFEST, scope=scope.prefix)
                    if manifest is None:
                        raise InvalidRecord(f"Missing {MANIFEST}.")
                    source = manifest.get("source")
                source = source if isinstance(source, dict) else {}
                kind, prefix = source.get("kind"), source.get("prefix")
                if kind == "folder" and prefix is None:
                    continue
                if (
                    kind not in ("raw", "prefix") or not isinstance(prefix, str)
                    or not prefix.endswith("/") or not valid_key_path(prefix[:-1])
                ):
                    raise InvalidRecord("Missing or invalid source in the completion records.")
            except InvalidRecord as error:
                if scope.owner_key in planned_owners:
                    continue
                raise InvalidRecord(
                    f"Cannot determine the raw source for packed version {scope.prefix!r}. {error} "
                    f"Restore the records or remove the version with {self.delete_command(scope)}"
                ) from None
            if any(target.startswith(prefix) for target in raw) or any(key.startswith(prefix) for key in keys):
                found.append(scope.prefix)
        return tuple(found)

    def execute_delete(
        self, plan: DeletionPlan, *, progress: Callable[[int, int], None] | None = None,
    ) -> None:
        count = bytes_done = 0
        for entries, verify in (
            (plan.content, plan.content),
            (plan.old_markers, plan.old_markers),
            (plan.markers, plan.entries),
        ):
            if not entries:
                continue
            for batch in batched(entries, 1000):
                self.storage.delete_versions(plan.prefix, batch)
                count += len(batch)
                bytes_done += sum(entry.size for entry in batch)
                if progress is not None:
                    progress(count, bytes_done)
            expected = {entry.identity for entry in verify}
            if any(entry.identity in expected for entry in self.storage.list_versions(plan.prefix)):
                raise StorageError(f"Planned object versions remain under prefix {plan.prefix!r}.")


def _kept(target: str, reason: str, entries: Iterable[ObjectVersion]) -> Kept:
    rows = list(entries)
    return Kept(target, reason, len(rows), sum(entry.size for entry in rows))
