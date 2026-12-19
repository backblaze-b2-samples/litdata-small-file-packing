"""Read the official BridgeData V2 RLDS 1.0.0 train shard format."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import isfinite, prod
from pathlib import Path
from struct import unpack
from time import perf_counter
from typing import BinaryIO, cast

from app.repo.rlds_wire import RldsFormatError as RldsFormatError
from app.repo.rlds_wire import fields, messages, read_varint, required_messages
from app.types.bridgedata import MAX_JPEG_BYTES

MAX_RECORD_BYTES = 64 * 1024 * 1024
MAX_STEPS = 512
MAX_INSTRUCTION_BYTES = 1024
MAX_FILE_PATH_BYTES = 4096
_FILE_PATH = "episode_metadata/file_path"
_UINT32 = 0xFFFFFFFF
_CAMERAS = tuple(f"steps/observation/image_{index}" for index in range(4))
_IMAGE_FLAGS = tuple(f"episode_metadata/has_image_{index}" for index in range(4))
_LIST_TYPES = {"text": 1, "jpeg": 1, "float32": 2, "bool": 3, "int32": 3}


@dataclass(frozen=True)
class _FeatureSpec:
    dtype: str
    shape: tuple[int, ...] = ()
    byte_limit: int = 0

    @property
    def values_per_item(self) -> int:
        return prod(self.shape) if self.dtype == "float32" else 1


# BridgeData V2 RLDS 1.0.0 metadata provenance (SHA-256).
# features.json (14194 bytes): b1b139dc3d48bc71b1f01552f6ad267fc35527cb756dbea4b089a44d6d128c4f
# dataset_info.json (17009 bytes): 977f2efb2a4be1d839b0b67b9cae8f2007568a1da689ad170f1b72846dc54653
_SCHEMA = {
    "steps/action": _FeatureSpec("float32", (7,)),
    "steps/language_embedding": _FeatureSpec("float32", (512,)),
    "steps/language_instruction": _FeatureSpec("text", byte_limit=MAX_INSTRUCTION_BYTES),
    "steps/observation/state": _FeatureSpec("float32", (7,)),
    **dict.fromkeys(_CAMERAS, _FeatureSpec("jpeg", (256, 256, 3), MAX_JPEG_BYTES)),
    "steps/is_first": _FeatureSpec("bool"),
    "steps/is_last": _FeatureSpec("bool"),
    "steps/is_terminal": _FeatureSpec("bool"),
    "steps/reward": _FeatureSpec("float32"),
    "steps/discount": _FeatureSpec("float32"),
    _FILE_PATH: _FeatureSpec("text", byte_limit=MAX_FILE_PATH_BYTES),
    "episode_metadata/episode_id": _FeatureSpec("int32"),
    **dict.fromkeys(_IMAGE_FLAGS, _FeatureSpec("bool")),
    "episode_metadata/has_language": _FeatureSpec("bool"),
}
_MAX_KEY_BYTES = max(map(len, _SCHEMA))


@dataclass(frozen=True, slots=True)
class RldsMetadata:
    episode_id: int
    file_path: str | None
    has_image: tuple[bool, ...]
    has_language: bool


@dataclass(frozen=True, slots=True)
class RldsStep:
    index: int
    image_0: bytes
    image_1: bytes
    image_2: bytes
    image_3: bytes
    state: tuple[float, ...]
    action: tuple[float, ...]
    instruction: str
    is_first: bool
    is_last: bool
    is_terminal: bool
    reward: float
    discount: float


@dataclass(frozen=True, slots=True)
class RldsEpisode:
    record_ordinal: int
    metadata: RldsMetadata
    steps: tuple[RldsStep, ...]


def _crc_table() -> tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
        table.append(crc)
    return tuple(table)


_CRC_TABLE = _crc_table()


def crc32c(data: bytes | bytearray) -> int:
    crc = _UINT32
    table = _CRC_TABLE
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ _UINT32


def masked_crc32c(data: bytes | bytearray) -> int:
    crc = crc32c(data)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & _UINT32


def iter_records(stream: BinaryIO) -> Iterator[bytes]:
    """Yield CRC-verified payloads from a buffered shard stream."""
    header = stream.read(12)
    if not header:
        raise RldsFormatError("empty TFRecord shard")
    while header:
        if len(header) != 12:
            raise RldsFormatError("truncated TFRecord header")
        length, length_crc = unpack("<QI", header)
        if masked_crc32c(header[:8]) != length_crc:
            raise RldsFormatError("invalid TFRecord length CRC")
        if length > MAX_RECORD_BYTES:
            raise RldsFormatError("TFRecord exceeds its record size limit")
        payload = stream.read(length)
        trailer = stream.read(4)
        if len(payload) != length or len(trailer) != 4:
            raise RldsFormatError("truncated TFRecord payload or checksum")
        if masked_crc32c(payload) != unpack("<I", trailer)[0]:
            raise RldsFormatError("invalid TFRecord payload CRC")
        yield payload
        header = stream.read(12)


def _text(value: bytes) -> str:
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError:
        raise RldsFormatError("invalid UTF-8 in RLDS Example") from None


type _Value = int | float | bytes


def _int64_list(data: memoryview, limit: int) -> Iterator[int]:
    offset = 0
    for _ in range(limit):
        if offset == len(data):
            return
        value, offset = read_varint(data, offset)
        yield value
    if offset != len(data):
        raise RldsFormatError("RLDS feature exceeds its value limit")


def _decode_values(
    feature: memoryview, spec: _FeatureSpec, limit: int, *, discard_bytes: bool = False,
) -> tuple[_Value, ...]:
    lists = list(messages(feature, 1, 2, 3, limit=4))
    if len(lists) != 1:
        raise RldsFormatError("expected exactly one RLDS feature type")
    (list_type, body), = lists
    if list_type != _LIST_TYPES[spec.dtype]:
        raise RldsFormatError("unexpected RLDS feature type")
    wires = {1: (2,), 2: (2, 5), 3: (0, 2)}[list_type]
    values: list[_Value] = []
    for _, wire, value in fields(body, {1: wires}, limit + 16):
        remaining = limit - len(values)
        if remaining == 0 and (list_type == 1 or wire == 0):
            raise RldsFormatError("RLDS feature exceeds its value limit")
        if list_type == 1:
            assert isinstance(value, memoryview)
            if discard_bytes:
                values.append(b"")
                continue
            if len(value) > spec.byte_limit:
                raise RldsFormatError("RLDS feature exceeds its byte limit")
            item = bytes(value)
            if spec.dtype == "jpeg" and not item.startswith(b"\xff\xd8"):
                raise RldsFormatError("RLDS camera image is missing the JPEG SOI marker")
            values.append(item)
        elif list_type == 2:
            assert isinstance(value, memoryview)
            size, remainder = divmod(len(value), 4)
            if remainder:
                raise RldsFormatError("invalid packed float length")
            if size > remaining:
                raise RldsFormatError("RLDS feature exceeds its value limit")
            values.extend(unpack(f"<{size}f", value))
        else:
            raw = (cast(int, value),) if wire == 0 else _int64_list(cast(memoryview, value), remaining)
            values.extend(number - (1 << 64) if number >= 1 << 63 else number for number in raw)
    return tuple(values)


def decode_example(payload: bytes, *, include_file_path: bool = True) -> dict[str, tuple[_Value, ...]]:
    """Decode Example features using the release schema and bounded value lists."""
    if len(payload) > MAX_RECORD_BYTES:
        raise RldsFormatError("RLDS Example exceeds its record size limit")
    features = required_messages(memoryview(payload), 1)[1]
    result: dict[str, tuple[_Value, ...]] = {}
    for _, body in messages(features, 1, limit=len(_SCHEMA) + 1):
        entry = required_messages(body, 1, 2)
        if len(entry[1]) > _MAX_KEY_BYTES:
            raise RldsFormatError("unknown feature in RLDS Example")
        key = _text(bytes(entry[1]))
        if key in result:
            raise RldsFormatError("duplicate feature in RLDS Example")
        spec = _SCHEMA.get(key)
        if spec is None:
            raise RldsFormatError("unknown feature in RLDS Example")
        limit = (MAX_STEPS if key.startswith("steps/") else 1) * spec.values_per_item
        result[key] = _decode_values(entry[2], spec, limit, discard_bytes=key == _FILE_PATH and not include_file_path)
    return result


def decode_episode(payload: bytes, record_ordinal: int, *, include_file_path: bool = True) -> RldsEpisode:
    features = decode_example(payload, include_file_path=include_file_path)
    if _SCHEMA.keys() - features.keys():
        raise RldsFormatError("missing feature in RLDS Example")
    size = len(features[_CAMERAS[0]])
    if not size:
        raise RldsFormatError("RLDS episode must contain at least one step")
    for key, spec in _SCHEMA.items():
        count = size if key.startswith("steps/") else 1
        values = features[key]
        if len(values) != count * spec.values_per_item:
            raise RldsFormatError(f"invalid RLDS feature cardinality for {key}")
        if spec.dtype == "bool" and any(value not in (0, 1) for value in values):
            raise RldsFormatError(f"invalid RLDS boolean value for {key}")
    states = cast(tuple[float, ...], features["steps/observation/state"])
    actions = cast(tuple[float, ...], features["steps/action"])
    if not all(map(isfinite, states)) or not all(map(isfinite, actions)):
        raise RldsFormatError("RLDS state and action values must be finite")
    episode_id = cast(int, features["episode_metadata/episode_id"][0])
    if not -(1 << 31) <= episode_id < 1 << 31:
        raise RldsFormatError("RLDS episode_id exceeds int32 range")
    metadata = RldsMetadata(
        episode_id=episode_id,
        file_path=_text(cast(bytes, features[_FILE_PATH][0])) if include_file_path else None,
        has_image=tuple(bool(features[key][0]) for key in _IMAGE_FLAGS),
        has_language=bool(features["episode_metadata/has_language"][0]),
    )
    steps = []
    for index in range(size):
        start = index * 7
        steps.append(RldsStep(
            index=index,
            image_0=cast(bytes, features[_CAMERAS[0]][index]),
            image_1=cast(bytes, features[_CAMERAS[1]][index]),
            image_2=cast(bytes, features[_CAMERAS[2]][index]),
            image_3=cast(bytes, features[_CAMERAS[3]][index]),
            state=states[start:start + 7],
            action=actions[start:start + 7],
            instruction=_text(cast(bytes, features["steps/language_instruction"][index])),
            is_first=bool(features["steps/is_first"][index]),
            is_last=bool(features["steps/is_last"][index]),
            is_terminal=bool(features["steps/is_terminal"][index]),
            reward=cast(float, features["steps/reward"][index]),
            discount=cast(float, features["steps/discount"][index]),
        ))
    return RldsEpisode(record_ordinal, metadata, tuple(steps))


def iter_shard(
    path: Path, *, include_file_path: bool = True, on_decode: Callable[[float], None] | None = None,
) -> Iterator[RldsEpisode]:
    """Read episodes in file order and optionally time framing, CRC checks and decoding."""
    with path.open("rb") as stream:
        started = perf_counter() if on_decode is not None else 0.0
        for ordinal, payload in enumerate(iter_records(stream)):
            episode = decode_episode(payload, ordinal, include_file_path=include_file_path)
            if on_decode is not None:
                on_decode(perf_counter() - started)
            yield episode
            if on_decode is not None:
                # Resume the timer after the caller has handled the previous episode.
                started = perf_counter()


def summarize_shard(path: Path) -> tuple[int, int]:
    """Return episode and step counts after validating every record."""
    episodes = steps = 0
    for episode in iter_shard(path):
        episodes += 1
        steps += len(episode.steps)
    return episodes, steps
