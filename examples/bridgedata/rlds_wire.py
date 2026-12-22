"""Bounded wire primitives for the protobuf messages in an RLDS Example."""

from collections.abc import Iterator


class RldsFormatError(ValueError):
    """Malformed BridgeData V2 RLDS input."""


def read_varint(data: memoryview, offset: int) -> tuple[int, int]:
    value = 0
    for index in range(10):
        if offset >= len(data):
            raise RldsFormatError("truncated protobuf varint")
        byte = data[offset]
        offset += 1
        if index == 9 and byte > 1:
            raise RldsFormatError("protobuf varint exceeds 64 bits")
        value |= (byte & 0x7F) << (7 * index)
        if byte < 0x80:
            return value, offset
    raise RldsFormatError("protobuf varint exceeds 10 bytes")


def fields(
    data: memoryview, known: dict[int, tuple[int, ...]], limit: int,
) -> Iterator[tuple[int, int, memoryview | int]]:
    """Yield known fields and skip unknown fields with supported wire types."""
    offset = 0
    for _ in range(limit):
        if offset == len(data):
            return
        tag, offset = read_varint(data, offset)
        number, wire = tag >> 3, tag & 7
        if not 1 <= number < 1 << 29:
            raise RldsFormatError("invalid protobuf field number")
        if wire not in (0, 1, 2, 5):
            raise RldsFormatError("unsupported protobuf wire type")
        if number in known and wire not in known[number]:
            raise RldsFormatError("wrong wire type for known protobuf field")
        if wire == 0:
            value, offset = read_varint(data, offset)
            if number in known:
                yield number, wire, value
            continue
        if wire == 2:
            size, offset = read_varint(data, offset)
        else:
            size = 8 if wire == 1 else 4
        end = offset + size
        if end > len(data):
            raise RldsFormatError("truncated protobuf field")
        if number in known:
            yield number, wire, data[offset:end]
        offset = end
    if offset != len(data):
        raise RldsFormatError("protobuf field limit exceeded")


def messages(
    data: memoryview, *numbers: int, limit: int = 16,
) -> Iterator[tuple[int, memoryview]]:
    for number, _, value in fields(data, dict.fromkeys(numbers, (2,)), limit):
        assert isinstance(value, memoryview)
        yield number, value


def required_messages(data: memoryview, *numbers: int) -> dict[int, memoryview]:
    result: dict[int, memoryview] = {}
    for number, value in messages(data, *numbers):
        if number in result:
            raise RldsFormatError("duplicate protobuf field")
        result[number] = value
    if len(result) != len(numbers):
        raise RldsFormatError("missing protobuf field")
    return result
