"""MTB1: series labels once, then little-endian i64 timestamps and IEEE-754 f64 bits."""
from pathlib import Path
import struct


def write_fixture(path, series):
    # Retain the established ordering and the writer's in-place sort contract.
    series.sort(key=lambda s: "".join(k + "=" + v + "\0" for k, v in s[0]))
    with Path(path).open("wb") as output:
        output.write(b"MTB1" + struct.pack("<I", len(series)))
        for labels, samples in series:
            output.write(struct.pack("<I", len(labels)))
            for key, value in labels:
                for text in (key, value):
                    encoded = text.encode()
                    output.write(struct.pack("<I", len(encoded)) + encoded)
            output.write(struct.pack("<I", len(samples)))
            for stamp, value in samples:
                output.write(struct.pack("<qd", stamp, value))


def read_fixture(path):
    data = memoryview(Path(path).read_bytes())
    position = 0

    def take(size):
        nonlocal position
        if size > len(data) - position:
            raise ValueError("truncated MTB1 fixture")
        result = data[position:position + size]
        position += size
        return result

    def u32():
        return struct.unpack("<I", take(4))[0]

    def string():
        return bytes(take(u32())).decode()

    if bytes(take(4)) != b"MTB1":
        raise ValueError("invalid MTB1 magic")
    result = []
    for _ in range(u32()):
        labels = [(string(), string()) for _ in range(u32())]
        samples = [struct.unpack("<qd", take(16)) for _ in range(u32())]
        result.append((labels, samples))
    if position != len(data):
        raise ValueError("trailing MTB1 bytes")
    return result
