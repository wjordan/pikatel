"""Request bodies in the wire formats real clients send, encoded without third-party
packages: Prometheus remote write, Loki push and OTLP traces, all protobuf."""
import struct

NS = 1_000_000_000
PROTOBUF = [("Content-Type", "application/x-protobuf")]
REMOTE_WRITE_HEADERS = PROTOBUF + [("Content-Encoding", "snappy"), ("X-Prometheus-Remote-Write-Version", "0.1.0")]


def _varint(n):
    out = bytearray()
    while n > 0x7F:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _field(number, payload):
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def snappy_literal(data):
    """A valid Snappy block that stores `data` uncompressed."""
    out = bytearray(_varint(len(data)))
    for start in range(0, len(data), 1 << 16):
        chunk = data[start:start + (1 << 16)]
        n = len(chunk) - 1
        out += bytes([n << 2]) if n < 60 else bytes([61 << 2]) + struct.pack("<H", n)
        out += chunk
    return bytes(out)


def write_request(series):
    """Remote write v1. `series` is [(sorted label pairs, [(timestamp_ms, value)])]."""
    out = bytearray()
    for labels, samples in series:
        one = bytearray()
        for name, value in labels:
            one += _field(1, _field(1, name.encode()) + _field(2, value.encode()))
        for stamp_ms, value in samples:
            one += _field(2, b"\x09" + struct.pack("<d", value) + b"\x10" + _varint(stamp_ms & (1 << 64) - 1))
        out += _field(1, bytes(one))
    return snappy_literal(bytes(out))


def _label_text(labels):
    quoted = (f'{k}="' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"' for k, v in labels)
    return "{" + ", ".join(quoted) + "}"


def loki_push(streams):
    """Loki's PushRequest. `streams` is {sorted label pairs: [(timestamp_ns, line)]}."""
    out = bytearray()
    for labels, entries in streams.items():
        one = bytearray(_field(1, _label_text(labels).encode()))
        for stamp, line in entries:
            when = b"\x08" + _varint(stamp // NS) + b"\x10" + _varint(stamp % NS)
            one += _field(2, _field(1, when) + _field(2, line.encode()))
        out += _field(1, bytes(one))
    return snappy_literal(bytes(out))


def _any_value(value):
    if "stringValue" in value:
        return _field(1, value["stringValue"].encode())
    if "boolValue" in value:
        return b"\x10" + _varint(int(value["boolValue"]))
    if "intValue" in value:
        return b"\x18" + _varint(int(value["intValue"]) & (1 << 64) - 1)
    if "doubleValue" in value:
        return b"\x21" + struct.pack("<d", float(value["doubleValue"]))
    if "arrayValue" in value:
        return _field(5, b"".join(_field(1, _any_value(v)) for v in value["arrayValue"].get("values", [])))
    if "kvlistValue" in value:
        return _field(6, _attributes(1, value["kvlistValue"].get("values", [])))
    if "bytesValue" in value:
        raise ValueError("bytes attribute values are not encoded")
    return b""


def _attributes(number, pairs):
    return b"".join(_field(number, _field(1, a["key"].encode()) + _field(2, _any_value(a.get("value", {})))) for a in pairs)


def _span(span):
    out = bytearray(_field(1, bytes.fromhex(span["traceId"])) + _field(2, bytes.fromhex(span["spanId"])))
    if span.get("traceState"):
        out += _field(3, span["traceState"].encode())
    if span.get("parentSpanId"):
        out += _field(4, bytes.fromhex(span["parentSpanId"]))
    out += _field(5, span["name"].encode())
    kind = span.get("kind", 0)
    if kind:
        out += b"\x30" + _varint(kind if isinstance(kind, int) else _SPAN_KINDS.index(kind))
    out += b"\x39" + struct.pack("<Q", int(span["startTimeUnixNano"])) + b"\x41" + struct.pack("<Q", int(span["endTimeUnixNano"]))
    out += _attributes(9, span.get("attributes", []))
    for event in span.get("events", []):
        out += _field(11, b"\x09" + struct.pack("<Q", int(event.get("timeUnixNano", 0)))
                      + _field(2, event.get("name", "").encode()) + _attributes(3, event.get("attributes", [])))
    for link in span.get("links", []):
        out += _field(13, _field(1, bytes.fromhex(link["traceId"])) + _field(2, bytes.fromhex(link["spanId"]))
                      + _attributes(4, link.get("attributes", [])))
    status = span.get("status") or {}
    if status:
        code = status.get("code", 0)
        code = code if isinstance(code, int) else _STATUS_CODES.index(code)
        out += _field(15, (_field(2, status["message"].encode()) if status.get("message") else b"")
                      + (b"\x18" + _varint(code) if code else b""))
    return bytes(out)


_SPAN_KINDS = ["SPAN_KIND_UNSPECIFIED", "SPAN_KIND_INTERNAL", "SPAN_KIND_SERVER", "SPAN_KIND_CLIENT",
               "SPAN_KIND_PRODUCER", "SPAN_KIND_CONSUMER"]
_STATUS_CODES = ["STATUS_CODE_UNSET", "STATUS_CODE_OK", "STATUS_CODE_ERROR"]


def otlp_traces(request):
    """An OTLP/JSON trace export request (parsed) as ExportTraceServiceRequest."""
    out = bytearray()
    for resource_spans in request.get("resourceSpans", []):
        one = bytearray(_field(1, _attributes(1, resource_spans.get("resource", {}).get("attributes", []))))
        for scope_spans in resource_spans.get("scopeSpans", []):
            scope = scope_spans.get("scope") or {}
            body = bytearray(_field(1, (_field(1, scope["name"].encode()) if scope.get("name") else b"")
                                    + (_field(2, scope["version"].encode()) if scope.get("version") else b"")))
            for span in scope_spans.get("spans", []):
                body += _field(2, _span(span))
            one += _field(2, bytes(body))
        out += _field(1, bytes(one))
    return bytes(out)
