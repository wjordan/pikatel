"""S3-compatible object store owned by the harness.

Engines write and read through it, so request and byte counts are observed from
outside the engine process. Path-style addressing, no signature checks.

Every request waits `LATENCY_S` before it is answered, as a round trip to a remote
store would, so the time a query takes shows whether its fetches ran in sequence or
together. `rounds` counts the spells during which at least one request was waiting.
"""
import hashlib
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit
from xml.etree import ElementTree
from xml.sax.saxutils import escape

OPS = ("get", "range_get", "put", "list", "delete", "head", "copy", "multipart")
LATENCY_S = 0.010


class CountingStore:
    """In-memory bucket contents plus counters."""

    def __init__(self, page=1000, latency=LATENCY_S):
        self.objects, self.etags = {}, {}
        self.uploads = {}
        self.lock = threading.Lock()
        self.page, self.latency, self.waiting = page, latency, 0
        self.readers = 0
        self.reset()

    def reset(self):
        with self.lock:
            self.counts = dict.fromkeys(OPS, 0)
            self.bytes_in = self.bytes_out = self.rounds = 0
            self.read_started = time.perf_counter()
            self.read_elapsed = 0.0

    def snapshot(self):
        with self.lock:
            requests = sum(self.counts.values())
            return dict(self.counts, requests=requests, rounds=self.rounds, bytes_in=self.bytes_in, bytes_out=self.bytes_out)

    def wait(self):
        """The round trip of one request."""
        with self.lock:
            self.rounds += self.waiting == 0
            self.waiting += 1
        time.sleep(self.latency)
        with self.lock:
            self.waiting -= 1

    @contextmanager
    def reading(self):
        """Measure the wall time covered by at least one object-store read."""
        with self.lock:
            if not self.readers:
                self.read_started = time.perf_counter()
            self.readers += 1
        try:
            yield
        finally:
            with self.lock:
                self.readers -= 1
                if not self.readers:
                    self.read_elapsed += time.perf_counter() - self.read_started

    def read_time(self):
        with self.lock:
            return self.read_elapsed + (time.perf_counter() - self.read_started if self.readers else 0.0)

    def etag(self, key, data):
        """The ETag of a stored object, hashed once and kept as a store keeps it: hashing
        on every read or listing would add time in proportion to the object's size."""
        kept = self.etags.get(key)
        if kept is None or kept[0] is not data:
            kept = self.etags[key] = (data, _etag(data))
        return kept[1]

    def listing(self):
        """Sorted (key, size) of every object in the bucket."""
        with self.lock:
            return sorted((k, len(v)) for k, v in self.objects.items())

    def stored(self):
        sizes = [size for _, size in self.listing()]
        return dict(stored_bytes=sum(sizes), stored_objects=len(sizes))

    def record(self, op, key, received=0, sent=0):
        with self.lock:
            self.counts[op] += 1
            self.bytes_in += received
            self.bytes_out += sent

    def serve(self):
        """Starts a server thread on a free loopback port; returns (server, endpoint URL)."""
        store = self

        class Handler(_Handler):
            pass

        Handler.store = store
        class Server(ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                if not isinstance(sys.exception(), ConnectionError):
                    super().handle_error(request, client_address)

        server = Server(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        # The default backlog of five drops the rest of a burst of new connections, as an
        # engine opens for concurrent reads, and each dropped one is retried a second later.
        server.socket.listen(1024)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return server, f"http://127.0.0.1:{server.server_address[1]}"


EPOCH = "Thu, 01 Jan 1970 00:00:00 GMT"  # modification times are not kept


def _unchunk(body):
    """The payload of an `aws-chunked` body: `<hex size>[;chunk-signature=...]\\r\\n<data>\\r\\n`
    repeated, ending with a zero-size chunk and any trailing checksum headers."""
    out, at = [], 0
    while True:
        eol = body.index(b"\r\n", at)
        size = int(body[at:eol].split(b";")[0], 16)
        if size == 0:
            return b"".join(out)
        out.append(body[eol + 2:eol + 2 + size])
        at = eol + 4 + size


def _etag(data):
    return '"' + hashlib.md5(data).hexdigest() + '"'


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    wbufsize = 1 << 16  # one write per response; flushed after each request
    store = None

    def log_message(self, *_):
        pass

    def _key(self):
        parts = urlsplit(self.path)
        path = unquote(parts.path).lstrip("/")
        _bucket, _, key = path.partition("/")
        return key, parse_qs(parts.query, keep_blank_values=True)

    def _reply(self, status, body=b"", headers=(), head=False):
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def do_GET(self):
        with self.store.reading():
            self._get()
            self.wfile.flush()

    def _get(self):
        self.store.wait()
        key, query = self._key()
        s = self.store
        if not key:
            return self._list(query)
        with s.lock:
            data = s.objects.get(key)
        span = self.headers.get("Range")
        if data is None:
            s.record("range_get" if span else "get", key)
            return self._reply(404)
        if not span:
            s.record("get", key, sent=len(data))
            return self._reply(200, data, [("ETag", s.etag(key, data)), ("Last-Modified", EPOCH)])
        first, _, last = span.removeprefix("bytes=").partition("-")
        if first == "":  # suffix range: the final `last` bytes
            start, end = max(0, len(data) - int(last)), len(data) - 1
        else:
            start, end = int(first), min(int(last) if last else len(data) - 1, len(data) - 1)
        if start > end:
            s.record("range_get", key)
            return self._reply(416, headers=[("Content-Range", f"bytes */{len(data)}")])
        body = data[start:end + 1]
        s.record("range_get", key, sent=len(body))
        self._reply(206, body, [("ETag", s.etag(key, data)), ("Last-Modified", EPOCH),
                                ("Content-Range", f"bytes {start}-{end}/{len(data)}")])

    def _list(self, query):
        s = self.store
        prefix = query.get("prefix", [""])[0]
        v2 = query.get("list-type") == ["2"]  # otherwise version 1, which pages by marker
        after = max(query.get(name, [""])[0] for name in (("continuation-token", "start-after") if v2 else ("marker",)))
        size = int(query.get("max-keys", ["0"])[0]) or s.page
        delimiter = query.get("delimiter", [""])[0]
        with s.lock:
            found = {}  # keys, and with a delimiter the common prefixes that stand for the keys under them
            for k, v in s.objects.items():
                if k.startswith(prefix):
                    cut = k.find(delimiter, len(prefix)) if delimiter else -1
                    entry = (k, len(v), s.etag(k, v)) if cut < 0 else (k[:cut + len(delimiter)], None, None)
                    found[entry[0]] = entry
        keys = sorted(entry for name, entry in found.items() if name > after)
        page, more = keys[:min(size, s.page)], len(keys) > min(size, s.page)
        xml = ["<ListBucketResult>"]
        for k, size, tag in page:
            xml.append(f"<CommonPrefixes><Prefix>{escape(k)}</Prefix></CommonPrefixes>" if tag is None else
                       f"<Contents><Key>{escape(k)}</Key><LastModified>1970-01-01T00:00:00.000Z</LastModified>"
                       f"<Size>{size}</Size><ETag>{escape(tag)}</ETag></Contents>")
        xml.append(f"<IsTruncated>{'true' if more else 'false'}</IsTruncated>")
        if more:
            tag = "NextContinuationToken" if v2 else "NextMarker"
            xml.append(f"<{tag}>{escape(page[-1][0])}</{tag}>")
        xml.append("</ListBucketResult>")
        body = "".join(xml).encode()
        s.record("list", prefix, sent=len(body))
        self._reply(200, body, [("Content-Type", "application/xml")])

    def do_PUT(self):
        self.store.wait()
        key, query = self._key()
        s = self.store
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.headers.get("x-amz-content-sha256", "").startswith("STREAMING-"):
            body = _unchunk(body)
        if "uploadId" in query:
            number = query.get("partNumber", [""])[0]
            s.record("put", key, received=len(body))
            with s.lock:
                parts = s.uploads.get((key, query["uploadId"][0]))
                if parts is not None and number.isdigit():
                    parts[int(number)] = body
            return self._reply(404 if parts is None else 400 if not number.isdigit() else 200,
                               headers=[("ETag", _etag(body))] if parts is not None and number.isdigit() else ())
        source = self.headers.get("x-amz-copy-source")
        if source:
            src = unquote(source).lstrip("/").partition("/")[2]
            with s.lock:
                data = s.objects.get(src)
                if data is not None:
                    s.objects[key] = data
            s.record("copy", key)
            if data is None:
                return self._reply(404)
            return self._reply(200, f"<CopyObjectResult><ETag>{escape(s.etag(key, data))}</ETag></CopyObjectResult>".encode())
        absent, match = self.headers.get("If-None-Match"), self.headers.get("If-Match")
        with s.lock:
            current = s.objects.get(key)
            if absent == "*" and current is not None:
                status = 412
            elif match is not None and current is None:
                status = 404
            elif match is not None and match.strip('"') != s.etag(key, current).strip('"'):
                status = 412
            else:
                s.objects[key], status = body, 200
        s.record("put", key, received=len(body))
        self._reply(status, headers=[("ETag", s.etag(key, body))] if status == 200 else ())

    def do_POST(self):
        self.store.wait()
        key, query = self._key()
        s = self.store
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        headers = [("Content-Type", "application/xml")]
        if "delete" in query:  # DeleteObjects: one request for many keys
            try:
                keys = [item.findtext("{*}Key") for item in ElementTree.fromstring(body).findall("{*}Object")]
            except ElementTree.ParseError:
                return self._reply(400)
            with s.lock:
                for name in keys:
                    s.objects.pop(name, None)
                    s.etags.pop(name, None)
            s.record("delete", key)
            done = "".join(f"<Deleted><Key>{escape(name)}</Key></Deleted>" for name in keys)
            return self._reply(200, f"<DeleteResult>{done}</DeleteResult>".encode(), headers)
        s.record("multipart", key)
        if "uploads" in query:
            upload_id = uuid.uuid4().hex
            with s.lock:
                s.uploads[key, upload_id] = {}
            xml = (f"<InitiateMultipartUploadResult><Bucket>bench</Bucket><Key>{escape(key)}</Key>"
                   f"<UploadId>{upload_id}</UploadId></InitiateMultipartUploadResult>")
            return self._reply(200, xml.encode(), headers)
        if "uploadId" not in query:
            return self._reply(501)
        try:
            wanted = [(int(part.findtext("{*}PartNumber")), part.findtext("{*}ETag", "").strip('"'))
                      for part in ElementTree.fromstring(body).findall("{*}Part")]
        except (ValueError, TypeError, ElementTree.ParseError):
            return self._reply(400)
        upload = key, query["uploadId"][0]
        with s.lock:
            parts = s.uploads.get(upload)
            if parts is None:
                return self._reply(404)
            order = [number for number, _ in wanted]
            if not order or order != sorted(set(order)) or any(
                    number not in parts or _etag(parts[number]).strip('"') != tag for number, tag in wanted):
                return self._reply(400)
            data = b"".join(parts[number] for number in order)
            s.objects[key] = data
            del s.uploads[upload]
        xml = f"<CompleteMultipartUploadResult><ETag>{s.etag(key, data)}</ETag></CompleteMultipartUploadResult>"
        self._reply(200, xml.encode(), headers)

    def do_HEAD(self):
        with self.store.reading():
            self._head()
            self.wfile.flush()

    def _head(self):
        self.store.wait()
        key, _ = self._key()
        with self.store.lock:
            data = self.store.objects.get(key)
        self.store.record("head", key)
        if data is None:
            return self._reply(404, head=True)
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("ETag", self.store.etag(key, data))
        self.send_header("Last-Modified", EPOCH)
        self.end_headers()

    def do_DELETE(self):
        self.store.wait()
        key, query = self._key()
        with self.store.lock:
            if "uploadId" in query:
                self.store.uploads.pop((key, query["uploadId"][0]), None)
            else:
                self.store.objects.pop(key, None)
                self.store.etags.pop(key, None)
        self.store.record("delete", key)
        self._reply(204)
