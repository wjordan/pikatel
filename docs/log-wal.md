# Log WAL row batches

Log WAL records retain the existing `TWAL` framing, tenant, signal tag 2, and
IEEE CRC-32. A Loki protobuf push is logged as it arrived: `TLP1`, then the snappy
body, which replay decodes as the push route does; compressing it again costs more
than its parse. Other log payloads contain `TLW1`, a little-endian u32 decoded length,
then a single zstd level-1 frame. The decoded batch is at most 64 MiB.

All lengths and counts are little-endian u32. Strings are a byte length followed
by UTF-8 bytes. The decoded payload contains:

1. Stream count.
2. For each stream: label count, label key/value strings, entry count.
3. For each entry: little-endian i64 nanosecond timestamp, message string, field
   count, and field key/value strings.

When every field in a batch can be reproduced from its message, the writer records
zero fields per entry; replay extracts them as ingestion does. A batch with explicit
fields or ambiguous dotted keys stores its field values.
Encoding and decoding reserve their temporary and retained buffers against the
runtime memory budget; malformed lengths/counts fail before allocating their output.

Writers encode first, then share the checkpoint gate's read guard across WAL append
and head publication. Metrics writers publish in WAL write order (a ticket taken under
the WAL mutex), so a duplicate keeps the same value live and after replay. A head
reaching `head_flush_bytes` is detached under the read guard and persisted on a
background thread (at most two in flight; further writers wait). A flush cycle (`/v1/maintain` for one tenant; every `flush_ms` for all known
tenants at once, so steady multi-tenant ingest still retires segments) holds the
write guard only to start a new segment (the cut) and detach its tenants' heads, then
encodes and puts outside it. It deletes segments below the cut only after every flush
that predates the cut has landed, none failed, and no other head held rows. A failed
put merges its rows back into the live head and keeps every segment, so a record is
deleted only once all its rows are in objects; it fails only that tenant, and a
cycle whose tenant got rows back from a failed concurrent flush runs again (at most
three cycles in all). Detached rows are invisible to queries until their object
lands. A size flush lands after the writer that tripped it is acknowledged, so that
writer can miss its own rows until then.

Checksums and syncs run outside the WAL mutex. Each segment tracks its synced
offset, so a writer covered by another's completed sync skips the syscall. Rotation
does not fsync the directory; a new segment's first sync fsyncs it before reporting
success, so no acknowledged durable record sits in an undurable entry. Linux reports
a writeback error once and may drop the dirty pages, so a failed sync marks its
segment failed: later syncs of unsynced bytes in it error and appends move to a new
segment. A failed directory fsync likewise fails every segment creation it covered.

`--wal-sync=<interval>` (default `1s`; `100ms`) acknowledges once written to the OS; a
thread syncs all written bytes, including rotated segments, every interval. A host
crash can lose writes acknowledged in the last interval plus one sync's duration,
longer while syncs fail; a process crash loses none. This is the exposure Prometheus,
VictoriaMetrics and VictoriaLogs accept (none syncs per request), so it is the default.
`--wal-sync=batch` acknowledges after a `sync_data` covering the batch. `--wal-sync=off` never syncs
appends, so a host crash can lose any acknowledged write. Every mode fsyncs the
directory after a checkpoint's unlinks, so a crash cannot resurrect segments whose
rows are in objects. SIGTERM and SIGINT wait for a running flush cycle, block new
appends, sync the WAL, and exit; restart replays unflushed rows.
`--no-wal` removes the WAL entirely.

The Linux binary uses jemalloc by default to reduce allocator contention between
ingest and flush threads, with a background purge thread and 100 ms dirty decay compiled
in (`_RJEM_MALLOC_CONF` overrides). `--no-default-features` keeps the system allocator;
library consumers choose their own.

Recovery accepts both legacy searchable-object payloads and new `TLW1` row batches,
including mixed segments. Old binaries cannot replay `TLW1` or `TLP1` payloads: flush and
checkpoint with the new binary before downgrading. No object-data migration is needed.
