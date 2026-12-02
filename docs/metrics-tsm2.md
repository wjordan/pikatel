# metrics encoding: tsm2

TSM2 is the metrics format for objects and metrics WAL records. It combines a series index with zform numeric payload programs.

```sh
# optional controls for grouping and cached hints
pikatel serve /tmp/pikatel --metrics-cache-series=4096
pikatel serve /tmp/pikatel --metrics-no-histogram-groups --metrics-cache-series=0
```

The flags apply to commands that open the configured database. Library callers use `MetricsWriteOptions` and `MetricsStore::set_write_options`.

The [structural selection contract](metrics-selection.md) describes bounded discovery, validation, drift handling, and the checks required for new modes.

## format scope

Objects, WAL records, compaction, and query readers use one format. There is no legacy reader, writer switch, or automatic migration path. Earlier experimental objects and WAL records are unsupported.

TSM2 preserves every input IEEE-754 value bit, including negative zero, subnormals, infinities, ordinary NaN payloads, and Prometheus stale NaNs.

Object encoding still sorts timestamps and resolves duplicate timestamps with the last sample's value. Empty series are omitted.

## object and chunk framing

An object contains chunk bytes, a zstd-compressed series index, then a 16-byte footer:

```text
chunks | index | chunk_region_length:u64le | index_length:u32le | "TSM2"
```

The index is a sequence of independently zstd-compressed blocks followed by a compressed directory and a `u32le` directory length. Readers fetch the index tail in one request (256 KiB, or the whole index when it is at most 1 MiB; the whole object when it is no larger than the fetch gap, so its chunks need no second round and no later query fetches again), decode the directory and whichever chunk-descriptor and posting blocks arrived with it, then read only the blocks a query touches: each phase of a lookup (symbols, postings, records, chunks plus label symbols) issues its block reads together, coalescing neighbours within the fetch gap. Four block sections hold symbol strings and series records (4,096 per block), postings, and physical chunk descriptors (1,024 per block). Decoded blocks are cached individually, so an index larger than the cache still serves selective queries from cache; indexes read whole are decoded eagerly. Readers reject other index schemas.

The directory begins with `IDX5`, the four section counts, the chunk region length, and the four block sizes. Symbols are front-coded within a block as `(shared prefix bytes, remaining bytes)`, split only at character boundaries. Each symbol block lists its compressed length and first symbol; record and chunk blocks list compressed lengths, with chunk blocks also listing their first offset; posting blocks list length and first key. Index fields use unsigned varints except signed timestamp bounds; strings have a varint byte length followed by UTF-8 bytes. A record block stores label counts, then a name-ordinal column and a value-ordinal column per label position (rows without that position are skipped), signed deltas of physical chunk ordinals restarting from zero, and minimum and maximum timestamp columns. Label names increase strictly within each row. Several records can reference the same chunk range. New record blocks begin with the varint for `2^32` and store each name and value column as signed ordinal deltas from zero. Readers still accept earlier blocks with absolute ordinals. The writer compresses blocks and the directory at zstd level 6.

Postings exist only for label names whose values are not already sorted along the series order. Sorted names (the leading sort keys) are listed in the directory with each record block's first value (a block without the name carries the last value seen), and a matcher on them binary-searches the block heads. Other `(name, value)` keys are sorted; a posting block stores the keys as name deltas with value deltas within a name, then each list as a length, a signed delta of its first series ordinal from the previous list's first, and ordinal deltas.

A chunk block's columns are payload length, descriptor kind, sample count, and optional clock ordinal. Kind 0 keeps a complete self-contained chunk and omits the remaining descriptor fields. Kinds 4 and 5 carry a sample count. Kind 5 also carries a clock ordinal. The high bit of the kind byte indicates that the value payload omits its leading row count and uses the descriptor count. Readers also accept earlier payloads with their own count. Offsets are cumulative payload lengths from the block's first offset. Every physical chunk must be referenced, aliases must agree on indexed clock bounds, and the total must match the footer.

The directory ends with a clock count followed by `(sample count, payload byte length, timestamp payload)` for each clock. A table holds at most 64 clocks, 65,536 decoded timestamps in total, and 65,536 encoded timestamp-payload bytes. The reader validates increasing timestamps and charges decoded clock memory to the index cache.

Standalone chunks begin with a kind byte. Independent streams and histogram groups use framed timestamp and value payloads. Empty and singleton chunks have compact native encodings; singleton values store their original IEEE bits directly.

These native layouts are also the writer’s intermediate representation. Object packaging moves the kind, count, clock ordinal, and value length from kinds 4 and 5 into descriptor columns. The descriptor supplies the row count when the payload omits it. Other kinds retain their complete native layout.

In the layouts below, `uv` means an unsigned varint; `sv` means a ZigZag signed varint. Chunk sample counts are limited to `1 << 24`.

```text
independent chunk:
  kind:0 | samples:uv
  time_length:uv | time_payload
  value_length:uv | value_payload

indexed regular-grid chunk:
  kind:4 | samples:uv
  value_length:uv | value_payload

indexed shared-clock chunk:
  kind:5 | samples:uv | clock_ordinal:uv
  value_length:uv | value_payload

histogram group:
  kind:1 | members:uv | samples:uv
  time_length:uv | time_payload
  repeated members times:
    object_series_ordinal:uv | value_length:uv | value_payload

empty chunk:
  kind:2

singleton chunk:
  kind:3 | timestamp:i64le | value_bits:u64le
```

All lengths count bytes. The containing chunk supplies the sample count to both payload decoders. Unknown kinds, invalid lengths, extra bytes, and malformed frames return errors.

Descriptor kind 4 uses the series index's minimum and maximum timestamps as the first and last grid points. It requires at least two samples, increasing bounds, and exact division of the span by `samples - 1`. The writer validates every timestamp before omitting the repeated clock. Readers derive the grid with wide arithmetic, including spans across the full `i64` range. No other chunk or additional object read is needed. Standalone `encode_chunk` remains self-contained. `decode_object_series_chunk` accepts an object index for kinds 4 and 5; `decode_indexed_series_chunk` accepts bounds for a native, framed kind 4 chunk only. Object payloads require their descriptor. Query readers decode only the sample positions inside the requested time window: kind 4 maps the window onto grid positions, kind 5 onto clock positions, and an ordered independent chunk onto its decoded timestamps. Zform currently reconstructs native lanes for the payload and returns only selected positions; complete payload validation still applies to narrow reads.

Classic histogram bucket independent chunks retain their timestamp frames. Shrinking those frames would tighten the smallest-member read-amplification budget and reject otherwise useful histogram groups. Other irregular clocks can use kind 5.

Descriptor kind 5 references a clock already loaded with the index, so it adds no object read or value-stream dependency. The decoder checks the ordinal, sample count, and both series bounds. Selection runs after histogram admission and complete-chunk sharing, counts unique physical frames, and requires repeated exact clock payloads with positive savings after table/reference framing. Those savings precede index compression; complete-object measurements check the final result. Unique clocks and candidates beyond the table budgets keep their independent payloads. Regular grids continue to use kind 4.

## numeric payloads

Timestamps are native signed lanes in zform payload graphs. Values preserve IEEE-754
bits, including signed zero, stale NaNs and payload bits. Zform selects numeric
prediction, scaling, exception and entropy representations; the database does not
interpret those choices. Programs and their constants travel in each payload.

The database provides the expected count and a decode budget. Malformed graphs,
count mismatches, out-of-range selections and trailing bytes fail decoding.

## histogram groups and query reads

Grouping applies to classic histogram series whose metric name ends in `_bucket` and whose labels differ only in `le`. Bounds must be distinct numeric values, finite or positive infinity. Members are ordered by numeric bound and split into groups of at most eight.

A group requires identical timestamps and sample counts across all members. At every timestamp, values must be exact nonnegative integer counts no greater than `2^53`, increasing or equal across bounds. Negative zero, fractional counts, invalid cumulative relationships, and alignment differences fall back to independent chunks. Counter resets over time and missing intermediate bounds are allowed.

The group stores timestamps once. Its first member stores absolute counts; subsequent members store differences from the preceding bucket. Member IDs are ordinals in the complete object's series index, not positions within the group.

A candidate's entire encoded chunk must be smaller than the sum of the independent chunks. It must also be no larger than eight times the smallest independent chunk. This bounds a single bucket's chunk bytes fetched relative to independent encoding. It does not bound total query latency or include index and transport overhead.

Histogram admission also compares against the bytes needed after independent-chunk sharing, so a group cannot replace a smaller shared alternative.

The index still selects individual series by labels and time. Matching members sharing an offset and length cause one range read. Batched group decoding reads timestamps once and decodes residual streams through the highest requested bucket once. It returns only requested series; their original object ordinals preserve output ordering. A request for a later bucket can decode preceding members, with a maximum dependency of eight members.

## identical independent chunks

An object can store one independent chunk for several series whose complete encoded timestamp/value bytes match. Labels remain separate index entries. Sharing is limited to chunks of at most 256 bytes and an object-local dictionary of at most 4,096 hashes and ranges. The dictionary retains offsets into the current output, not copied payloads; it is discarded after each object. Byte comparison follows every hash match, so a collision can miss sharing but cannot merge different samples.

This changes neither chunk framing nor the index layout. Histogram chunks contain member ordinals and are excluded from independent sharing. Shared ranges can make series offsets nonmonotonic; readers group matching ranges and restore series order. An independent shared chunk is decoded once per selected range, then its samples are copied for the requested series. Narrow reads gain no additional series dependency from sharing an independent chunk.

For kind 4, sharing also hashes and compares the exact index time bounds. Equal value bytes with different clocks cannot share a decoded sample range. Batched readers reject conflicting bounds for a shared indexed-clock range.

## warm encoders and bounded hints

Each store retains a pool of encoders, capped at the available CPU count or four, whichever is smaller. Each encoder owns numeric scratch and a hint cache; zform reuses entropy contexts. Concurrent writes lease separate encoders; additional writers wait for a free encoder.

WAL and flush hint keys hash the tenant and canonical series labels. Compaction uses a shared namespace because the merge interface does not supply a tenant; hints remain fully validated. Compaction merges input objects series by series in key order, decoding one series at a time, staging chunk bytes in scratch, and charging the index state to the compaction budget; the output is byte-identical to encoding the merged series at once. Each worker caches at most 4,096 series by default, with FIFO eviction. `--metrics-cache-series=0` disables hints; values above `1 << 20` are rejected. The configured limit is per worker, so a four-worker pool can retain four times that many entries.

The zform hint is advisory and every value is validated before encoding. The database
bounds the number of hints and isolates their keys by tenant and labels. Hint history
may change bytes, but never decoded timestamp or floating-point bits.

`MetricsEncodeStats` records object assembly, chunk sharing, histogram admission,
indexed grids and hint-cache reuse. Numeric mode diagnostics belong to zform.
Counters accumulate through worker-pool configuration changes.

Changing write options discards idle encoders and starts a new configuration generation. Writes already holding an encoder finish with their original options; later leases use the new options. Work counters remain cumulative. Cache counts describe idle workers and update when active workers return.

The implementation is in `src/metrics/{encoder,payload,histogram_group,pool,chunk,framing}.rs`. Public object APIs are `encode_metrics`, `decode_metrics`, `decode_metrics_footer`, and `parse_metrics_index`. `src/metrics/v2_tests.rs` covers compaction, selective histogram reads, byte amplification, precision changes, compact chunks, corrupt frames, and exact WAL replay.
