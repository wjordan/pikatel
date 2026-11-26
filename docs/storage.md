# object lifecycle on the bucket

How rows become objects, how objects are replaced and deleted, and who may do it.
`src/storage.rs` (`Engine<C>`) implements this for every signal; a codec supplies the merge.

## assumptions

These are what make the design small. Each is a product decision, not an accident.

1. **Telemetry rows are timestamped and never updated.** Objects are immutable and their
   keys are never reused.
2. **An acknowledgement means the owner's local WAL, not the bucket.** Rows reach the bucket
   at the next flush (2 min or a 128 MiB head). A writer host that dies for good
   takes its unflushed rows with it; the engine replicates nothing.
3. **Where that exposure sits is a deployment choice.** Applications that send to a gateway or
   writer on another machine hand their telemetry off at the acknowledgement, with no
   object-store PUT per batch, and lose nothing by dying. Unflushed rows then live only on
   writers, which can be made as durable as a deployment wants by ordinary means:
   `--wal-sync=batch`, a data directory on replicated storage reattached under the same owner
   ID (the conditional manifest write below makes that safe against a writer that is not
   really dead), or delivery of each batch to two writers (which doubles log aggregates, see
   5). The engine supplies the roles, the duplicate rules and the fence; the rest is not
   built in.
4. **No handoff.** A writer (an *owner*) is the only process that writes, replaces or deletes
   under its ID. Every other node only reads. A dead owner's objects stay readable until
   retention; nobody takes them over.
5. **Duplicates are tolerated, not prevented.** A client retry after an ambiguous response
   can land the same rows twice, on one owner or two. Each signal says what one row is:

   | signal | one row is | copies |
   | --- | --- | --- |
   | metrics | series, timestamp | merged at read and compaction; within one owner the later manifest position wins, across owners the winner is undefined |
   | traces | span ID | merged at read, a later copy wins |
   | logs, spans at rest | stream, timestamp, line and every field | stored once by compaction; returned once by row queries wherever the copies sit |

   Log scans that never build whole rows (aggregations, projections, counts from block
   metadata) count stored copies. A copy leaves them when compaction merges the objects
   holding it, which does not happen across owners or between two full-size objects. Like
   Loki, a source that repeats a line must give the repeats distinct timestamps; lines that
   arrive with none get consecutive nanoseconds.

6. **Each node uses its own clock.** Grace periods and retention compare a node's wall clock
   with row timestamps: the owner's when it retires and deletes, a reader's when it skips
   another owner's expired objects. Hosts need no agreement beyond `retire_delay` exceeding
   clock skew plus the longest query.

## layout

```text
{signal}/{tenant}/{level}/{owner}/{yyyymmdd}/{minT}-{maxT}-{id}{ext}    objects
{signal}/{tenant}/_manifest/{owner}.json                                {tail, objects[], retired[]}
```

`level` is `raw` for a flush, `draft` for a compaction output that a later merge will
replace, and `1d` for one in its lasting form (`1h` exists only under the fixed ladder). Keys are self-describing, so a lost manifest can be rebuilt by listing.
A manifest is one owner's view of one tenant and is replaced whole by one PUT. Readers union
the manifests of every owner they are told about and fetch them by exact key.

## object states

| state | recorded as | queries read it | leaves by |
| --- | --- | --- | --- |
| staged | the object exists, no manifest names it | no | a manifest PUT, or deletion on the owner's next start |
| live | `objects[]` | yes | a manifest PUT that retires it |
| retired | `retired[]` with the time it left the live set | only plans made earlier | deletion after `retire_delay` |
| deleted | nothing | fails explicitly | |

Rules the code keeps:

1. An object's PUT completes before any manifest names it.
2. One manifest PUT moves a compaction's inputs to `retired` and its outputs to `objects`.
   There is no moment where an input is neither.
3. Only objects a written manifest lists as retired are deleted, and an entry leaves
   `retired` only after its delete succeeded. Failed deletes are retried on the next pass.
4. A `raw` key under the owner's prefix that its manifest names in neither list is a flush
   whose manifest write had not happened yet. The owner adopts it when it loads the tenant
   (manifest writes are batched for `manifest_interval`, 5 s, so this is the normal restart path).
5. A WAL segment is deleted only once every row in it is in an object and the manifests
   naming those objects are written ([log-wal.md](log-wal.md)).

Together: at every crash point of a maintenance pass, a restarted owner sees each flushed
row in exactly one live object and ends with no object its manifest does not name.
`a_crash_at_any_point_of_maintenance_keeps_every_row_exactly_once` walks every mutation of a
pass under both policies.

| crash after | left behind | recovery |
| --- | --- | --- |
| flush PUT | staged raw object; rows also still in the WAL | adopted on load, then replayed and flushed again: a second copy, handled as any duplicate |
| compaction output PUT | unnamed object under `draft/` or `1d/` | never read; deleted on the owner's next start |
| manifest PUT | inputs retired but present | deleted by a later pass |
| some deletes | entries still retired | retried |
| manifest lost | objects only | `rebuild_manifest` lists keys; unnamed and retired objects not yet deleted come back live as duplicates, and pruning summaries are gone until rewritten |

## compaction

Default policy, per owner and tenant, one pass at a time, at most 4 merges per pass.
`maintain` and `POST /v1/maintain` repeat passes until nothing changes.

- **Recent data is size-tiered.** Objects group with time-neighbours of the same fourfold
  size class, at most 3 h apart (`max_span / 8`) and 24 h end to end. A group merges at four
  inputs, or as soon as it reaches 64 MiB. Raw and draft objects shrink when rewritten, so
  a group of them that reaches 64 MiB waits until it holds 96: its lasting object is then
  full-size and final, not merged once more. A smaller group merges once it has been idle 3 h,
  when nothing in timestamp order can still join it. Size classes stop a small late arrival
  from rewriting a large settled neighbour.
- **Data older than 24 h can merge across size classes.** Each group spans at most 24 h.
  When all eligible cold inputs are raw or draft, the planner groups adjacent ones in
  manifest order up to 96 MiB (1.5 times the target), however many they are: overlapping,
  out-of-order flushes can then feed one rewrite. Other cold groups use timestamp order,
  the usual 64 MiB target and at most 32 inputs.
- **A merge that will be merged again writes a draft.** A recent group merges at four
  inputs long before it holds 64 MiB, so a row is encoded once per size class on its way
  up. For logs and traces such a merge writes `draft`: the lasting format with its message
  model and indexes, read the same way, but without the shared value dictionary and at
  zstd level 3. A merge writes `1d` when no later merge is due to replace its output: the
  group is idle, older than 24 h, or holds 64 MiB.
- **Flush-format and draft objects are always re-encoded.** A raw log or trace object
  lacks the trained message model and the term index, and a draft lacks the dictionary,
  so compaction rewrites even a lone or full-size one.
- **A merge must pay.** Other merges publish only if the output is no larger than the inputs
  and either saves 10% or halves the object count; otherwise the output is deleted and the
  group is remembered (the last 128) so it is not retried.
- A `1d` object at or above 64 MiB is final. A raw or draft object already that large
  gets its own rewrite.
- Merge inputs must be adjacent in the manifest and outputs take their place, which keeps
  metric duplicate precedence stable.

Why not the hour/day ladder (`--compaction=fixed`, kept for comparison): it writes one
object per closed hour and day whatever the size. A single S3 PUT stops at 5 GiB and the
client has no multipart upload, so a busy tenant's day fails outright; below that, one merge
is one unbounded job. It also leaves up to an hour of flushes unmerged and, for logs,
unindexed, and it copies lone objects twice just to rename their level.

Measured on GH Archive 2020-06-17 hours 16-17 (999 MB). Settled in one pass from 8 flush
objects, both policies end at one object after 3 merges. Flushed every 30 s and maintained
every 60 s of its own clock, then once a day later, maintenance
writes 19% of the raw bytes as drafts and 4.0% as the one lasting object, for 53 CPU s/GB.
Writing every merge in the lasting form took 70, and the last merge held ten inputs'
dictionaries at once (641 MiB peak against 490). The price is recent data at 6.2% of raw
instead of 5.0%. With a 4 MiB target standing in for a tenant that fills several objects,
the lasting form is written once per row (5.3% of raw, where it was 14.9%) for 31 s/GB
against 43. Not measured: a full day (where the ladder's single object becomes
several of about 64 MiB).

## retention

`--retention` expires an object once its newest row is older than the limit. Expiry is the
same manifest PUT as compaction: the object moves to `retired` and is deleted after
`retire_delay`. A flush holding only rows already past retention is accepted and expires at
the next pass.

## ownership

One process writes under an owner ID. A lock on the data directory stops a second one on
the same disk; the manifest write stops one anywhere else. Two processes under one ID each
believe their in-memory manifest, so unchecked they overwrite each other's and each deletes
objects the other still lists: the one operator error here that loses data.

- Every manifest PUT is conditional on the manifest this process last read or wrote:
  `If-None-Match: *` when it found none, `If-Match: <etag>` after. No lease, epoch or second
  object, and no extra request. A process claims nothing by loading, so readers and the CLI
  never fence a server. Each manifest carries a random write ID: ETags are content hashes,
  and a rewrite of unchanged bytes would otherwise keep the tag another process holds.
- A refused PUT is followed by one GET. If the bucket holds exactly the bytes just sent, or
  those of an earlier attempt that failed without saying whether it landed, the write was
  this process's own and it carries on from there.
- Anything else means the ID is in use elsewhere. The process publishes and deletes nothing
  further, logs `fatal: another process is writing as owner ...`, syncs its WAL and exits 3.
  The other process never notices. Which of the two is the impostor is unknowable and does
  not matter: one survives with a consistent manifest. A supervisor that restarts the loser
  only makes the two take turns, each starting from the manifest the other wrote.
- The loser's unflushed rows stay in its WAL for a restart under its own ID. Flushes it had
  uploaded but not published are adopted by the survivor at its next restart, so those rows
  can end up stored twice.
- The first conditional write probes the store by creating one key twice. A store that
  ignores or rejects the condition gets a warning and a GET before each manifest PUT
  instead: the same check with a gap between read and write. Filesystem buckets work that
  way too. AWS S3, MinIO, OVH, Scaleway and CoreWeave document `If-Match` on PutObject; R2,
  Tigris and GCS advertise equivalents; Backblaze B2 is unverified.
- `rebuild_manifest` writes conditionally on the manifest it read, so it fences a writer
  still alive under that ID.

Unnamed compaction outputs (a crash before the manifest write, or a discarded output whose
delete failed) are collected on a tenant's first maintenance pass in a process and again
after such a failure: list the owner's `1h/` and `1d/` prefixes, rewrite the manifest, then
delete the listed keys that manifest does not name. The write in the middle is what makes
it safe: a process that lost the ID is fenced there, and one that kept it has just fenced
whoever staged the others. A clean prefix costs the LISTs and no write.

Rejected:

- Random owner IDs. One minted per process start cannot collide, but every restart strands
  a manifest nobody compacts or expires, and readers must list to find owners. One minted
  once and kept in the data directory is copied by a disk clone or snapshot restore, stays
  live in a process whose volume was moved from under it, and does not fit a roster that
  names owners so readers fetch manifests by key.
- Merging on conflict, so several processes share an ID: the in-memory manifest stops being
  authoritative and every commit becomes a read-modify-write.
- Leases: a clock dependency for a problem a precondition header already solves.

## dead owners

A retired or lost owner stays in `archive_owners` and its manifest keeps serving reads.
Nothing compacts or expires its objects, and flushes it uploaded in its last
`manifest_interval` are in the bucket but in no manifest.

- Readers skip another owner's objects once their newest row is past the reader's own
  retention, so retention holds whether or not anything deleted the bytes. Nodes must be
  given the same retention flags.
- `pikatel maintain --owner=<id>` run from any machine with an empty data directory acts as
  that owner: it adopts the unpublished flushes, compacts, expires and deletes. Nothing
  schedules it. Run against an owner that is still alive, it fences that writer.

## known gaps

- Log aggregations count a row once per stored copy. Counting it once would mean reading
  whole rows wherever objects of one stream overlap in time, which is everywhere under a
  pooled set of writers.
- Under the fixed ladder `maintain --recompact` writes a rewritten raw object back under
  `raw/`; a crash before its manifest PUT gets it adopted beside the original.
- A merge holds the dictionary of every `1d` input for as long as it runs, up to 32 MiB
  each and its match tables. Drafts keep that out of recent merges; a cold group of many
  small `1d` objects still pays it.
- A manifest is rewritten whole on every commit. At 64 MiB objects a tenant storing 1 TB
  under one owner has about 16,000 entries; the target should scale with tenant size before then.
- Retention is one number across levels under the default policy; the per-level map only
  matters to the fixed ladder.
- A three-object metrics test fixture grows 37% when merged (4,540 to 6,199 bytes). The
  acceptance rule rejects it; the ladder publishes it. Not checked on real metrics data.
- A query that outlives `retire_delay` (5 s standalone, 10 min fleet) fails on a deleted
  object instead of returning partial results.
