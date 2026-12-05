# Performance limits

Where another engine in the benchmark grid is still ahead of pikatel on one query class,
and the reason is the storage format, the object layout or a policy rather than code that
has not been tuned yet. Each entry says what it costs, why, what the faster engine does,
and what would have to change. Revisit an entry when the thing it blames changes; delete
it when it stops being true.

Numbers are warm `wall/CPU` in milliseconds from a local replay of the suite's queries
unless marked cold; `rN` is rounds of object-store requests. The suite's store adds 10 ms
per round, so rounds come first.

## Rounds

**A warm query that touches bytes it has not read costs one round.** Engines that keep
data on local disk, or cache whole objects after the first touch, answer at r0. Log and
trace reads grow each request to 64 KiB boundaries (`--fetch-align-bytes`), which serves
most nearby reads (cloudtrail warm draws 35 rounds to 9) for 6 to 24% more cold bytes on
objects of a few MB and none on a 40 MB one; reads of counts and block times stay exact.
Metrics chunks are cached by the exact range fetched, so a draw that picks new series
still fetches (r1), except that an object within the fetch gap (512 KiB) is read whole.
Fetching whole objects after a touch is what a local-disk cache tier is for.

**A cold metrics query on a large object is three dependent rounds**: manifest and raw-tail
listing, index tail, chunks (the 16500-series fleet's 1.5-2.5 MB objects). Objects up to
about 1 MB, every default corpus, come whole in the second round. The index tail's offset
is only known from the object; an index hint in the manifest is a format change. The same shape costs traces a second warm round when a draw
touches an object whose index has not been read (crisp `trace_by_id`, `span_attribute`),
and logs a round for the count index of an unopened object (cloudtrail `group_low` third
draw, 21 ms r2). Loading every object's index when the manifest is read would trade those
rounds for bytes on every cold query.

**With peers configured, a reader lists `_manifest/` once per `--peer-refresh-ms`**
(2 s default). The suite cannot see it: warm draws land inside one interval. Mimir
rediscovers blocks about every 15 minutes, Loki and Tempo about every 5; GreptimeDB has
one owner per region and never lists. The bound here is other owners' writes visible
within `peer_refresh + manifest_interval`; lengthening it is a staleness policy, not an
engine limit.

**A warm log query that asks for new labels or terms is two dependent rounds**: a block
page and a codec filter page, then the lines they point to (1 GB term, any-of and newest:
4 to 8 rounds over three draws, none of it re-fetched bytes). Reading ahead of the index
costs fetched bytes. A cold line read is the object tail (with the disk cache, the whole
object up to two of its 1 MiB blocks), then blocks and lines; the tail carries the codec's
directory pages (0.1 to 1.3 KB per codec block), count queries a shorter one. A time window asks for its lines before it has
block times, so a block the window cuts is fetched whole (gharchive 20k `time_window`
cold 1.10 to 1.69 MB, for one round fewer).

**Newest-first reads take a block per round** until they have enough rows (cloudtrail
`term_newest` cold r7), because stopping early is what keeps the bytes down. Scans also
open their objects one after another, so cold rounds grow with the object count; that one
is a restructuring of `scan_planned`, not a trade.

**A maintenance pass runs signals and merges one after another.** Unloaded signals preload
their initial tenant state side by side in one round, and empty signals remember they have no
objects, so active signals dominate settle rounds (flush, training, merge). Running active
compactions or merges side by side hides those rounds; they share the compaction memory
budget, so it is a memory decision.

## Log search

**A search narrows to blocks, never to rows.** gharchive 1 GB identifier 60/49 against
Elasticsearch 1.6/5.6, `term_newest` 85/68 against 42/73. The codec's block filters
(letter runs of 3 or 4, every 5 letters of a longer run, 128 Kbit per 8 MB block) leave
the blocks that may hold the needle; each is then decompressed to match, about 1 ms, and
one with a hit again in full to rebuild its rows, 4.5 ms in all, half of it zstd.
Elasticsearch looks the token up and reads each hit from a small stored chunk. Smaller
blocks cost density; a decoded-column cache costs memory; matching on several threads was
measured and dropped (wall down 15 to 20%, CPU up 15 to 30%). Three kinds of needle get
little or nothing from the filters:

- Fewer than 5 letters in a row, unless non-letters bound a run of 3 or 4 inside the
  needle (`albi` 147/130). Grams of four are in most blocks whatever the needle.
- Digits. Tokens over letters and digits are 163,000 a block against 34,000, which fills
  the filter (hdfs `blk_<digits>` 35/24 r1 against 4.5/15.6: the id column of every
  block, 400,000 cells, is decoded to test, and again in each block with a hit, whose
  other columns are the round).
- Long needles made of common five-letter pieces (`iterating` passes 111 of 128 blocks, 37
  hold it; grams of eight passed those 37 and could not test a needle under eight).

The word index (`--log-term-index`: per word a count, its blocks and row offsets) would
give rows, and is off by default: 18% on an object and 25% on compaction CPU, measured
2026-11-09. It also only answers word filters without letters, since `|=` is a substring
test and the index keeps case-sensitive fingerprints, not words; and it leaves out
identifier-like tokens, about half its bytes. An earlier on-demand substring index stored
the token bytes and only skipped blocks. It was removed because it was as large as the
data it indexed.

**A needle that is not made of word bytes has no index at all.** cloudtrail `miss`
11.6/7.2 r0.7 against Elasticsearch 2.4: the query reads the 0.8 MB message column to
find no rows. Needs an n-gram index.

**Field projection decodes the JSON tree.** gharchive 1 GB `group_high` cold 239/63 r9
against OpenObserve at 46 CPU: reading one field out of a zform payload walks the row
structure and materializes it. A cheaper single-field path belongs in zform.

**Rebuilding JSON lines runs at about 245 MB/s per core.** Reading the 1 GB corpus back
takes 5.3 s wall and 3.9 s CPU against ClickHouse 2.3/4.0 and VictoriaLogs 2.6/3.0. Half
the CPU is zform reconstructing lines (zstd against the dictionary 15%, column decode
29%), then JSON string escaping 19% and copying 17%. Decoding zform blocks on threads
gave 3% wall for 8% CPU: the 8 MB blocks are too coarse to split evenly. Smaller blocks
would parallelize and cost density.

**Every cold line read on a large object fetches the object's shared value dictionary**,
5.39 MB on the 1 GB corpus, before any line. It is what makes the object small.

## Metrics

**A chunk has no random access.** The 16500-series fleet `group_high` instant query
decodes each series' whole chunk to read its last point (17/10): integer unpacking 17%,
copying samples 7%. Decoding only the needed window helps the copy; skipping to an offset
needs sync points in the chunk payload, a format change.

**Reading back many series is JSON encoding.** The 16500 read-back returns a 147 MB
matrix in 350 to 480 ms, 60 to 70% of it formatting numbers and copying. Needs series
encoded in parallel; unscored today.

## Traces

**A process's first search of an object summarizes all of it.** A search answer carries
each trace's root and duration, so the engine keeps them per object in memory (64 bytes a
trace, 19% of rcaeval's stored bytes), built the first time a search would decode half the
object's blocks anyway. That search reads every row's span and parent id where a scan reads
the wanted traces': rcaeval cold `search_duration` 33 to 39 ms, 84M to 155M instructions.
ClickHouse and OpenObserve are asked for `DISTINCT trace_id` and compute no summary.
Storing the summaries would move the work to settle and add 5 to 6% to stored bytes; ids
readable as integers, not hex text a row at a time, would cut the build. An object over
2^20 rows is not summarized and is scanned by every search.

**A fresh trace lookup reads one index page per lookup**, in sequence, because the client
sends them in sequence (fresh r6). Carrying the id section in the listing round would
remove it and add bytes to every cold search.

## Writes

**Logs are encoded twice, and the second encoding is what buys density.** Ingest writes
raw objects for 5-9 CPU s/GB, already about as small as the other engines' stores. Settling
then spends 13-20 s/GB to make them 1.3-3.6x smaller, where ClickHouse, VictoriaLogs and
GreptimeDB encode once and settle for 0-4. On the 1 GB corpus the shared value dictionary
is 45% of settle CPU (cache misses matching against 32 MiB) for 24% of the bytes, and
recompressing at level 9 what level 3 priced is 30% for 10%. Without either, settle is
still 9 s/GB of JSON splitting, column coding and block filters. A sampled dictionary
survey, larger blocks in place of the dictionary (warm queries +50%) and codec choices
reused across blocks were measured and do not pay. Passing those engines means flushes
that write final objects and merges that concatenate their blocks, which a per-object
dictionary rules out. Encoding stays at two threads: four peaked at 480 MiB of a 512 MiB
limit.

**A server on a bucket writes on the clock.** A tenant with rows puts an object and its
manifest at every 2 min flush, with merges on top: 16 PUTs in a streamed ten minutes
whatever the rate, about 2,300 a day, plus 430 LISTs for tenant discovery; $0.40 a month.
Streamed at 8 to 11 GB a day that is $2.0 to $2.6 of the $4.6 to $6.3 a terabyte costs to
ingest and keep three months; GreptimeDB, which flushes a memtable by size, spends $0.6 to
$1.1 of $8.3 to $8.9. At 144 GB a day it is $0.22. Flushing by size alone would close it,
and leave a quiet tenant's rows on one host's WAL until its head fills: the bound in
[storage.md](storage.md) invariant 2 is a policy. Against a 30 s flush, the 2 min one
also keeps recent rows in unindexed raw objects four times longer, until four flushes
make a draft: on `logs-paced`, live data is 26% larger and live term search on the GH
Archive sample takes 69 ms instead of 16. Flushes that write drafts would remove both.

**A running server encodes a row once per size class.** At a 30 s flush the 1 GB corpus
is merged three times on its way up before its lasting encode. Those merges write drafts
([storage.md](storage.md#compaction)), which cost 34 CPU s/GB where the lasting form cost
51, on top of the 19 the lasting encode takes. What is left of a draft encode is JSON
splitting, block filters and column coding, with no single part above a fifth. A draft
has no dictionary, so merging drafts by concatenating their blocks would leave one draft
encode per row; that needs one object to hold blocks written under different profiles,
and merged indexes, and is not sized.
