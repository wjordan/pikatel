use log_object::{access::*, key_hash::*, scan::*};
use super::platform::{MmapBytes, BlockDecoder};
use super::text_search::{bloom_has, bloom_may_contain, contains_word_bytes, routing_may_contain_file, xxh64};

use super::catalog::{ObjMeta};
use super::json::{parse_json_str};
use super::object::{TslogObject};
use log_object::lines::{LineTest, RowSet};
use super::columns::{decode_any_column, decode_timestamps, match_column_term, };
use super::projection::{first_field_value};
use super::term_index;
use std::sync::atomic::{AtomicUsize};
use std::sync::OnceLock;
use std::collections::HashMap;
use std::time::{Instant};
use std::sync::atomic::Ordering::Relaxed;

// ---- Query Implementations (Q1..Q7 + full-decode) ---------------------------

// Q1 / Q1b: Count events where `col_name == target` (e.g. `actor = "Cyan4973"` or `"dependabot-preview[bot]"`)

// One worker per thread; see SharedObjects for what they share. Workers claim blocks from
// per-object cursors, so a block runs exactly once.
pub(super) fn run_block_workers<T: Send>(
    objs: &[ObjMeta],
    worker: impl Fn(&[AtomicUsize]) -> Result<T, String> + Sync,
) -> Result<Vec<T>, String> {
    let cursors: Vec<AtomicUsize> = objs.iter().map(|_| AtomicUsize::new(0)).collect();
    let n = QUERY_THREADS.load(Relaxed);
    if n <= 1 {
        return Ok(vec![worker(&cursors)?]);
    }
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..n).map(|_| s.spawn(|| worker(&cursors))).collect();
        let mut out = Vec::with_capacity(n);
        for h in handles {
            out.push(h.join().map_err(|_| "query worker panicked".to_string())??);
        }
        Ok(out)
    })
}

// Each object is mapped, opened and prepared once per query. Workers borrow the result and take
// The mapping
// dies with the query, and advice on it reaches no other query or the postings sidecar's mapping.
#[derive(Default)]
pub(super) struct ObjectMaps {
    data: OnceLock<MmapBytes>,
}

pub(super) struct SharedObjects<'m, P> {
    pub(super) maps: &'m [ObjectMaps],
    pub(super) opened: Vec<OnceLock<Result<(TslogObject<'m>, P), String>>>,
    pub(super) exact: bool,
}

pub(super) fn map_slots(objs: &[ObjMeta]) -> Vec<ObjectMaps> {
    objs.iter().map(|_| ObjectMaps::default()).collect()
}

impl<'m, P: Send + Sync> SharedObjects<'m, P> {
    pub(super) fn new(maps: &'m [ObjectMaps]) -> Self {
        Self { maps, opened: maps.iter().map(|_| OnceLock::new()).collect(), exact: false }
    }

    // Opens with open_exact: for queries that prefetch everything they read.
    pub(super) fn exact(maps: &'m [ObjectMaps]) -> Self {
        Self { exact: true, ..Self::new(maps) }
    }

    // The first caller for `oi` does the work; concurrent callers wait rather than repeat it.
    pub(super) fn get(
        &self,
        oi: usize,
        meta: &ObjMeta,
        zdec: &mut BlockDecoder,
        prepare: impl FnOnce(&mut TslogObject<'m>, &mut BlockDecoder) -> Result<P, String>,
    ) -> Result<&(TslogObject<'m>, P), String> {
        self.opened[oi]
            .get_or_init(|| {
                let map = MmapBytes::open(&meta.path)?;
                let data: &'m [u8] = self.maps[oi].data.get_or_init(|| map);
                let mut obj =
                    if self.exact { open_exact(data, zdec)? } else { TslogObject::open(data, zdec)? };
                // Lines in a zform file ask for the ranges they read.
                if obj.lines.is_some() {
                    advise_range(data, 0, data.len(), MADV_RANDOM);
                }
                let prepared = prepare(&mut obj, zdec)?;
                Ok((obj, prepared))
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

pub(super) fn sum_pairs(rs: Vec<(u64, u64)>) -> (u64, u64) {
    rs.into_iter().fold((0, 0), |a, x| (a.0 + x.0, a.1 + x.1))
}

// Term equality reuses dictionary predicates before materializing selected rows.
pub(super) fn run_q1_term(objs: &[ObjMeta], col_name: &str, target: &[u8]) -> Result<u64, String> {
    let maps = map_slots(objs);
    let shared = SharedObjects::new(&maps);
    let counts =
        run_block_workers(objs, |cursors| run_q1_worker(objs, &shared, col_name, target, cursors))?;
    Ok(counts.into_iter().sum())
}

pub(super) fn run_q1_worker(
    objs: &[ObjMeta],
    shared: &SharedObjects<'_, ()>,
    col_name: &str,
    target: &[u8],
    cursors: &[AtomicUsize],
) -> Result<u64, String> {
    let mut zdec = BlockDecoder::new();
    let mut total_matches = 0u64;
    let mut scratch = Vec::new();
    let col_bytes = col_name.as_bytes();
    let target_hash = xxh64(target);

    for (oi, meta) in objs.iter().enumerate() {
        if !bloom_has(&meta.bloom, col_bytes, target)
            && !routing_may_contain_file(&meta.path, &meta.routing, col_bytes, target)?
        {
            continue;
        }
        let (obj, ()) = shared.get(oi, meta, &mut zdec, |obj, _| {
            // Faulting scattered columns one by one reads about 9x the bytes through mmap readahead.
            if obj.region_map.is_none() {
                for b in 0..obj.entries.len() {
                    if let Some(bd) = &obj.bloom_dir {
                        match bd.get_blooms(obj.data, b, col_name) {
                            Some((tok, _)) if bloom_may_contain(tok, target_hash) => {}
                            _ => continue,
                        }
                    }
                    if let Some(cr) = obj.entries[b].col_ranges.get(col_name) {
                        advise_range(obj.data, cr.off, cr.len, MADV_WILLNEED);
                    }
                }
            }
            Ok(())
        })?;
        loop {
            let b = cursors[oi].fetch_add(1, Relaxed);
            if b >= obj.entries.len() {
                break;
            }
            if let Some(bd) = &obj.bloom_dir {
                if let Some((tok, _)) = bd.get_blooms(obj.data, b, col_name) {
                    if !bloom_may_contain(tok, target_hash) {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            let Some(cr) = obj.entries[b].col_ranges.get(col_name).copied() else {
                continue;
            };
            let rows = obj.entries[b].count;
            let matches = match obj.line_term_rows(b, cr, target) {
                Some(rows) => rows?,
                None => match_column_term(obj.column(b, cr, &mut scratch)?, rows, target, &mut zdec)?,
            };
            total_matches += matches.len() as u64;
        }
    }
    Ok(total_matches)
}

// Q2: 24-hour volume histogram across all events
pub(super) fn run_q2_volume(objs: &[ObjMeta]) -> Result<(u64, [u64; 24]), String> {
    let mut zdec = BlockDecoder::new();
    let mut total = 0u64;
    let mut buckets = [0u64; 24];
    let mut scratch = Vec::new();

    if objs.is_empty() {
        return Ok((0, buckets));
    }
    let min_ms = objs.iter().map(|o| o.min_t).min().unwrap_or(0);
    let day_start_ms = min_ms.div_euclid(86_400_000) * 86_400_000;
    let hour = |t: i64| ((t - day_start_ms) / 3_600_000).clamp(0, 23) as usize;

    for meta in objs {
        let data = MmapBytes::open(&meta.path)?;
        // Only the index and hour-straddling blocks' timestamps are read, not columns.
        let obj = open_exact(&data, &mut zdec)?;
        if obj.region_map.is_none() {
            for e in obj.entries.iter().filter(|e| hour(e.min_t) != hour(e.max_t)) {
                advise_range(obj.data, e.ts_range.0, e.ts_range.1, MADV_WILLNEED);
            }
        }
        for e in &obj.entries {
            total += e.count as u64;
            let h0 = hour(e.min_t);
            if h0 == hour(e.max_t) {
                buckets[h0] += e.count as u64;
            } else {
                let (ts_off, ts_len) = e.ts_range;
                let raw = obj.read_range(ts_off, ts_len, &mut scratch);
                let ts = decode_timestamps(raw, e.count, &mut zdec)?;
                for t in ts {
                    buckets[hour(t)] += 1;
                }
            }
        }
    }
    Ok((total, buckets))
}

// Q1-hourly-bytes: Hourly event count and reconstructed `_msg` byte total
pub(super) fn run_q1_hourly_bytes(objs: &[ObjMeta]) -> Result<Vec<(usize, u64, u64)>, String> {
    let mut zdec = BlockDecoder::new();
    let mut scratch = Vec::new();
    let mut ts_scratch = Vec::new();
    let min_ms = objs.iter().map(|o| o.min_t).min().unwrap_or(0);
    let day_start_ms = min_ms.div_euclid(86_400_000) * 86_400_000;
    let mut hours = vec![(0u64, 0u64); 24];

    for meta in objs {
        let t0 = Instant::now();
        let data = MmapBytes::open(&meta.path)?;
        let obj = TslogObject::open(&data, &mut zdec)?;
        let _t_open = t0.elapsed().as_micros();
        let _t1 = Instant::now();

        for b in 0..obj.entries.len() {
            let count = obj.entries[b].count;
            let h0 = ((obj.entries[b].min_t - day_start_ms) / 3_600_000).clamp(0, 23) as usize;
            let h1 = ((obj.entries[b].max_t - day_start_ms) / 3_600_000).clamp(0, 23) as usize;
            let ts_vec = if h0 != h1 {
                let (ts_off, ts_len) = obj.entries[b].ts_range;
                let ts_raw = if let Some(rm) = &obj.region_map {
                    rm.read(obj.data, ts_off, ts_len, &mut ts_scratch)
                } else {
                    &obj.data[ts_off..ts_off + ts_len]
                };
                Some(decode_timestamps(
                    ts_raw,
                    count,

                    &mut zdec,
                )?)
            } else {
                None
            };

            let mut add = |r: usize, message: &[u8]| {
                let h = ts_vec.as_ref().map_or(h0, |ts| {
                    ((ts[r] - day_start_ms) / 3_600_000).clamp(0, 23) as usize
                });
                hours[h].0 += 1;
                hours[h].1 += message.len() as u64;
            };
            if let Some(lines) = &obj.lines {
                lines.each(&lines.rows(b, None), |row, message| add((row - lines.starts[b]) as usize, message))?;
            } else {
                let cr = obj.entries[b].col_ranges["_msg"];
                let raw = obj.column(b, cr, &mut scratch)?;
                for (r, message) in decode_any_column(raw, count, &mut zdec)?.iter().enumerate() {
                    add(r, message);
                }
            }
        }
    }

    let mut res = Vec::new();
    for (h, &(c, b)) in hours.iter().enumerate() {
        if c > 0 {
            res.push((h, c, b));
        }
    }
    Ok(res)
}

// SipHash was a third of q3: keys here are query results, not attacker-chosen table probes.
pub(super) type KeyCounts = HashMap<Vec<u8>, u64, std::hash::BuildHasherDefault<KeyHasher>>;

// Bumps without cloning the key on a hit: most rows repeat a key in these aggregates.
#[inline]
pub(super) fn bump_count(counts: &mut KeyCounts, key: &[u8], n: u64) {
    if let Some(c) = counts.get_mut(key) {
        *c += n;
    } else {
        counts.insert(key.to_vec(), n);
    }
}

pub(super) fn merge_worker_counts(rs: Vec<(u64, KeyCounts)>) -> (u64, KeyCounts) {
    let mut total = 0u64;
    let mut merged = KeyCounts::default();
    for (n, mut counts) in rs {
        total += n;
        if counts.len() > merged.len() {
            std::mem::swap(&mut counts, &mut merged);
        }
        for (k, v) in counts {
            bump_count(&mut merged, &k, v);
        }
    }
    (total, merged)
}

// Exact top n by (count desc, key asc). Cuts on count alone first: the long tail is mostly tied
// counts, and ordering those by key is where a full sort spends its time.
pub(super) fn top_counts(counts: KeyCounts, n: usize) -> Vec<(Vec<u8>, u64)> {
    let mut all: Vec<(Vec<u8>, u64)> = counts.into_iter().collect();
    if all.len() > n {
        let floor = all.select_nth_unstable_by_key(n - 1, |e| std::cmp::Reverse(e.1)).1.1;
        all.retain(|e| e.1 >= floor);
    }
    all.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    all.truncate(n);
    all
}

// Q3: Top 100 repos on `type="WatchEvent"`
pub(super) fn run_q3_watch_repos(objs: &[ObjMeta]) -> Result<(u64, usize, Vec<(String, u64)>), String> {
    let maps = map_slots(objs);
    let shared = SharedObjects::exact(&maps);
    // One object's Watch blocks don't repay parallel workers: on the day, wall stayed flat from 1 to
    // 8 threads.
    let rs = if objs.len() == 1 {
        vec![run_q3_worker(objs, &shared, &[AtomicUsize::new(0)])?]
    } else {
        run_block_workers(objs, |cursors| run_q3_worker(objs, &shared, cursors))?
    };
    let (matched, counts) = merge_worker_counts(rs);
    let top = top_counts(counts, 100)
        .into_iter()
        .map(|(k, v)| (String::from_utf8_lossy(&k).into_owned(), v))
        .collect();
    Ok((matched, objs.len(), top))
}

pub(super) fn run_q3_worker(
    objs: &[ObjMeta],
    shared: &SharedObjects<'_, ()>,
    cursors: &[AtomicUsize],
) -> Result<(u64, KeyCounts), String> {
    let mut zdec = BlockDecoder::new();
    let mut counts = KeyCounts::default();
    let mut matched = 0u64;
    let mut scratch = Vec::new();

    for (oi, meta) in objs.iter().enumerate() {
        let (obj, ()) = shared.get(oi, meta, &mut zdec, |obj, _| {
            if obj.region_map.is_none() {
                for e in obj.entries.iter().filter(|e| e.type_label == "WatchEvent") {
                    if let Some(cr) = e.col_ranges.get("repo") {
                        advise_range(obj.data, cr.off, cr.len, MADV_WILLNEED);
                    }
                }
            }
            Ok(())
        })?;
        loop {
            let b = cursors[oi].fetch_add(1, Relaxed);
            if b >= obj.entries.len() {
                break;
            }
            if obj.entries[b].type_label != "WatchEvent" {
                continue;
            }
            let rows = obj.entries[b].count;
            matched += rows as u64;
            let Some(cr) = obj.entries[b].col_ranges.get("repo").copied() else {
                continue;
            };
            let count = |v: &[u8]| {
                if !v.is_empty() {
                    bump_count(&mut counts, v, 1);
                }
            };
            if let Some(counted) = obj.line_values(b, cr, count) {
                counted?;
                continue;
            }
            let raw = obj.column(b, cr, &mut scratch)?;
            super::columns::visit_column_rows(raw, rows, None, &mut zdec, |_, v| {
                if !v.is_empty() { bump_count(&mut counts, v, 1); }
            })?;
        }
    }
    Ok((matched, counts))
}

// Q4 (word scan) & Q5 (substr scan) for `"clickhouse"` in `_msg`
// Selective mode uses compressed predicates; full mode reconstructs every message.
pub(super) fn run_q4_q5_scan(
    objs: &[ObjMeta],
    needle: &[u8],
    word_mode: bool,
    selective: bool,
) -> Result<(u64, u64), String> {
    let maps = map_slots(objs);
    let shared = if selective { SharedObjects::exact(&maps) } else { SharedObjects::new(&maps) };
    let rs = run_block_workers(objs, |cursors| {
        run_q4_q5_worker(objs, &shared, needle, word_mode, selective, cursors)
    })?;
    Ok(sum_pairs(rs))
}

// Each worker claims disjoint blocks from the shared cursors.
pub(super) fn run_q4_q5_worker(
    objs: &[ObjMeta],
    shared: &SharedObjects<'_, ()>,
    needle: &[u8],
    word_mode: bool,
    selective: bool,
    cursors: &[AtomicUsize],
) -> Result<(u64, u64), String> {
    let mut zdec = BlockDecoder::new();
    let mut total_matches = 0u64;
    let mut blocks_decoded = 0u64;
    let mut scratch = Vec::new();

    for (oi, meta) in objs.iter().enumerate() {
        let (obj, _) = shared.get(oi, meta, &mut zdec, |obj, _| {
            if obj.lines.is_none() { advise_range(obj.data, 0, obj.data.len(), MADV_NORMAL); }
            Ok(())
        })?;
        // Lines in a zform file are tested a zform block at a time, which its filter may skip.
        if let Some(lines) = &obj.lines {
            loop {
                let zb = cursors[oi].fetch_add(1, Relaxed);
                if zb >= lines.zblocks() {
                    break;
                }
                blocks_decoded += 1;
                if selective {
                    total_matches += lines.passing(zb, &LineTest::Needle(needle, word_mode))?.len();
                } else {
                    lines.each(&lines.zrows(zb), |_, message| {
                        total_matches += u64::from(if word_mode { contains_word_bytes(message, needle) } else { super::text_search::contains_subslice(message, needle) });
                    })?;
                }
            }
            continue;
        }

        loop {
            let b = cursors[oi].fetch_add(1, Relaxed);
            if b >= obj.entries.len() {
                break;
            }
            if selective && !block_may_match(obj, b, needle, word_mode, false) {
                continue;
            }

            blocks_decoded += 1;
            if selective {
                total_matches += block_needle_rows(obj, b, needle, word_mode, false, &mut zdec, &mut scratch)?.len() as u64;
            } else {
                let entry = &obj.entries[b];
                let raw = obj.column(b, entry.col_ranges["_msg"], &mut scratch)?;
                super::columns::visit_column_rows(raw, entry.count, None, &mut zdec, |_, message| {
                    total_matches += u64::from(if word_mode { contains_word_bytes(message, needle) } else { super::text_search::contains_subslice(message, needle) });
                })?;
            }
        }
    }
    Ok((total_matches, blocks_decoded))
}

// f(i) for i in 0..n on the query threads, results in order.
pub(super) fn par_map<T: Send>(n: usize, f: impl Fn(usize, &mut BlockDecoder) -> Result<T, String> + Sync) -> Result<Vec<T>, String> {
    let next = AtomicUsize::new(0);
    let parts = std::thread::scope(|s| {
        let hs: Vec<_> = (0..QUERY_THREADS.load(Relaxed).min(n))
            .map(|_| {
                s.spawn(|| {
                    let (mut zdec, mut out) = (BlockDecoder::new(), Vec::new());
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= n {
                            return Ok::<_, String>(out);
                        }
                        out.push((i, f(i, &mut zdec)?));
                    }
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().map_err(|_| "query worker panicked".to_string())?).collect::<Result<Vec<_>, String>>()
    })?;
    let mut all: Vec<(usize, T)> = parts.into_iter().flatten().collect();
    all.sort_unstable_by_key(|p| p.0);
    Ok(all.into_iter().map(|p| p.1).collect())
}

// (ts, object, block, row, the row if already rebuilt)
pub(super) type Found = (i64, usize, usize, usize, Option<Vec<u8>>);

// Per object: the candidate blocks, from a term index with exact counts or else the needle
// prefilter, which then also scans them.
pub(super) struct NewestPrep {
    pub(super) cands: Vec<term_index::BlockHits>,
}

// Read-ahead for the ranges a stage is about to fault in one page at a time under open_exact: the
// block's timestamps and, for a block to decode, every column.
pub(super) fn prefetch_block(obj: &TslogObject<'_>, b: usize, columns: bool) {
    if obj.region_map.is_some() {
        return;
    }
    let e = &obj.entries[b];
    advise_range(obj.data, e.ts_range.0, e.ts_range.1, MADV_WILLNEED);
    if columns {
        for c in e.col_ranges.values() {
            advise_range(obj.data, c.off, c.len, MADV_WILLNEED);
        }
    }
}

// The `limit` newest rows holding `needle` when the index gives every candidate block's count.
// One wave decodes the timestamps of every block that can hold one: those whose `max_t` reaches the
// oldest `min_t` among the newest blocks that together hold `limit`. Listed rows are hits as they
// stand; for the rest, each block's density estimates how far back the hits reach, so only rows
// newer than a shared cutoff are rebuilt and tested, lowering it until `limit` are found.
pub(super) fn newest_by_counts(
    opened: &[(&TslogObject<'_>, &NewestPrep)],
    cands: &[(i64, usize, usize)],
    limit: usize,
    needle: &[u8],
) -> Result<(Vec<Found>, usize), String> {
    let hit_of = |c: &(i64, usize, usize)| &opened[c.1].1.cands[c.2];
    let entry_of = |c: &(i64, usize, usize)| &opened[c.1].0.entries[hit_of(c).block];
    let (mut acc, mut floor) = (0u64, i64::MAX);
    for c in cands {
        if acc >= limit as u64 {
            break;
        }
        acc += hit_of(c).count.unwrap_or(0) as u64;
        floor = floor.min(entry_of(c).min_t);
    }
    if acc < limit as u64 {
        floor = i64::MIN;
    }
    let set = &cands[..cands.partition_point(|c| c.0 >= floor)];
    for c in set {
        prefetch_block(opened[c.1].0, hit_of(c).block, false);
    }
    let ts = par_map(set.len(), |i, zdec| {
        let e = entry_of(&set[i]);
        decode_timestamps(opened[set[i].1].0.read_range(e.ts_range.0, e.ts_range.1, &mut Vec::new()), e.count, zdec)
    })?;
    // Listed rows are found as they stand; other rows weigh in at their block's hit density.
    let mut found: Vec<Found> = Vec::new();
    let mut weighted: Vec<(i64, f64)> = Vec::new();
    for (c, ts) in set.iter().zip(&ts) {
        let h = hit_of(c);
        match &h.rows {
            Some(rows) => found.extend(rows.iter().map(|&r| (ts[r as usize], c.1, h.block, r as usize, None))),
            None => {
                let w = h.count.unwrap_or(0) as f64 / ts.len().max(1) as f64;
                weighted.extend(ts.iter().map(|&t| (t, w)));
            }
        }
    }
    weighted.extend(found.iter().map(|f| (f.0, 1.0)));
    weighted.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let (mut hi, mut target, mut opened_blocks) = (i64::MAX, (limit + limit / 2 + 8) as f64, 0);
    let mut left: Vec<u32> = set.iter().map(|c| hit_of(c).count.unwrap_or(0)).collect();
    loop {
        let mut sum = 0.0;
        let at = weighted.iter().position(|p| { sum += p.1; sum >= target });
        let lo = at.map_or(i64::MIN, |i| weighted[i].0);
        let work: Vec<(usize, Vec<usize>)> = set
            .iter()
            .enumerate()
            .filter(|(i, c)| hit_of(c).rows.is_none() && left[*i] > 0)
            .map(|(i, _)| (i, (0..ts[i].len()).filter(|&r| ts[i][r] >= lo && ts[i][r] < hi).collect::<Vec<_>>()))
            .filter(|w| !w.1.is_empty())
            .collect();
        for (i, _) in &work {
            prefetch_block(opened[set[*i].1].0, hit_of(&set[*i]).block, true);
        }
        let hits = par_map(work.len(), |j, zdec| {
            let (i, sel) = &work[j];
            let ((obj, _), h) = (opened[set[*i].1], hit_of(&set[*i]));
            match h.count {
                Some(count) if count <= term_index::OFFSETS_K => {
                    let rows = block_needle_rows(obj, h.block, needle, true, false, zdec, &mut Vec::new())?;
                    Ok((true, rows.into_iter().filter(|&r| ts[*i][r] < hi).map(|r| (r, None)).collect::<Vec<_>>()))
                }
                _ => Ok((false, block_msg_rows(obj, h.block, sel, Some((needle, left[*i] as usize)), zdec)?.into_iter().map(|(r, m)| (r, Some(m))).collect())),
            }
        })?;
        opened_blocks += work.len();
        for ((i, _), (all, rows)) in work.iter().zip(hits) {
            left[*i] = if all { 0 } else { left[*i] - rows.len() as u32 };
            let (c, ts) = (&set[*i], &ts[*i]);
            found.extend(rows.into_iter().map(|(r, m)| (ts[r], c.1, hit_of(c).block, r, m)));
        }
        // Every row at or after `lo` is now known, so the newest `limit` of them are final.
        if found.iter().filter(|f| f.0 >= lo).count() >= limit || lo == i64::MIN {
            found.sort_unstable_by(|a, b| (b.0, b.1, b.2, b.3).cmp(&(a.0, a.1, a.2, a.3)));
            found.truncate(limit);
            return Ok((found, opened_blocks));
        }
        (hi, target) = (lo, target * 2.0);
    }
}

/// The `limit` newest rows holding the word `needle` (ties: higher object, block, row first),
/// rebuilt in full, newest first. With hit counts for every candidate block see `newest_by_counts`;
/// otherwise candidate blocks are scanned newest `max_t` first in parallel waves until every
/// unscanned one is older than the `limit`th row found. `brute` rebuilds every row of every block.
/// Returns the rows, blocks scanned and candidate blocks.
pub(super) fn run_q4n_newest(objs: &[ObjMeta], needle: &[u8], limit: usize, brute: bool) -> Result<(Vec<Vec<u8>>, usize, usize), String> {
    newest_rows(objs, needle, limit, brute, true)
}

// Listed rows are re-tested once rebuilt: a needle absent from an object can share a term's
// fingerprint, and then the query reruns without the index.
pub(super) fn newest_rows(objs: &[ObjMeta], needle: &[u8], limit: usize, brute: bool, use_index: bool) -> Result<(Vec<Vec<u8>>, usize, usize), String> {
    if limit == 0 {
        return Ok((Vec::new(), 0, 0));
    }
    let maps = map_slots(objs);
    let shared = SharedObjects::exact(&maps);
    let opened = par_map(objs.len(), |oi, zdec| {
        shared.get(oi, &objs[oi], zdec, |obj, _zdec| {
            let all = |obj: &TslogObject<'_>| (0..obj.entries.len()).map(|block| term_index::BlockHits { block, count: None, rows: None }).collect();
            if brute {
                return Ok(NewestPrep { cands: all(obj) });
            }
            let indexed = if use_index { term_index::word_blocks(&objs[oi].path, needle)? } else { None };
            for h in indexed.iter().flatten() {
                let n = obj.entries.get(h.block).ok_or("term index names a block past the object's")?.count;
                if h.count.is_some_and(|c| c as usize > n) || h.rows.iter().flatten().any(|&r| r as usize >= n) {
                    return Err("term index lists rows past its block's".into());
                }
            }
            match indexed {
                // Without row offsets, a word whose newest `limit` hits all sit in blocks of few hits
                // is leaf-scanned: the prefilter costs about what rebuilding ~1k rows does.
                Some(c) if c.iter().all(|h| h.count.is_some()) => {
                    Ok(NewestPrep { cands: c })
                }
                indexed => {
                    let cands = match indexed {
                        Some(c) => c.into_iter().map(|h| term_index::BlockHits { rows: None, ..h }).collect(),
                        None => all(obj).into_iter().filter(|h| block_may_match(obj, h.block, needle, true, false)).collect(),
                    };
                    Ok(NewestPrep { cands })
                }
            }
        })
    })?;
    // (max_t, object, candidate index), newest first.
    let mut cands: Vec<(i64, usize, usize)> = opened
        .iter()
        .enumerate()
        .flat_map(|(oi, (obj, p))| p.cands.iter().enumerate().map(move |(ci, h)| (obj.entries[h.block].max_t, oi, ci)))
        .collect();
    let block_of = |c: &(i64, usize, usize)| opened[c.1].1.cands[c.2].block;
    cands.sort_unstable_by(|a, b| (b.0, b.1, block_of(b)).cmp(&(a.0, a.1, block_of(a))));
    let hits_of = |c: &(i64, usize, usize)| &opened[c.1].1.cands[c.2];

    let threads = QUERY_THREADS.load(Relaxed).max(1);
    let mut found: Vec<Found> = Vec::new();
    let mut next = 0;
    let counted = !brute && cands.iter().all(|c| hits_of(c).count.is_some());
    if counted {
        let refs: Vec<(&TslogObject<'_>, &NewestPrep)> = opened.iter().map(|(o, p)| (o, p)).collect();
        (found, next) = newest_by_counts(&refs, &cands, limit, needle)?;
    }
    while !counted && next < cands.len() {
        let end = if brute {
            cands.len()
        } else if found.len() >= limit {
            let kth = found[limit - 1].0;
            next + cands[next..].partition_point(|c| c.0 >= kth)
        } else {
            let (mut end, mut got, need) = (next, 0u64, (limit - found.len()) as u64);
            while end < cands.len() && got < need && (end - next < threads || cands[next..end].iter().all(|c| hits_of(c).count.is_some())) {
                got += hits_of(&cands[end]).count.unwrap_or(0) as u64;
                end += 1;
            }
            end
        };
        if end == next {
            break;
        }
        for c in &cands[next..end] {
            prefetch_block(&opened[c.1].0, block_of(c), hits_of(c).rows.is_none());
        }
        let wave = par_map(end - next, |i, zdec| {
            let c = &cands[next + i];
            let (obj, _) = opened[c.1];
            let (h, mut scratch) = (hits_of(c), Vec::new());
            let e = &obj.entries[h.block];
            let ts = decode_timestamps(obj.read_range(e.ts_range.0, e.ts_range.1, &mut scratch), e.count, zdec)?;
            let rows: Vec<(usize, Option<Vec<u8>>)> = match &h.rows {
                Some(rows) => rows.iter().map(|&r| (r as usize, None)).collect(),
                // A counted object beside unindexed ones: its blocks are walked in full.
                None => {
                    let rows = block_needle_rows(obj, h.block, needle, true, false, zdec, &mut scratch)?;
                    rows.into_iter().map(|r| (r, None)).collect()
                }
            };
            Ok(rows.into_iter().map(|(r, m)| (ts[r], c.1, h.block, r, m)).collect::<Vec<_>>())
        })?;
        found.extend(wave.into_iter().flatten());
        found.sort_unstable_by(|a, b| (b.0, b.1, b.2, b.3).cmp(&(a.0, a.1, a.2, a.3)));
        found.truncate(limit);
        next = end;
    }

    let mut groups: std::collections::BTreeMap<(usize, usize), Vec<usize>> = Default::default();
    for &(_, oi, b, r, ref m) in &found {
        if m.is_none() {
            groups.entry((oi, b)).or_default().push(r);
        }
    }
    let groups: Vec<_> = groups.into_iter().map(|(k, mut rows)| (k, { rows.sort_unstable(); rows })).collect();
    for ((oi, b), _) in &groups {
        prefetch_block(&opened[*oi].0, *b, true);
    }
    let rebuilt = par_map(groups.len(), |i, zdec| {
        let ((oi, b), rows) = &groups[i];
        let obj = &opened[*oi].0;
        Ok(block_msg_rows(obj, *b, rows, None, zdec)?.into_iter().map(|p| p.1).collect::<Vec<_>>())
    })?;
    let mut by_row: HashMap<(usize, usize, usize), Vec<u8>> = HashMap::new();
    for (((oi, b), rows), msgs) in groups.iter().zip(rebuilt) {
        by_row.extend(rows.iter().zip(msgs).map(|(&r, m)| ((*oi, *b, r), m)));
    }
    let out: Vec<Vec<u8>> = found.into_iter().map(|(_, oi, b, r, m)| m.or_else(|| by_row.remove(&(oi, b, r))).ok_or("row not rebuilt")).collect::<Result<_, _>>()?;
    if use_index && !out.iter().all(|m| contains_word_bytes(m, needle)) {
        return newest_rows(objs, needle, limit, brute, false);
    }
    Ok((out, next, cands.len()))
}

// Q6: Fetch events and total `_msg` bytes where `repo == "flutter/flutter"`
pub(super) fn run_q6_repo_fetch(objs: &[ObjMeta], target_repo: &[u8]) -> Result<(u64, u64), String> {
    let maps = map_slots(objs);
    let shared = SharedObjects::new(&maps);
    let rs = run_block_workers(objs, |cursors| run_q6_worker(objs, &shared, target_repo, cursors))?;
    let (mut events, mut bytes) = (0, 0);
    let mut line_rows: Vec<Vec<u64>> = vec![Vec::new(); objs.len()];
    for (e, b, rows) in rs {
        (events, bytes) = (events + e, bytes + b);
        for (oi, r) in rows {
            line_rows[oi].extend(r);
        }
    }
    // Lines in a zform file are read a zform block at a time, each once.
    let mut parts = Vec::new();
    for (oi, rows) in line_rows.iter_mut().enumerate().filter(|(_, r)| !r.is_empty()) {
        rows.sort_unstable();
        let (obj, ()) = shared.get(oi, &objs[oi], &mut BlockDecoder::new(), |_, _| Ok(()))?;
        let lines = obj.lines.as_ref().ok_or("rows of lines the object lacks")?;
        let wanted = RowSet::from_sorted(rows.iter().copied());
        parts.extend((0..lines.zblocks()).map(|zb| (lines, lines.zrows(zb).intersect(&wanted))).filter(|p| !p.1.is_empty()));
    }
    let read = par_map(parts.len(), |i, _| {
        let mut n = 0u64;
        parts[i].0.each(&parts[i].1, |_, rec| n += rec.len() as u64)?;
        Ok(n)
    })?;
    Ok((events, bytes + read.iter().sum::<u64>()))
}

pub(super) fn run_q6_worker(
    objs: &[ObjMeta],
    shared: &SharedObjects<'_, ()>,
    target_repo: &[u8],
    cursors: &[AtomicUsize],
) -> Result<(u64, u64, Vec<(usize, Vec<u64>)>), String> {
    let mut zdec = BlockDecoder::new();
    let mut total_events = 0u64;
    let mut total_bytes = 0u64;
    // By object that keeps its lines in a zform file, the matching rows, read by the caller.
    let mut line_rows: Vec<(usize, Vec<u64>)> = Vec::new();
    let mut scratch = Vec::new();
    let target_hash = xxh64(target_repo);

    for (oi, meta) in objs.iter().enumerate() {
        if !bloom_has(&meta.bloom, b"repo", target_repo)
            && !routing_may_contain_file(&meta.path, &meta.routing, b"repo", target_repo)?
        {
            continue;
        }
        let (obj, ()) = shared.get(oi, meta, &mut zdec, |obj, _| {
            if obj.region_map.is_none() {
                for b in 0..obj.entries.len() {
                    if let Some(bd) = &obj.bloom_dir {
                        match bd.get_blooms(obj.data, b, "repo") {
                            Some((tok, _)) if bloom_may_contain(tok, target_hash) => {}
                            _ => continue,
                        }
                    }
                    if let Some(cr) = obj.entries[b].col_ranges.get("repo") {
                        advise_range(obj.data, cr.off, cr.len, MADV_WILLNEED);
                    }
                }
            }
            Ok(())
        })?;

        loop {
            let b = cursors[oi].fetch_add(1, Relaxed);
            if b >= obj.entries.len() {
                break;
            }
            if let Some(bd) = &obj.bloom_dir {
                if let Some((tok, _)) = bd.get_blooms(obj.data, b, "repo") {
                    if !bloom_may_contain(tok, target_hash) {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            let Some(repo_cr) = obj.entries[b].col_ranges.get("repo").copied() else {
                continue;
            };
            let rows = obj.entries[b].count;
            let matched_rows = match obj.line_term_rows(b, repo_cr, target_repo) {
                Some(rows) => rows?,
                None => match_column_term(obj.column(b, repo_cr, &mut scratch)?, rows, target_repo, &mut zdec)?,
            };
            if matched_rows.is_empty() {
                continue;
            }
            total_events += matched_rows.len() as u64;
            if let Some(lines) = &obj.lines {
                if line_rows.last().is_none_or(|l| l.0 != oi) {
                    line_rows.push((oi, Vec::new()));
                }
                line_rows.last_mut().unwrap().1.extend(matched_rows.iter().map(|&r| lines.starts[b] + r as u64));
                continue;
            }

            let msg_cr = obj.entries[b].col_ranges.get("_msg").copied().unwrap();
            if obj.region_map.is_none() {
                advise_range(obj.data, msg_cr.off, msg_cr.len, MADV_WILLNEED);
            }
            for (_, message) in block_msg_rows(obj, b, &matched_rows, None, &mut zdec)? {
                total_bytes += message.len() as u64;
            }
        }
    }
    Ok((total_events, total_bytes, line_rows))
}

// 2020-06-17 16:43:00..16:53:00 and 17:21:30..17:22:30 UTC, half-open, in ms.
pub(super) const Q8_WINDOW: (i64, i64) = (1592412180000, 1592412780000);
pub(super) const Q8M_WINDOW: (i64, i64) = (1592414490000, 1592414550000);

#[derive(Default)]
pub(super) struct TimeRangeResult {
    pub(super) rows: u64,
    pub(super) bytes: u64,
    /// Blocks whose timestamps had to be decoded because they straddle the window.
    pub(super) ts_blocks: u64,
    /// Blocks wholly inside the window, counted from the index.
    pub(super) inside_blocks: u64,
    pub(super) total_blocks: u64,
}

// Q8: count rows and `_msg` bytes in [lo, hi). Skips blocks by min/max and decodes timestamps only for
// straddling blocks, so it costs what a real engine's time filter would.
pub(super) fn run_q8_time_range(
    objs: &[ObjMeta],
    lo: i64,
    hi: i64,
    with_msg: bool,
) -> Result<TimeRangeResult, String> {
    let maps = map_slots(objs);
    let shared = SharedObjects::new(&maps);
    let rs =
        run_block_workers(objs, |cursors| run_q8_worker(objs, &shared, lo, hi, with_msg, cursors))?;
    Ok(rs.into_iter().fold(TimeRangeResult::default(), |a, x| TimeRangeResult {
        rows: a.rows + x.rows,
        bytes: a.bytes + x.bytes,
        ts_blocks: a.ts_blocks + x.ts_blocks,
        inside_blocks: a.inside_blocks + x.inside_blocks,
        total_blocks: a.total_blocks + x.total_blocks,
    }))
}

pub(super) fn run_q8_worker(
    objs: &[ObjMeta],
    shared: &SharedObjects<'_, ()>,
    lo: i64,
    hi: i64,
    with_msg: bool,
    cursors: &[AtomicUsize],
) -> Result<TimeRangeResult, String> {
    let mut zdec = BlockDecoder::new();
    let mut out = TimeRangeResult::default();
    let mut scratch = Vec::new();

    for (oi, meta) in objs.iter().enumerate() {
        if meta.max_t < lo || meta.min_t >= hi {
            continue;
        }
        let (obj, ()) = shared.get(oi, meta, &mut zdec, |_, _| Ok(()))?;
        loop {
            let b = cursors[oi].fetch_add(1, Relaxed);
            if b >= obj.entries.len() {
                break;
            }
            out.total_blocks += 1;
            let (min_t, max_t, rows) = (obj.entries[b].min_t, obj.entries[b].max_t, obj.entries[b].count);
            if max_t < lo || min_t >= hi {
                continue;
            }
            // None: every row is in the window.
            let matched: Option<Vec<usize>> = if min_t >= lo && max_t < hi {
                out.inside_blocks += 1;
                None
            } else {
                out.ts_blocks += 1;
                let (ts_off, ts_len) = obj.entries[b].ts_range;
                let raw = obj.read_range(ts_off, ts_len, &mut scratch);
                let ts = decode_timestamps(raw, rows, &mut zdec)?;
                Some((0..rows).filter(|&r| ts[r] >= lo && ts[r] < hi).collect())
            };
            let n_matched = matched.as_ref().map_or(rows, |m| m.len());
            out.rows += n_matched as u64;
            if !with_msg || n_matched == 0 {
                continue;
            }
            if let Some(lines) = &obj.lines {
                lines.each(&lines.rows(b, matched.as_deref()), |_, message| out.bytes += message.len() as u64)?;
            } else {
                let selected = matched.unwrap_or_else(|| (0..rows).collect());
                for (_, message) in block_msg_rows(obj, b, &selected, None, &mut zdec)? {
                    out.bytes += message.len() as u64;
                }
            }
        }
    }
    Ok(out)
}

// Q7: JSON path projection `$.payload.pull_request.base.repo.language` on `type="PullRequestEvent"`
pub(super) fn run_q7_pr_languages(
    objs: &[ObjMeta],
    json_path: &str,
) -> Result<(u64, usize, Vec<(String, u64)>), String> {
    let maps = map_slots(objs);
    let shared = SharedObjects::exact(&maps);
    let rs = run_block_workers(objs, |cursors| run_q7_worker(objs, &shared, json_path, cursors))?;
    let (total_matched, counts) = merge_worker_counts(rs);

    let mut cleaned = KeyCounts::default();
    for (k, v) in counts {
        if v == 0 || k.is_empty() || k == b"null" {
            continue;
        }
        let s = unquote_json_scalar(&k);
        if !s.is_empty() {
            bump_count(&mut cleaned, s.as_bytes(), v);
        }
    }
    let top = top_counts(cleaned, 20)
        .into_iter()
        .map(|(k, v)| (String::from_utf8_lossy(&k).into_owned(), v))
        .collect();
    Ok((total_matched, objs.len(), top))
}

pub(super) fn run_q7_worker(
    objs: &[ObjMeta],
    shared: &SharedObjects<'_, ()>,
    json_path: &str,
    cursors: &[AtomicUsize],
) -> Result<(u64, KeyCounts), String> {
    let mut zdec = BlockDecoder::new();
    let mut counts = KeyCounts::default();
    let mut total_matched = 0u64;
    let mut scratch = Vec::new();

    for (oi, meta) in objs.iter().enumerate() {
        let (obj, ()) = shared.get(oi, meta, &mut zdec, |obj, _| {
            if obj.region_map.is_none() {
                for e in obj.entries.iter().filter(|e| e.type_label == "PullRequestEvent") {
                    if let Some(cr) = e.col_ranges.get("_msg") {
                        prefetch_msg_start(obj.data, cr);
                    }
                }
            }
            Ok(())
        })?;
        // Lines in a zform file give the path's values a zform block at a time.
        if let Some(lines) = &obj.lines {
            loop {
                let zb = cursors[oi].fetch_add(1, Relaxed);
                if zb >= lines.zblocks() {
                    break;
                }
                let mut rows = RowSet::default();
                for b in lines.blocks_of(zb).filter(|&b| obj.entries[b].type_label == "PullRequestEvent") {
                    rows.push_range(lines.starts[b], lines.starts[b + 1]);
                }
                let rows = rows.intersect(&lines.zrows(zb));
                total_matched += rows.len();
                lines.each_value(json_path, &rows, |v| bump_count(&mut counts, v.unwrap_or_default(), 1))?;
            }
            continue;
        }

        loop {
            let b = cursors[oi].fetch_add(1, Relaxed);
            if b >= obj.entries.len() {
                break;
            }
            if obj.entries[b].type_label != "PullRequestEvent" {
                continue;
            }
            let rows = obj.entries[b].count;
            total_matched += rows as u64;
            let cr = obj.entries[b].col_ranges.get("_msg").copied().unwrap();
            let raw = obj.column(b, cr, &mut scratch)?;

            let dense = decode_any_column(raw, rows, &mut zdec)?;
            for v in &dense {
                let val = first_field_value(v, json_path).unwrap_or_default();
                bump_count(&mut counts, &val, 1);
            }
        }
    }
    Ok((total_matched, counts))
}

pub(super) fn unquote_json_scalar(raw: &[u8]) -> String {
    if raw.len() >= 2 && raw[0] == b'"' && raw[raw.len() - 1] == b'"' {
        let inner = &raw[1..raw.len() - 1];
        if !inner.contains(&b'\\') {
            return String::from_utf8_lossy(inner).into_owned();
        }
        let mut pos = 0usize;
        if let Ok(s) = parse_json_str(raw, &mut pos) {
            return s;
        }
    }
    String::from_utf8_lossy(raw).into_owned()
}

// Full-decode: Reconstruct every `_msg` row across every block in the store
pub(super) fn run_full_decode(objs: &[ObjMeta]) -> Result<(u64, u64, u64, u64), String> {
    let mut zdec = BlockDecoder::new();
    // Order-dependent fold of row hashes, to compare stores row for row.
    let mut digest = 0u64;
    let mut fold = |row: &[u8]| digest = digest.rotate_left(7) ^ xxh64(row);
    let mut total_rows = 0u64;
    let mut total_bytes = 0u64;
    let mut total_blocks = 0u64;
    let mut scratch = Vec::new();

    for meta in objs {
        let t0 = Instant::now();
        let data = MmapBytes::open(&meta.path)?;
        let obj = TslogObject::open(&data, &mut zdec)?;
        let _t_open = t0.elapsed().as_micros();
        let _t1 = Instant::now();

        for b in 0..obj.entries.len() {
            total_blocks += 1;
            let rows = obj.entries[b].count;
            total_rows += rows as u64;

            let mut add = |message: &[u8]| {
                total_bytes += message.len() as u64;
                fold(message);
            };
            if let Some(lines) = &obj.lines {
                lines.each(&lines.rows(b, None), |_, message| add(message))?;
            } else {
                let cr = obj.entries[b].col_ranges["_msg"];
                let raw = obj.column(b, cr, &mut scratch)?;
                for message in &decode_any_column(raw, rows, &mut zdec)? {
                    add(message);
                }
            }
        }
    }
    Ok((total_rows, total_bytes, total_blocks, digest))
}
