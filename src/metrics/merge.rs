//! Streaming compaction: inputs are already sorted by series key, so a k-way merge visits
//! one series at a time. Decoded samples never outlive that series, chunk bytes stage in
//! scratch, and the index state is charged to the compaction budget.
use super::{index, MetricsCodec, Sample, TsmIndex, TsmSeriesEntry};
use crate::cache::CacheRef;
use crate::resources::StagingFile;
use crate::bloom::build_bloom;
use crate::storage::{MergeJob, ObjMeta, ObjectStore, StoreError};
use std::collections::HashSet;
use std::sync::Arc;

const WINDOW: u64 = 1 << 20;

pub(super) fn merge(codec: &MetricsCodec, bucket: &Arc<dyn ObjectStore>, job: &MergeJob, inputs: &[ObjMeta])
    -> Result<Option<(ObjMeta, Vec<String>)>, String> {
    let budget = job.resources.compaction().clone();
    let mut present = Vec::new();
    let mut indexes = Vec::new();
    let opened = codec.fetch.each(inputs, |om| match codec.open_index(bucket, &codec.cache, om) {
        Ok(idx) => Ok(Some(idx)),
        Err(StoreError::NotFound(_)) => Ok(None),
        Err(e) => Err(e.to_string()),
    })?;
    for (om, idx) in inputs.iter().zip(opened) {
        if let Some(idx) = idx { indexes.push(idx); present.push(om.clone()); }
    }
    if indexes.is_empty() { return Ok(None); }
    let (symbols, remaps) = merge_symbols(&indexes)?;
    let pool = job.resources.scratch().clone();
    let path = job.spool_dir.join(format!("metrics-merge-{}-{}.tsm", std::process::id(), job.id));
    let mut staging = StagingFile::create(&path, &pool).map_err(|e| format!("resource exhausted: metrics compaction staging: {e}"))?;
    let mut tokens = HashSet::new();
    let (series, chunk_len, index_len) = codec.pool.with_encoder(|encoder| {
        let mut builder = encoder.object_builder("", pool.clone(), job.spool_dir, budget.clone())?;
        builder.set_symbols(symbols)?;
        let mut cursors: Vec<Cursor> = indexes.iter().zip(&present).zip(remaps)
            .map(|((idx, om), remap)| Cursor::new(idx, om, remap)).collect();
        for cursor in &mut cursors { cursor.advance(builder.symbols())?; }
        // Every input starts at its first series: read those windows together.
        let spans = cursors.iter_mut().filter(|c| !c.done).map(|c| c.span().map(|(_, _, start, len)| (c.om.key.as_str(), start, len)))
            .collect::<Result<Vec<_>, _>>()?;
        let windows = codec.fetch.each(&spans, |&(key, start, len)| read(&codec.cache, bucket, key, start, len).map(|w| (start, w)))?;
        for (cursor, window) in cursors.iter_mut().filter(|c| !c.done).zip(windows) { cursor.window = Some(window); }
        let mut samples = Vec::new();
        let mut matched = Vec::new();
        loop {
            let mut best: Option<usize> = None;
            for (i, c) in cursors.iter().enumerate() {
                if !c.done && best.is_none_or(|b| c.key < cursors[b].key) { best = Some(i); }
            }
            let Some(best) = best else { break; };
            matched.clear();
            samples.clear();
            for i in 0..cursors.len() {
                if cursors[i].done || cursors[i].key != cursors[best].key { continue; }
                cursors[i].decode(&codec.cache, bucket, &mut samples)?;
                matched.push(i);
            }
            builder.push(&cursors[best].labels, &samples)?;
            for &i in &matched { cursors[i].advance(builder.symbols())?; }
        }
        let series = builder.series_len();
        if series == 0 { return Ok((0, 0, 0)); }
        let (chunk_len, index_len) = builder.finish(&mut staging, Some(&mut tokens))?;
        Ok((series, chunk_len, index_len))
    })?;
    if series == 0 { return Ok(None); }
    staging.seal().map_err(|e| format!("metrics compaction staging: {e}"))?;
    let min_t = present.iter().map(|o| o.min_t).min().unwrap_or(0);
    let max_t = present.iter().map(|o| o.max_t).max().unwrap_or(0);
    let key = job.keys.object_key(job.tenant, job.level, job.owner, min_t, max_t, job.id);
    bucket.put_file(&key, &path, job.resources.memory()).map_err(|e| e.to_string())?;
    let meta = ObjMeta {
        count_tail: 0,
        key,
        level: job.level.to_string(),
        min_t,
        max_t,
        size: chunk_len + index_len as u64 + super::METRICS_FOOTER_LEN as u64,
        idx_len: index_len as u64,
        bloom: build_bloom(&tokens, job.bloom_floor_bits),
        routing: Vec::new(),
        raw_size: present.iter().map(|o| o.raw_size).sum(),
    };
    Ok(Some((meta, present.into_iter().map(|o| o.key).collect())))
}

/// The sorted union of the inputs' symbol tables and each input's ordinal remap.
fn merge_symbols(indexes: &[CacheRef<TsmIndex>]) -> Result<(Vec<String>, Vec<Vec<u32>>), String> {
    struct Head<'a> { idx: &'a TsmIndex, rd: index::IndexReader<'a>, next: usize, current: Option<String> }
    let mut heads: Vec<Head> = indexes.iter().map(|idx| Head { idx, rd: idx.reader(), next: 0, current: None }).collect();
    let mut remaps: Vec<Vec<u32>> = indexes.iter().map(|idx| Vec::with_capacity(idx.symbols_len())).collect();
    let mut symbols: Vec<String> = Vec::new();
    for head in &mut heads { if head.idx.symbols_len() > 0 { head.current = Some(head.rd.symbol(0)?); head.next = 1; } }
    loop {
        let Some(best) = (0..heads.len()).filter(|&i| heads[i].current.is_some())
            .min_by(|&a, &b| heads[a].current.cmp(&heads[b].current)) else { break; };
        let symbol = heads[best].current.take().unwrap();
        if symbols.last() != Some(&symbol) { symbols.push(symbol); }
        let ord = (symbols.len() - 1) as u32;
        for (i, head) in heads.iter_mut().enumerate() {
            if i != best && head.current.as_deref() != Some(symbols.last().unwrap().as_str()) { continue; }
            head.current = None;
            remaps[i].push(ord);
            if head.next < head.idx.symbols_len() {
                // A fresh reader releases the blocks a finished stretch pinned.
                if head.next.is_multiple_of(index::SYMBOLS_PER_BLOCK) { head.rd = head.idx.reader(); }
                head.current = Some(head.rd.symbol(head.next as u32)?);
                head.next += 1;
            }
        }
    }
    Ok((symbols, remaps))
}

/// One input's position in the series order, with a window over its chunk region.
struct Cursor<'a> {
    idx: &'a TsmIndex,
    om: &'a ObjMeta,
    rd: index::IndexReader<'a>,
    remap: Vec<u32>,
    ord: usize,
    done: bool,
    labels: Vec<(u32, u32)>,
    key: Vec<u8>,
    window: Option<(u64, CacheRef<Vec<u8>>)>,
}

impl<'a> Cursor<'a> {
    fn new(idx: &'a TsmIndex, om: &'a ObjMeta, remap: Vec<u32>) -> Self {
        Self { idx, om, rd: idx.reader(), remap, ord: usize::MAX, done: false, labels: Vec::new(), key: Vec::new(), window: None }
    }

    /// Moves to the next series and rebuilds its serialized key in the output symbol space.
    fn advance(&mut self, symbols: &[std::borrow::Cow<'_, str>]) -> Result<(), String> {
        self.ord = self.ord.wrapping_add(1);
        if self.ord >= self.idx.series_len() { self.done = true; return Ok(()); }
        if self.ord.is_multiple_of(index::RECORDS_PER_BLOCK) { self.rd = self.idx.reader(); }
        self.labels.clear();
        for (name, value) in self.rd.label_ords(self.ord)? {
            let remap = |ord: u32| self.remap.get(ord as usize).copied().ok_or("metrics symbol ordinal out of bounds");
            self.labels.push((remap(name)?, remap(value)?));
        }
        self.key.clear();
        for &(name, value) in &self.labels {
            self.key.extend_from_slice(symbols[name as usize].as_bytes());
            self.key.push(b'=');
            self.key.extend_from_slice(symbols[value as usize].as_bytes());
            self.key.push(0);
        }
        Ok(())
    }

    /// The current chunk's range and the window to read it with. Series order follows chunk
    /// order, so aligned windows serve runs of chunks; a chunk crossing a window edge is read exactly.
    fn span(&mut self) -> Result<(TsmSeriesEntry, u64, u64, u64), String> {
        let entry = self.rd.entry(self.ord)?;
        let region = self.idx.chunk_region_len();
        let end = entry.off.checked_add(entry.len).filter(|&end| end <= region).ok_or("metrics chunk outside data region")?;
        let block = entry.off / WINDOW * WINDOW;
        let (start, len) = if end <= block + WINDOW { (block, (region - block).min(WINDOW)) } else { (entry.off, entry.len) };
        Ok((entry, end, start, len))
    }

    fn decode(&mut self, cache: &crate::cache::ObjectCache, bucket: &Arc<dyn ObjectStore>, out: &mut Vec<Sample>) -> Result<(), String> {
        let (entry, end, start, len) = self.span()?;
        let hit = self.window.as_ref().is_some_and(|(start, bytes)| entry.off >= *start && end <= start + bytes.len() as u64);
        if !hit { self.window = Some((start, read(cache, bucket, &self.om.key, start, len)?)); }
        let (start, bytes) = self.window.as_ref().unwrap();
        let chunk = &bytes[(entry.off - start) as usize..(end - start) as usize];
        out.extend(super::decode_object_series_chunk(chunk, self.ord, &mut self.rd)?);
        Ok(())
    }
}

fn read(cache: &crate::cache::ObjectCache, bucket: &Arc<dyn ObjectStore>, key: &str, start: u64, len: u64) -> Result<CacheRef<Vec<u8>>, String> {
    cache.get_range(key, start, len, |o, l| bucket.get_range(key, o, l).map_err(|e| e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::bloom::build_bloom;
    use crate::resources::ResourceLimits;
    use crate::storage::MemBucket;

    fn open(bucket: Arc<MemBucket>, limits: ResourceLimits) -> MetricsStore {
        // The window ladder merges unconditionally: these tests are about the merge, not whether it pays.
        let adaptive = crate::storage::AdaptiveCompactionConfig { fixed_windows: true, ..Default::default() };
        MetricsStore::new(bucket, EngineConfig { owner: "w".into(), compact_grace: 0, manifest_interval: 0, retire_delay: 0,
            adaptive, ..Default::default() }.with_resource_limits(limits), 1 << 20)
    }

    fn series(name: &str, instance: usize, t0: i64, step: i64, n: usize, value: impl Fn(usize) -> f64) -> SeriesData {
        SeriesData { labels: vec![("__name__".into(), name.into()), ("instance".into(), format!("i{instance}"))],
            samples: (0..n).map(|i| Sample { t: t0 + i as i64 * step, v: value(i) }).collect() }
    }

    /// Three objects with overlapping series, constants shared across series, a jittered clock
    /// shared by many series, out-of-order and duplicate timestamps, and a histogram family.
    fn fixture(store: &MetricsStore) -> Vec<ObjMeta> {
        let mut objects = Vec::new();
        for part in 0..3usize {
            let t0 = 1_000_000 + part as i64 * 600_000;
            let mut batch = Vec::new();
            for instance in 0..40 {
                batch.push(series("constant", instance, t0, 15_000, 40, |_| 1.0));
                batch.push(series("counter", instance, t0, 15_000, 40, |i| (i * (instance + 1)) as f64));
                let mut jittered = series("jittered", instance, t0, 15_000, 40, move |i| (i * (instance + 1)) as f64 * 0.5);
                for (i, s) in jittered.samples.iter_mut().enumerate() { s.t += (i % 3) as i64 * 7; }
                batch.push(jittered);
            }
            let mut messy = series("messy", part, t0 - 300_000 * part as i64, 1_000, 30, |i| i as f64);
            messy.samples.reverse();
            messy.samples.push(messy.samples[3]);
            batch.push(messy);
            for (bucket, le) in ["0.1", "1", "10", "+Inf"].iter().enumerate() {
                let mut s = series("latency_bucket", part % 2, t0, 15_000, 40, move |i| (i * 3 + bucket * 10) as f64);
                s.labels.push(("le".into(), (*le).into()));
                batch.push(s);
            }
            store.append("t", &batch);
            objects.push(store.flush("t").unwrap().unwrap());
        }
        objects
    }

    fn merged_bytes(store: &MetricsStore, bucket: &Arc<MemBucket>, inputs: &[ObjMeta]) -> (Vec<u8>, Vec<u8>) {
        let raws: Vec<Vec<u8>> = inputs.iter().map(|o| bucket.get(&o.key).unwrap()).collect();
        let slices: Vec<&[u8]> = raws.iter().map(Vec::as_slice).collect();
        let generic = store.codec.generic_merge(&slices).unwrap().unwrap();
        let resources = store.engine().resources().clone();
        let job = MergeJob { tenant: "t", keys: store.engine().keys(), owner: "w", level: "1d", id: 7,
            spool_dir: &std::env::temp_dir(), resources: &resources, bloom_floor_bits: 10,
            fetch: store.engine().config().fetch() };
        let dyn_bucket: Arc<dyn ObjectStore> = bucket.clone();
        let (meta, read) = store.codec.merge_streaming(&dyn_bucket, &job, inputs).unwrap().unwrap().unwrap();
        assert_eq!(read, inputs.iter().map(|o| o.key.clone()).collect::<Vec<_>>());
        let streamed = bucket.get(&meta.key).unwrap();
        assert_eq!(meta.size as usize, streamed.len());
        assert_eq!(meta.idx_len, store.codec.index_len(&streamed));
        assert_eq!(meta.bloom, build_bloom(&store.codec.summary_tokens(&streamed), 10));
        (generic, streamed)
    }

    #[test]
    fn streaming_merge_matches_whole_object_merge_byte_for_byte() {
        for scratch_memory in [32 << 20, 0] {
            let bucket = MemBucket::new();
            let store = open(bucket.clone(), ResourceLimits { scratch_memory_bytes: scratch_memory, ..Default::default() });
            let objects = fixture(&store);
            let (generic, streamed) = merged_bytes(&store, &bucket, &objects);
            assert_eq!(generic, streamed, "scratch memory {scratch_memory}");
            let decoded = decode_metrics(&streamed).unwrap();
            assert!(decoded.iter().any(|s| s.labels[0].1 == "messy" && s.samples.windows(2).all(|w| w[0].t < w[1].t)));
            let index = parse_metrics_index(&streamed[streamed.len() - METRICS_FOOTER_LEN - meta_len(&streamed)..streamed.len() - METRICS_FOOTER_LEN]).unwrap();
            assert!(!index.clocks().is_empty(), "jittered series should share a clock");
            let mut rd = index.reader();
            let mut shared = HashSet::new();
            for o in 0..index.series_len() {
                if rd.labels(o).unwrap()[0].1 == "constant" { shared.insert(rd.entry(o).unwrap().off); }
            }
            assert_eq!(shared.len(), 1, "constant series should share one chunk");
        }
    }

    fn meta_len(data: &[u8]) -> usize { decode_metrics_footer(data, data.len() as u64).unwrap().1 as usize }

    #[test]
    fn fresh_metrics_store_compacts_without_an_existing_spool_directory() {
        let dir = std::env::temp_dir().join(format!("metrics-fresh-spool-{}", std::process::id()));
        assert!(!dir.exists());
        let spool_dir = dir.join("spool");
        let bucket = MemBucket::new();
        let store = MetricsStore::new(bucket, EngineConfig {
            owner: "w".into(), compact_grace: 0, manifest_interval: 0, retire_delay: 0,
            spool_dir: spool_dir.clone(), ..Default::default()
        }.with_resource_limits(ResourceLimits { scratch_memory_bytes: 0, ..Default::default() }), 1 << 20);
        for part in 0..2 {
            store.append("t", &[series("counter", 0, 1_000_000 + part * 30_000, 15_000, 2, |i| i as f64)]);
            store.flush("t").unwrap().unwrap();
        }
        let expected = store.select("t", i64::MIN, i64::MAX, &[]).unwrap();
        assert!(!spool_dir.exists());
        store.maintain("t", i64::MAX / 2).unwrap();
        assert_eq!(store.engine().list_objects("t").unwrap().len(), 1);
        assert_eq!(store.select("t", i64::MIN, i64::MAX, &[]).unwrap(), expected);
        assert_eq!(std::fs::read_dir(&spool_dir).unwrap().count(), 0);
        assert_eq!(store.engine().resources().scratch().disk.used(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn compaction_streams_within_the_budget_and_refuses_beyond_it() {
        let bucket = MemBucket::new();
        let store = open(bucket.clone(), ResourceLimits { memory_bytes: 48 << 20, compaction_memory_bytes: 8 << 20,
            scratch_memory_bytes: 0, cache_live_memory_bytes: 16 << 20, ..Default::default() });
        fixture(&store);
        let expected = store.select("t", i64::MIN, i64::MAX, &[]).unwrap();
        store.maintain("t", i64::MAX / 2).unwrap();
        assert_eq!(store.engine().list_objects("t").unwrap().len(), 1);
        assert_eq!(store.select("t", i64::MIN, i64::MAX, &[]).unwrap(), expected);
        assert_eq!(store.engine().resources().compaction().used(), 0);

        let bucket = MemBucket::new();
        let store = open(bucket.clone(), ResourceLimits { compaction_memory_bytes: 1024, ..Default::default() });
        let objects = fixture(&store);
        assert!(matches!(store.maintain("t", i64::MAX / 2), Err(StoreError::ResourceExhausted(_))));
        assert_eq!(store.engine().list_objects("t").unwrap().len(), objects.len());
        assert_eq!(store.select("t", i64::MIN, i64::MAX, &[]).unwrap(), expected);
    }
}
