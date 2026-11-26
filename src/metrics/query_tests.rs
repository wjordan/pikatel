use super::*;
use crate::storage::{MemBucket, ObjectInfo};

#[derive(Default)]
struct CountingBucket {
    inner: MemBucket,
    ranges: Mutex<Vec<(String, u64, u64)>>,
}
impl CountingBucket {
    fn ranges(&self) -> Vec<(String, u64, u64)> { self.ranges.lock().unwrap().clone() }
    fn clear(&self) { self.ranges.lock().unwrap().clear(); }
}
impl ObjectStore for CountingBucket {
    fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> { self.inner.get(key) }
    fn get_range(&self, key: &str, off: u64, len: u64) -> Result<Vec<u8>, StoreError> {
        self.ranges.lock().unwrap().push((key.into(), off, len));
        self.inner.get_range(key, off, len)
    }
    fn put(&self, key: &str, data: &[u8]) -> Result<(), StoreError> { self.inner.put(key, data) }
    fn list(&self, prefix: &str) -> Result<Vec<ObjectInfo>, StoreError> { self.inner.list(prefix) }
    fn delete(&self, key: &str) -> Result<(), StoreError> { self.inner.delete(key) }
    fn stat(&self, key: &str) -> Result<ObjectInfo, StoreError> { self.inner.stat(key) }
}

fn store(bucket: Arc<CountingBucket>) -> MetricsStore { store_with_gap(bucket, 0) }
fn store_with_gap(bucket: Arc<CountingBucket>, fetch_gap_bytes: u64) -> MetricsStore {
    MetricsStore::new(bucket, EngineConfig { owner: "query-test".into(), manifest_interval: 0,
        compact_grace: 0, retire_delay: 0, fetch_gap_bytes, ..Default::default() }, 1 << 20)
}
fn series(count: usize) -> Vec<SeriesData> {
    (0..count).map(|i| SeriesData {
        labels: vec![("__name__".into(), "requests_total".into()),
            ("instance".into(), format!("node-{i:04}")),
            ("zone".into(), if i % 2 == 1 { "selected" } else { "other" }.into())],
        samples: (0..16).map(|t| Sample { t, v: (i * 100 + t as usize * 7) as f64 }).collect(),
    }).collect()
}
fn index(bucket: &CountingBucket, object: &ObjMeta) -> (TsmIndex, u64) {
    let bytes = bucket.inner.get(&object.key).unwrap();
    let (chunks, len) = decode_metrics_footer(&bytes, bytes.len() as u64).unwrap();
    (parse_metrics_index(&bytes[chunks as usize..(chunks + len) as usize]).unwrap(), chunks)
}
fn entry(idx: &TsmIndex, ord: usize) -> TsmSeriesEntry { idx.reader().entry(ord).unwrap() }
fn assert_bits(actual: &[SeriesData], expected: &[SeriesData]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.labels, expected.labels);
        assert_eq!(actual.samples.len(), expected.samples.len());
        for (a, b) in actual.samples.iter().zip(&expected.samples) {
            assert_eq!(a.t, b.t);
            assert_eq!(a.v.to_bits(), b.v.to_bits());
        }
    }
}

#[test]
fn streaming_count_declines_duplicate_records_across_batch_boundary() {
    let store = store(Arc::new(CountingBucket::default()));
    let batch = store.count_batch_size();
    let count = batch + 44;
    let mut rows = series(count);
    rows.insert(batch, rows[batch - 1].clone());
    let bytes = store.codec.encode("t", &rows).unwrap();
    store.engine.write_object("t", LEVEL_RAW, &bytes, 0, 15).unwrap();
    assert!(store.try_count_samples("t", 0, 15, &[], &store.query_memory()).unwrap().is_none());
    assert_eq!(store.select("t", 0, 15, &[]).unwrap().iter().map(|s| s.samples.len()).sum::<usize>(), count * 16);
}

#[test]
fn batched_matchers_preserve_index_selection_across_record_boundaries() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket);
    store.append("t", &series(4200));
    let object = store.flush("t").unwrap().unwrap();
    let idx = store.load_index(&object).unwrap();
    for matchers in [vec![], vec![LabelMatcher::eq("zone", "selected")],
        vec![LabelMatcher::eq("instance", "node-4096")], vec![LabelMatcher::eq("absent", "value")]] {
        let memory = store.query_memory();
        let expected = idx.reader().matching_series(1, 14, &matchers).unwrap();
        let actual: Vec<_> = (0..idx.series_len()).step_by(251).flat_map(|start| {
            idx.reader().matching_series_batch(1, 14, &matchers, &memory, start..start + 251).unwrap()
        }).collect();
        assert_eq!(actual, expected);
    }
}

#[test]
fn literal_alternations_select_through_the_index_like_label_verification() {
    let store = store(Arc::new(CountingBucket::default()));
    let mut rows = series(4200);
    for (i, row) in rows.iter_mut().enumerate() { row.labels[0].1 = format!("metric_{}", i % 3); }
    store.append("t", &rows);
    let idx = store.load_index(&store.flush("t").unwrap().unwrap()).unwrap();
    let regex = |name: &str, value: &str| LabelMatcher { name: name.into(), op: MatchOp::Regex, value: value.into() };
    for matchers in [
        vec![regex("instance", "node-0007")],
        vec![regex("instance", "node-0007|node-4100|node-9999")],
        vec![regex("__name__", "metric_0|metric_2"), regex("instance", "node-0006|node-0007|node-4199")],
        vec![regex("__name__", "metric_1|absent"), LabelMatcher::eq("zone", "selected")],
        vec![regex("__name__", "metric_2|metric_1"), regex("instance", "node-00.*")],
        vec![regex("zone", "selected|other"), regex("__name__", "metric_1")],
        vec![regex("instance", "absent|missing")], vec![regex("absent", "a|b")],
    ] {
        let mut rd = idx.reader();
        let expected: Vec<_> = (0..idx.series_len())
            .filter(|&ord| { let labels = rd.labels(ord).unwrap(); matchers.iter().all(|m| m.matches_labels(&labels)) }).collect();
        assert_eq!(idx.reader().matching_series(0, 15, &matchers).unwrap(), expected, "{matchers:?}");
        let memory = store.query_memory();
        let batched: Vec<_> = (0..idx.series_len()).step_by(251).flat_map(|start| {
            idx.reader().matching_series_batch(0, 15, &matchers, &memory, start..start + 251).unwrap()
        }).collect();
        assert_eq!(batched, expected, "{matchers:?}");
    }
}

#[test]
fn single_object_merge_preserves_key_order_and_last_sample_bits() {
    let fragment = |name: &str, points: &[(i64, f64)]| SeriesData {
        labels: vec![(name.into(), "value".into())],
        samples: points.iter().map(|&(t, v)| Sample { t, v }).collect(),
    };
    let nan = f64::from_bits(0x7ff8_0000_0000_0321);
    let selected = vec![
        (fragment("a", &[(2, 2.), (1, 1.)]), false),
        (fragment("a!", &[(0, -0.)]), true),
        (fragment("a", &[(2, nan), (3, 3.)]), true),
        (fragment("a", &[(3, -0.), (4, 4.)]), true),
    ];
    // Serialized keys order 'a!' before 'a='; stable merging keeps the later NaN/zero bits.
    assert_bits(&single_object_series(selected), &[
        fragment("a!", &[(0, -0.)]),
        fragment("a", &[(1, 1.), (2, nan), (3, -0.), (4, 4.)]),
    ]);
    assert!(single_object_series(Vec::new()).is_empty());
}

#[test]
fn single_object_still_merges_an_overlapping_head() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket);
    let mut expected = series(2);
    store.append("tenant", &expected);
    store.flush("tenant").unwrap();
    let latest = Sample { t: 7, v: -0. };
    store.append("tenant", &[SeriesData { labels: expected[0].labels.clone(), samples: vec![latest] }]);
    expected[0].samples[7] = latest;
    assert_bits(&store.select("tenant", 0, 15, &[]).unwrap(), &expected);
}

#[test]
fn overlapping_flushes_preserve_duplicate_timestamp_precedence() {
    let store = store(Arc::new(CountingBucket::default()));
    let row = |v| SeriesData { labels: vec![("__name__".into(), "up".into())], samples: vec![Sample { t: 1, v }] };
    store.append("t", &[row(1.)]);
    let first = store.detach("t").unwrap();
    store.append("t", &[row(2.)]);
    assert!(store.detach("t").is_none(), "a newer head must not publish before its pending predecessor");
    assert_bits(&store.select_latest("t", 1, 1, &[]).unwrap(), &[row(2.)]);
    store.persist("t", first).unwrap();
    assert_bits(&store.select_latest("t", 1, 1, &[]).unwrap(), &[row(2.)]);
    store.flush("t").unwrap();
    assert_bits(&store.select_latest("t", 1, 1, &[]).unwrap(), &[row(2.)]);
}

#[test]
fn latest_matches_full_merge_for_overlaps_duplicates_staleness_and_history() {
    let store = store(Arc::new(CountingBucket::default()));
    let mut rows = series(6);
    rows[1].samples.reverse();
    rows[2].samples.push(Sample { t: 15, v: -0.0 });
    rows[3].samples.push(Sample { t: 15, v: f64::from_bits(0x7ff0_0000_0000_0002) });
    let check = || {
        for (lo, hi) in [(-1, -1), (0, 0), (2, 7), (7, 15), (16, 40), (0, 40), (40, 20)] {
            for matchers in [vec![], vec![LabelMatcher { name: "zone".into(), op: MatchOp::Eq, value: "selected".into() }]] {
                let expected: Vec<_> = store.select("t", lo, hi, &matchers).unwrap().into_iter().map(|mut row| {
                    row.samples = vec![*row.samples.last().unwrap()]; row
                }).collect();
                assert_bits(&store.select_latest("t", lo, hi, &matchers).unwrap(), &expected);
            }
        }
    };
    store.append("t", &rows);
    check();
    store.flush("t").unwrap();
    check();
    for row in rows.iter_mut().take(4) {
        row.samples = vec![Sample { t: 15, v: 42. }, Sample { t: 20, v: 20. }, Sample { t: 6, v: -6. }];
    }
    store.append("t", &rows[..4]);
    check();
    store.flush("t").unwrap();
    check();
    // An older head cannot hide a newer object, and an equal timestamp must win.
    rows[0].samples = vec![Sample { t: 15, v: 100. }];
    rows[1].samples = vec![Sample { t: 20, v: f64::from_bits(0x7ff0_0000_0000_0002) }];
    store.append("t", &rows[..2]);
    check();
    let pending = store.detach("t").unwrap();
    check();
    store.persist("t", pending).unwrap();
    check();
}

#[test]
fn projected_latest_preserves_identity_and_bits_across_live_pending_and_disk() {
    let store = store(Arc::new(CountingBucket::default()));
    let mut rows = series(6);
    rows[1].samples.reverse();
    rows[2].samples.push(Sample { t: 15, v: -0.0 });
    rows[3].samples.push(Sample { t: 15, v: f64::from_bits(STALE_NAN_BITS) });
    let check = || {
        for (lo, hi) in [(0, 15), (3, 7), (15, 20), (30, 40)] {
            for keep in ["zone", "instance", "missing"] {
                let mut expected = store.select("t", lo, hi, &[]).unwrap();
                for row in &mut expected {
                    row.samples = vec![*row.samples.last().unwrap()];
                    row.labels.retain(|(name, _)| name == keep);
                }
                let actual = store.select_latest_projected_accounted("t", lo, hi, &[], &|name| name == keep, &store.query_memory()).unwrap();
                assert_bits(&actual, &expected);
            }
        }
    };
    store.append("t", &rows);
    check();
    let pending = store.detach("t").unwrap();
    rows[0].samples = vec![Sample { t: 15, v: 42. }, Sample { t: 20, v: -0.0 }];
    store.append("t", &rows[..1]);
    check();
    store.persist("t", pending).unwrap();
    check();
    store.flush("t").unwrap();
    check();
}

#[test]
fn latest_label_projection_releases_ingestion_lock_and_preserves_snapshot() {
    let store = store(Arc::new(CountingBucket::default()));
    let rows = series(2);
    store.append("t", &rows);
    let injected = std::sync::atomic::AtomicBool::new(false);
    let actual = store.select_latest_projected_accounted("t", 0, 20, &[], &|name| {
        assert!(store.head.try_lock().is_ok(), "label materialization must not hold the ingestion lock");
        assert!(store.pending.try_lock().is_ok());
        if !injected.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let mut newer = rows[0].clone();
            newer.samples = vec![Sample { t: 20, v: 100. }];
            store.append("t", &[newer]);
        }
        name == "zone"
    }, &store.query_memory()).unwrap();
    assert!(injected.into_inner());
    let expected: Vec<_> = rows.into_iter().map(|mut row| {
        row.samples = vec![*row.samples.last().unwrap()];
        row.labels.retain(|(name, _)| name == "zone"); row
    }).collect();
    assert_bits(&actual, &expected);
    assert_eq!(store.select_latest("t", 20, 20, &[]).unwrap()[0].samples[0].v, 100.);
}

#[test]
fn pending_latest_accounts_for_the_selected_point_not_its_history() {
    let cfg = EngineConfig::default().with_resource_limits(crate::resources::ResourceLimits {
        memory_bytes: 16 << 10, ..Default::default()
    });
    let store = MetricsStore::new(Arc::new(MemBucket::default()), cfg, 1 << 20);
    store.append("t", &[SeriesData { labels: vec![("__name__".into(), "up".into())],
        samples: (0..1000).rev().map(|t| Sample { t, v: t as f64 }).collect() }]);
    let _pending = store.detach("t").unwrap();
    let latest = store.select_latest("t", 0, 999, &[]).unwrap();
    assert_eq!(latest[0].samples, vec![Sample { t: 999, v: 999. }]);
    assert!(matches!(store.select("t", 0, 999, &[]), Err(StoreError::ResourceExhausted(_))));
    assert_eq!(store.memory.used(), 0);
}

#[test]
fn latest_skips_object_payloads_covered_by_the_head() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket.clone());
    let mut rows = series(8);
    store.append("t", &rows);
    store.flush("t").unwrap();
    store.series_labels("t", 0, 100, &[]).unwrap();
    for row in &mut rows { row.samples = vec![Sample { t: 16, v: 123. }]; }
    store.append("t", &rows);
    bucket.clear();
    assert_bits(&store.select_latest("t", 0, 100, &[]).unwrap(), &rows);
    assert!(bucket.ranges().is_empty(), "covered chunks must not trigger storage reads");
}

#[test]
fn latest_plan_budget_refusal_falls_back_to_a_narrow_read() {
    let mut store = store(Arc::new(CountingBucket::default()));
    let mut rows = series(32);
    for row in &mut rows {
        row.labels.push(("large".into(), "shared".repeat(1024)));
        row.labels.sort();
    }
    store.append("t", &rows);
    let object = store.flush("t").unwrap().unwrap();
    let probe = crate::resources::Budget::new(1 << 20);
    store.cache = ObjectCache::with_budget(0, probe.clone());
    drop(store.prepare_object(15, 15, &[], store.load_index(&object).unwrap(), &store.query_memory()).unwrap());
    let budget = crate::resources::Budget::new(probe.peak_used() + 4096);
    store.cache = ObjectCache::with_budget(0, budget.clone());
    assert!(matches!(store.latest_plan(&object, &[]), Err(StoreError::ResourceExhausted(_))));
    for row in &mut rows { row.samples = vec![*row.samples.last().unwrap()]; }
    assert_bits(&store.select_latest("t", 15, 15, &[]).unwrap(), &rows);
    assert_eq!(budget.used(), 0);
    assert!(budget.peak_used() <= budget.limit());
}

#[test]
fn object_over_live_budget_streams_in_ordinal_batches() {
    let mut store = store(Arc::new(CountingBucket::default()));
    // Incompressible labels keep the index above the eager whole-read limit, so blocks load lazily.
    let mix = |i: u64| { let z = i.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15); (z ^ (z >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9) };
    let rows: Vec<_> = (0..18_000u64).map(|i| SeriesData {
        labels: vec![("__name__".into(), "m".into()), ("a".into(), (0..8).fold(format!("{i:05}"), |s, k| s + &format!("{:016x}", mix(i * 8 + k))))],
        samples: vec![Sample { t: 1, v: i as f64 }],
    }).collect();
    store.append("t", &rows);
    let object = store.flush("t").unwrap().unwrap();
    let matchers = [LabelMatcher { name: "__name__".into(), op: MatchOp::Eq, value: "m".into() }];
    // Live bytes a whole-object preparation pins when the LRU retains nothing.
    let probe = crate::resources::Budget::new(1 << 30);
    store.cache = ObjectCache::with_budget(0, probe.clone());
    drop(store.prepare_object(0, 2, &matchers, store.load_index(&object).unwrap(), &store.query_memory()).unwrap());
    let budget = crate::resources::Budget::new(probe.peak_used() / 2);
    store.cache = ObjectCache::with_budget(budget.limit() as usize, budget.clone());
    assert_bits(&store.select("t", 0, 2, &matchers).unwrap(), &rows);
    assert_bits(&store.try_select_projected("t", 0, 2, &matchers, &|_| true).unwrap().unwrap(), &rows);
    assert!(budget.peak_used() <= budget.limit());
    // Below one record block's pins the query still fails cleanly.
    let tiny = crate::resources::Budget::new(probe.peak_used() / 64);
    store.cache = ObjectCache::with_budget(0, tiny.clone());
    assert!(matches!(store.select("t", 0, 2, &matchers), Err(StoreError::ResourceExhausted(_))));
    assert_eq!(tiny.used(), 0);
}

#[test]
fn projected_reads_preserve_full_identity_order_and_head_merges() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket);
    let mut rows = series(8);
    rows[0].samples[0].v = f64::from_bits(0x7ff8_0000_0000_0345);
    store.append("t", &rows);
    store.flush("t").unwrap();
    for stage in 0..3 {
        if stage == 1 {
            let mut row = rows[0].clone();
            row.samples = vec![Sample { t: 0, v: -0.0 }, Sample { t: 20, v: 42.0 }];
            store.append("t", &[row]);
        }
        if stage == 2 { store.flush("t").unwrap(); }
        for keep in ["zone", "missing", "instance"] {
            let mut expected = store.select("t", 0, 30, &[]).unwrap();
            for row in &mut expected { row.labels.retain(|(name, _)| name == keep); }
            let actual = match store.try_select_projected("t", 0, 30, &[], &|name| name == keep).unwrap() {
                Some(rows) => { assert_eq!(stage, 0); rows }
                None => {
                    assert_ne!(stage, 0);
                    let mut rows = store.select("t", 0, 30, &[]).unwrap();
                    for row in &mut rows { row.labels.retain(|(name, _)| name == keep); }
                    rows
                }
            };
            assert_bits(&actual, &expected);
            assert_eq!(actual.len(), 8, "projection must not collapse member identities");
        }
    }
}

#[test]
fn cold_contiguous_scan_coalesces_and_warm_scan_reuses_parsed_index() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket.clone());
    let source = series(64);
    store.append("tenant", &source);
    let object = store.flush("tenant").unwrap().unwrap();
    bucket.clear();
    assert_bits(&store.select("tenant", 0, 15, &[]).unwrap(), &source);
    assert_eq!(bucket.ranges(), [(object.key.clone(), 0, object.size)]);
    let first = store.cache().stats();
    bucket.clear();
    assert_bits(&store.select("tenant", 0, 15, &[]).unwrap(), &source);
    assert!(bucket.ranges().is_empty());
    assert_eq!(store.cache().stats().loads, first.loads);
    assert!(store.cache().stats().hits > first.hits);
    assert!(store.cache().stats().cur_bytes <= store.cache().stats().max_bytes);
}

#[test]
fn selective_reads_do_not_fetch_unselected_chunks_between_matches() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket.clone());
    let source = series(4);
    store.append("tenant", &source);
    let object = store.flush("tenant").unwrap().unwrap();
    let (idx, chunks) = index(&bucket, &object);
    bucket.clear();
    let expected: Vec<_> = source.iter().enumerate().filter(|(i, _)| i % 2 == 1).map(|(_, s)| {
        let mut s = s.clone(); s.samples.retain(|p| p.t >= 5 && p.t <= 9); s
    }).collect();
    assert_bits(&store.select("tenant", 5, 9, &[LabelMatcher::eq("zone", "selected")]).unwrap(), &expected);
    assert_eq!(bucket.ranges(), [
        (object.key.clone(), chunks, object.idx_len + METRICS_FOOTER_LEN as u64),
        (object.key.clone(), entry(&idx, 1).off, entry(&idx, 1).len),
        (object.key.clone(), entry(&idx, 3).off, entry(&idx, 3).len),
    ]);
}

#[test]
fn nearby_chunks_share_one_request_under_the_fetch_gap() {
    let bucket = Arc::new(CountingBucket::default());
    // Wide enough to bridge the chunk between the matches, narrower than the object.
    let store = store_with_gap(bucket.clone(), 16);
    let source = series(4);
    store.append("tenant", &source);
    let object = store.flush("tenant").unwrap().unwrap();
    let (idx, chunks) = index(&bucket, &object);
    bucket.clear();
    let expected: Vec<_> = source.iter().enumerate().filter(|(i, _)| i % 2 == 1).map(|(_, s)| s.clone()).collect();
    assert_bits(&store.select("tenant", 0, 15, &[LabelMatcher::eq("zone", "selected")]).unwrap(), &expected);
    let (first, last) = (entry(&idx, 1), entry(&idx, 3));
    assert_eq!(bucket.ranges(), [
        (object.key.clone(), chunks, object.idx_len + METRICS_FOOTER_LEN as u64),
        (object.key.clone(), first.off, last.off + last.len - first.off),
    ]);
}

#[test]
fn an_object_within_the_fetch_gap_is_read_whole_and_serves_other_series_from_cache() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store_with_gap(bucket.clone(), 512 << 10);
    let source = series(4);
    store.append("tenant", &source);
    let object = store.flush("tenant").unwrap().unwrap();
    bucket.clear();
    let zone = |name: &str| -> Vec<_> { source.iter().filter(|s| s.labels[2].1 == name).cloned().collect() };
    assert_bits(&store.select("tenant", 0, 15, &[LabelMatcher::eq("zone", "selected")]).unwrap(), &zone("selected"));
    assert_eq!(bucket.ranges(), [(object.key.clone(), 0, object.size)]);
    bucket.clear();
    assert_bits(&store.select("tenant", 0, 15, &[LabelMatcher::eq("zone", "other")]).unwrap(), &zone("other"));
    assert!(bucket.ranges().is_empty());
}

#[test]
fn histogram_selection_reads_each_shared_range_once() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket.clone());
    let mut total = 0u64;
    let base: Vec<_> = (0..128).map(|i| { total += ((i * 47 + i * i * 13) % 101 + 1) as u64; total }).collect();
    let mut source: Vec<_> = ["0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "+Inf"]
        .iter().enumerate().map(|(bucket, bound)| SeriesData {
            labels: vec![("__name__".into(), "duration_bucket".into()), ("le".into(), (*bound).into())],
            samples: base.iter().enumerate().map(|(i, value)| Sample { t: i as i64, v: (value + bucket as u64 * 10) as f64 }).collect(),
        }).collect();
    source.sort_by_cached_key(|s| labels_key(&s.labels));
    store.append("tenant", &source);
    let object = store.flush("tenant").unwrap().unwrap();
    let (idx, chunks) = index(&bucket, &object);
    assert!((0..idx.series_len()).all(|i| { let e = entry(&idx, i); e.off == 0 && e.len == chunks }));
    bucket.clear();
    assert_bits(&store.select("tenant", 0, 127, &[]).unwrap(), &source);
    assert_eq!(bucket.ranges(), [(object.key.clone(), 0, object.size)]);
    bucket.clear();
    let expected: Vec<_> = source.into_iter().filter(|s| s.labels[1].1 == "+Inf").collect();
    assert_bits(&store.select("tenant", 0, 127, &[LabelMatcher::eq("le", "+Inf")]).unwrap(), &expected);
    assert!(bucket.ranges().is_empty());
}

#[test]
fn overlapping_objects_and_unsorted_head_keep_the_last_value_bits() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket);
    let labels = vec![("__name__".into(), "value".into())];
    let batch = |pairs: &[(i64, f64)]| vec![SeriesData { labels: labels.clone(),
        samples: pairs.iter().map(|&(t, v)| Sample { t, v }).collect() }];
    store.append("tenant", &batch(&[(10, 1.), (20, 2.), (30, 3.)]));
    store.flush("tenant").unwrap();
    store.append("tenant", &batch(&[(20, 20.), (30, 30.), (40, 40.)]));
    store.flush("tenant").unwrap();
    let nan = f64::from_bits(0x7ff8_0000_0000_0234);
    store.append("tenant", &batch(&[(30, -0.), (25, 25.), (30, nan), (50, 50.)]));
    let expected = batch(&[(10, 1.), (20, 20.), (25, 25.), (30, nan), (40, 40.), (50, 50.)]);
    assert_bits(&store.select("tenant", 10, 50, &[]).unwrap(), &expected);
    assert_bits(&store.select("tenant", 20, 30, &[]).unwrap(), &batch(&[(20, 20.), (25, 25.), (30, nan)]));
}

#[test]
fn parsed_indexes_obey_shared_budget_and_metadata_changes_miss_cache() {
    let bucket = Arc::new(CountingBucket::default());
    let mut store = store(bucket.clone());
    store.append("tenant", &series(4));
    let object = store.flush("tenant").unwrap().unwrap();
    let charge = store.load_index(&object).unwrap().retained_bytes() + std::mem::size_of::<TsmIndex>();
    store.cache = ObjectCache::new(charge);
    let first = store.load_index(&object).unwrap();
    let stats = store.cache.stats();
    assert_eq!(stats.cur_bytes, charge);
    assert!(first.ptr_eq(&store.load_index(&object).unwrap()));
    assert_eq!(store.cache.stats().loads, stats.loads);

    let mut bad_size = object.clone(); bad_size.size += 1;
    assert!(store.load_index(&bad_size).is_err());
    let mut bad_index = object.clone(); bad_index.idx_len -= 1;
    assert!(store.load_index(&bad_index).is_err());

    store.cache = ObjectCache::new(charge - 1);
    let oversized = store.load_index(&object).unwrap();
    let before = store.cache.stats();
    let repeated = store.load_index(&object).unwrap();
    assert!(!oversized.ptr_eq(&repeated));
    assert_eq!(store.cache.stats().loads, before.loads + 1);
    assert!(store.cache.stats().cur_bytes <= charge - 1);
}

#[test]
fn capacity_planning_reads_uncacheable_indexes_only_once() {
    let bucket = Arc::new(CountingBucket::default());
    let mut store = store(bucket.clone());
    store.cache = ObjectCache::new(1);
    let first = series(4);
    let mut second = first.clone();
    for row in &mut second { for sample in &mut row.samples { sample.t += 32; } }
    for batch in [&first, &second] {
        store.append("tenant", batch);
        store.flush("tenant").unwrap();
    }
    let expected: Vec<_> = first.into_iter().zip(second).map(|(mut a, b)| {
        a.samples.extend(b.samples); a
    }).collect();
    bucket.clear();
    assert_bits(&store.select("tenant", 0, 47, &[]).unwrap(), &expected);
    let ranges = bucket.ranges();
    assert_eq!(ranges.len(), 4);
    assert_eq!(ranges.iter().collect::<std::collections::HashSet<_>>().len(), 4);
}

#[test]
fn failed_index_loads_preserve_error_type_and_allow_retry() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket.clone());
    store.append("tenant", &series(1));
    let object = store.flush("tenant").unwrap().unwrap();
    let bytes = bucket.inner.get(&object.key).unwrap();
    bucket.inner.delete(&object.key).unwrap();
    assert!(matches!(store.load_index(&object), Err(StoreError::Io(_))));
    bucket.inner.put(&object.key, &bytes).unwrap();
    assert_eq!(store.load_index(&object).unwrap().series_len(), 1);
}

#[test]
fn shared_irregular_clocks_use_loaded_index_for_narrow_and_full_reads() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket.clone());
    let mut source = series(16);
    for s in &mut source {
        for (i, point) in s.samples.iter_mut().enumerate() {
            point.t = i as i64 * 15_000 + if i == 7 || i == 11 { 13 } else { 0 };
        }
    }
    store.append("tenant", &source);
    let object = store.flush("tenant").unwrap().unwrap();
    let (idx, chunks) = index(&bucket, &object);
    assert_eq!(idx.clocks().len(), 1);
    bucket.clear();
    let selected = store.select("tenant", 0, 225_000, &[LabelMatcher::eq("instance", "node-0004")]).unwrap();
    assert_bits(&selected, &source[4..5]);
    let fifth = entry(&idx, 4);
    assert_eq!(bucket.ranges(), [
        (object.key.clone(), chunks, object.idx_len + METRICS_FOOTER_LEN as u64),
        (object.key.clone(), fifth.off, fifth.len),
    ]);
    assert_bits(&store.select("tenant", 0, 225_000, &[]).unwrap(), &source);
    bucket.clear();
    let expected = SeriesData { labels: source[4].labels.clone(), samples: source[4].samples[7..12].to_vec() };
    assert_bits(&store.select("tenant", 105_013, 165_013, &[LabelMatcher::eq("instance", "node-0004")]).unwrap(), &[expected]);
    assert!(bucket.ranges().is_empty());
}

#[test]
fn disjoint_daily_fragments_keep_full_and_partial_ranges_exact() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket.clone());
    let mut expected = series(2);
    for row in &mut expected { row.samples.clear(); }
    for day in 0..4 {
        let mut batch = series(2);
        for (ordinal, row) in batch.iter_mut().enumerate() {
            for (i, point) in row.samples.iter_mut().enumerate() {
                point.t = day * 86_400_000 + i as i64 * 60_000;
                point.v = (day * 16 + i as i64) as f64 + ordinal as f64 / 4.;
            }
            expected[ordinal].samples.extend_from_slice(&row.samples);
        }
        store.append("tenant", &batch);
        let object = store.flush("tenant").unwrap().unwrap();
        let (idx, _) = index(&bucket, &object);
        assert!((0..idx.chunks_len()).all(|c| idx.reader().chunk(c).unwrap().kind == 4));
    }
    assert_bits(&store.select("tenant", i64::MIN, i64::MAX, &[]).unwrap(), &expected);
    let lo = 5 * 60_000;
    let hi = 3 * 86_400_000 + 9 * 60_000;
    for row in &mut expected { row.samples.retain(|p| p.t >= lo && p.t <= hi); }
    assert_bits(&store.select("tenant", lo, hi, &[]).unwrap(), &expected);
    assert!(store.select("tenant", -100, -1, &[]).unwrap().is_empty());
    assert!(store.select("empty", i64::MIN, i64::MAX, &[]).unwrap().is_empty());
}

#[test]
fn reversed_object_fragments_and_head_ties_keep_last_bits() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket);
    let labels = vec![("__name__".into(), "temperature".into())];
    for day in [2, 0, 1] {
        let row = SeriesData { labels: labels.clone(),
            samples: (0..8).map(|i| Sample { t: day * 100 + i, v: (day * 100 + i) as f64 }).collect() };
        store.append("tenant", &[row]);
        store.flush("tenant").unwrap();
    }
    let bits = 0x7ff8_0000_0000_0034;
    store.append("tenant", &[SeriesData { labels: labels.clone(), samples: vec![
        Sample { t: 105, v: -0. }, Sample { t: 50, v: 50. },
        Sample { t: 105, v: f64::from_bits(bits) }, Sample { t: 205, v: -0. },
    ] }]);
    let mut expected: Vec<_> = (0..3).flat_map(|day|
        (0..8).map(move |i| Sample { t: day * 100 + i, v: (day * 100 + i) as f64 })).collect();
    expected.push(Sample { t: 50, v: 50. });
    expected.sort_by_key(|p|p.t);
    expected.iter_mut().find(|p|p.t == 105).unwrap().v = f64::from_bits(bits);
    expected.iter_mut().find(|p|p.t == 205).unwrap().v = -0.;
    assert_bits(&store.select("tenant", i64::MIN, i64::MAX, &[]).unwrap(),
        &[SeriesData { labels, samples: expected }]);
}

#[test]
fn mixed_indexed_shared_and_generic_clocks_merge_with_a_singleton_head() {
    let bucket = Arc::new(CountingBucket::default());
    let store = store(bucket.clone());
    let mut expected: BTreeMap<String, SeriesData> = BTreeMap::new();
    for (part, count) in [(0, 1), (1, 1), (2, 8)] {
        let mut batch = series(count);
        for row in &mut batch {
            for (i, point) in row.samples.iter_mut().enumerate() {
                point.t = part * 1_000_000 + i as i64 * 15_000
                    + if part > 0 && (i == 7 || i == 11) { 13 } else { 0 };
            }
            expected.entry(labels_key(&row.labels)).or_insert_with(|| SeriesData {
                labels: row.labels.clone(), samples: Vec::new(),
            }).samples.extend_from_slice(&row.samples);
        }
        store.append("tenant", &batch);
        let object = store.flush("tenant").unwrap().unwrap();
        let (idx, _) = index(&bucket, &object);
        let wanted = match part { 0 => 4, 1 => 0, _ => 5 };
        assert!((0..idx.chunks_len()).all(|c| idx.reader().chunk(c).unwrap().kind == wanted));
    }
    let key = expected.first_key_value().unwrap().0.clone();
    let first = expected.get_mut(&key).unwrap();
    let tail = Sample { t: 3_000_000, v: -0. };
    store.append("tenant", &[SeriesData { labels: first.labels.clone(), samples: vec![tail] }]);
    first.samples.push(tail);
    let expected: Vec<_> = expected.into_values().collect();
    assert_bits(&store.select("tenant", i64::MIN, i64::MAX, &[]).unwrap(), &expected);
    let lo = 1_105_013;
    let hi = 2_165_013;
    let clipped: Vec<_> = expected.into_iter().filter_map(|mut row| {
        row.samples.retain(|point| point.t >= lo && point.t <= hi);
        (!row.samples.is_empty()).then_some(row)
    }).collect();
    assert_bits(&store.select("tenant", lo, hi, &[]).unwrap(), &clipped);
}

#[test]
fn index_construction_reserves_expansion_before_caching_and_releases_failure() {
    let bucket = Arc::new(CountingBucket::default());
    let mut store = store(bucket.clone());
    let mut rows = series(12);
    for row in &mut rows { row.labels.push(("large".into(), "repeated".repeat(512))); }
    store.append("tenant", &rows);
    let object = store.flush("tenant").unwrap().unwrap();
    let budget = crate::resources::Budget::new(1 << 10);
    store.cache = ObjectCache::with_budget(0, budget.clone());
    assert!(matches!(store.load_index(&object), Err(StoreError::ResourceExhausted(_))));
    assert_eq!(budget.used(), 0);
    assert!(budget.peak_used() <= budget.limit());

    let budget = crate::resources::Budget::new(1 << 20);
    store.cache = ObjectCache::with_budget(0, budget.clone());
    let loaded = store.load_index(&object).unwrap();
    assert_eq!(loaded.series_len(), rows.len());
    assert_eq!(budget.used() as usize, loaded.retained_bytes() + std::mem::size_of::<TsmIndex>());
    assert!(budget.peak_used() > budget.used());
    drop(loaded);
    assert_eq!(budget.used(), 0);
}

#[test]
fn text_parser_reserves_retained_series_and_releases_repeated_label_scratch() {
    let memory = crate::resources::Budget::new(16 << 10);
    let repeated = "requests{job=\"api\"} 1 10\n".repeat(128);
    let (batch, count, charge) = MetricsStore::parse_prometheus_text_budgeted(&repeated, &memory).unwrap();
    assert_eq!(count, 128);
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].samples.len(), 128);
    assert!(memory.used() < memory.limit());
    drop(batch);
    drop(charge);
    assert_eq!(memory.used(), 0);

    let unique: String = (0..128).map(|i| format!("requests{{job=\"{i}\"}} 1 10\n")).collect();
    assert!(MetricsStore::parse_prometheus_text_budgeted(&unique, &memory).err().unwrap().starts_with("resource exhausted:"));
    assert_eq!(memory.used(), 0);
    assert!(MetricsStore::parse_prometheus_text_budgeted("requests 1\nbad{broken", &memory).is_err());
    assert_eq!(memory.used(), 0);
    assert!(memory.peak_used() <= memory.limit());
}

#[test]
fn whole_metrics_decode_bounds_expansion_and_reuses_chunk_workspace() {
    let rows: Vec<_> = (0..4).map(|i| SeriesData {
        labels: vec![("instance".into(), i.to_string())],
        samples: (0..4096).map(|t| Sample { t, v: i as f64 }).collect(),
    }).collect();
    let bytes = encode_metrics(&rows).unwrap();
    assert!(bytes.len() < 16 << 10);
    let small = crate::resources::Budget::new(128 << 10);
    assert!(decode_metrics_budgeted(&bytes, &small).err().unwrap().starts_with("resource exhausted:"));
    assert_eq!(small.used(), 0);
    let memory = crate::resources::Budget::new(1536 << 10);
    let (decoded, charge) = decode_metrics_budgeted(&bytes, &memory).unwrap();
    assert_eq!(decoded, rows);
    assert!(memory.used() >= (4 * 4096 * std::mem::size_of::<Sample>()) as u64);
    assert!(memory.used() < memory.peak_used());
    assert!(memory.peak_used() <= memory.limit());
    drop(decoded);
    drop(charge);
    assert_eq!(memory.used(), 0);
}

#[test]
fn multi_object_select_releases_pins_when_live_budget_fits_one_object() {
    let bucket = Arc::new(CountingBucket::default());
    let mut store = store(bucket);
    let mut expected = series(12);
    for (i, row) in expected.iter_mut().enumerate() {
        row.labels.push(("detail".into(), format!("series-{i:03}-").repeat(128)));
        canonical_labels(&mut row.labels);
    }
    let mut objects = Vec::new();
    for block in 0..8 {
        let mut rows = expected.clone();
        for row in &mut rows {
            for point in &mut row.samples { point.t += block * 16; }
        }
        store.append("tenant", &rows);
        objects.push(store.flush("tenant").unwrap().unwrap());
    }
    let probe = crate::resources::Budget::new(1 << 20);
    store.cache = ObjectCache::with_budget(0, probe.clone());
    let index = store.load_index(&objects[0]).unwrap();
    drop(store.prepare_object(0, 127, &[], index, &store.query_memory()).unwrap());
    assert_eq!(probe.used(), 0);
    let budget = crate::resources::Budget::new(probe.peak_used() + 4096);
    store.cache = ObjectCache::with_budget(0, budget.clone());
    let actual = store.select("tenant", 0, 127, &[]).unwrap();
    for row in &mut expected {
        let initial = row.samples.clone();
        row.samples = (0..8).flat_map(|block| initial.iter().map(move |s| Sample { t: s.t + block * 16, v: s.v })).collect();
    }
    expected.sort_by_key(|s| labels_key(&s.labels));
    assert_bits(&actual, &expected);
    for row in &mut expected { row.samples = vec![*row.samples.last().unwrap()]; }
    assert_bits(&store.select_latest("tenant", 0, 127, &[]).unwrap(), &expected);
    assert_eq!(budget.used(), 0);
    assert!(budget.peak_used() <= budget.limit());
}
