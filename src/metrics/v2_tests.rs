use super::*;
use crate::storage::{EngineConfig, MemBucket, ObjectStore};
use std::sync::Arc;

fn ordered(mut series: Vec<SeriesData>) -> Vec<SeriesData> {
    for s in &mut series { canonical_labels(&mut s.labels); }
    series.sort_by_key(|s| labels_key(&s.labels));
    series
}

fn assert_bits(actual: &[SeriesData], expected: &[SeriesData]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.labels, b.labels);
        assert_eq!(a.samples.len(), b.samples.len());
        for (a, b) in a.samples.iter().zip(&b.samples) {
            assert_eq!(a.t, b.t);
            assert_eq!(a.v.to_bits(), b.v.to_bits());
        }
    }
}

fn metric(name: &str, start: i64, values: &[f64]) -> SeriesData {
    SeriesData { labels: vec![("__name__".into(), name.into()), ("instance".into(), "one".into())],
        samples: values.iter().enumerate().map(|(i, &v)| Sample { t: start + i as i64 * 15_000, v }).collect() }
}

fn index(data: &[u8]) -> TsmIndex {
    let (_, len) = decode_metrics_footer(data, data.len() as u64).unwrap();
    let end = data.len() - METRICS_FOOTER_LEN;
    parse_metrics_index(&data[end - len as usize..end]).unwrap()
}

fn entry(idx: &TsmIndex, ord: usize) -> TsmSeriesEntry { idx.reader().entry(ord).unwrap() }

fn magic(data: &[u8]) -> u32 {
    u32::from_le_bytes(data[data.len() - 4..].try_into().unwrap())
}

fn store(bucket: Arc<MemBucket>) -> MetricsStore {
    MetricsStore::new(bucket, EngineConfig {
        owner: "metrics-v2-test".into(), compact_grace: 0, manifest_interval: 0,
        retire_delay: 0, ..Default::default()
    }, 1 << 20)
}

fn buckets() -> Vec<SeriesData> {
    let mut total = 0u64;
    let base: Vec<_> = (0..128).map(|i| {
        total += ((i * 47 + i * i * 13) % 101 + 1) as u64;
        total
    }).collect();
    let bounds = ["0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "+Inf"];
    ordered(bounds.iter().enumerate().map(|(bucket, bound)| SeriesData {
        labels: vec![("__name__".into(), "request_duration_seconds_bucket".into()),
                     ("instance".into(), "one".into()), ("le".into(), (*bound).into())],
        samples: base.iter().enumerate().map(|(i, &n)| Sample {
            t: 1000 + i as i64 * 15000, v: (n + bucket as u64 * 10) as f64,
        }).collect(),
    }).collect())
}

#[test]
fn default_encoder_preserves_float_bits() {
    let source = ordered(vec![metric("temperature", -1000, &[3.125, -0.0, 3.127, 4.0])]);
    let mut modern = MetricsEncoder::new(MetricsWriteOptions::default()).unwrap();
    let v2 = modern.encode(&source).unwrap();
    assert_eq!(magic(&v2), METRICS_MAGIC);
    assert_bits(&decode_metrics(&v2).unwrap(), &source);
    let special = ordered(vec![metric("special", 0, &[
        -0.0, f64::from_bits(1), f64::from_bits(0x7ff8_0000_0000_0123),
        f64::from_bits(STALE_NAN_BITS), f64::INFINITY, f64::NEG_INFINITY,
    ])]);
    assert_bits(&decode_metrics(&encode_metrics(&special).unwrap()).unwrap(), &special);
}

#[test]
fn normalized_values_survive_sharing_warm_encoding_and_compaction() {
    let mut value = 1 << 30;
    let values: Vec<_> = (0..60).map(|i| {
        value += ((i * 47 + i * i * 13) % 65 - 32) * 4096;
        value as f64
    }).collect();
    let source = ordered(vec![metric("pages_a", 1000, &values), metric("pages_b", 1000, &values)]);
    let mut encoder = MetricsEncoder::new(MetricsWriteOptions::default()).unwrap();
    let cold = encoder.encode(&source).unwrap();
    assert_eq!(encoder.stats().shared_chunks, 1);
    assert!(cold.len() < source.iter().map(|s| s.samples.len() * 16).sum::<usize>());
    assert_bits(&decode_metrics(&cold).unwrap(), &source);
    assert_eq!(encoder.encode(&source).unwrap(), cold);

    let store = store(MemBucket::new());
    store.append("tenant", &source);
    store.flush("tenant").unwrap();
    let next = ordered(vec![metric("pages_a", 901_000, &values), metric("pages_b", 901_000, &values)]);
    store.append("tenant", &next);
    store.flush("tenant").unwrap();
    let mut expected = source;
    for (s, next) in expected.iter_mut().zip(next) { s.samples.extend(next.samples); }
    store.maintain("tenant", 86_400_000).unwrap();
    assert_eq!(store.engine().list_objects("tenant").unwrap().len(), 1);
    assert_bits(&store.select("tenant", 0, 2_000_000, &[]).unwrap(), &expected);
}

#[test]
fn compact_empty_and_singleton_chunks_preserve_all_bits() {
    let mut empty = Vec::new();
    encode_chunk(&mut empty, &[]).unwrap();
    assert_eq!(empty, [2]);
    assert!(decode_chunk(&empty).unwrap().is_empty());
    assert!(decode_chunk(&[2, 0]).is_err());
    for bits in [0, (-0.0f64).to_bits(), 1, 0x7ff8_0000_0000_0123,
                 STALE_NAN_BITS, f64::INFINITY.to_bits(), f64::NEG_INFINITY.to_bits()] {
        let sample = Sample { t: i64::MIN + 7, v: f64::from_bits(bits) };
        let mut chunk = Vec::new();
        encode_chunk(&mut chunk, &[sample]).unwrap();
        assert_eq!(chunk.len(), 17);
        assert_eq!(chunk[0], 3);
        assert_eq!(&chunk[1..9], &sample.t.to_le_bytes());
        assert_eq!(&chunk[9..], &bits.to_le_bytes());
        let decoded = decode_chunk(&chunk).unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].t, sample.t);
        assert_eq!(decoded[0].v.to_bits(), bits);
        for end in 0..chunk.len() { assert!(decode_chunk(&chunk[..end]).is_err()); }
        chunk.push(0);
        assert!(decode_chunk(&chunk).is_err());
    }
}

#[test]
fn wal_replay_preserves_float_bits() {
    use crate::sql::UnifiedDb;
    let dir = std::env::temp_dir().join(format!("tsdb-metrics-v2-wal-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let bucket = MemBucket::new();
    let counter = metric("requests_total", 1000, &[1.0, 2.0]);
    let gauge = metric("temperature", 1000, &[
        f64::from_bits(0x7ff8_0000_0000_0123), -0.0, 1e-12, f64::from_bits(1),
    ]);
    {
        let (db, replayed) = UnifiedDb::new_with_wal(
            bucket.clone(), dir.join("vectors"), dir.join("wal"), "writer", 1 << 20,
        ).unwrap();
        assert_eq!(replayed, 0);
        db.append_metrics("tenant", &[counter.clone()]).unwrap();
        db.append_metrics("tenant", &[gauge.clone()]).unwrap();
    }
    {
        let (db, replayed) = UnifiedDb::new_with_wal(
            bucket, dir.join("vectors"), dir.join("wal"), "reader", 1 << 20,
        ).unwrap();
        assert_eq!(replayed, 2);
        let actual = db.metrics.select("tenant", i64::MIN, i64::MAX, &[]).unwrap();
        assert_bits(&ordered(actual), &ordered(vec![counter, gauge]));
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn store_query_and_compaction_preserve_samples() {
    let bucket = MemBucket::new();
    let store = store(bucket.clone());
    let first = metric("temperature", 1000, &[1.125, -0.0]);
    store.append("tenant", &[first.clone()]);
    let old = store.flush("tenant").unwrap().unwrap();
    assert_eq!(magic(&bucket.get(&old.key).unwrap()), METRICS_MAGIC);
    let second = metric("temperature", 31_000, &[3.125, 4.5]);
    store.append("tenant", &[second.clone()]);
    let new = store.flush("tenant").unwrap().unwrap();
    assert_eq!(magic(&bucket.get(&new.key).unwrap()), METRICS_MAGIC);
    assert_eq!(store.engine().list_objects("tenant").unwrap().len(), 2);
    let mut combined = first;
    combined.samples.extend(second.samples);
    let expected = vec![combined];
    assert_bits(&store.select("tenant", 0, 100_000, &[]).unwrap(), &expected);

    store.maintain("tenant", 86_400_000).unwrap();
    let objects = store.engine().list_objects("tenant").unwrap();
    assert_eq!(objects.len(), 1);
    assert_eq!(magic(&bucket.get(&objects[0].key).unwrap()), METRICS_MAGIC);
    assert_bits(&store.select("tenant", 0, 100_000, &[]).unwrap(), &expected);
    assert!(store.encode_stats().objects >= 2);
}

#[test]
fn histogram_groups_save_bytes_and_bound_single_bucket_reads() {
    let source = buckets();
    let mut grouped = MetricsEncoder::new(MetricsWriteOptions::default()).unwrap();
    let group_bytes = grouped.encode(&source).unwrap();
    let mut separate = MetricsEncoder::new(MetricsWriteOptions {
        histogram_groups: false, ..Default::default()
    }).unwrap();
    let independent_bytes = separate.encode(&source).unwrap();
    let grouped_index = index(&group_bytes);
    let independent_index = index(&independent_bytes);
    assert_eq!(grouped.stats().groups, 1);
    assert_eq!(grouped.stats().grouped_series, 8);
    assert!(grouped.stats().saved_group_bytes > 0);
    assert_eq!(grouped_index.series_len(), 8);
    let shared = { let e = entry(&grouped_index, 0); (e.off, e.len) };
    assert!((0..8).all(|i| { let e = entry(&grouped_index, i); (e.off, e.len) == shared }));
    let independent_total: u64 = (0..independent_index.series_len()).map(|i| entry(&independent_index, i).len).sum();
    assert!(shared.1 < independent_total);
    for i in 0..8 {
        assert_eq!(grouped_index.reader().labels(i).unwrap(), independent_index.reader().labels(i).unwrap());
        assert!(shared.1 <= 8 * entry(&independent_index, i).len);
    }
    assert_bits(&decode_metrics(&group_bytes).unwrap(), &source);
    assert_bits(&decode_metrics(&independent_bytes).unwrap(), &source);

    let bucket = MemBucket::new();
    let store = store(bucket.clone());
    store.append("tenant", &source);
    let object = store.flush("tenant").unwrap().unwrap();
    assert_eq!(store.encode_stats().groups, 1);
    assert_eq!(entry(&index(&bucket.get(&object.key).unwrap()), 0).len, shared.1);
    let min_t = source[0].samples[17].t;
    let max_t = source[0].samples[33].t;
    let mut selected: Vec<_> = source.iter().filter(|s| s.labels.iter().any(|(k, v)| k == "le" && v == "0.1"))
        .cloned().collect();
    selected[0].samples.retain(|s| s.t >= min_t && s.t <= max_t);
    assert_bits(&store.select("tenant", min_t, max_t, &[LabelMatcher::eq("le", "0.1")]).unwrap(), &selected);
    assert_bits(&store.select("tenant", i64::MIN, i64::MAX,
        &[LabelMatcher::eq("__name__", "request_duration_seconds_bucket")]).unwrap(), &source);
}

#[test]
fn cached_hints_validate_precision_drift_and_stay_bounded() {
    let values: Vec<_> = (0..64).map(|i| (3000 + i % 17) as f64 / 1000.0).collect();
    let first = ordered(vec![metric("sensor_a", 0, &values), metric("sensor_b", 0, &values)]);
    let mut encoder = MetricsEncoder::new(MetricsWriteOptions {
        histogram_groups: false, cached_series: 2, ..Default::default()
    }).unwrap();
    encoder.encode(&first).unwrap();
    encoder.encode(&first).unwrap();
    assert!(encoder.stats().hint_hits >= 2);
    assert_eq!(encoder.stats().cached_series, 2);
    let mut changed = first.clone();
    changed[0].samples[37].v = f64::from_bits(3.0f64.to_bits() + 7);
    changed[1].samples[19].v = -0.0;
    assert_bits(&decode_metrics(&encoder.encode(&changed).unwrap()).unwrap(), &changed);
    encoder.encode(&[metric("sensor_c", 0, &values)]).unwrap();
    assert_eq!(encoder.stats().cached_series, 2);
    assert!(MetricsEncoder::new(MetricsWriteOptions { cached_series: (1 << 20) + 1, ..Default::default() }).is_err());
}

#[test]
fn corrupt_frames_and_unknown_kinds_return_errors() {
    let source = ordered(vec![metric("temperature", 0, &[1.125, 2.25, 3.375, 4.5])]);
    let encoded = encode_metrics(&source).unwrap();
    let mut bad_footer = encoded.clone();
    let last = bad_footer.len() - 1;
    bad_footer[last] ^= 0x80;
    assert!(std::panic::catch_unwind(|| decode_metrics(&bad_footer)).unwrap().is_err());
    let mut short_footer = encoded.clone();
    short_footer.truncate(short_footer.len() - 1);
    assert!(std::panic::catch_unwind(|| decode_metrics(&short_footer)).unwrap().is_err());

    let mut chunk = Vec::new();
    encode_chunk(&mut chunk, &source[0].samples).unwrap();
    for end in 0..chunk.len() {
        assert!(std::panic::catch_unwind(|| decode_chunk(&chunk[..end])).unwrap().is_err(), "prefix {end}");
    }
    let mut trailing = chunk.clone();
    trailing.push(0);
    assert!(decode_chunk(&trailing).is_err());
    let mut unknown_kind = chunk.clone();
    unknown_kind[0] = 255;
    assert!(decode_chunk(&unknown_kind).is_err());

    let idx = index(&encoded);
    let first = entry(&idx, 0);
    let bad = index::testing::rewrite(&encoded, |ed| ed.chunks[first.chunk_ordinal].kind = 255);
    let (_, len) = decode_metrics_footer(&bad, bad.len() as u64).unwrap();
    let end = bad.len() - METRICS_FOOTER_LEN;
    assert!(parse_metrics_index(&bad[end - len as usize..end])
        .and_then(|idx| decode_object_series_chunk(&encoded[first.off as usize..(first.off + first.len) as usize], 0, &mut idx.reader())).is_err());
    // A valid footer cannot hide bytes omitted by the physical descriptor lengths.
    let (chunk_len, _) = decode_metrics_footer(&encoded, encoded.len() as u64).unwrap();
    let mut corrupt_object = encoded;
    corrupt_object.insert(chunk_len as usize, 0);
    let footer = corrupt_object.len() - METRICS_FOOTER_LEN;
    corrupt_object[footer..footer + 8].copy_from_slice(&(chunk_len + 1).to_le_bytes());
    assert!(std::panic::catch_unwind(|| decode_metrics(&corrupt_object)).unwrap().is_err());

    // Manifest index lengths must not let the ranged-read path bypass the format version.
    let bucket = MemBucket::new();
    let store = store(bucket.clone());
    store.append("tenant", &source);
    let object = store.flush("tenant").unwrap().unwrap();
    assert!(object.idx_len > 0);
    let mut corrupt = bucket.get(&object.key).unwrap();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0x80;
    bucket.put(&object.key, &corrupt).unwrap();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
        store.select("tenant", i64::MIN, i64::MAX, &[]))).unwrap().is_err());
}

#[test]
fn shortened_index_tail_with_valid_footer_returns_error_without_panic() {
    let bucket = MemBucket::new();
    let store = store(bucket.clone());
    store.append("tenant", &[metric("temperature", 0, &[1.125, 2.25, 3.375, 4.5])]);
    let object = store.flush("tenant").unwrap().unwrap();
    let original = bucket.get(&object.key).unwrap();
    let (chunk_len, index_len) = decode_metrics_footer(&original, object.size).unwrap();
    assert!(index_len > METRICS_FOOTER_LEN as u64);
    // Keep the expected footer at the requested index offset, but omit the index.
    // Its declared lengths still agree with the unmodified manifest.
    let mut shortened = original[..chunk_len as usize].to_vec();
    shortened.extend_from_slice(&original[original.len() - METRICS_FOOTER_LEN..]);
    bucket.put(&object.key, &shortened).unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
        store.select("tenant", i64::MIN, i64::MAX, &[])));
    assert!(result.expect("short tail must not panic").is_err());
}

#[test]
fn missing_object_returns_query_error_instead_of_incomplete_results() {
    let bucket = MemBucket::new();
    let store = store(bucket.clone());
    store.append("tenant", &[metric("temperature", 0, &[1.125, 2.25])]);
    let object = store.flush("tenant").unwrap().unwrap();
    bucket.delete(&object.key).unwrap();
    assert!(store.select("tenant", i64::MIN, i64::MAX, &[]).is_err());
    assert!(store.series_labels("tenant", i64::MIN, i64::MAX, &[]).is_err());
}

#[test]
fn columnar_index_rebuilds_postings_for_ragged_labels() {
    let source = ordered(vec![
        SeriesData { labels: vec![], samples: vec![Sample { t: 1, v: 2. }] },
        SeriesData { labels: vec![("a".into(), "shared".into())], samples: vec![Sample { t: 1, v: 3. }] },
        SeriesData { labels: vec![("a".into(), "shared".into()), ("z".into(), "singleton".into())], samples: vec![Sample { t: 1, v: 4. }] },
    ]);
    let data = encode_metrics(&source).unwrap();
    assert_bits(&decode_metrics(&data).unwrap(), &source);
    let idx = index(&data);
    let ord = |s: &str| idx.symbol_ord(s).unwrap().unwrap();
    assert_eq!(idx.symbol_ord("missing").unwrap(), None);
    let mut rd = idx.reader();
    assert_eq!(rd.postings(ord("a"), ord("shared")).unwrap().len(), 2);
    let one = rd.postings(ord("z"), ord("singleton")).unwrap();
    assert_eq!(one.len(), 1);
    assert_eq!(rd.labels(one[0] as usize).unwrap().len(), 2);
    assert!(rd.postings(ord("z"), ord("shared")).unwrap().is_empty());
    let (_, n) = decode_metrics_footer(&data, data.len() as u64).unwrap();
    let end = data.len() - METRICS_FOOTER_LEN;
    let region = &data[end - n as usize..end];
    for cut in 0..region.len() {
        assert!(parse_metrics_index(&region[..cut]).and_then(|idx| index::testing::exercise(&idx)).is_err());
    }
    let mut trailing = region.to_vec(); trailing.push(0);
    assert!(parse_metrics_index(&trailing).and_then(|idx| index::testing::exercise(&idx)).is_err());
}

#[test]
fn columnar_index_rejects_invalid_label_columns() {
    let data = encode_metrics(&[SeriesData { labels: vec![("a".into(), "1".into()), ("b".into(), "2".into())],
        samples: vec![Sample { t: 1, v: 2. }] }]).unwrap();
    let check = |tamper: &dyn Fn(&mut index::testing::Editable)| {
        let bytes = index::testing::rewrite(&data, tamper);
        let (off, len) = decode_metrics_footer(&bytes, bytes.len() as u64).unwrap();
        parse_metrics_index(&bytes[off as usize..(off + len) as usize]).and_then(|idx| index::testing::exercise(&idx))
    };
    assert!(check(&|_| {}).is_ok());
    assert!(check(&|ed| ed.series[0].0.swap(0, 1)).is_err());
    assert!(check(&|ed| ed.series[0].0[1].1 = ed.symbols.len() as u32).is_err());
    assert!(check(&|ed| ed.series[0].0[1].0 = ed.series[0].0[0].0).is_err());
}
