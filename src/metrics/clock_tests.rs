use super::*;

fn fixture(clocks: usize, copies: usize) -> Vec<SeriesData> {
    (0..clocks * copies).map(|i| SeriesData {
        labels: vec![("__name__".into(), "scrape_value".into()), ("instance".into(), format!("{i:04}"))],
        samples: (0..60).map(|j| Sample {
            t: 1_700_000_000_000 + j * 15_000 + if [7, 19, 43].contains(&j) { (i / copies + 1) as i64 * 3 } else { 0 },
            v: (i * 100 + j as usize) as f64,
        }).collect(),
    }).collect()
}

fn index(data: &[u8]) -> TsmIndex {
    let (offset, len) = decode_metrics_footer(data, data.len() as u64).unwrap();
    parse_metrics_index(&data[offset as usize..(offset + len) as usize]).unwrap()
}

fn entry(idx: &TsmIndex, ord: usize) -> TsmSeriesEntry { idx.reader().entry(ord).unwrap() }

fn assert_bits(actual: &[SeriesData], expected: &[SeriesData]) {
    assert_eq!(actual.len(), expected.len());
    for (a,b) in actual.iter().zip(expected) {
        assert_eq!(a.labels, b.labels);
        assert_eq!(a.samples.len(), b.samples.len());
        for (a,b) in a.samples.iter().zip(&b.samples) {
            assert_eq!((a.t, a.v.to_bits()), (b.t, b.v.to_bits()));
        }
    }
}

#[test]
fn object_roundtrip_preserves_wide_timestamp_bounds() {
    for times in [[0, 30 * 86_400_000], [i64::MIN, i64::MAX]] {
        let source = vec![SeriesData { labels: vec![("__name__".into(), "wide".into())],
            samples: times.into_iter().map(|t| Sample { t, v: 1.0 }).collect() }];
        let data = encode_metrics(&source).unwrap();
        assert_bits(&decode_metrics(&data).unwrap(), &source);
    }
}

#[test]
fn shared_jittered_clocks_preserve_full_scans_and_independent_value_reads() {
    let mut source = fixture(2, 8);
    source[3].samples[19].v = f64::from_bits(STALE_NAN_BITS);
    source[4].samples[30].v = -0.0;
    source[5].samples.remove(23);
    source[6].samples = source[2].samples.clone();
    let data = encode_metrics(&source).unwrap();
    let idx = index(&data);
    assert_eq!(idx.clocks().len(), 2);
    assert_eq!((entry(&idx, 2).off, entry(&idx, 2).len), (entry(&idx, 6).off, entry(&idx, 6).len));
    assert_bits(&decode_metrics(&data).unwrap(), &source);
    let mut rd = idx.reader();
    for ord in 0..idx.series_len() {
        let e = rd.entry(ord).unwrap();
        let chunk = &data[e.off as usize..(e.off+e.len) as usize];
        assert_eq!(rd.chunk(e.chunk_ordinal).unwrap().kind, if ord == 5 { 0 } else { 5 });
        let samples = decode_object_series_chunk(chunk, ord, &mut rd).unwrap();
        assert_bits(&[SeriesData { labels: rd.labels(ord).unwrap(), samples }], &source[ord..ord+1]);
    }
    let without = index(&index::testing::rewrite(&data, |e| e.clocks.clear()));
    assert!(idx.retained_bytes() >= without.retained_bytes() + 2 * 60 * 8);
}

#[test]
fn shared_clock_selection_counts_physical_chunks_and_keeps_standalone_encoding() {
    let mut source = fixture(1, 8);
    for s in &mut source { s.samples = source_samples(); }
    let data = encode_metrics(&source).unwrap();
    let idx = index(&data);
    assert!(idx.clocks().is_empty());
    assert!((0..idx.series_len()).all(|i| entry(&idx, i).off == 0));
    let mut standalone = Vec::new();
    encode_chunk(&mut standalone, &source[0].samples).unwrap();
    assert_eq!(standalone[0], 0);
    assert_eq!(decode_chunk(&standalone).unwrap(), source[0].samples);
    let unique = fixture(8, 1);
    assert!(index(&encode_metrics(&unique).unwrap()).clocks().is_empty());
}

fn source_samples() -> Vec<Sample> { fixture(1, 1).remove(0).samples }

#[test]
fn clock_table_has_bounded_entries_and_standalone_overflow() {
    let source = fixture(encoder::CLOCK_MAX_ENTRIES + 1, 3);
    let data = encode_metrics(&source).unwrap();
    let idx = index(&data);
    assert_eq!(idx.clocks().len(), encoder::CLOCK_MAX_ENTRIES);
    assert_eq!(data[entry(&idx, idx.series_len() - 1).off as usize], 0);
    assert_bits(&decode_metrics(&data).unwrap(), &source);
}

#[test]
fn malformed_shared_clock_references_counts_frames_and_bounds_are_rejected() {
    let source = fixture(1, 3);
    let data = encode_metrics(&source).unwrap();
    let idx = index(&data);
    let e = entry(&idx, 0);
    let chunk = &data[e.off as usize..(e.off + e.len) as usize];
    assert_eq!(idx.reader().chunk(e.chunk_ordinal).unwrap().kind, 5);
    let tampered = |tamper: &dyn Fn(&mut index::testing::Editable)| index(&index::testing::rewrite(&data, tamper));
    let bad_idx = tampered(&|ed| ed.chunks[e.chunk_ordinal].clock = 1);
    assert!(decode_object_series_chunk(chunk, 0, &mut bad_idx.reader()).is_err());
    let bad_idx = tampered(&|ed| ed.chunks[e.chunk_ordinal].count -= 1);
    assert!(decode_object_series_chunk(chunk, 0, &mut bad_idx.reader()).is_err());
    let mut bad = chunk.to_vec(); bad.push(0);
    assert!(decode_object_series_chunk(&bad, 0, &mut idx.reader()).is_err());
    for n in 0..chunk.len() { assert!(decode_object_series_chunk(&chunk[..n], 0, &mut idx.reader()).is_err()); }
    let bad_idx = tampered(&|ed| ed.series[0].2 += 1);
    assert!(decode_object_series_chunk(chunk, 0, &mut bad_idx.reader()).is_err());
    let bad_idx = tampered(&|ed| ed.series[1].2 += 1);
    assert!(decode_object_chunk_many(chunk, &[0,1], &mut bad_idx.reader(), encoder::FULL_WINDOW).is_err());
    assert!(decode_object_series_chunk(chunk, idx.series_len(), &mut idx.reader()).is_err());
}

#[test]
fn clock_table_reader_bounds_samples_bytes_and_monotonicity() {
    let parse = |bytes: &[u8]| index::parse_clock_table(&mut framing::Reader::new(bytes));
    use crate::bloom::append_uvarint;
    assert!(parse(&[65]).is_err());
    for count in [0, 1, encoder::CLOCK_MAX_SAMPLES + 1] {
        let mut raw = vec![1]; append_uvarint(&mut raw, count as u64);
        assert!(parse(&raw).is_err());
    }
    let mut raw = vec![1, 2];
    append_uvarint(&mut raw, encoder::CLOCK_MAX_BYTES as u64 + 1);
    raw.resize(raw.len() + encoder::CLOCK_MAX_BYTES + 1, 0);
    assert!(parse(&raw).is_err());
    let mut raw = vec![2];
    append_uvarint(&mut raw, encoder::CLOCK_MAX_SAMPLES as u64);
    let times: Vec<_> = (0..encoder::CLOCK_MAX_SAMPLES as i64).collect();
    let bytes = zform::numeric::encode_i64(&times); append_uvarint(&mut raw, bytes.len() as u64); raw.extend(bytes); raw.push(2);
    assert!(parse(&raw).is_err());
    for payload in [zform::numeric::encode_i64(&[0,0]), zform::numeric::encode_i64(&[2,1]), { let mut b = zform::numeric::encode_i64(&[0,2]); b.push(0); b }] {
        let mut raw = vec![1, 2]; append_uvarint(&mut raw, payload.len() as u64); raw.extend(payload);
        assert!(parse(&raw).is_err());
    }
    assert!(parse_metrics_index(&crate::compression::compress(b"old schema", 1).unwrap()).is_err());
}

#[test]
fn windowed_chunk_reads_match_filtered_full_decodes() {
    let mut seed = 5u64;
    let mut noise = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    let mut source = fixture(1, 3);
    source[1].samples.remove(23);
    let series = |name: &str, samples: Vec<Sample>| SeriesData {
        labels: vec![("__name__".into(), name.into()), ("instance".into(), "w".into())], samples };
    source.push(series("grid", (0..1440).map(|j| Sample { t: 1_700_000_000_000 + j * 60_000, v: (noise() % 97) as f64 }).collect()));
    source.push(series("decimal", (0..240).map(|j| Sample { t: 1_700_000_000_000 + j * 15_000, v: (20100 + j % 17) as f64 / 1000. }).collect()));
    source.push(series("floats", (0..240).map(|j| Sample { t: 1_700_000_000_000 + j * 15_000, v: f64::from_bits(noise()) }).collect()));
    source.push(series("ragged", (0..100).map(|j| Sample { t: 1_700_000_000_000 + j * 15_000 + (noise() % 7_000) as i64, v: j as f64 }).collect()));
    let data = encode_metrics(&source).unwrap();
    let idx = index(&data);
    let mut rd = idx.reader();
    let mut kinds = std::collections::BTreeSet::new();
    for ord in 0..idx.series_len() {
        let e = rd.entry(ord).unwrap();
        let chunk = &data[e.off as usize..(e.off + e.len) as usize];
        kinds.insert(rd.chunk(e.chunk_ordinal).unwrap().kind);
        let full = decode_object_series_chunk(chunk, ord, &mut rd).unwrap();
        let (first, last) = (full[0].t, full[full.len() - 1].t);
        let mid = full[full.len() / 2].t;
        for window in [(first, last), (i64::MIN, i64::MAX), (first, first), (last, last), (first - 9, first - 1), (last + 1, last + 9),
                       (mid - 70_001, mid + 44_000), (full[7].t + 1, full[8].t - 1), (mid, i64::MAX), (i64::MIN, mid)] {
            let got = decode_object_chunk_many(chunk, &[ord], &mut rd, window).unwrap().pop().unwrap().1;
            let want: Vec<_> = full.iter().filter(|s| s.t >= window.0 && s.t <= window.1).copied().collect();
            assert_eq!(got.len(), want.len(), "ord {ord} window {window:?}");
            for (a, b) in got.iter().zip(&want) { assert_eq!((a.t, a.v.to_bits()), (b.t, b.v.to_bits())); }
        }
    }
    assert_eq!(kinds, [0, 4, 5].into_iter().collect());
}
