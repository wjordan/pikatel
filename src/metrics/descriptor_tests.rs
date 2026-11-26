use super::*;
use index::testing::{exercise, Editable};

fn index(data: &[u8]) -> TsmIndex {
    let (off, len) = decode_metrics_footer(data, data.len() as u64).unwrap();
    parse_metrics_index(&data[off as usize..(off + len) as usize]).unwrap()
}

#[test]
fn descriptors_preserve_exception_headers_and_physical_aliases() {
    let mut samples: Vec<_> = (0..60).map(|i| Sample { t: i * 15_000,
        v: (1000 + (i * i + 3 * i) % 19) as f64 / 1000. }).collect();
    samples[45].v = f64::from_bits(STALE_NAN_BITS);
    let source: Vec<_> = ["a", "b"].into_iter().map(|name| SeriesData {
        labels: vec![("__name__".into(), name.into())], samples: samples.clone(),
    }).collect();
    let data = encode_metrics(&source).unwrap();
    let idx = index(&data);
    let mut rd = idx.reader();
    assert_eq!(idx.chunks_len(), 1);
    assert_eq!(rd.entry(0).unwrap().chunk_ordinal, rd.entry(1).unwrap().chunk_ordinal);
    let descriptor = rd.chunk(0).unwrap();
    assert_eq!(descriptor.kind, 4);
    assert!(descriptor.implicit_count);
    assert_eq!(rd.entry(0).unwrap().off, 0);
    assert_eq!(descriptor.len, decode_metrics_footer(&data, data.len() as u64).unwrap().0);
    for (actual, expected) in decode_metrics(&data).unwrap().iter().zip(&source) {
        assert_eq!(actual.labels, expected.labels);
        for (a, b) in actual.samples.iter().zip(&expected.samples) {
            assert_eq!((a.t, a.v.to_bits()), (b.t, b.v.to_bits()));
        }
    }
    // Both series must name the same physical chunk when decoded together.
    let unaliased = index(&index::testing::rewrite(&data, |ed| {
        let mut second = ed.chunks[0].clone();
        second.off = ed.chunks[0].len;
        ed.chunk_region_len += second.len;
        ed.chunks.push(second);
        ed.series[1].1 = 1;
    }));
    assert!(decode_object_chunk_many(&data[..descriptor.len as usize], &[0,1], &mut unaliased.reader(), encoder::FULL_WINDOW).is_err());
}

fn minimal(ordinal: usize, lengths: &[u64], kind: u8, count: usize, max: i64) -> Editable {
    let mut off = 0;
    let chunks = lengths.iter().map(|&len| {
        let descriptor = TsmChunkDescriptor { off, len, kind, count: if kind == 0 { 0 } else { count }, ..Default::default() };
        off += len;
        descriptor
    }).collect();
    Editable { symbols: vec![], series: vec![(vec![], ordinal, 0, max)], chunks, clocks: vec![], chunk_region_len: lengths.iter().sum() }
}

#[test]
fn descriptor_index_rejects_bad_counts_references_clocks_and_lengths() {
    let payload = zform::numeric::FloatEncoder::default().encode(&[7.;3], &mut Default::default());
    let valid = minimal(0, &[payload.len() as u64], 4, 3, 30_000);
    let bytes = valid.index_bytes();
    let idx = parse_metrics_index(&bytes).unwrap();
    assert_eq!(decode_object_series_chunk(&payload, 0, &mut idx.reader()).unwrap(), vec![
        Sample { t: 0, v: 7. }, Sample { t: 15_000, v: 7. }, Sample { t: 30_000, v: 7. }]);
    let mut uncovered = minimal(0, &[1, 1], 4, 3, 30_000);
    uncovered.chunk_region_len = 1;
    for editable in [minimal(1, &[1], 4, 3, 30_000),
                     minimal(0, &[0], 4, 3, 30_000),
                     minimal(0, &[1], 6, 3, 30_000),
                     minimal(0, &[1], 0x80, 3, 30_000),
                     minimal(0, &[1], 4, 1, 30_000),
                     minimal(0, &[1], 4, (1 << 24) + 1, 30_000),
                     uncovered] {
        assert!(parse_metrics_index(&editable.index_bytes()).and_then(|idx| exercise(&idx)).is_err());
    }
    // Grid bounds and clock references are validated against the descriptor when decoding.
    for editable in [minimal(0, &[1], 4, 3, 30_001), minimal(0, &[1], 5, 3, 30_000)] {
        let idx = parse_metrics_index(&editable.index_bytes()).unwrap();
        assert!(decode_object_series_chunk(&[14], 0, &mut idx.reader()).is_err());
    }
    for cut in 0..bytes.len() { assert!(parse_metrics_index(&bytes[..cut]).and_then(|idx| exercise(&idx)).is_err()); }
    let mut trailing = bytes.clone(); trailing.push(0);
    assert!(parse_metrics_index(&trailing).and_then(|idx| exercise(&idx)).is_err());
    assert!(decode_object_series_chunk(&[], 0, &mut idx.reader()).is_err());
    assert!(decode_object_series_chunk(&[14, 0], 0, &mut idx.reader()).is_err());


    // Both grids are valid alone, but aliases must agree even for a narrow read.
    let mut alias = minimal(0, &[1], 4, 3, 30_000);
    alias.series.push((vec![], 0, 0, 30_001));
    let alias = parse_metrics_index(&alias.index_bytes()).unwrap();
    assert!(decode_object_chunk_many(&[14], &[0, 1], &mut alias.reader(), encoder::FULL_WINDOW).is_err());
}
