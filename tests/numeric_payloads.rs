use pikatel::metrics::{self, Sample};

fn samples() -> Vec<Sample> {
    (0..256).map(|i| Sample {
        t: -1000 + i * 15 + i % 7,
        v: match i % 64 {
            0 => f64::from_bits(0x7ff0000000000002),
            1 => -0.,
            2 => f64::INFINITY,
            _ => i as f64 / 1000.,
        },
    }).collect()
}
fn assert_samples(actual: &[Sample], expected: &[Sample]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!((a.t, a.v.to_bits()), (b.t, b.v.to_bits()));
    }
}
#[test]
fn numeric_programs_preserve_sample_bits_in_chunks_and_objects() {
    let expected = samples();
    let mut encoded = Vec::new();
    metrics::encode_chunk(&mut encoded, &expected).unwrap();
    assert_samples(&metrics::decode_chunk(&encoded).unwrap(), &expected);
    for end in 0..encoded.len() { assert!(metrics::decode_chunk(&encoded[..end]).is_err()); }
    let series = vec![metrics::SeriesData { labels: vec![("__name__".into(), "fixture".into())], samples: expected.clone() }];
    let data = metrics::encode_metrics(&series).unwrap();
    let decoded = metrics::decode_metrics(&data).unwrap();
    assert_eq!(decoded[0].labels, series[0].labels);
    assert_samples(&decoded[0].samples, &expected);
}
