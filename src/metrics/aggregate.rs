//! Monotonic windows for the JSON metrics aggregate endpoint.
use super::{AggFunc, Labels, QueryAgg, Sample, SeriesData, canonical_labels, labels_key};
use std::collections::BTreeMap;

struct Cursor<'a> {
    samples: &'a [Sample],
    end: usize,
    first: usize,
    last_finite: Option<usize>,
}

impl Cursor<'_> {
    fn value(&mut self, start: i64, end: i64, rate: bool) -> Option<f64> {
        while self.end < self.samples.len() && self.samples[self.end].t <= end {
            if self.samples[self.end].v.is_finite() { self.last_finite = Some(self.end); }
            self.end += 1;
        }
        let last = &self.samples[self.last_finite?];
        if last.t < start { return None; }
        if !rate { return Some(last.v); }
        while self.first < self.end
            && (self.samples[self.first].t < start || !self.samples[self.first].v.is_finite()) {
            self.first += 1;
        }
        let first = self.samples.get(self.first)?;
        // This endpoint uses finite endpoints, not PromQL's counter-reset extrapolation.
        let dt = (last.t as i128 - first.t as i128) as f64 / 1000.0;
        (dt > 0.0 && last.v >= first.v).then(|| (last.v - first.v) / dt)
    }
}

pub(super) fn evaluate(raw_series: &[SeriesData], min_t: i64, max_t: i64, agg: &QueryAgg) -> Vec<SeriesData> {
    let mut groups: BTreeMap<String, (Labels, Vec<Cursor<'_>>)> = BTreeMap::new();
    for series in raw_series {
        let mut labels = Vec::new();
        for name in &agg.by {
            if let Some((_, value)) = series.labels.iter().find(|(k, _)| k == name) {
                labels.push((name.clone(), value.clone()));
            }
        }
        canonical_labels(&mut labels);
        groups.entry(labels_key(&labels)).or_insert_with(|| (labels, Vec::new())).1.push(Cursor {
            samples: &series.samples, end: 0, first: 0, last_finite: None,
        });
    }
    let lookback = agg.range_ms.max(agg.step_ms).max(1);
    let step = agg.step_ms.max(1);
    let mut out = Vec::new();
    for (_, (labels, mut members)) in groups {
        let mut samples = Vec::new();
        let mut values = Vec::with_capacity(members.len());
        let mut t = min_t;
        while t <= max_t {
            values.clear();
            let start = t.saturating_sub(lookback);
            for member in &mut members {
                if let Some(value) = member.value(start, t, agg.func == AggFunc::Rate) { values.push(value); }
            }
            if !values.is_empty() {
                // Preserve the original member order and f64 sum/fold behavior.
                let value = match agg.func {
                    AggFunc::Sum | AggFunc::Rate => values.iter().sum(),
                    AggFunc::Avg => values.iter().sum::<f64>() / values.len() as f64,
                    AggFunc::Min => values.iter().copied().fold(f64::INFINITY, f64::min),
                    AggFunc::Max => values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    AggFunc::Count => values.len() as f64,
                };
                samples.push(Sample { t, v: value });
            }
            let Some(next) = t.checked_add(step) else { break };
            t = next;
        }
        if !samples.is_empty() { out.push(SeriesData { labels, samples }); }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(input: &[SeriesData], min: i64, max: i64, agg: &QueryAgg) -> Vec<SeriesData> {
        let mut groups: BTreeMap<String, (Labels, Vec<&SeriesData>)> = BTreeMap::new();
        for s in input {
            let mut labels = Vec::new();
            for name in &agg.by {
                if let Some((_, value)) = s.labels.iter().find(|(k, _)| k == name) { labels.push((name.clone(), value.clone())); }
            }
            canonical_labels(&mut labels);
            groups.entry(labels_key(&labels)).or_insert_with(|| (labels, Vec::new())).1.push(s);
        }
        let mut out = Vec::new();
        for (_, (labels, members)) in groups {
            let mut samples = Vec::new();
            let mut t = min;
            while t <= max {
                let lo = t.saturating_sub(agg.range_ms.max(agg.step_ms).max(1));
                let values: Vec<_> = members.iter().filter_map(|s| {
                    let window: Vec<_> = s.samples.iter().filter(|p| p.t >= lo && p.t <= t && p.v.is_finite()).collect();
                    if agg.func == AggFunc::Rate {
                        let first = window.first()?;
                        let last = window.last()?;
                        let dt = (last.t as i128 - first.t as i128) as f64 / 1000.;
                        (window.len() >= 2 && dt > 0. && last.v >= first.v).then(|| (last.v - first.v) / dt)
                    } else { window.last().map(|p| p.v) }
                }).collect();
                if !values.is_empty() {
                    let v = match agg.func {
                        AggFunc::Sum | AggFunc::Rate => values.iter().sum(),
                        AggFunc::Avg => values.iter().sum::<f64>() / values.len() as f64,
                        AggFunc::Min => values.iter().copied().fold(f64::INFINITY, f64::min),
                        AggFunc::Max => values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                        AggFunc::Count => values.len() as f64,
                    };
                    samples.push(Sample { t, v });
                }
                let Some(next) = t.checked_add(agg.step_ms.max(1)) else { break };
                t = next;
            }
            if !samples.is_empty() { out.push(SeriesData { labels, samples }); }
        }
        out
    }

    fn check(input: &[SeriesData], min: i64, max: i64, agg: &QueryAgg) {
        let actual = evaluate(input, min, max, agg);
        let expected = naive(input, min, max, agg);
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.labels, b.labels);
            assert_eq!(a.samples.len(), b.samples.len());
            for (a, b) in a.samples.iter().zip(b.samples) {
                assert_eq!(a.t, b.t);
                assert_eq!(a.v.to_bits(), b.v.to_bits());
            }
        }
    }

    #[test]
    fn moving_windows_match_naive_with_gaps_resets_and_nonfinite_values() {
        let mut input = Vec::new();
        for i in 0..8 {
            input.push(SeriesData {
                labels: vec![("job".into(), (i % 3).to_string()), ("instance".into(), i.to_string())],
                samples: (-12..30).filter(|t| (t + i) % 7 != 0).map(|t| Sample {
                    t: t * 500,
                    v: match (t + i).rem_euclid(13) {
                        0 => f64::NAN, 1 => f64::from_bits(super::super::STALE_NAN_BITS),
                        2 => f64::INFINITY, 3 => f64::NEG_INFINITY, 4 => -0.0,
                        _ => ((t + i).rem_euclid(17) as f64) / 10.,
                    },
                }).collect(),
            });
        }
        input.push(SeriesData { labels: Vec::new(), samples: Vec::new() });
        for func in [AggFunc::Sum, AggFunc::Avg, AggFunc::Count, AggFunc::Min, AggFunc::Max, AggFunc::Rate] {
            for (step_ms, range_ms) in [(1, 1), (500, 1700), (1000, 5000), (8000, 1)] {
                let agg = QueryAgg { func, by: vec!["job".into(), "job".into(), "missing".into()], step_ms, range_ms };
                check(&input, -7000, if step_ms == 1 { -6950 } else { 22000 }, &agg);
            }
        }
    }

    #[test]
    fn extremes_terminate_and_rate_span_does_not_overflow() {
        let input = [SeriesData { labels: Vec::new(), samples: vec![
            Sample { t: i64::MIN, v: 0. }, Sample { t: -1, v: 1. },
            Sample { t: 0, v: 2. }, Sample { t: i64::MAX - 1, v: 3. },
            Sample { t: i64::MAX, v: 4. },
        ] }];
        for func in [AggFunc::Sum, AggFunc::Rate] {
            let agg = QueryAgg { func, by: Vec::new(), step_ms: i64::MAX, range_ms: i64::MAX };
            check(&input, i64::MIN, i64::MAX, &agg);
            check(&input, i64::MAX - 1, i64::MAX, &QueryAgg { step_ms: 1, ..agg });
        }
        assert!(evaluate(&input, 2, 1, &QueryAgg { func: AggFunc::Sum, by: Vec::new(), step_ms: 1, range_ms: 1 }).is_empty());
    }
}
