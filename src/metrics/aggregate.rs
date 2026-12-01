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

    #[test]
    fn moving_windows_keep_the_latest_finite_value_and_rate_between_endpoints() {
        let series = |id: &str, points: &[(i64, f64)]| SeriesData {
            labels: vec![("id".into(), id.into()), ("job".into(), "api".into())],
            samples: points.iter().map(|&(t, v)| Sample { t: t * 1000, v }).collect(),
        };
        let input = [
            series("a", &[(1, 100.), (2, 0.), (3, 120.), (4, f64::NAN)]),
            series("b", &[(2, 20.), (3, 30.), (4, f64::INFINITY), (5, 35.)]),
        ];
        for (func, values) in [
            (AggFunc::Sum, &[150., 150., 155., 35., 35.][..]),
            (AggFunc::Avg, &[75., 75., 77.5, 35., 35.]),
            (AggFunc::Min, &[30., 30., 35., 35., 35.]),
            (AggFunc::Max, &[120., 120., 120., 35., 35.]),
            (AggFunc::Count, &[2., 2., 2., 1., 1.]),
            (AggFunc::Rate, &[20., 130., 2.5]),
        ] {
            let agg = QueryAgg { func, by: vec!["job".into(), "job".into(), "absent".into()],
                step_ms: 1000, range_ms: 2000 };
            let expected = SeriesData { labels: vec![("job".into(), "api".into())],
                samples: values.iter().enumerate().map(|(i, &v)| Sample { t: 3000 + 1000 * i as i64, v }).collect() };
            assert_eq!(evaluate(&input, 3000, 8000, &agg), [expected], "{func:?}");
        }
    }

    #[test]
    fn extremes_terminate_and_rate_span_does_not_overflow() {
        let input = [SeriesData { labels: Vec::new(), samples: vec![
            Sample { t: i64::MIN, v: 0. }, Sample { t: -1, v: 1. },
            Sample { t: i64::MAX - 1, v: 3. }, Sample { t: i64::MAX, v: 4. },
        ] }];
        let agg = QueryAgg { func: AggFunc::Rate, by: Vec::new(), step_ms: i64::MAX, range_ms: 1 };
        let span = i64::MAX as f64 / 1000.;
        assert_eq!(evaluate(&input, i64::MIN, i64::MAX, &agg)[0].samples, [
            Sample { t: -1, v: 1. / span }, Sample { t: i64::MAX - 1, v: 2. / span }]);
        let last = QueryAgg { step_ms: 1, ..agg };
        assert_eq!(evaluate(&input, i64::MAX - 1, i64::MAX, &last)[0].samples, [Sample { t: i64::MAX, v: 1000. }]);
        assert!(evaluate(&input, 2, 1, &last).is_empty());
    }
}
