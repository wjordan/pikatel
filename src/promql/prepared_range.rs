use super::*;
use crate::storage::StoreError;

struct Contribution {
    labels: Labels,
    values: Vec<Option<f64>>,
}

#[derive(Clone, Copy)]
struct Accumulator {
    value: f64,
    count: usize,
}

impl Accumulator {
    fn new(op: AggOp) -> Self {
        Self { value: if matches!(op, AggOp::Min | AggOp::Max) { f64::NAN } else { -0.0 }, count: 0 }
    }

    fn push(&mut self, op: AggOp, value: f64) {
        self.value = match op {
            AggOp::Sum | AggOp::Avg => self.value + value,
            AggOp::Min => if self.value > value || self.value.is_nan() { value } else { self.value },
            AggOp::Max => if self.value < value || self.value.is_nan() { value } else { self.value },
            AggOp::Count => self.value,
            _ => unreachable!(),
        };
        self.count += 1;
    }

    fn finish(self, op: AggOp) -> Option<f64> {
        (self.count != 0).then(|| match op {
            AggOp::Avg => self.value / self.count as f64,
            AggOp::Count => self.count as f64,
            _ => self.value,
        })
    }
}

/// Reduce decoded series in batches instead of retaining the whole query's sample matrix.
pub(super) fn evaluate(
    store: &MetricsStore, tenant: &str, q: &Query, start: i64, end: i64, step: i64,
    memory: &QueryMemory,
) -> Result<Option<Vec<RangeSeries>>, String> {
    if let Expr::Bin { op: BinOp::Div, lhs, rhs, .. } = &q.expr
        && is_sum_rate(lhs) && is_sum_rate(rhs)
    {
        let denominators = memory.scoped();
        let Some(right) = aggregate(store, tenant, q, rhs, start, end, step, &denominators)? else { return Ok(None) };
        let Some(left) = aggregate(store, tenant, q, lhs, start, end, step, memory)? else { return Ok(None) };
        return Ok(Some(divide_rates(left, right)));
    }
    if let Expr::Call(Func::HistogramQuantile, args) = &q.expr && let [Expr::Num(phi), buckets] = args.as_slice() {
        let Some(buckets) = aggregate(store, tenant, q, buckets, start, end, step, &memory.scoped())? else { return Ok(None) };
        return quantiles(*phi, buckets, memory).map(Some);
    }
    aggregate(store, tenant, q, &q.expr, start, end, step, memory)
}

fn is_sum_rate(expr: &Expr) -> bool {
    matches!(expr, Expr::Agg { op: AggOp::Sum, param: None, expr, .. }
        if matches!(expr.as_ref(), Expr::Call(Func::Rate, args) if matches!(args.as_slice(), [Expr::Sel(_)])))
}

// rate drops the metric name, so each complete label set is a unique vector-match key.
// Either operand can have gaps even when the group exists on both sides.
fn divide_rates(mut left: Vec<RangeSeries>, right: Vec<RangeSeries>) -> Vec<RangeSeries> {
    let right: HashMap<_, _> = right.into_iter().collect();
    left.retain_mut(|(labels, points)| {
        let Some(divisors) = right.get(labels) else { return false };
        let mut divisors = divisors.iter().peekable();
        points.retain_mut(|(t, value)| {
            while divisors.next_if(|(ts, _)| ts < t).is_some() {}
            let Some((_, divisor)) = divisors.next_if(|(ts, _)| ts == t) else { return false };
            *value /= *divisor;
            true
        });
        !points.is_empty()
    });
    left
}

/// `histogram_quantile(phi, buckets)` at each step as the stepwise evaluator gives it: per
/// labels other than `le`, the quantile of the buckets that hold a value at the step.
fn quantiles(phi: f64, buckets: Vec<RangeSeries>, memory: &QueryMemory) -> Result<Vec<RangeSeries>, String> {
    let mut groups: BTreeMap<String, (Labels, BTreeMap<i64, Vec<(f64, f64)>>)> = BTreeMap::new();
    for (labels, points) in buckets {
        let Ok(bound) = label(&labels, "le").parse::<f64>() else { continue };
        let mut rest = drop_name(labels);
        rest.retain(|(k, _)| k != "le");
        let steps = &mut groups.entry(labels_key(&rest)).or_insert_with(|| (rest, BTreeMap::new())).1;
        for (t, v) in points { steps.entry(t).or_default().push((bound, v)); }
    }
    groups.into_values().map(|(labels, steps)| {
        memory.charge(512usize.saturating_add(crate::metrics::labels_memory(&labels).saturating_mul(4)).saturating_add(steps.len().saturating_mul(64)))?;
        Ok((labels, steps.into_iter().map(|(t, b)| (t, bucket_quantile(phi, b))).collect()))
    }).collect()
}

fn aggregate(
    store: &MetricsStore, tenant: &str, q: &Query, expr: &Expr, start: i64, end: i64, step: i64,
    memory: &QueryMemory,
) -> Result<Option<Vec<RangeSeries>>, String> {
    let Expr::Agg { op, param: None, without, labels: by, expr } = expr else { return Ok(None) };
    if !matches!(op, AggOp::Sum | AggOp::Avg | AggOp::Min | AggOp::Max | AggOp::Count) { return Ok(None); }
    let Expr::Call(function, args) = expr.as_ref() else { return Ok(None) };
    let [Expr::Sel(id)] = args.as_slice() else { return Ok(None) };
    let selector = &q.sels[*id];
    let Some(range) = selector.range else { return Ok(None) };
    if step <= 0 { return Err("range query step must be positive".into()); }
    if start > end { return Ok(Some(Vec::new())); }
    let Some(first_end) = start.checked_sub(selector.offset) else { return Ok(None) };
    let Some(first_start) = first_end.checked_sub(range) else { return Ok(None) };
    let Some(last_end) = end.checked_sub(selector.offset) else { return Ok(None) };
    let steps = usize::try_from((end as i128 - start as i128) / step as i128 + 1)
        .map_err(|_| "range query has too many steps".to_string())?;
    let steps_bytes = steps.checked_mul(std::mem::size_of::<Option<f64>>())
        .ok_or_else(|| "range query has too many steps".to_string())?;
    let streamed_memory = memory.batched();
    let keeps_name = *function == Func::LastOT;
    let grouped = |name: &str| {
        (keeps_name || name != "__name__")
            && if *without { name != "__name__" && !by.iter().any(|n| n == name) }
               else { by.iter().any(|n| n == name) }
    };
    let keep = |name: &str| grouped(name) || selector.regexes.iter().any(|(n, _, _)| n == name);
    let reduce = |series: SeriesData| -> Result<Option<Contribution>, StoreError> {
        if !selector.regexes.iter().all(|(name, regex, neg)| regex.is_match(label(&series.labels, name)) != *neg) {
            return Ok(None);
        }
        let has_stale = series.samples.iter().any(|sample| sample.v.to_bits() == STALE_NAN_BITS);
        let _filtered = if has_stale { Some(streamed_memory.reserve(series.samples.len().saturating_mul(std::mem::size_of::<Sample>()))
            .map_err(StoreError::ResourceExhausted)?) } else { None };
        let samples = if has_stale {
            std::borrow::Cow::Owned(series.samples.iter().filter(|sample| sample.v.to_bits() != STALE_NAN_BITS).copied().collect::<Vec<_>>())
        } else { std::borrow::Cow::Borrowed(series.samples.as_slice()) };
        if samples.is_empty() { return Ok(None); }
        streamed_memory.charge(256usize.saturating_add(crate::metrics::labels_memory(&series.labels).saturating_mul(2))
            .saturating_add(steps_bytes)).map_err(StoreError::ResourceExhausted)?;
        let labels = series.labels.iter().filter(|(name, _)| grouped(name)).cloned().collect();
        // A counter that never falls has no reset in any window, so none is scanned for one:
        // overlapping windows would each walk the same samples again.
        let steady = matches!(function, Func::Rate | Func::Increase) && !samples.windows(2).any(|p| p[1].v < p[0].v);
        let mut values = Vec::with_capacity(steps);
        let (mut left, mut right) = (0, 0);
        let mut t = start;
        for index in 0..steps {
            let hi = t - selector.offset;
            let lo = hi - range;
            while left < samples.len() && samples[left].t <= lo { left += 1; }
            right = right.max(left);
            while right < samples.len() && samples[right].t <= hi { right += 1; }
            let window = &samples[left..right];
            values.push(if steady { extrapolated_over(window, lo, hi, true, *function == Func::Rate, false) }
                        else { range_fn(*function, window, lo, hi) });
            if index + 1 != steps { t += step; }
        }
        Ok(Some(Contribution { labels, values }))
    };
    let matchers: Vec<_> = selector.matchers.iter()
        .filter(|m| matches!(m.op, MatchOp::Eq | MatchOp::NotEq) || store_regex_exact(&m.value))
        .cloned().collect();
    let temporary = memory.scoped();
    let contributions = store.map_projected_accounted(
        tenant, first_start.saturating_add(1), last_end, &matchers, &keep, &streamed_memory, reduce,
    ).map_err(|e| e.to_string())?;
    let mut groups: HashMap<Labels, Vec<Accumulator>> = HashMap::new();
    for contribution in contributions.into_iter().flatten() {
        let group = match groups.entry(contribution.labels) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                temporary.charge(512usize.saturating_add(crate::metrics::labels_memory(entry.key()).saturating_mul(4))
                    .saturating_add(steps.saturating_mul(std::mem::size_of::<Accumulator>())))?;
                entry.insert(vec![Accumulator::new(*op); steps])
            }
        };
        // Storage returns original series order, preserving floating-point fold order.
        for (accumulator, value) in group.iter_mut().zip(contribution.values) {
            if let Some(value) = value { accumulator.push(*op, value); }
        }
    }
    let mut sorted_groups: Vec<(String, Labels, Vec<Accumulator>)> = groups.into_iter()
        .map(|(labels, accs)| (labels_key(&labels), labels, accs)).collect();
    sorted_groups.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut output = Vec::with_capacity(sorted_groups.len());
    for (_, labels, accumulators) in sorted_groups {
        let mut points = Vec::new();
        let mut t = start;
        for (index, accumulator) in accumulators.into_iter().enumerate() {
            if let Some(value) = accumulator.finish(*op) {
                memory.charge(64)?;
                points.push((t, value));
            }
            if index + 1 != steps { t += step; }
        }
        if !points.is_empty() {
            memory.charge(512usize.saturating_add(crate::metrics::labels_memory(&labels).saturating_mul(4)))?;
            output.push((labels, points));
        }
    }
    Ok(Some(output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{EngineConfig, MemBucket};

    fn reference(store: &MetricsStore, query: &Query, start: i64, end: i64, step: i64) -> Vec<RangeSeries> {
        let ev = Eval::fetch(store, "t", query, start, end).unwrap();
        let mut out: BTreeMap<String, RangeSeries> = BTreeMap::new();
        let mut t = start;
        while t <= end {
            let Value::Vector(values) = ev.eval(&query.expr, t).unwrap() else { panic!() };
            for e in values { out.entry(labels_key(&e.labels)).or_insert_with(|| (e.labels, Vec::new())).1.push((t, e.v)); }
            let Some(next) = t.checked_add(step) else { break };
            t = next;
        }
        out.into_values().collect()
    }

    fn assert_bits(actual: &[RangeSeries], expected: &[RangeSeries]) {
        assert_eq!(actual.len(), expected.len());
        for ((al, av), (el, ev)) in actual.iter().zip(expected) {
            assert_eq!(al, el); assert_eq!(av.len(), ev.len());
            for ((at, av), (et, ev)) in av.iter().zip(ev) {
                assert_eq!(at, et);
                assert_eq!(av.to_bits(), ev.to_bits(), "actual={av:?}, expected={ev:?}");
            }
        }
    }

    #[test]
    fn prepared_windows_match_generic_groups_gaps_offsets_and_special_values() {
        let store = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        let bits = [0., -0., 1e16, 1., -1e16, f64::INFINITY, f64::NEG_INFINITY,
            f64::from_bits(0x7ff8_0000_0000_0123), f64::from_bits(STALE_NAN_BITS)];
        let rows: Vec<_> = (0..6).map(|i| SeriesData {
            labels: vec![("__name__".into(), format!("m{}", i%2)), ("group".into(), (i%2).to_string()), ("id".into(), i.to_string())],
            samples: (-2..8).filter(|j| (j+i)%4 != 0).map(|j| Sample { t: j * 10_000, v: bits[((j+2+i) as usize)%bits.len()] }).collect(),
        }).collect();
        store.append("t", &rows);
        for stage in 0..3 {
            if stage != 0 { store.flush("t").unwrap(); }
            for outer in ["sum", "avg", "min", "max", "count"] {
                for inner in ["avg_over_time", "min_over_time", "last_over_time", "rate", "increase"] {
                    for group in ["by (group)", "without (id)", "by (__name__)"] {
                        for offset in ["", " offset 10s", " offset -10s"] {
                            let query = parse(&format!("{outer} {group} ({inner}({{__name__=~\"m[01]\"}}[25s]{offset}))")).unwrap();
                            let expected = reference(&store, &query, 0, 80_000, 10_000);
                            let actual = evaluate(&store, "t", &query, 0, 80_000, 10_000, &store.query_memory()).unwrap().unwrap();
                            assert_bits(&actual, &expected);
                        }
                    }
                }
            }
            if stage == 1 { store.append("t", &rows); }
        }
    }

    #[test]
    fn prepared_rate_ratios_match_groups_and_steps() {
        let store = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        let mut rows = Vec::new();
        for (name, job, samples) in [
            ("failed", "api", vec![(0, 7.), (10, 9.), (20, 0.), (30, 1.), (70, 1.), (80, 1.)]),
            ("total", "api", vec![(10, 0.), (20, 0.), (40, 6.), (50, 8.), (70, 8.), (80, 8.)]),
            ("failed", "left_only", vec![(0, 0.), (10, 1.)]),
            ("total", "right_only", vec![(0, 0.), (10, 1.)]),
        ] {
            rows.push(SeriesData { labels: vec![("__name__".into(), name.into()), ("job".into(), job.into())],
                samples: samples.into_iter().map(|(s, v)| Sample { t: s * 1000, v }).collect() });
        }
        store.append("t", &rows);
        let check = |source: &str| {
            let query = parse(source).unwrap();
            let expected = reference(&store, &query, 0, 90_000, 10_000);
            let actual = evaluate(&store, "t", &query, 0, 90_000, 10_000, &store.query_memory()).unwrap().unwrap();
            assert_bits(&actual, &expected);
            actual
        };
        for flushed in [false, true] {
            if flushed { store.flush("t").unwrap(); }
            let result = check("sum by (job) (rate(failed[25s])) / sum by (job) (rate(total[25s]))");
            assert_eq!(result.len(), 1);
            assert!(result[0].1.iter().any(|(_, v)| v.is_infinite()));
            assert!(result[0].1.iter().any(|(_, v)| v.is_nan()));
            check("sum(rate(failed[20s] offset 10s)) / sum(rate(total[35s]))");
        }
    }

    #[test]
    fn prepared_quantiles_match_generic_over_resets_gaps_and_odd_buckets() {
        let store = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        // Two jobs of two instances; one counter resets, one bucket starts late, one job
        // lacks +Inf, and one series has a bound that is not a number.
        let mut rows = Vec::new();
        for (job, bounds) in [("a", &["0.1", "1", "+Inf", "x"][..]), ("b", &["0.5", "2"][..])] {
            for inst in 0..2i64 {
                for (b, le) in bounds.iter().enumerate() {
                    let samples = (0..12i64).filter(|j| !(b == 1 && inst == 1 && *j < 4)).map(|j| {
                        let grown = ((b as i64 + 1) * (j + 1) * (inst + 2)) as f64;
                        Sample { t: j * 10_000, v: if job == "a" && inst == 0 && j >= 7 { grown - 30. } else { grown } }
                    }).collect();
                    rows.push(SeriesData { samples, labels: vec![("__name__".into(), "h_bucket".into()), ("inst".into(), inst.to_string()),
                        ("job".into(), job.into()), ("le".into(), le.to_string())] });
                }
            }
        }
        store.append("t", &rows);
        for flushed in [false, true] {
            if flushed { store.flush("t").unwrap(); }
            for phi in ["0.5", "0.99", "2"] {
                for group in ["by (le)", "by (le, job)", "without (inst)", "by (job)"] {
                    for function in ["rate", "increase"] {
                        let query = parse(&format!("histogram_quantile({phi}, sum {group} ({function}(h_bucket[35s])))")).unwrap();
                        let expected = reference(&store, &query, 0, 120_000, 10_000);
                        let actual = evaluate(&store, "t", &query, 0, 120_000, 10_000, &store.query_memory()).unwrap().unwrap();
                        assert_bits(&actual, &expected);
                        assert!(group == "by (job)" || !actual.is_empty());
                    }
                }
            }
        }
    }

    #[test]
    fn prepared_windows_charge_groups_and_release_failed_queries() {
        let store = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        store.append("t", &[SeriesData { labels: vec![("__name__".into(), "m".into())],
            samples: vec![Sample { t: 0, v: 3. }, Sample { t: 1000, v: 5. }] }]);
        let query = parse("avg(avg_over_time(m[2s]))").unwrap();
        for flushed in [false, true] {
            if flushed { store.flush("t").unwrap(); }
            let budget = crate::resources::Budget::new(128);
            let memory = QueryMemory::new(budget.clone());
            assert!(evaluate(&store, "t", &query, 1000, 1000, 1000, &memory).is_err());
            drop(memory);
            assert_eq!(budget.used(), 0);
        }
    }

    #[test]
    fn prepared_windows_preserve_finite_cancellation_and_signed_zero() {
        for values in [[1e16, 1., -1e16], [-0., -0., -0.], [0., -0., 0.]] {
            let store = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
            store.append("t", &values.iter().enumerate().map(|(i, &v)| SeriesData {
                labels: vec![("__name__".into(), "m".into()), ("id".into(), i.to_string())],
                samples: vec![Sample { t: 0, v }, Sample { t: 1000, v }],
            }).collect::<Vec<_>>());
            store.flush("t").unwrap();
            for outer in ["sum", "avg", "min", "max"] {
                let q = parse(&format!("{outer}(avg_over_time(m[2s]))")).unwrap();
                let expected = reference(&store, &q, 0, 2000, 1000);
                let actual = evaluate(&store, "t", &q, 0, 2000, 1000, &store.query_memory()).unwrap().unwrap();
                assert_bits(&actual, &expected);
            }
        }
    }

    #[test]
    fn streamed_windows_fit_when_retained_sample_matrix_exceeds_budget() {
        let store = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        let rows: Vec<_> = (0..64).map(|i| SeriesData {
            labels: vec![("__name__".into(), "m".into()), ("id".into(), format!("{i:03}"))],
            samples: (0..256).map(|j| Sample { t: j * 1000, v: (i+j) as f64 }).collect(),
        }).collect();
        // Two objects: the window is reduced without first merging them into one matrix.
        for half in [0..128, 128..256] {
            store.append("t", &rows.iter().map(|row| SeriesData { labels: row.labels.clone(), samples: row.samples[half.clone()].to_vec() }).collect::<Vec<_>>());
            store.flush("t").unwrap();
        }
        let budget = crate::resources::Budget::new(512 << 10);
        let memory = QueryMemory::new(budget.clone());
        assert!(store.select_accounted("t", -45_000, 255_000, &[LabelMatcher::eq("__name__", "m")], &memory).is_err());
        drop(memory);
        assert_eq!(budget.used(), 0);
        let memory = QueryMemory::new(budget.clone());
        let query = parse("avg(avg_over_time(m[5m]))").unwrap();
        let result = evaluate(&store, "t", &query, 255_000, 255_000, 1000, &memory).unwrap().unwrap();
        assert_eq!(result, vec![(Vec::new(), vec![(255_000, 159.)])]);
        assert!(budget.used() < 1024, "only final output remains charged");
        drop(memory);
        assert_eq!(budget.used(), 0);
    }

}
