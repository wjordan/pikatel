use super::*;
use crate::storage::StoreError;

struct Contribution {
    labels: Labels,
    values: Vec<Option<f64>>,
    in_subset: bool,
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
    if let Expr::Bin { op: BinOp::Div, matching: None, lhs, rhs, .. } = &q.expr
        && is_sum_rate(lhs) && is_sum_rate(rhs)
    {
        let denominators = memory.scoped();
        if let Some(extra) = numerator_subset(q, lhs, rhs) {
            let Some([right, left]) = aggregate_parts(store, tenant, q, rhs, start, end, step, Some(&extra), [&denominators, memory])?
                else { return Ok(None) };
            return Ok(Some(divide_rates(left, right)));
        }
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

/// When both sides group alike and read the same window, and the numerator's selector only
/// adds matchers to the denominator's, its series are a subset that one read can serve.
fn numerator_subset(q: &Query, lhs: &Expr, rhs: &Expr) -> Option<Vec<LabelMatcher>> {
    fn parts<'a>(q: &'a Query, e: &'a Expr) -> Option<(bool, &'a [String], &'a SelSpec)> {
        let Expr::Agg { without, labels, expr, .. } = e else { return None };
        let Expr::Call(_, args) = expr.as_ref() else { return None };
        let [Expr::Sel(id)] = args.as_slice() else { return None };
        Some((*without, labels, &q.sels[*id]))
    }
    let ((lw, lby, l), (rw, rby, r)) = (parts(q, lhs)?, parts(q, rhs)?);
    if lw != rw || lby != rby || l.range != r.range || l.offset != r.offset
        || !r.matchers.iter().all(|m| l.matchers.contains(m)) { return None; }
    Some(l.matchers.iter().filter(|m| !r.matchers.contains(m)).cloned().collect())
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
    Ok(aggregate_parts(store, tenant, q, expr, start, end, step, None, [memory, memory])?.map(|[all, _]| all))
}

/// `[all series, the series that also match subset]`, from one read; outputs charge their own memory.
fn aggregate_parts(
    store: &MetricsStore, tenant: &str, q: &Query, expr: &Expr, start: i64, end: i64, step: i64,
    subset: Option<&[LabelMatcher]>, outputs: [&QueryMemory; 2],
) -> Result<Option<[Vec<RangeSeries>; 2]>, String> {
    let memory = outputs[1];
    let Expr::Agg { op, param: None, without, labels: by, expr } = expr else { return Ok(None) };
    if !matches!(op, AggOp::Sum | AggOp::Avg | AggOp::Min | AggOp::Max | AggOp::Count) { return Ok(None); }
    let Expr::Call(function, args) = expr.as_ref() else { return Ok(None) };
    let [Expr::Sel(id)] = args.as_slice() else { return Ok(None) };
    let selector = &q.sels[*id];
    let Some(range) = selector.range else { return Ok(None) };
    if step <= 0 { return Err("range query step must be positive".into()); }
    if start > end { return Ok(Some([Vec::new(), Vec::new()])); }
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
    let compiled: Vec<_> = subset.unwrap_or_default().iter().map(crate::metrics::CompiledMatcher::new).collect();
    let kept = |name: &str| grouped(name) || subset.unwrap_or_default().iter().any(|m| m.name == name);
    let reduce = |series: SeriesData| -> Result<Option<Contribution>, StoreError> {
        let has_stale = series.samples.iter().any(|sample| sample.v.to_bits() == STALE_NAN_BITS);
        let _filtered = if has_stale { Some(streamed_memory.reserve(series.samples.len().saturating_mul(std::mem::size_of::<Sample>()))
            .map_err(StoreError::ResourceExhausted)?) } else { None };
        let samples = if has_stale {
            std::borrow::Cow::Owned(series.samples.iter().filter(|sample| sample.v.to_bits() != STALE_NAN_BITS).copied().collect::<Vec<_>>())
        } else { std::borrow::Cow::Borrowed(series.samples.as_slice()) };
        if samples.is_empty() { return Ok(None); }
        streamed_memory.charge(256usize.saturating_add(crate::metrics::labels_memory(&series.labels).saturating_mul(2))
            .saturating_add(steps_bytes)).map_err(StoreError::ResourceExhausted)?;
        let mut labels = series.labels; // already projected to the grouping and subset labels
        let in_subset = subset.is_some() && compiled.iter().all(|m| m.matches_labels(&labels));
        if subset.is_some() { labels.retain(|(name, _)| grouped(name)); }
        // Counter resets are found once, not by every overlapping window walking its samples.
        let counter = matches!(function, Func::Rate | Func::Increase);
        let resets: Vec<usize> = if counter { (1..samples.len()).filter(|&i| samples[i].v < samples[i - 1].v).collect() } else { Vec::new() };
        let mut values = Vec::with_capacity(steps);
        let (mut left, mut right, mut first_reset, mut end_reset) = (0, 0, 0, 0);
        let mut t = start;
        for index in 0..steps {
            let hi = t - selector.offset;
            let lo = hi - range;
            while left < samples.len() && samples[left].t <= lo { left += 1; }
            right = right.max(left);
            while right < samples.len() && samples[right].t <= hi { right += 1; }
            let window = &samples[left..right];
            values.push(if counter {
                // A reset at i lies inside the window when left < i < right.
                while first_reset < resets.len() && resets[first_reset] <= left { first_reset += 1; }
                end_reset = end_reset.max(first_reset);
                while end_reset < resets.len() && resets[end_reset] < right { end_reset += 1; }
                let inside = resets[first_reset..end_reset].iter().map(|&i| samples[i - 1].v);
                extrapolated_over(window, lo, hi, true, *function == Func::Rate, inside)
            } else { range_fn(*function, window, lo, hi) });
            if index + 1 != steps { t += step; }
        }
        Ok(Some(Contribution { labels, values, in_subset }))
    };
    let temporary = memory.scoped();
    let contributions = store.map_projected_accounted(
        tenant, first_start.saturating_add(1), last_end, &selector.matchers, &kept, &streamed_memory, reduce,
    ).map_err(|e| e.to_string())?;
    let mut groups: [HashMap<Labels, Vec<Accumulator>>; 2] = [HashMap::new(), HashMap::new()];
    let fold = |groups: &mut HashMap<Labels, Vec<Accumulator>>, labels: Labels, values: &[Option<f64>]| -> Result<(), String> {
        let group = match groups.entry(labels) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                temporary.charge(512usize.saturating_add(crate::metrics::labels_memory(entry.key()).saturating_mul(4))
                    .saturating_add(steps.saturating_mul(std::mem::size_of::<Accumulator>())))?;
                entry.insert(vec![Accumulator::new(*op); steps])
            }
        };
        // Storage returns series in label order whatever the projection, so a subset folds
        // in the order its own read would give.
        for (accumulator, value) in group.iter_mut().zip(values) {
            if let Some(value) = value { accumulator.push(*op, *value); }
        }
        Ok(())
    };
    for contribution in contributions.into_iter().flatten() {
        if contribution.in_subset { fold(&mut groups[1], contribution.labels.clone(), &contribution.values)?; }
        fold(&mut groups[0], contribution.labels, &contribution.values)?;
    }
    let mut parts = [Vec::new(), Vec::new()];
    for ((groups, memory), output) in groups.into_iter().zip(outputs).zip(&mut parts) {
        let mut sorted_groups: Vec<(String, Labels, Vec<Accumulator>)> = groups.into_iter()
            .map(|(labels, accs)| (labels_key(&labels), labels, accs)).collect();
        sorted_groups.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for (_, labels, accumulators) in sorted_groups {
            let mut points = Vec::new();
            let mut t = start;
            for (index, accumulator) in accumulators.into_iter().enumerate() {
                if let Some(value) = accumulator.finish(*op) { points.push((t, value)); }
                if index + 1 != steps { t += step; }
            }
            if !points.is_empty() {
                memory.charge(512usize.saturating_add(crate::metrics::labels_memory(&labels).saturating_mul(4))
                    .saturating_add(points.len().saturating_mul(64)))?;
                output.push((labels, points));
            }
        }
    }
    Ok(Some(parts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{EngineConfig, MemBucket};

    use super::super::tests::{assert_range_bits, generic_range};

    fn check(store: &MetricsStore, source: &str, end: i64, step: i64) -> Vec<RangeSeries> {
        let query = parse(source).unwrap();
        let ev = Eval::fetch(store, "t", &query, 0, end).unwrap();
        let expected = generic_range(&ev, 0, end, step);
        let actual = evaluate(store, "t", &query, 0, end, step, &store.query_memory()).unwrap().unwrap();
        assert_range_bits(&actual, &expected);
        actual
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
            if stage == 1 { store.flush("t").unwrap(); }
            if stage == 2 { store.append("t", &rows); }
            for source in [
                "sum by (group) (avg_over_time({__name__=~\"m[01]\"}[25s]))",
                "avg without (id) (min_over_time(m1[25s] offset 10s))",
                "min by (__name__) (last_over_time({__name__=~\"m[01]\"}[25s] offset -10s))",
                "max by (__name__) (rate({__name__=~\"m[01]\"}[25s]))",
                "count(increase(m0[25s]))",
            ] {
                check(&store, source, 80_000, 10_000);
            }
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
        for flushed in [false, true] {
            if flushed { store.flush("t").unwrap(); }
            let result = check(&store, "sum by (job) (rate(failed[25s])) / sum by (job) (rate(total[25s]))", 90_000, 10_000);
            assert_eq!(result.len(), 1);
            assert!(result[0].1.iter().any(|(_, v)| v.is_infinite()));
            assert!(result[0].1.iter().any(|(_, v)| v.is_nan()));
            check(&store, "sum(rate(failed[20s] offset 10s)) / sum(rate(total[35s]))", 90_000, 10_000);
        }
    }

    #[test]
    fn subset_ratios_from_one_read_match_generic() {
        let store = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        let rows: Vec<_> = (0..12).map(|i: i64| {
            let mut labels = vec![("__name__".into(), "req".into()), ("job".into(), ["a", "b"][i as usize % 2].into())];
            if i % 5 != 4 { labels.push(("code".into(), ["200", "500", "503", "404"][i as usize % 4].into())); }
            labels.push(("zone".into(), (i / 3).to_string()));
            SeriesData { labels, samples: (0..10).map(|j| Sample { t: j * 10_000, v: ((j * (i + 1)) % 23) as f64 * 0.1 }).collect() }
        }).collect();
        store.append("t", &rows);
        for stage in 0..3 {
            if stage == 1 { store.flush("t").unwrap(); }
            if stage == 2 { store.append("t", &rows.iter().map(|r| SeriesData { labels: r.labels.clone(),
                samples: r.samples.iter().map(|s| Sample { t: s.t + 100_000, v: s.v }).collect() }).collect::<Vec<_>>()); }
            for source in [
                "sum by (job) (rate(req{code=~\"5..\"}[25s])) / sum by (job) (rate(req[25s]))",
                "sum(rate(req{code!=\"200\",zone=~\"[12]\"}[25s] offset 5s)) / sum(rate(req{zone=~\"[12]\"}[25s] offset 5s))",
                "sum by (code) (rate(req{code=~\"5..\"}[25s])) / sum by (code) (rate(req[25s]))",
                "sum without (zone) (rate(req{code=\"\"}[25s])) / sum without (zone) (rate(req[25s]))",
                "sum(rate({__name__=\"req\",job=\"a\"}[25s])) / sum(rate({job=\"a\"}[25s]))",
            ] {
                let query = parse(source).unwrap();
                let Expr::Bin { lhs, rhs, .. } = &query.expr else { panic!() };
                assert!(numerator_subset(&query, lhs, rhs).is_some());
                check(&store, source, 190_000, 10_000);
            }
        }
    }

    #[test]
    fn prepared_rates_match_generic_with_several_resets_per_window() {
        let store = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        let samples = (0..40).map(|i| Sample { t: i * 1000, v: (i % 7 * 3 + i % 3) as f64 + 0.1 }).collect();
        store.append("t", &[SeriesData { labels: vec![("__name__".into(), "c".into())], samples }]);
        store.flush("t").unwrap();
        for source in ["sum(rate(c[9s]))", "sum(increase(c[20s]))", "sum(rate(c[3s] offset 2s))"] {
            check(&store, source, 45_000, 1000);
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
            for source in [
                "histogram_quantile(0.5, sum by (le) (rate(h_bucket[35s])))",
                "histogram_quantile(0.99, sum by (le, job) (increase(h_bucket[35s])))",
                "histogram_quantile(2, sum without (inst) (rate(h_bucket[35s])))",
            ] {
                assert!(!check(&store, source, 120_000, 10_000).is_empty());
            }
            assert!(check(&store, "histogram_quantile(0.5, sum by (job) (rate(h_bucket[35s])))", 120_000, 10_000).is_empty());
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
                check(&store, &format!("{outer}(avg_over_time(m[2s]))"), 2_000, 1_000);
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
