use super::*;

fn constant(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Num(value) => Some(*value),
        Expr::Neg(expr) => Some(-constant(expr)?),
        Expr::Bin { op, lhs, rhs, .. } => {
            let (value, keep) = op.apply(constant(lhs)?, constant(rhs)?);
            Some(if op.is_cmp() { if keep { 1.0 } else { 0.0 } } else { value })
        }
        _ => None,
    }
}

pub(super) fn evaluate(ev: &Eval<'_>, start: i64, end: i64, step: i64) -> Result<Option<Vec<RangeSeries>>, String> {
    let Expr::Bin { op, ret_bool, lhs, rhs } = &ev.q.expr else { return Ok(None) };
    if !op.is_cmp() { return Ok(None); }
    let (id, scalar, reversed) = match (lhs.as_ref(), rhs.as_ref()) {
        (Expr::Sel(id), rhs) => match constant(rhs) {
            Some(value) => (*id, value, false), None => return Ok(None),
        },
        (lhs, Expr::Sel(id)) => match constant(lhs) {
            Some(value) => (*id, value, true), None => return Ok(None),
        },
        _ => return Ok(None),
    };
    if ev.q.sels[id].range.is_some() { return Ok(None); }
    if step <= 0 { return Err("range query step must be positive".into()); }
    let _workspace = ev.memory.reserve(ev.data[id].len().saturating_mul(128))?;
    let offset = ev.q.sels[id].offset as i128;
    let block_points = (((end as i128 - start as i128) / step as i128 + 1).clamp(1, 64)) as usize;
    let chunks = crate::query_parallel::map_chunks(&ev.data[id], 128, &ev.memory, |chunk| {
        let mut output = Vec::new();
        for series in chunk {
            let mut cursor = 0usize;
            let mut points = Vec::new();
            let mut t = start;
            while t <= end {
                let ts = t as i128 - offset;
                while cursor < series.samples.len() && series.samples[cursor].t as i128 <= ts { cursor += 1; }
                if let Some(index) = cursor.checked_sub(1) {
                    let sample = series.samples[index];
                    // Choose the latest point before testing staleness; a marker suppresses older values.
                    if sample.t as i128 > ts - LOOKBACK_MS as i128 && sample.v.to_bits() != STALE_NAN_BITS {
                        let (_, keep) = if reversed { op.apply(scalar, sample.v) } else { op.apply(sample.v, scalar) };
                        if keep || *ret_bool {
                            if points.len() == points.capacity() {
                                let grow = points.capacity().max(block_points);
                                ev.memory.charge(grow.saturating_mul(32))?;
                                points.reserve_exact(grow);
                            }
                            points.push((t, if *ret_bool { if keep { 1.0 } else { 0.0 } } else { sample.v }));
                        }
                    }
                }
                let Some(next) = t.checked_add(step) else { break };
                t = next;
            }
            if points.is_empty() { continue; }
            ev.memory.charge(512usize.saturating_add(crate::metrics::labels_memory(&series.labels).saturating_mul(4)))?;
            let labels = if *ret_bool { drop_name(series.labels.clone()) } else { series.labels.clone() };
            let key = labels_key(&labels);
            output.push((key, (labels, points)));
        }
        Ok(output)
    })?;
    let mut output: BTreeMap<String, RangeSeries> = BTreeMap::new();
    for (key, (labels, points)) in chunks.into_iter().flatten() {
        match output.entry(key) {
            std::collections::btree_map::Entry::Vacant(entry) => { entry.insert((labels, points)); }
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                let previous = &mut entry.get_mut().1;
                let _merging = ev.memory.reserve(previous.capacity().saturating_add(points.capacity()).saturating_mul(16))?;
                previous.extend(points);
                previous.sort_by_key(|point| point.0);
                if previous.windows(2).any(|pair| pair[0].0 == pair[1].0) {
                    return Err("vector cannot contain metrics with the same labelset".into());
                }
            }
        }
    }
    Ok(Some(output.into_values().collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::Budget;

    fn series(name: &str, host: &str, samples: &[(i64, f64)]) -> SeriesData {
        SeriesData {
            labels: vec![("__name__".into(), name.into()), ("host".into(), host.into())],
            samples: samples.iter().map(|&(t,v)| Sample { t, v }).collect(),
        }
    }

    fn generic(ev: &Eval<'_>, start: i64, end: i64, step: i64) -> Vec<RangeSeries> {
        let mut output: BTreeMap<String, RangeSeries> = BTreeMap::new();
        let mut t = start;
        while t <= end {
            let Value::Vector(values) = ev.eval(&ev.q.expr, t).unwrap() else { panic!("vector expected") };
            for e in values { output.entry(labels_key(&e.labels)).or_insert_with(|| (e.labels, Vec::new())).1.push((t,e.v)); }
            let Some(next) = t.checked_add(step) else { break };
            t = next;
        }
        output.into_values().collect()
    }

    fn assert_bits(actual: &[RangeSeries], expected: &[RangeSeries]) {
        assert_eq!(actual.len(), expected.len());
        for ((al, ap), (el, ep)) in actual.iter().zip(expected) {
            assert_eq!(al, el); assert_eq!(ap.len(), ep.len());
            for ((at,av), (et,ev)) in ap.iter().zip(ep) { assert_eq!(at,et); assert_eq!(av.to_bits(),ev.to_bits()); }
        }
    }

    #[test]
    fn comparisons_match_generic_with_gaps_staleness_nan_offsets_and_bool() {
        let data = vec![
            series("probe", "z", &[(-300_000, 2.), (0, 0.), (30_000, -0.), (60_000, 3.),
                (75_000, f64::from_bits(STALE_NAN_BITS)), (110_000, f64::NAN), (440_000, 4.)]),
            series("probe", "a", &[(-300_001, 9.), (10_000, -2.), (40_000, f64::INFINITY), (450_000, f64::NEG_INFINITY)]),
        ];
        for operator in [">", "<", ">=", "<=", "==", "!="] {
            for boolean in ["", " bool"] {
                for offset in ["", " offset 15s", " offset -15s"] {
                    for source in [format!("probe{offset} {operator}{boolean} (1 + 1)"), format!("-2 {operator}{boolean} probe{offset}")] {
                        let q = parse(&source).unwrap();
                        let budget = Budget::new(8 << 20);
                        let ev = Eval { q: &q, data: vec![data.clone()], memory: QueryMemory::new(budget.clone()), _workspace: None };
                        let expected = generic(&ev, 0, 780_000, 15_000);
                        assert_bits(&evaluate(&ev, 0, 780_000, 15_000).unwrap().unwrap(), &expected);
                        drop(ev);
                        assert_eq!(budget.used(), 0);
                    }
                }
            }
        }
    }

    #[test]
    fn chunked_thresholds_keep_deterministic_series_order() {
        let q = parse("probe >= bool 2").unwrap();
        let data = (0..384).rev().map(|i| series("probe", &format!("h{i}"), &[(0, i as f64), (1_000, -1.), (2_000, 3.)])).collect();
        let budget = Budget::new(32 << 20);
        let ev = Eval { q: &q, data: vec![data], memory: QueryMemory::new(budget.clone()), _workspace: None };
        assert_bits(&evaluate(&ev, 0, 3_000, 1_000).unwrap().unwrap(), &generic(&ev, 0, 3_000, 1_000));
        drop(ev);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn bool_name_collisions_merge_disjoint_points_and_reject_overlaps() {
        let q = parse("{__name__=~\"a|b\"} > bool 0").unwrap();
        let mut ev = Eval { q: &q, data: vec![vec![series("a", "h", &[(0,1.)]), series("b", "h", &[(300_000,2.)])]],
            memory: QueryMemory::new(Budget::new(1 << 20)), _workspace: None };
        assert_bits(&evaluate(&ev, 0, 300_000, 300_000).unwrap().unwrap(), &generic(&ev, 0, 300_000, 300_000));
        ev.data[0][1].samples[0].t = 0;
        assert!(evaluate(&ev, 0, 0, 1).unwrap_err().contains("same labelset"));
    }

    #[test]
    fn bounded_output_and_timestamp_edges() {
        let q = parse("probe > 0").unwrap();
        let budget = Budget::new(128);
        let ev = Eval { q: &q, data: vec![vec![series("probe", "h", &[(0,1.)])]], memory: QueryMemory::new(budget.clone()), _workspace: None };
        assert!(evaluate(&ev, 0, 0, 1).unwrap_err().starts_with("resource exhausted:"));
        drop(ev); assert_eq!(budget.used(), 0);
        for source in ["probe > 0", "probe offset -1s > 0", "probe offset 1s > 0"] {
            let q = parse(source).unwrap();
            let ev = Eval { q: &q, data: vec![vec![series("probe", "h", &[(i64::MIN,1.), (i64::MAX,2.)])]],
                memory: QueryMemory::new(Budget::new(1 << 20)), _workspace: None };
            assert!(evaluate(&ev, i64::MAX - 1, i64::MAX, 1).is_ok());
            assert!(evaluate(&ev, i64::MIN, i64::MIN + 1, 1).is_ok());
            assert!(evaluate(&ev, 0, 1, 0).is_err());
        }
        let q = parse("probe > time()").unwrap();
        let ev = Eval { q: &q, data: vec![], memory: QueryMemory::new(Budget::new(1024)), _workspace: None };
        assert!(evaluate(&ev, 0, 1, 1).unwrap().is_none());
    }
}
