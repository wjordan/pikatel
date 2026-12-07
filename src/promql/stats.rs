//! Pure-Rust statistical, regression, and smoothing helpers for PromQL and MetricsQL extensions.

use crate::metrics::Sample;

/// Linearly interpolated quantile matching Prometheus R-7 semantics (`rank = phi * (n - 1)`).
/// Non-NaN values (including infinities) are ordered; returns `NaN` when none exist or `phi` is NaN.
pub(super) fn quantile(phi: f64, values: &[f64]) -> f64 {
    if phi.is_nan() {
        return f64::NAN;
    }
    if phi < 0.0 {
        return f64::NEG_INFINITY;
    }
    if phi > 1.0 {
        return f64::INFINITY;
    }
    let mut vals: Vec<f64> = values.iter().copied().filter(|v| !v.is_nan()).collect();
    if vals.is_empty() {
        return f64::NAN;
    }
    vals.sort_by(f64::total_cmp);
    quantile_sorted(phi, &vals)
}

/// Quantile over a non-empty slice already sorted with `f64::total_cmp` and free of NaNs.
pub(super) fn quantile_sorted(phi: f64, sorted: &[f64]) -> f64 {
    if phi.is_nan() || sorted.is_empty() {
        return f64::NAN;
    }
    if phi < 0.0 {
        return f64::NEG_INFINITY;
    }
    if phi > 1.0 {
        return f64::INFINITY;
    }
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let rank = phi * (n - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    if lo == hi || sorted[lo] == sorted[hi] {
        return sorted[lo];
    }
    let weight = rank - lo as f64;
    sorted[lo] * (1.0 - weight) + sorted[hi] * weight
}

/// Unscaled median absolute deviation: `median(|x_i - median(x)|)` (Prometheus `mad_over_time`).
pub(super) fn mad(values: &[f64]) -> f64 {
    let mut vals: Vec<f64> = values.iter().copied().filter(|v| !v.is_nan()).collect();
    if vals.is_empty() {
        return f64::NAN;
    }
    vals.sort_by(f64::total_cmp);
    let med = quantile_sorted(0.5, &vals);
    if !med.is_finite() {
        return f64::NAN;
    }
    for v in &mut vals {
        *v = (*v - med).abs();
    }
    vals.sort_by(f64::total_cmp);
    quantile_sorted(0.5, &vals)
}

/// Median and unscaled MAD over non-NaN values; returns `(NaN, NaN)` if none exist.
pub(super) fn median_and_mad(values: &[f64]) -> (f64, f64) {
    let mut vals: Vec<f64> = values.iter().copied().filter(|v| !v.is_nan()).collect();
    if vals.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    vals.sort_by(f64::total_cmp);
    let med = quantile_sorted(0.5, &vals);
    if !med.is_finite() {
        return (med, f64::NAN);
    }
    for v in &mut vals {
        *v = (*v - med).abs();
    }
    vals.sort_by(f64::total_cmp);
    (med, quantile_sorted(0.5, &vals))
}

/// First and third quartiles `(q25, q75)` over non-NaN values.
pub(super) fn quartiles(values: &[f64]) -> (f64, f64) {
    let mut vals: Vec<f64> = values.iter().copied().filter(|v| !v.is_nan()).collect();
    if vals.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    vals.sort_by(f64::total_cmp);
    (quantile_sorted(0.25, &vals), quantile_sorted(0.75, &vals))
}

/// Population mean and variance via Welford's one-pass algorithm for numerical stability.
/// Any NaN or infinity propagates as NaN variance, matching Prometheus `stddev`/`stdvar`.
pub(super) fn mean_and_var(values: impl IntoIterator<Item = f64>) -> (f64, f64) {
    let (mut n, mut mean, mut m2) = (0usize, 0.0, 0.0);
    for x in values {
        n += 1;
        let delta = x - mean;
        mean += delta / n as f64;
        let delta2 = x - mean;
        m2 += delta * delta2;
    }
    if n == 0 {
        (f64::NAN, f64::NAN)
    } else {
        (mean, (m2 / n as f64).max(0.0))
    }
}

/// Ordinary least squares slope (per second) and intercept evaluated at `intercept_ms`.
pub(super) fn linear_regression(samples: &[Sample], intercept_ms: i64) -> Option<(f64, f64)> {
    let n = samples.len();
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    for s in samples {
        sum_x += (s.t as i128 - intercept_ms as i128) as f64 / 1000.0;
        sum_y += s.v;
    }
    let (mx, my) = (sum_x / nf, sum_y / nf);
    let (mut cov, mut var_x) = (0.0, 0.0);
    for s in samples {
        let dx = (s.t as i128 - intercept_ms as i128) as f64 / 1000.0 - mx;
        cov += dx * (s.v - my);
        var_x += dx * dx;
    }
    let slope = cov / var_x;
    let intercept = my - slope * mx;
    Some((slope, intercept))
}

/// Prometheus `holt_winters` / `double_exponential_smoothing` over `samples`.
pub(super) fn double_exponential_smoothing(samples: &[Sample], sf: f64, tf: f64) -> Result<Option<f64>, String> {
    if !(sf > 0.0 && sf < 1.0) {
        return Err(format!("invalid smoothing factor {sf}: expected 0 < sf < 1"));
    }
    if !(tf > 0.0 && tf < 1.0) {
        return Err(format!("invalid trend factor {tf}: expected 0 < tf < 1"));
    }
    if samples.len() < 2 {
        return Ok(None);
    }
    let mut s = samples[0].v;
    let mut b = samples[1].v - samples[0].v;
    for sample in &samples[1..] {
        let next_s = sf * sample.v + (1.0 - sf) * (s + b);
        b = tf * (next_s - s) + (1.0 - tf) * b;
        s = next_s;
    }
    Ok(Some(s))
}

/// MetricsQL `zscore_over_time`: `(last - mean) / stddev`, returning `0` when `stddev == 0`.
pub(super) fn zscore_over_time(samples: &[Sample]) -> Option<f64> {
    let last = samples.last()?.v;
    let (mean, var) = mean_and_var(samples.iter().map(|s| s.v));
    let sd = var.sqrt();
    if sd == 0.0 {
        Some(if last.is_nan() { f64::NAN } else { 0.0 })
    } else {
        Some((last - mean) / sd)
    }
}

/// Prometheus `changes(m[d])`: count of value changes between consecutive samples.
pub(super) fn changes(samples: &[Sample]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let count = samples
        .windows(2)
        .filter(|p| p[0].v != p[1].v && !(p[0].v.is_nan() && p[1].v.is_nan()))
        .count();
    Some(count as f64)
}

/// Prometheus `resets(m[d])`: count of value decreases between consecutive samples.
pub(super) fn resets(samples: &[Sample]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    Some(samples.windows(2).filter(|p| p[1].v < p[0].v).count() as f64)
}

/// MetricsQL `share_gt_over_time` / `share_le_over_time`.
pub(super) fn share_cmp(samples: &[Sample], limit: f64, gt: bool) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let hits = samples
        .iter()
        .filter(|s| if gt { s.v > limit } else { s.v <= limit })
        .count();
    Some(hits as f64 / samples.len() as f64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RangeOp {
    SmoothExponential,
    RangeAvg,
    RangeMin,
    RangeMax,
    RangeMedian,
    RangeQuantile,
    RangeStddev,
    RunningSum,
    RunningAvg,
    RunningMin,
    RunningMax,
}

/// Applies a MetricsQL range-series transform across one series' `(step_idx, value)` sequence.
pub(super) fn apply_range_transform(
    op: RangeOp,
    param: Option<f64>,
    points: &[(usize, f64)],
) -> Result<Vec<(usize, f64)>, String> {
    if points.is_empty() {
        return Ok(Vec::new());
    }
    match op {
        RangeOp::SmoothExponential => {
            let sf = param.unwrap_or(f64::NAN);
            if !(sf > 0.0 && sf <= 1.0) {
                return Err(format!("invalid smoothing factor {sf}: expected 0 < sf <= 1"));
            }
            let mut out = Vec::with_capacity(points.len());
            let mut prev: Option<f64> = None;
            for &(idx, v) in points {
                if v.is_nan() {
                    out.push((idx, f64::NAN));
                } else {
                    let s = match prev {
                        None => v,
                        Some(p) => sf * v + (1.0 - sf) * p,
                    };
                    prev = Some(s);
                    out.push((idx, s));
                }
            }
            Ok(out)
        }
        RangeOp::RunningSum | RangeOp::RunningAvg | RangeOp::RunningMin | RangeOp::RunningMax => {
            let mut out = Vec::with_capacity(points.len());
            let (mut sum, mut count) = (0.0, 0usize);
            let mut extremum = f64::NAN;
            for &(idx, v) in points {
                let y = if v.is_nan() {
                    f64::NAN
                } else {
                    match op {
                        RangeOp::RunningSum => {
                            sum += v;
                            sum
                        }
                        RangeOp::RunningAvg => {
                            sum += v;
                            count += 1;
                            sum / count as f64
                        }
                        RangeOp::RunningMin => {
                            if extremum.is_nan() || v < extremum {
                                extremum = v;
                            }
                            extremum
                        }
                        RangeOp::RunningMax => {
                            if extremum.is_nan() || v > extremum {
                                extremum = v;
                            }
                            extremum
                        }
                        _ => unreachable!(),
                    }
                };
                out.push((idx, y));
            }
            Ok(out)
        }
        RangeOp::RangeAvg
        | RangeOp::RangeMin
        | RangeOp::RangeMax
        | RangeOp::RangeMedian
        | RangeOp::RangeQuantile
        | RangeOp::RangeStddev => {
            let vals: Vec<f64> = points.iter().map(|&(_, v)| v).collect();
            let summary = match op {
                RangeOp::RangeAvg => mean_and_var(vals.iter().copied()).0,
                RangeOp::RangeMin => vals.iter().copied().fold(f64::NAN, |m, x| if m > x || m.is_nan() { x } else { m }),
                RangeOp::RangeMax => vals.iter().copied().fold(f64::NAN, |m, x| if m < x || m.is_nan() { x } else { m }),
                RangeOp::RangeMedian => quantile(0.5, &vals),
                RangeOp::RangeQuantile => quantile(param.unwrap_or(f64::NAN), &vals),
                RangeOp::RangeStddev => mean_and_var(vals.iter().copied()).1.sqrt(),
                _ => unreachable!(),
            };
            Ok(points.iter().map(|&(idx, _)| (idx, summary)).collect())
        }
    }
}
