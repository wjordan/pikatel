//! Bounded histogram groups share one time grid and encode exact bucket differences.
//!
//! The envelope is kind 1, member count, sample count, time payload length/data,
//! then `(object series ordinal, value payload length/data)` in increasing bucket order.
//! All integers after the kind byte use unsigned varints. The first value
//! stream stands alone; later payload programs may reference the preceding bucket.

use super::Sample;
use crate::bloom::{append_uvarint, read_uvarint};
use std::collections::BTreeMap;

pub(super) const KIND: u8 = 1;
pub(super) const MAX_GROUP_SERIES: usize = 8;
const MAX_SAMPLES: usize = 1 << 24;
const MAX_EXACT_COUNT: u64 = 1 << 53;

#[derive(Clone, Copy)]
pub(super) struct SeriesRef<'a> {
    pub labels: &'a [(&'a str, &'a str)],
    pub samples: &'a [Sample],
}

/// Returns object ordinals; labels identify candidate families but never establish
/// that their sample values are actually cumulative. Encoding validates that separately.
pub(super) fn plan_groups(series: &[SeriesRef<'_>]) -> Vec<Vec<usize>> {
    let mut families: BTreeMap<Vec<(&str, &str)>, Vec<(f64, usize)>> = BTreeMap::new();
    for (ordinal, s) in series.iter().enumerate() {
        if s.samples.is_empty()
            || !s.labels.iter().any(|&(k, v)| k == "__name__" && v.ends_with("_bucket"))
            || !s.labels.iter().any(|&(k, _)| k == "le") {
            continue;
        }
        let mut name = None;
        let mut bound = None;
        let mut valid = true;
        let mut family = Vec::with_capacity(s.labels.len());
        for &(k, v) in s.labels {
            if k == "__name__" {
                if name.replace(v).is_some() {
                    valid = false;
                }
            }
            if k == "le" {
                if bound.is_some() {
                    valid = false;
                }
                bound = Some(v.parse::<f64>().ok());
            } else {
                family.push((k, v));
            }
        }
        if !valid || !name.is_some_and(|name| name.ends_with("_bucket")) {
            continue;
        }
        let Some(Some(bound)) = bound else { continue };
        if bound.is_nan() || bound == f64::NEG_INFINITY {
            continue;
        }
        family.sort_unstable();
        if family.windows(2).any(|w| w[0].0 == w[1].0) {
            continue;
        }
        families.entry(family).or_default().push((bound, ordinal));
    }
    let mut groups = Vec::new();
    for (_, mut family) in families {
        family.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Numerically equal bounds (including alternative spellings and signed zero)
        // do not identify an unambiguous cumulative sequence.
        if family.windows(2).any(|w| w[0].0 >= w[1].0) {
            continue;
        }
        for group in family.chunks(MAX_GROUP_SERIES) {
            if group.len() >= 2 {
                groups.push(group.iter().map(|(_, ordinal)| *ordinal).collect());
            }
        }
    }
    groups
}

/// A nonnegative integer within 2^53, where the signed conversion is exact.
fn exact_count(v: f64) -> bool {
    (0.0..=MAX_EXACT_COUNT as f64).contains(&v) && !v.is_sign_negative() && v as i64 as f64 == v
}

/// A group must save total bytes and bound the bytes fetched for even its smallest
/// independent member. Limiting member count alone does not bound read amplification.
pub(super) fn worth_grouping(group_bytes: usize, independent_bytes: &[usize]) -> bool {
    if !(2..=MAX_GROUP_SERIES).contains(&independent_bytes.len()) {
        return false;
    }
    let Some(total) = independent_bytes.iter().try_fold(0usize, |sum, &n| sum.checked_add(n)) else {
        return false;
    };
    let smallest = *independent_bytes.iter().min().unwrap();
    group_bytes < total && group_bytes <= smallest.saturating_mul(MAX_GROUP_SERIES)
}

/// Returns no group for unaligned, nonintegral, negative, or noncumulative samples.
/// Independent encoding remains valid for all these inputs.
pub(super) fn encode_group(
    members: &[(usize, &[Sample])],
    mut encode_time: impl FnMut(&[Sample]) -> Result<Vec<u8>, String>,
    mut encode_values: impl FnMut(&[Sample], Option<&[Sample]>) -> Result<Vec<u8>, String>,
) -> Result<Option<Vec<u8>>, String> {
    if !(2..=MAX_GROUP_SERIES).contains(&members.len()) {
        return Ok(None);
    }
    let n = members[0].1.len();
    if n == 0 || n > MAX_SAMPLES {
        return Ok(None);
    }
    for (member, &(ordinal, samples)) in members.iter().enumerate() {
        if samples.len() != n || members[..member].iter().any(|&(other, _)| other == ordinal) {
            return Ok(None);
        }
        // The previous member's values passed `exact_count`, so comparing as floats is exact.
        let below = members[member.saturating_sub(1)].1;
        for ((sample, first), prev) in samples.iter().zip(members[0].1).zip(below) {
            if sample.t != first.t || !exact_count(sample.v) || sample.v < prev.v {
                return Ok(None);
            }
        }
    }

    let time = encode_time(members[0].1)?;
    let mut out = vec![KIND];
    append_uvarint(&mut out, members.len() as u64);
    append_uvarint(&mut out, n as u64);
    append_uvarint(&mut out, time.len() as u64);
    out.extend_from_slice(&time);
    for (member, &(ordinal, samples)) in members.iter().enumerate() {
        let values = encode_values(samples, member.checked_sub(1).map(|i| members[i].1))?;
        append_uvarint(&mut out, ordinal as u64);
        append_uvarint(&mut out, values.len() as u64);
        out.extend_from_slice(&values);
    }
    Ok(Some(out))
}

fn uint(src: &mut &[u8]) -> Result<usize, String> {
    let (value, n) = read_uvarint(src).ok_or("invalid histogram varint")?;
    *src = &src[n..];
    usize::try_from(value).map_err(|_| "histogram integer exceeds address space".into())
}

fn payload<'a>(src: &mut &'a [u8]) -> Result<&'a [u8], String> {
    let n = uint(src)?;
    let head = src.get(..n).ok_or("truncated histogram payload")?;
    *src = &src[n..];
    Ok(head)
}

/// Decodes at most eight value streams, stopping at the requested cumulative bucket.
/// Other groups and later bucket payloads do not need to be decompressed.
pub(super) fn decode_group(
    data: &[u8],
    ordinal: usize,
    decode_time: impl FnMut(&[u8], usize) -> Result<Vec<i64>, String>,
    decode_values: impl FnMut(&[u8], usize, Option<&[f64]>) -> Result<Vec<f64>, String>,
) -> Result<Vec<Sample>, String> {
    let mut decoded = decode_group_many(data, &[ordinal], decode_time, decode_values)?;
    Ok(decoded.pop().unwrap().1)
}

/// Returns requested members in bucket order, decoding each needed residual stream once.
/// A scan selecting an entire group must not repeatedly decode every predecessor chain.
pub(super) fn decode_group_many(
    data: &[u8],
    ordinals: &[usize],
    mut decode_time: impl FnMut(&[u8], usize) -> Result<Vec<i64>, String>,
    mut decode_values: impl FnMut(&[u8], usize, Option<&[f64]>) -> Result<Vec<f64>, String>,
) -> Result<Vec<(usize, Vec<Sample>)>, String> {
    if ordinals.is_empty() {
        return Ok(Vec::new());
    }
    if ordinals.len() > MAX_GROUP_SERIES || ordinals.iter().enumerate()
        .any(|(i, ordinal)| ordinals[..i].contains(ordinal)) {
        return Err("invalid histogram requested members".into());
    }
    let mut src = data.strip_prefix(&[KIND])
        .ok_or("invalid histogram group prefix")?;
    let members = uint(&mut src)?;
    if !(2..=MAX_GROUP_SERIES).contains(&members) {
        return Err("histogram group member count exceeds bounds".into());
    }
    let n = uint(&mut src)?;
    if n == 0 || n > MAX_SAMPLES {
        return Err("histogram group sample count exceeds bounds".into());
    }
    let time = payload(&mut src)?;
    let mut streams = Vec::with_capacity(members);
    let mut selected = None;
    let mut found = 0;
    for member in 0..members {
        let id = uint(&mut src)?;
        if streams.iter().any(|&(other, _)| other == id) {
            return Err("duplicate histogram member ordinal".into());
        }
        if ordinals.contains(&id) {
            selected = Some(member);
            found += 1;
        }
        streams.push((id, payload(&mut src)?));
    }
    if !src.is_empty() {
        return Err("trailing histogram group bytes".into());
    }
    if found != ordinals.len() {
        return Err("series missing from histogram group".into());
    }
    let selected = selected.ok_or("series missing from histogram group")?;
    let times = decode_time(time, n)?;
    if times.len() != n {
        return Err("histogram timestamp count mismatch".into());
    }
    let mut values = decode_values(streams[0].1, n, None)?;
    if values.len() != n || values.iter().any(|&v| !exact_count(v)) {
        return Err("invalid histogram absolute counts".into());
    }
    let mut out = Vec::with_capacity(ordinals.len());
    if ordinals.contains(&streams[0].0) {
        out.push((streams[0].0, times.iter().zip(&values).map(|(&t, &v)| Sample { t, v }).collect()));
    }
    for &(id, bytes) in &streams[1..=selected] {
        let next = decode_values(bytes, n, Some(&values))?;
        if next.len() != n || next.iter().zip(&values).any(|(&v, &previous)| !exact_count(v) || v < previous) {
            return Err("invalid cumulative histogram counts".into());
        }
        values = next;
        if ordinals.contains(&id) {
            out.push((id, times.iter().zip(&values).map(|(&t, &v)| Sample { t, v }).collect()));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels<'a>(bound: &'a str, instance: &'a str) -> Vec<(&'a str, &'a str)> {
        vec![("__name__", "request_duration_bucket"), ("instance", instance), ("le", bound)]
    }
    fn time_encode(samples: &[Sample]) -> Result<Vec<u8>, String> {
        Ok(samples.iter().flat_map(|s| s.t.to_le_bytes()).collect())
    }
    fn value_encode(samples: &[Sample], base: Option<&[Sample]>) -> Result<Vec<u8>, String> {
        super::super::payload::encode_values_with_base(samples, base)
    }
    fn time_decode(bytes: &[u8], n: usize) -> Result<Vec<i64>, String> {
        if bytes.len() != n * 8 { return Err("time length".into()); }
        Ok(bytes.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect())
    }
    fn value_decode(bytes: &[u8], n: usize, base: Option<&[f64]>) -> Result<Vec<f64>, String> {
        super::super::payload::values_with_base(bytes, n, base)
    }

    #[test]
    fn family_planning_uses_numeric_bounds_and_limits_dependencies() {
        let sample = [Sample { t: 0, v: 1.0 }];
        let mut all = Vec::new();
        for bound in ["10", "2", "+Inf", "1", "3", "4", "5", "6", "7", "8", "9"] {
            all.push(labels(bound, "a"));
        }
        all.push(labels("1", "b"));
        let refs: Vec<_> = all.iter().map(|labels| SeriesRef { labels, samples: &sample }).collect();
        let groups = plan_groups(&refs);
        assert_eq!(groups, [vec![3, 1, 4, 5, 6, 7, 8, 9], vec![10, 0, 2]]);
        assert!(groups.iter().all(|group| group.len() <= MAX_GROUP_SERIES));

        let duplicate = [labels("1", "x"), labels("1.0", "x"), labels("2", "x")];
        let refs: Vec<_> = duplicate.iter().map(|labels| SeriesRef { labels, samples: &sample }).collect();
        assert!(plan_groups(&refs).is_empty());
        let invalid = [labels("NaN", "x"), labels("-inf", "x"), labels("bad", "x")];
        let refs: Vec<_> = invalid.iter().map(|labels| SeriesRef { labels, samples: &sample }).collect();
        assert!(plan_groups(&refs).is_empty());
    }

    #[test]
    fn groups_preserve_resets_gaps_and_exact_bucket_values() {
        let first = vec![Sample { t: -100, v: 10.0 }, Sample { t: 200, v: 0.0 }, Sample { t: 901, v: 4.0 }];
        let second = vec![Sample { t: -100, v: 10.0 }, Sample { t: 200, v: 3.0 }, Sample { t: 901, v: 8.0 }];
        let third = vec![Sample { t: -100, v: MAX_EXACT_COUNT as f64 }, Sample { t: 200, v: 5.0 }, Sample { t: 901, v: 9.0 }];
        let members = [(7, first.as_slice()), (3, second.as_slice()), (11, third.as_slice())];
        let encoded = encode_group(&members, time_encode, value_encode).unwrap().unwrap();
        for (ordinal, samples) in members {
            let decoded = decode_group(&encoded, ordinal, time_decode, value_decode).unwrap();
            assert_eq!(decoded, samples);
            assert!(decoded.iter().zip(samples).all(|(a, b)| a.v.to_bits() == b.v.to_bits()));
        }
        assert!(decode_group(&encoded, 100, time_decode, value_decode).is_err());
        for end in 0..encoded.len() {
            assert!(decode_group(&encoded[..end], 7, time_decode, value_decode).is_err());
        }
        let mut trailing = encoded;
        trailing.push(0);
        assert!(decode_group(&trailing, 7, time_decode, value_decode).is_err());
    }

    #[test]
    fn batch_selection_decodes_shared_streams_once() {
        let first = [Sample { t: 1, v: 1.0 }, Sample { t: 2, v: 2.0 }];
        let second = [Sample { t: 1, v: 2.0 }, Sample { t: 2, v: 4.0 }];
        let third = [Sample { t: 1, v: 3.0 }, Sample { t: 2, v: 6.0 }];
        let encoded = encode_group(&[(7, &first), (4, &second), (9, &third)], time_encode, value_encode)
            .unwrap().unwrap();
        let (mut time_calls, mut value_calls) = (0, 0);
        let decoded = decode_group_many(&encoded, &[9, 7], |bytes, n| {
            time_calls += 1;
            time_decode(bytes, n)
        }, |bytes, n, base| {
            value_calls += 1;
            value_decode(bytes, n, base)
        }).unwrap();
        assert_eq!(decoded, [(7, first.to_vec()), (9, third.to_vec())]);
        assert_eq!((time_calls, value_calls), (1, 3));
        assert!(decode_group_many(&encoded, &[7, 100], time_decode, value_decode).is_err());
        assert!(decode_group_many(&encoded, &[7, 7], time_decode, value_decode).is_err());
    }

    #[test]
    fn invalid_relationships_fall_back_without_using_codecs() {
        let first = [Sample { t: 0, v: 1.0 }, Sample { t: 1, v: 2.0 }];
        for second in [
            vec![Sample { t: 0, v: 0.0 }, Sample { t: 1, v: 3.0 }],
            vec![Sample { t: 0, v: 1.5 }, Sample { t: 1, v: 3.0 }],
            vec![Sample { t: 0, v: 1.0 }, Sample { t: 2, v: 3.0 }],
            vec![Sample { t: 0, v: 1.0 }],
            vec![Sample { t: 0, v: 1.0 }, Sample { t: 1, v: f64::INFINITY }],
            vec![Sample { t: 0, v: 1.0 }, Sample { t: 1, v: f64::NAN }],
            vec![Sample { t: 0, v: 1.0 }, Sample { t: 1, v: (MAX_EXACT_COUNT + 2) as f64 }],
        ] {
            let members = [(0, first.as_slice()), (1, second.as_slice())];
            assert!(encode_group(&members, |_| panic!("invalid time"), |_, _| panic!("invalid values")).unwrap().is_none());
        }
        let negative_zero = [Sample { t: 0, v: -0.0 }];
        assert!(encode_group(&[(0, &negative_zero), (1, &negative_zero)], time_encode, value_encode).unwrap().is_none());
    }

    #[test]
    fn corrupt_group_counts_and_residuals_fail_closed() {
        let mut huge = vec![KIND];
        append_uvarint(&mut huge, 2);
        append_uvarint(&mut huge, u64::MAX);
        assert!(decode_group(&huge, 0, |_, _| panic!("oversized time"),
                             |_, _, _| panic!("oversized values")).is_err());

        let samples = [Sample { t: 1, v: MAX_EXACT_COUNT as f64 }];
        let members = [(0, samples.as_slice()), (1, samples.as_slice())];
        for corrupt in [-0.0, -1.0, 1.0, f64::NAN, f64::INFINITY] {
            let mut calls = 0;
            let encoded = encode_group(&members, time_encode, |rows, base| {
                calls += 1;
                if calls == 2 { Ok(corrupt.to_bits().to_le_bytes().to_vec()) }
                else { value_encode(rows, base) }
            }).unwrap().unwrap();
            assert!(decode_group(&encoded, 1, time_decode, value_decode).is_err());
        }
        let encoded = encode_group(&members, time_encode, value_encode).unwrap().unwrap();
        assert!(decode_group(&encoded, 1, |_, _| Ok(Vec::new()), value_decode).is_err());
        assert!(decode_group(&encoded, 1, time_decode, |_, _, _| Ok(Vec::new())).is_err());

        let mut duplicate = vec![KIND];
        for n in [2, 1, 8] { append_uvarint(&mut duplicate, n); }
        duplicate.extend_from_slice(&1i64.to_le_bytes());
        for _ in 0..2 {
            append_uvarint(&mut duplicate, 0);
            append_uvarint(&mut duplicate, 8);
            duplicate.extend_from_slice(&0f64.to_bits().to_le_bytes());
        }
        assert!(decode_group(&duplicate, 0, |_, _| panic!("duplicate time"),
                             |_, _, _| panic!("duplicate values")).is_err());
    }

    #[test]
    fn adoption_bounds_small_member_read_amplification() {
        assert!(worth_grouping(70, &[10, 100]));
        assert!(!worth_grouping(81, &[10, 100]));
        assert!(!worth_grouping(100, &[50, 50]));
        assert!(!worth_grouping(1, &[0, 100]));
        assert!(!worth_grouping(1, &[100; 9]));
    }
}
