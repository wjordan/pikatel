//! Database sample chunk envelopes around numeric payloads.
use super::{Sample, framing, payload};
use crate::bloom::append_uvarint;
/// Assemble a self-contained chunk using caller-owned encoding state.
pub fn encode_with(
    time: &mut payload::Times,
    value: &mut payload::Values,
    samples: &[Sample],
    hint: &mut payload::Hint,
) -> Result<Vec<u8>, String> {
    if samples.len() <= 1 {
        let mut out = Vec::with_capacity(17);
        append_small(&mut out, samples);
        return Ok(out);
    }
    let ts = time.encode(samples)?;
    let values = value.encode(samples, hint)?;
    let mut out = vec![0];
    append_uvarint(&mut out, samples.len() as u64);
    append_uvarint(&mut out, ts.len() as u64);
    out.extend_from_slice(&ts);
    append_uvarint(&mut out, values.len() as u64);
    out.extend_from_slice(&values);
    Ok(out)
}


/// Ordered independent chunks return only positions in the closed time window.
/// Empty/singleton and unordered chunks retain their original behavior; the caller filters them.
pub fn decode_window(data: &[u8], window: (i64, i64)) -> Result<Vec<Sample>, String> {
    let (&kind, rest) = data.split_first().ok_or("missing metrics chunk kind")?;
    if kind == 2 {
        if !rest.is_empty() {
            return Err("trailing empty chunk bytes".into());
        }
        return Ok(Vec::new());
    }
    if kind == 3 {
        if rest.len() != 16 {
            return Err("invalid singleton chunk length".into());
        }
        return Ok(vec![Sample {
            t: i64::from_le_bytes(rest[..8].try_into().unwrap()),
            v: f64::from_bits(u64::from_le_bytes(rest[8..].try_into().unwrap())),
        }]);
    }
    if kind != 0 {
        return Err("unknown metrics chunk kind".into());
    }
    let mut r = framing::Reader::new(rest);
    let n = r.size(1 << 24)?;
    let times = r.frame()?;
    let values = r.frame()?;
    r.finish()?;
    let times = payload::times(times, n)?;
    if times.len() != n {
        return Err("metrics sample count mismatch".into());
    }
    // Only an ordered clock can be windowed by position; callers filter unordered chunks.
    let (lo, hi) = if window == (i64::MIN, i64::MAX) || !times.windows(2).all(|w| w[0] < w[1]) {
        (0, n)
    } else {
        let lo = times.partition_point(|&t| t < window.0);
        (lo, times.partition_point(|&t| t <= window.1).max(lo))
    };
    let values = payload::values_window(values, n, (lo, hi))?;
    if values.len() != hi - lo {
        return Err("metrics sample count mismatch".into());
    }
    Ok(times[lo..hi]
        .iter()
        .copied()
        .zip(values)
        .map(|(t, v)| Sample { t, v })
        .collect())
}

pub fn append_small(out: &mut Vec<u8>, samples: &[Sample]) {
    if let Some(s) = samples.first() {
        out.push(3);
        out.extend_from_slice(&s.t.to_le_bytes());
        out.extend_from_slice(&s.v.to_bits().to_le_bytes());
    } else {
        out.push(2);
    }
}
