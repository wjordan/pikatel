//! Sample-column adapters. Numeric programs and entropy framing belong to zform.
use super::Sample;
use zform::{numeric, DecodeBudget};
pub use numeric::FloatHint as Hint;
#[derive(Default)]
pub struct Times { scratch: Vec<i64> }
impl Times {
    pub fn encode(&mut self, samples: &[Sample]) -> Result<Vec<u8>, String> {
        self.scratch.clear(); self.scratch.extend(samples.iter().map(|s| s.t));
        Ok(numeric::encode_i64(&self.scratch))
    }
}
#[derive(Default)]
pub struct Values { encoder: numeric::FloatEncoder, scratch: Vec<f64> }
impl Values {
    pub fn encode(&mut self, samples: &[Sample], hint: &mut Hint) -> Result<Vec<u8>, String> {
        self.scratch.clear(); self.scratch.extend(samples.iter().map(|s| s.v));
        Ok(self.encoder.encode(&self.scratch, hint))
    }
}
pub fn times(bytes: &[u8], n: usize) -> Result<Vec<i64>, String> {
    numeric::decode_i64(bytes, n, &DecodeBudget::default()).map_err(|e| e.to_string())
}
pub fn times_reserved(bytes: &[u8], n: usize, reserve: &mut dyn FnMut(usize) -> Result<(), String>) -> Result<Vec<i64>, String> {
    reserve(n.checked_mul(8).ok_or("timestamp allocation overflow")?)?;
    times(bytes, n)
}
pub fn values_window(bytes: &[u8], n: usize, (lo,hi): (usize,usize)) -> Result<Vec<f64>, String> {
    numeric::decode_f64(bytes, n, lo..hi, &DecodeBudget::default()).map_err(|e| e.to_string())
}

pub fn values_body_window(bytes: &[u8], n: usize, (lo,hi): (usize,usize)) -> Result<Vec<f64>, String> {
    numeric::decode_f64_body(bytes, n, lo..hi, &DecodeBudget::default()).map_err(|e| e.to_string())
}

pub fn values_with_base(bytes: &[u8], n: usize, base: Option<&[f64]>) -> Result<Vec<f64>, String> {
    numeric::decode_f64_with_base(bytes, n, base, &DecodeBudget::default()).map_err(|e| e.to_string())
}
pub fn encode_values_with_base(samples: &[Sample], base: Option<&[Sample]>) -> Result<Vec<u8>, String> {
    let values: Vec<_> = samples.iter().map(|s| s.v).collect();
    if let Some(base) = base {
        let prior: Vec<_> = base.iter().map(|s| s.v).collect();
        numeric::encode_f64_with_base(&values, &prior).map_err(|e| e.to_string())
    } else { Ok(numeric::FloatEncoder::default().encode(&values, &mut Default::default())) }
}
