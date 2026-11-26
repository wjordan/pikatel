//! Checked framing for the metric object index and chunk envelopes.
pub struct Reader<'a> { src: &'a [u8] }
impl<'a> Reader<'a> {
    pub fn new(src: &'a [u8]) -> Self { Self { src } }
    pub fn remaining(&self) -> usize { self.src.len() }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.src.len() { return Err("truncated metrics frame".into()); }
        let (head, tail) = self.src.split_at(n); self.src = tail; Ok(head)
    }
    pub fn uv(&mut self) -> Result<u64, String> {
        let (v,n) = crate::bloom::read_uvarint(self.src).ok_or("invalid metrics varint")?;
        self.src = &self.src[n..]; Ok(v)
    }
    pub fn int(&mut self) -> Result<i64, String> {
        let v = self.uv()?; Ok(((v >> 1) as i64) ^ -((v & 1) as i64))
    }
    pub fn size(&mut self, limit: usize) -> Result<usize, String> {
        let v = self.uv()?;
        if v > limit as u64 { return Err("metrics count exceeds bound".into()); }
        Ok(v as usize)
    }
    pub fn frame(&mut self) -> Result<&'a [u8], String> {
        let n = self.size(self.remaining())?; self.take(n)
    }
    pub fn finish(self) -> Result<(), String> {
        if self.src.is_empty() { Ok(()) } else { Err("trailing metrics frame bytes".into()) }
    }
}
