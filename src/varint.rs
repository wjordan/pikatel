//! LEB128 and ZigZag primitives for database framing.
pub use log_object::ingest_raw::{append_uvarint, append_varint};

/// Decodes an unsigned 64-bit LEB128 uvarint from `buf`, returning `(value, bytes_read)`.
#[inline]
pub fn read_uvarint(buf: &[u8]) -> Option<(u64, usize)> {
    let mut x = 0u64;
    let mut s = 0u32;
    for (i, &b) in buf.iter().enumerate() {
        if i >= 10 {
            return None;
        }
        if b < 0x80 {
            if i == 9 && b > 1 {
                return None;
            }
            return Some((x | ((b as u64) << s), i + 1));
        }
        x |= ((b & 0x7f) as u64) << s;
        s += 7;
    }
    None
}
