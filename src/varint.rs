//! LEB128 and ZigZag primitives for database framing.
/// Encodes an unsigned 64-bit integer as LEB128 uvarint.
#[inline]
pub fn append_uvarint(dst: &mut Vec<u8>, mut x: u64) {
    while x >= 0x80 {
        dst.push((x as u8) | 0x80);
        x >>= 7;
    }
    dst.push(x as u8);
}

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

/// Encodes a signed 64-bit integer using ZigZag + LEB128 varint.
#[inline]
pub fn append_varint(dst: &mut Vec<u8>, v: i64) {
    let ux = ((v << 1) ^ (v >> 63)) as u64;
    append_uvarint(dst, ux);
}

/// Decodes a signed 64-bit ZigZag + LEB128 varint from `buf`.
#[inline]
pub fn read_varint(buf: &[u8]) -> Option<(i64, usize)> {
    let (ux, n) = read_uvarint(buf)?;
    let v = ((ux >> 1) as i64) ^ -((ux & 1) as i64);
    Some((v, n))
}
