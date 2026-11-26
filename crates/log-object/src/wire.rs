

// ---- Varint & Primitive Readers ---------------------------------------------

#[inline(always)]
pub fn read_uvarint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let p = *pos;
    if p < buf.len() {
        let b0 = unsafe { *buf.get_unchecked(p) };
        if b0 < 0x80 {
            *pos = p + 1;
            return Ok(b0 as u64);
        }
        if p + 1 < buf.len() {
            let b1 = unsafe { *buf.get_unchecked(p + 1) };
            if b1 < 0x80 {
                *pos = p + 2;
                return Ok(((b0 & 0x7f) as u64) | ((b1 as u64) << 7));
            }
            if buf.len() - p >= 10 {
                let mut x = ((b0 & 0x7f) as u64) | (((b1 & 0x7f) as u64) << 7);
                let (mut s, mut i) = (14u32, p + 2);
                loop {
                    let b = unsafe { *buf.get_unchecked(i) };
                    i += 1;
                    if b < 0x80 {
                        if s == 63 && b > 1 {
                            return Err("uvarint overflow".into());
                        }
                        *pos = i;
                        return Ok(x | ((b as u64) << s));
                    }
                    if s == 63 {
                        return Err("uvarint too long".into());
                    }
                    x |= ((b & 0x7f) as u64) << s;
                    s += 7;
                }
            }
        }
    }
    read_uvarint_slow(buf, pos)
}

#[cold]
pub(super) fn read_uvarint_slow(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut x = 0u64;
    let mut s = 0u32;
    for i in 0..10 {
        if *pos >= buf.len() {
            return Err("unexpected EOF in uvarint".into());
        }
        let b = buf[*pos];
        *pos += 1;
        if b < 0x80 {
            if i == 9 && b > 1 {
                return Err("uvarint overflow".into());
            }
            return Ok(x | ((b as u64) << s));
        }
        x |= ((b & 0x7f) as u64) << s;
        s += 7;
    }
    Err("uvarint too long".into())
}

#[inline(always)]
pub(super) fn unzigzag(u: u64) -> i64 {
    ((u >> 1) as i64) ^ -((u & 1) as i64)
}

#[inline(always)]
pub fn read_varint(buf: &[u8], pos: &mut usize) -> Result<i64, String> {
    Ok(unzigzag(read_uvarint(buf, pos)?))
}

#[inline(always)]
pub fn read_bytes<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a [u8], String> {
    let len = usize::try_from(read_uvarint(buf, pos)?).map_err(|_| "byte length overflow")?;
    if len > buf.len().saturating_sub(*pos) {
        return Err("unexpected EOF in read_bytes".into());
    }
    let s = &buf[*pos..*pos + len];
    *pos += len;
    Ok(s)
}

#[inline]
pub fn read_string(buf: &[u8], pos: &mut usize) -> Result<String, String> {
    let b = read_bytes(buf, pos)?;
    Ok(String::from_utf8_lossy(b).into_owned())
}

/// Counts encoded as at least one byte per element; reject before allocating.
pub(crate) fn read_count(buf: &[u8], pos: &mut usize) -> Result<usize, String> {
    let n = usize::try_from(read_uvarint(buf, pos)?).map_err(|_| "count overflow")?;
    if n > buf.len().saturating_sub(*pos) { return Err("count exceeds encoded input".into()); }
    Ok(n)
}
