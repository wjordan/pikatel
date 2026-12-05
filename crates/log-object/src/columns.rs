//! Database column envelopes around self-describing zform payloads.
use super::{BlockDecoder, object::TslogObject, read_bytes};
use zform::{cells::{Cells, Col}, DecodeBudget};

/// Transient values produced by a message projection; never a compression format.
pub const COL_RAW: u8 = 1;
pub const COL_GRAPH: u8 = 2;
pub const COL_ZLINE: u8 = 3;
pub const COL_LINE_REF: u8 = 4;
pub const COL_PEER: u8 = 5;
/// A canonical decimal integer with a self-describing numeric payload.
pub const COL_INTEGER: u8 = 6;
/// Fixed-width lowercase hex, stored as a single packed byte stream.
pub const COL_HEX: u8 = 7;

const NIBBLE: [u8; 256] = {
    let mut table = [255; 256];
    let mut i = 0;
    while i < 16 {
        table[if i < 10 { b'0' as usize + i } else { b'a' as usize + i - 10 }] = i as u8;
        i += 1;
    }
    table
};

fn packed_hex(values: &[&[u8]]) -> Option<Vec<u8>> {
    let width = values.first()?.len();
    if !matches!(width, 16 | 32 | 64) { return None; }
    let mut packed = Vec::with_capacity(values.len().checked_mul(width / 2)?);
    for &value in values {
        if value.len() != width { return None; }
        for pair in value.chunks_exact(2) {
            let hi = NIBBLE[pair[0] as usize];
            let lo = NIBBLE[pair[1] as usize];
            if hi | lo > 15 { return None; }
            packed.push(hi << 4 | lo);
        }
    }
    let mut raw = vec![COL_HEX, (width / 2) as u8];
    raw.extend(zform::bytes::encode(&packed, 1));
    Some(raw)
}

/// Unstructured, high-entropy values are already near their fixed-width lower bound.
/// A formatted graph adds work at both ends for the same literal bytes, and decodes one row
/// only by decoding the whole column, so it must save a sixteenth to be kept.
pub(super) fn hex_or_graph(values: &[&[u8]], graph: impl FnOnce() -> Vec<u8>) -> Vec<u8> {
    let Some(hex) = packed_hex(values) else { return graph() };
    let binary_len = values.len() * hex[1] as usize;
    if values.len() > 1 && hex.len() >= binary_len - binary_len / 16 { return hex; }
    let graph = graph();
    if graph.len() + hex.len() / 16 < hex.len() { graph } else { hex }
}

fn decode_hex(raw: &[u8], count: usize) -> Result<(usize, Vec<u8>), String> {
    let (&width, payload) = raw.split_first().ok_or("missing hex width")?;
    if !matches!(width, 8 | 16 | 32) { return Err("invalid hex width".into()); }
    let budget = DecodeBudget::default();
    if count > budget.max_records_per_block || count > budget.max_single_alloc_bytes / (2 * width as usize) {
        return Err("hex column too large".into());
    }
    let bytes = zform::bytes::decode_exact(payload, count * width as usize).map_err(|e| e.to_string())?;
    Ok((width as usize, bytes))
}

fn format_hex(bytes: &[u8], text: &mut [u8]) {
    for (out, &b) in text.chunks_exact_mut(2).zip(bytes) {
        let hex = |n: u8| n + b'0' + if n > 9 { b'a' - b'0' - 10 } else { 0 };
        out.copy_from_slice(&[hex(b >> 4), hex(b & 15)]);
    }
}

pub(super) fn integer_column(values: &[&[u8]]) -> Option<Vec<u8>> {
    let ints: Vec<i64> = values.iter().map(|v| {
        let n = std::str::from_utf8(v).ok()?.parse::<i64>().ok()?;
        (itoa::Buffer::new().format(n).as_bytes() == *v).then_some(n)
    }).collect::<Option<_>>()?;
    Some(zform::numeric::encode_i64(&ints))
}

pub(crate) fn decode_integers(raw: &[u8], count: usize) -> Result<Vec<i64>, String> {
    zform::numeric::decode_i64(raw, count, &DecodeBudget::default()).map_err(|e| e.to_string())
}

pub fn decode_timestamps(raw: &[u8], count: usize, _zdec: &mut BlockDecoder) -> Result<Vec<i64>, String> {
    decode_integers(raw, count)
}

pub fn unpack_leaf_frame<'a>(data: &'a [u8], _zdec: &mut BlockDecoder) -> Result<(u8, std::borrow::Cow<'a, [u8]>), String> {
    let (&mode, bytes) = data.split_first().ok_or("empty column")?;
    Ok((mode, std::borrow::Cow::Borrowed(bytes)))
}

pub fn open_column(raw: &[u8], count: usize) -> Result<Col, String> {
    let (&mode, payload) = raw.split_first().ok_or("empty column")?;
    match mode {
        COL_GRAPH => zform::column::decode(payload, count, &[], &DecodeBudget::default()).map_err(|e| e.to_string()),
        COL_HEX => {
            let (width, bytes) = decode_hex(payload, count)?;
            let mut text = vec![0; bytes.len() * 2];
            format_hex(&bytes, &mut text);
            Cells::from_fixed(count, width * 2, text).map(Col::Flat).map_err(|e| e.to_string())
        }
        COL_INTEGER => {
            let nums = decode_integers(payload, count)?;
            let mut cells = Cells::with_capacity(count, payload.len());
            let mut buf = itoa::Buffer::new();
            for x in nums { cells.push(buf.format(x).as_bytes()); }
            Ok(Col::Flat(cells))
        }
        COL_RAW => {
            let mut pos = 0;
            let mut cells = Cells::with_capacity(count, payload.len());
            for _ in 0..count { cells.push(read_bytes(payload, &mut pos)?); }
            if pos != payload.len() { return Err("trailing column values".into()); }
            Ok(Col::Flat(cells))
        }
        _ => Err(format!("column {mode} requires object resolution")),
    }
}

pub fn visit_column_rows(raw: &[u8], count: usize, sel: Option<&[usize]>, _zdec: &mut BlockDecoder, mut f: impl FnMut(usize, &[u8])) -> Result<(), String> {
    if let Some((&COL_HEX, payload)) = raw.split_first() {
        let (width, bytes) = decode_hex(payload, count)?;
        let mut scratch = [0; 64];
        let text = &mut scratch[..2 * width];
        if let Some(sel) = sel {
            for &r in sel {
                if r >= count { return Err("row out of range".into()); }
                format_hex(&bytes[r * width..(r + 1) * width], text);
                f(r, text);
            }
        } else {
            for (r, value) in bytes.chunks_exact(width).enumerate() {
                format_hex(value, text);
                f(r, text);
            }
        }
        return Ok(());
    }
    if let Some((&COL_INTEGER, payload)) = raw.split_first() {
        let nums = decode_integers(payload, count)?;
        let mut buf = itoa::Buffer::new();
        if let Some(sel) = sel {
            for &r in sel { f(r, buf.format(*nums.get(r).ok_or("row out of range")?).as_bytes()); }
        } else {
            for (r, x) in nums.into_iter().enumerate() { f(r, buf.format(x).as_bytes()); }
        }
        return Ok(());
    }
    let column = open_column(raw, count)?;
    let mut scratch = Vec::new();
    if let Some(sel) = sel {
        for &r in sel { f(r, column.get(r, &mut scratch).map_err(|e| e.to_string())?); }
    } else {
        for r in 0..count { f(r, column.get(r, &mut scratch).map_err(|e| e.to_string())?); }
    }
    Ok(())
}

pub fn decode_column_rows(raw: &[u8], count: usize, sel: &[usize], zdec: &mut BlockDecoder) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::with_capacity(sel.len());
    visit_column_rows(raw, count, Some(sel), zdec, |_, v| out.push(v.to_vec()))?;
    Ok(out)
}

pub fn decode_any_column(raw: &[u8], count: usize, zdec: &mut BlockDecoder) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::with_capacity(count);
    visit_column_rows(raw, count, None, zdec, |_, v| out.push(v.to_vec()))?;
    Ok(out)
}

pub fn predicate_mask(raw: &[u8], count: usize, test: impl FnMut(&[u8]) -> bool) -> Result<Vec<bool>, String> {
    zform::column::matching(&open_column(raw, count)?, test).map_err(|e| e.to_string())
}

pub(super) fn column_rows_where(raw: &[u8], count: usize, test: &dyn Fn(&[u8]) -> bool, _zdec: &mut BlockDecoder, keep: &mut [bool], deferred: Option<&mut bool>) -> Result<(), String> {
    col_rows_where(&open_column(raw, count)?, test, keep, deferred)
}

/// Narrows `keep` to the rows of `column` that are empty or pass `test`; `deferred` is set
/// when a kept row is empty, as its value may come from the line. Without `deferred` (an
/// object whose fields are all stored), an empty value is the value and must pass `test`.
pub(super) fn col_rows_where(column: &Col, test: &dyn Fn(&[u8]) -> bool, keep: &mut [bool], deferred: Option<&mut bool>) -> Result<(), String> {
    let Some(deferred) = deferred else {
        let matches = zform::column::matching(column, test).map_err(|e| e.to_string())?;
        keep.iter_mut().zip(matches).for_each(|(k, m)| *k &= m);
        return Ok(());
    };
    let matches = zform::column::matching(column, |v| v.is_empty() || test(v)).map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    for (r, (k, m)) in keep.iter_mut().zip(matches).enumerate() {
        *k &= m;
        if *k && !*deferred {
            *deferred = column.get(r, &mut buf).map_err(|e| e.to_string())?.is_empty();
        }
    }
    Ok(())
}

pub(super) fn column_rows_num(raw: &[u8], count: usize, test: &dyn Fn(f64)->bool, zdec: &mut BlockDecoder, keep: &mut [bool], deferred: Option<&mut bool>) -> Result<(), String> {
    if let Some((&COL_INTEGER, payload)) = raw.split_first() {
        let nums = decode_integers(payload, count)?;
        for (k, x) in keep.iter_mut().zip(nums) { *k &= test(x as f64); }
        return Ok(());
    }
    column_rows_where(raw, count, &|v| std::str::from_utf8(v).ok().and_then(|s| s.parse::<f64>().ok()).is_some_and(test), zdec, keep, deferred)
}

pub(super) fn column_rows_eq(raw: &[u8], count: usize, target: &[u8], zdec: &mut BlockDecoder, keep: &mut [bool], deferred: Option<&mut bool>) -> Result<(), String> {
    if let Some((&COL_HEX, payload)) = raw.split_first() {
        // Compared packed: no value is empty, and a target that is not lowercase hex of the
        // column's width matches nothing.
        let (width, bytes) = decode_hex(payload, count)?;
        let want: Option<Vec<u8>> = (target.len() == 2 * width).then(|| target.chunks_exact(2).map(|p| {
            let (hi, lo) = (NIBBLE[p[0] as usize], NIBBLE[p[1] as usize]);
            (hi | lo < 16).then_some(hi << 4 | lo)
        }).collect()).flatten();
        for (k, v) in keep.iter_mut().zip(bytes.chunks_exact(width)) {
            *k &= want.as_deref() == Some(v);
        }
        return Ok(());
    }
    column_rows_where(raw, count, &|v| v == target, zdec, keep, deferred)
}

pub fn numeric_range(vals: &[&[u8]]) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in vals {
        let x = std::str::from_utf8(v).ok().filter(|s| !s.is_empty())?.parse::<f64>().ok()?;
        if !x.is_nan() {
            lo = lo.min(x);
            hi = hi.max(x);
        }
    }
    (lo <= hi).then_some((lo, hi))
}

pub fn decode_block_rows(
    obj: &mut TslogObject<'_>,
    b: usize,
    sel: Option<&[usize]>,
    cols: Option<&[&str]>,
    zdec: &mut BlockDecoder,
) -> Result<(Vec<i64>, Vec<Vec<u8>>, Vec<(String, Vec<Vec<u8>>)>), String> {
    decode_block_rows_read(obj, b, sel, cols, zdec, None, &[])
}

/// `decode_block_rows`, given the lines of the selected rows when they were read already
/// and the columns whose selected rows all hold one known value.
pub fn decode_block_rows_read(
    obj: &mut TslogObject<'_>,
    b: usize,
    sel: Option<&[usize]>,
    cols: Option<&[&str]>,
    zdec: &mut BlockDecoder,
    mut read: Option<Vec<Vec<u8>>>,
    known: &[(&str, &[u8])],
) -> Result<(Vec<i64>, Vec<Vec<u8>>, Vec<(String, Vec<Vec<u8>>)>), String> {
    let mut scratch = Vec::new();
    let e = &obj.entries[b];
    let rows = e.count;
    let n = sel.map_or(rows, <[usize]>::len);
    if n == 0 {
        return Ok(Default::default());
    }
    let ts_raw = obj.read_range(e.ts_range.0, e.ts_range.1, &mut scratch).to_vec();
    let mut ts = decode_timestamps(&ts_raw, rows, zdec)?;
    if let Some(sel) = sel {
        ts = sel.iter().map(|&r| ts[r]).collect();
    }
    let mut names: Vec<String> = e.col_ranges.keys().filter(|k| cols.is_none_or(|c| c.contains(&k.as_str()))).cloned().collect();
    names.sort();
    let mut msgs = vec![Vec::new(); n];
    let mut cols = Vec::with_capacity(names.len());
    let mut opened = Vec::new();
    for name in names {
        let cr = obj.entries[b].col_ranges[&name];
        if name == "_msg" && let Some(read) = read.take() {
            msgs = read;
            continue;
        }
        if name == "_msg" && let Some(lines) = &obj.lines {
            msgs = lines.records(&lines.rows(b, sel))?;
            continue;
        }
        if name != "_msg" && let Some(&(_, v)) = known.iter().find(|k| k.0 == name) {
            cols.push((name, vec![v.to_vec(); n]));
            continue;
        }
        if cr.mode == COL_PEER {
            // Decoded against its peer's cells rather than written out as a plain column.
            let i = super::store_view::opened_col(obj, b, &name, &mut opened, &mut scratch)?;
            let col = &opened[i].1;
            let mut buf = Vec::new();
            let mut get = |r: usize| col.get(r, &mut buf).map(<[u8]>::to_vec).map_err(|e| e.to_string());
            let vals = match sel {
                Some(sel) => sel.iter().map(|&r| get(r)).collect::<Result<_, _>>()?,
                None => (0..rows).map(get).collect::<Result<_, _>>()?,
            };
            cols.push((name, vals));
            continue;
        }
        let raw = obj.column_bytes(b, cr, &mut scratch, zdec)?;
        let vals = if let Some(sel) = sel {
            decode_column_rows(&raw, rows, sel, zdec)?
        } else {
            decode_any_column(&raw, rows, zdec)?
        };
        if name == "_msg" {
            msgs = vals;
        } else {
            cols.push((name, vals));
        }
    }
    Ok((ts, msgs, cols))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_hex_columns_preserve_spelling_and_selection_order() {
        for width in [16, 32, 64] {
            let first = b"000000000000abcd".repeat(width / 16);
            let last = b"fedcba9876543210".repeat(width / 16);
            let values = [first.as_slice(), last.as_slice(), first.as_slice()];
            let raw = packed_hex(&values).unwrap();
            let mut dec = BlockDecoder::new();
            assert_eq!(decode_any_column(&raw, 3, &mut dec).unwrap(), values);
            assert_eq!(open_column(&raw, 3).unwrap().to_cells().unwrap().iter().collect::<Vec<_>>(), values);
            assert_eq!(decode_column_rows(&raw, 3, &[1, 0, 1], &mut dec).unwrap(), [values[1], values[0], values[1]]);
            assert_eq!(predicate_mask(&raw, 3, |v| v == values[0]).unwrap(), [true, false, true]);
            let upper = values[1].to_ascii_uppercase();
            for (target, want) in [(values[0], [true, false, true]), (&upper, [false; 3]), (&values[1][1..], [false; 3])] {
                let (mut keep, mut deferred) = (vec![true; 3], false);
                column_rows_eq(&raw, 3, target, &mut dec, &mut keep, Some(&mut deferred)).unwrap();
                assert_eq!((keep.as_slice(), deferred), (want.as_slice(), false));
            }
            assert!(decode_column_rows(&raw, 3, &[3], &mut dec).is_err());
            assert!(open_column(&raw, 4).is_err());
            assert!(open_column(&raw[..raw.len()-1], 3).is_err());
            assert!(open_column(&raw, usize::MAX).is_err());
        }
        for invalid in [b"fedcba987654321A".as_slice(), b"FEDCBA9876543210", b"00112233445566gg", b"012345", b""] {
            let vals = [b"0000000000000000".as_slice(), invalid];
            let graph = hex_or_graph(&vals, || {
                let mut graph = vec![COL_GRAPH];
                graph.extend(zform::column::Encoder::fast().encode(&vals));
                graph
            });
            assert_eq!(graph[0], COL_GRAPH);
            assert_eq!(decode_any_column(&graph, 2, &mut BlockDecoder::new()).unwrap(), vals);
        }
        assert!(open_column(&[COL_HEX, 0], 0).is_err());
        assert!(open_column(&[COL_HEX], 0).is_err());
    }

    #[test]
    fn integer_fields_preserve_their_spelling_and_numeric_comparisons() {
        let values: &[&[u8]] = &[b"-9223372036854775808", b"0", b"9007199254740993", b"9223372036854775807"];
        let mut raw = vec![COL_INTEGER];
        raw.extend(integer_column(values).unwrap());
        let mut dec = BlockDecoder::new();
        assert_eq!(decode_any_column(&raw, values.len(), &mut dec).unwrap(), values);
        assert_eq!(decode_column_rows(&raw, values.len(), &[1, 3], &mut dec).unwrap(), [values[1], values[3]]);
        let mut keep = vec![true; values.len()];
        column_rows_num(&raw, values.len(), &|x| x > 0.0, &mut dec, &mut keep, None).unwrap();
        assert_eq!(keep, [false, false, true, true]);
        for text in [b"01".as_slice(), b"-0", b"+1", b"1e3", b"", b"9223372036854775808"] {
            assert!(integer_column(&[text]).is_none());
        }
    }
}
