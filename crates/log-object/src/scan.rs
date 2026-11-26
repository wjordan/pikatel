//! Encoded-domain filtering of individual objects and blocks.
use super::platform::BlockDecoder;
use super::text_search::{contains_word_bytes, msg_bloom_may_match, needle_in};
use super::object::{TslogObject};
use super::lines::LineTest;
use super::columns::{predicate_mask, decode_column_rows};

pub fn block_may_match(obj: &TslogObject<'_>, b: usize, needle: &[u8], word_mode: bool, fold: bool) -> bool {
    if let (Some(bd), false) = (&obj.bloom_dir, fold) {
        if let Some((tok, tri)) = bd.get_blooms(obj.data, b, "_msg") {
            return msg_bloom_may_match(tok, tri, needle, word_mode);
        }
    }
    true
}

/// Rows matching the predicate, using the codec for compressed messages.
pub fn block_needle_rows(
    obj: &TslogObject<'_>,
    b: usize,
    needle: &[u8],
    word_mode: bool,
    fold: bool,
    _zdec: &mut BlockDecoder,
    scratch: &mut Vec<u8>,
) -> Result<Vec<usize>, String> {
    if let Some(lines) = obj.lines.as_ref().filter(|_| !fold) {
        return lines.block_passing(b, &LineTest::Needle(needle, word_mode));
    }
    let e = &obj.entries[b];
    let cr = e.col_ranges.get("_msg").copied().ok_or("no _msg column")?;
    let hit = |v: &[u8]| needle_in(v, needle, word_mode, fold);
    Ok(predicate_mask(obj.column(b, cr, scratch)?, e.count, hit)?.into_iter().enumerate().filter_map(|(r,m)| m.then_some(r)).collect())
}

// Rows `sel` (ascending) of block `b`'s `_msg`, rebuilt in full; with `hits`, only those holding
// the word, stopping after the given number.
pub fn block_msg_rows(
    obj: &TslogObject<'_>,
    b: usize,
    sel: &[usize],
    hits: Option<(&[u8], usize)>,
    zdec: &mut BlockDecoder,
) -> Result<Vec<(usize, Vec<u8>)>, String> {
    let e = &obj.entries[b];
    let cr = e.col_ranges.get("_msg").copied().ok_or("no _msg column")?;
    if sel.is_empty() { return Ok(Vec::new()); }
    let keep = |m: &[u8]| hits.is_none_or(|(w, _)| contains_word_bytes(m, w));
    let cap = hits.map_or(usize::MAX, |h| h.1);
    if let Some(lines) = &obj.lines {
        let rows = lines.records(&lines.rows(b, Some(sel)))?;
        return Ok(sel.iter().copied().zip(rows).filter(|(_, m)| keep(m)).take(cap).collect());
    }

    let mut scratch = Vec::new();
    let rows = decode_column_rows(obj.column(b, cr, &mut scratch)?, e.count, sel, zdec)?;
    Ok(sel.iter().copied().zip(rows).filter(|(_, m)| keep(m)).take(cap).collect())
}
