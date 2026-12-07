use std::collections::{HashMap};

// ---- TSL3 Sections, Index, BloomDir, ColumnDir, RegionMap -------------------

#[derive(Copy, Clone, Debug, Default)]
pub struct Section {
    pub kind: u16,
    pub(super) version: u16,
    pub(super) required: bool,
    pub off: usize,
    pub len: usize,
}

pub(super) const SEC_BLOCKS: u16 = 1;
pub(super) const SEC_BLOOMS: u16 = 2;
/// A field routing filter, no longer written; readers skip it in older objects.
pub(super) const SEC_ROUTING: u16 = 3;
pub(super) const SEC_INDEX: u16 = 6;
pub(super) const SEC_PROFILE: u16 = 7;
/// Per block, the numeric span of each field column whose values all parse (ident_index is 11).
pub(super) const SEC_NUMRANGE: u16 = 12;
/// Every line as a zform file (`lines`): its data region, its index region up to the root, and
/// the root, which an open reads.
pub(crate) const SEC_ZLINES: u16 = 15;
pub(crate) const SEC_ZINDEX: u16 = 16;
pub(crate) const SEC_ZROOT: u16 = 17;
/// Complete logical field names. Version 2 also certifies no fields come from a message.
pub(crate) const SEC_FIELDS: u16 = 18;
/// Offset and length of message BM25 postings, which only ranked queries fetch.
pub(crate) const SEC_RANKED: u16 = 19;
/// Directory of the independently compressed ranked projections and canonical row IDs.
pub(crate) const SEC_RANKED_FIELDS: u16 = 20;
/// Directory of optional per-field `VEC1` quantized chunk vector sections.
pub(crate) const SEC_VECTOR_FIELDS: u16 = 21;

pub fn logical_field_names(data: &[u8]) -> Result<Option<Vec<String>>, String> {
    let end = data.len().checked_sub(12).ok_or("object too small")?;
    if !data.ends_with(b"TSL3") { return Err("bad object magic".into()); }
    let sections = parse_section_directory(&data[..end], data.len())?;
    let Some(sec) = sections.iter().find(|s| s.kind == SEC_FIELDS && matches!(s.version, 1 | 2)) else {
        return Ok(None);
    };
    let bytes = &data[sec.off..sec.off + sec.len];
    let mut pos = 0;
    let n = super::wire::read_count(bytes, &mut pos)?;
    let mut names = Vec::with_capacity(n);
    for _ in 0..n { names.push(super::wire::read_string(bytes, &mut pos)?); }
    if pos != bytes.len() { return Err("trailing logical field names".into()); }
    Ok(Some(names))
}


pub fn parse_section_directory(tail: &[u8], obj_size: usize) -> Result<Vec<Section>, String> {
    if tail.len() < 4 {
        return Err("corrupt section dir: too short".into());
    }
    let dir_len = u32::from_le_bytes(tail[tail.len() - 4..].try_into().unwrap()) as usize;
    if dir_len < 3 || (dir_len - 3) % 21 != 0 || dir_len + 4 > tail.len() {
        return Err("corrupt section dir: bad length".into());
    }
    let b = &tail[tail.len() - 4 - dir_len..tail.len() - 4];
    if b[0] != 1 {
        return Err("unsupported section dir version".into());
    }
    let n = u16::from_le_bytes(b[1..3].try_into().unwrap()) as usize;
    if 3 + n * 21 != dir_len {
        return Err("corrupt section dir count".into());
    }
    let mut secs = Vec::with_capacity(n);
    let mut p = 3;
    for _ in 0..n {
        let kind = u16::from_le_bytes(b[p..p + 2].try_into().unwrap());
        let version = u16::from_le_bytes(b[p + 2..p + 4].try_into().unwrap());
        let flags = b[p + 4];
        let off = u64::from_le_bytes(b[p + 5..p + 13].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(b[p + 13..p + 21].try_into().unwrap()) as usize;
        if off.checked_add(len).is_none_or(|end| end > obj_size) {
            return Err("section out of object bounds".into());
        }
        secs.push(Section {
            kind,
            version,
            required: (flags & 1) != 0,
            off,
            len,
        });
        p += 21;
    }
    Ok(secs)
}

#[derive(Copy, Clone, Debug, Default)]
pub struct ColRange {
    pub off: usize,
    pub len: usize,
    pub mode: u8,
}

#[derive(Clone, Debug)]
pub struct StreamEntry {
    pub labels: Vec<(String, String)>,
    pub(super) block_off: usize,
    pub(super) block_len: usize,
    pub min_t: i64,
    pub max_t: i64,
    pub count: usize,
    pub(super) plain_field_paths: bool,
    pub(super) hot: usize,
    pub ts_range: (usize, usize),
    pub col_ranges: HashMap<String, ColRange>,
    pub(super) col_nums: HashMap<String, (f64, f64)>,
}

pub struct BloomDir {
    pub(super) cols: Vec<String>,
    pub(super) col_index: HashMap<String, usize>,
    pub(super) tok_len: Vec<i32>,
    pub(super) tok_off: Vec<usize>,
    pub(super) tri_len: Vec<i32>,
    pub(super) tri_off: Vec<usize>,
}

impl BloomDir {
    pub fn get_blooms<'a>(&self, obj_data: &'a [u8], block: usize, col_name: &str) -> Option<(&'a [u8], &'a [u8])> {
        let &c = self.col_index.get(col_name)?;
        let idx = block * self.cols.len() + c;
        let tl = self.tok_len[idx];
        if tl < 0 {
            return None;
        }
        let t_off = self.tok_off[idx];
        let tok = &obj_data[t_off..t_off + (tl as usize)];
        let trl = self.tri_len[idx];
        let tri = if trl > 0 {
            let r_off = self.tri_off[idx];
            &obj_data[r_off..r_off + (trl as usize)]
        } else {
            &[][..]
        };
        Some((tok, tri))
    }
}

#[derive(Clone, Debug)]
pub(super) struct RegionPiece {
    pub(super) log_off: usize,
    pub(super) phys_off: usize,
    pub(super) len: usize,
}

#[derive(Clone, Debug)]
pub struct RegionMap {
    pub(super) pieces: Vec<RegionPiece>, // sorted by log_off
}

impl RegionMap {
    pub(super) fn from_grouped(entries: &[StreamEntry], blocks_len: usize) -> Self {
        let mut hot_len = 0usize;
        for e in entries {
            hot_len += e.hot;
        }
        let mut pieces = Vec::with_capacity(entries.len() * 2);
        let mut hot_phys = 0usize;
        let mut cold_phys = hot_len;
        for e in entries {
            if e.hot > 0 {
                pieces.push(RegionPiece {
                    log_off: e.block_off,
                    phys_off: hot_phys,
                    len: e.hot,
                });
                hot_phys += e.hot;
            }
            let cold = e.block_len - e.hot;
            if cold > 0 {
                pieces.push(RegionPiece {
                    log_off: e.block_off + e.hot,
                    phys_off: cold_phys,
                    len: cold,
                });
                cold_phys += cold;
            }
        }
        debug_assert_eq!(cold_phys, blocks_len);
        pieces.sort_by_key(|p| p.log_off);
        Self { pieces }
    }

    pub fn read<'a>(&self, obj_data: &'a [u8], off: usize, len: usize, scratch: &'a mut Vec<u8>) -> &'a [u8] {
        if len == 0 {
            return &[];
        }
        let idx = self.pieces.partition_point(|p| p.log_off + p.len <= off);
        if idx < self.pieces.len() {
            let p = &self.pieces[idx];
            if p.log_off <= off && off + len <= p.log_off + p.len {
                let start = p.phys_off + (off - p.log_off);
                return &obj_data[start..start + len];
            }
        }
        scratch.clear();
        scratch.reserve(len);
        let mut cur = off;
        let end = off + len;
        let mut i = idx;
        while cur < end && i < self.pieces.len() {
            let p = &self.pieces[i];
            let take_start = cur.max(p.log_off);
            let take_end = end.min(p.log_off + p.len);
            if take_end > take_start {
                let phys_start = p.phys_off + (take_start - p.log_off);
                scratch.extend_from_slice(&obj_data[phys_start..phys_start + (take_end - take_start)]);
                cur = take_end;
            }
            i += 1;
        }
        scratch.as_slice()
    }
}
