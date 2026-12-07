//! Native objects read in pieces, for `LogsStore`: the metadata an `OpenPlan` names (or else the
//! whole region after the blocks) at open, then blocks, codec ranges and identifiers on demand. Also the in-memory raw object writer and a per-column size inspector.

use super::ingest_raw::{encode_raw_object, BlockEncoder};
use super::spool::{RowSpool, Spool};
use super::term_index;
pub use super::lines::LineFile;
use super::{
    bloom_may_contain, col_rows_where, column_rows_eq, column_rows_num, COL_PEER, decode_any_column, decode_block_rows_read, decode_timestamps,
    needle_in, open_column,
    visit_column_rows, Lazy, ProjText,
    block_needle_rows, parse_section_directory, block_may_match, xxh64, TslogObject, BlockDecoder,
    SEC_BLOCKS, SEC_BLOOMS, SEC_INDEX, SEC_NUMRANGE, SEC_PROFILE, SEC_ROUTING,
};
use std::sync::Arc;
pub use zform::cells::Col;

/// A decoded block column retaining its compressed representation (`Col::Dict`, `Col::Const`,
/// `Col::Flat`, or native `i64` values) for batch operators.
pub enum BlockCol {
    Missing,
    Col(Col),
    Int(Vec<i64>),
}

impl BlockCol {
    #[inline]
    pub fn bytes<'a>(&'a self, row: usize, scratch: &'a mut Vec<u8>) -> Result<&'a [u8], String> {
        match self {
            BlockCol::Missing => Ok(&[]),
            BlockCol::Int(v) => match v.get(row) {
                None => Ok(&[]),
                Some(&x) => {
                    let mut buf = itoa::Buffer::new();
                    scratch.clear();
                    scratch.extend_from_slice(buf.format(x).as_bytes());
                    Ok(scratch.as_slice())
                }
            },
            BlockCol::Col(Col::Flat(c)) => Ok(c.get(row).unwrap_or(&[])),
            BlockCol::Col(Col::Const { val, .. }) => Ok(val.as_slice()),
            BlockCol::Col(Col::Dict { dict, ords }) => Ok(ords.get(row).and_then(|&o| dict.get(o as usize)).unwrap_or(&[])),
            BlockCol::Col(col) => col.get(row, scratch).map_err(|e| e.to_string()),
        }
    }

    #[inline]
    pub fn int(&self, row: usize, scratch: &mut Vec<u8>) -> Option<i64> {
        match self {
            BlockCol::Missing => None,
            BlockCol::Int(v) => v.get(row).copied(),
            BlockCol::Col(col) => {
                let b = match col {
                    Col::Flat(c) => c.get(row)?,
                    Col::Const { val, .. } => val.as_slice(),
                    Col::Dict { dict, ords } => dict.get(*ords.get(row)? as usize)?,
                    _ => col.get(row, scratch).ok()?,
                };
                std::str::from_utf8(b).ok()?.parse().ok()
            }
        }
    }

}

pub const FOOTER_LEN: usize = 12;

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    // Off: `decode_where` rebuilds every row, as before leaf scans, for tests comparing the two.
    pub static LEAF_SCAN: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Whether an object's last bytes contain the section-directory footer.
pub fn has_native_footer(tail: &[u8]) -> bool {
    tail.len() >= FOOTER_LEN && tail.ends_with(b"TSL3")
}

/// Where the blocks end, from the object's last `tail.len()` bytes; None when the tail does not
/// reach back to the section directory.
/// Where the blocks end and where the metadata a reader needs begins. Writers lay the term
/// index (and older ones a routing filter) first so that readers skip them.
pub fn meta_bounds(tail: &[u8], size: usize) -> Result<Option<(usize, usize)>, String> {
    if !has_native_footer(tail) {
        return Err("not a native object".into());
    }
    let end = tail.len() - FOOTER_LEN;
    if end < 4 {
        return Ok(None);
    }
    let dir_len = u32::from_le_bytes(tail[end - 4..end].try_into().unwrap()) as usize;
    if dir_len + 4 > end {
        return Ok(None);
    }
    let secs = parse_section_directory(&tail[..end], size)?;
    let blocks = secs.iter().find(|s| s.kind == SEC_BLOCKS).ok_or("missing SEC_BLOCKS")?;
    let blocks_end = blocks.off + blocks.len;
    let mut meta = blocks_end;
    while let Some(s) = secs.iter().find(|s| matches!(s.kind, SEC_ROUTING | term_index::SECTION) && s.off == meta && s.len > 0) {
        meta = s.off + s.len;
    }
    Ok(Some((blocks_end, meta)))
}

/// What an open of a native object reads: its last bytes from `tail_off`, and `ranges` before
/// them. Zform ranges and identifier sections are read on demand.
#[derive(Debug, PartialEq)]
pub struct OpenPlan {
    pub blocks_end: usize,
    pub meta_off: usize,
    pub tail_off: usize,
    /// An exact short tail containing the block index and section directory; zero when far apart.
    pub count_tail: usize,
    pub ranges: Vec<(usize, usize)>,
}

/// `OpenPlan` from the object's last `tail.len()` bytes, which hold its section directory; None
/// when the section directory lies before `tail`.
pub fn open_plan(tail: &[u8], size: usize) -> Result<Option<OpenPlan>, String> {
    let Some((blocks_end, meta_off)) = meta_bounds(tail, size)? else { return Ok(None) };
    let secs = parse_section_directory(&tail[..tail.len() - FOOTER_LEN], size)?;
    let lazy = |k: u16| matches!(k, super::ident_index::SECTION | super::format::SEC_ZLINES | super::format::SEC_ZINDEX);
    let tail_off = secs.iter().filter(|s| lazy(s.kind)).map(|s| s.off + s.len).fold(meta_off, usize::max);
    let mut ranges: Vec<(usize, usize)> = secs
        .iter()
        .filter(|s| s.len > 0 && s.off < tail_off && !lazy(s.kind) && !matches!(s.kind, SEC_BLOCKS | SEC_ROUTING | term_index::SECTION))
        .map(|s| (s.off, s.len))
        .collect();

    ranges.sort_unstable();
    let count_tail = secs.iter().find(|s| s.kind == SEC_INDEX)
        .map(|s| size - s.off).filter(|&len| len < COUNT_TAIL_PROBE).unwrap_or(0);
    Ok(Some(OpenPlan { blocks_end, meta_off, tail_off, count_tail, ranges }))
}

pub fn blocks_end(tail: &[u8], size: usize) -> Result<Option<usize>, String> {
    Ok(meta_bounds(tail, size)?.map(|(end, _)| end))
}

/// One block's index entry.
#[derive(Clone, Debug)]
pub struct BlockInfo {
    pub labels: Vec<(String, String)>,
    pub min_t: i64,
    pub max_t: i64,
    pub rows: usize,
    pub off: usize,
    pub len: usize,
}

pub const COUNT_TAIL_PROBE: usize = 4096;

/// The sections required to count rows by timestamp without opening the message file.
pub struct CountIndex {
    pub off: usize,
    pub len: usize,
    blocks: std::ops::Range<usize>,
}

pub fn count_index_range(tail: &[u8], size: usize) -> Result<Option<CountIndex>, String> {
    if !has_native_footer(tail) || tail.len() > size { return Err("bad object footer".into()); }
    let end = tail.len() - FOOTER_LEN;
    let declared = u64::from_le_bytes(tail[end..end + 8].try_into().unwrap());
    if declared > (size - FOOTER_LEN) as u64 { return Err("corrupt footer actual_len".into()); }
    if meta_bounds(tail, size)?.is_none() { return Ok(None); }
    let secs = parse_section_directory(&tail[..end], size)?;
    let Some(blocks) = secs.iter().find(|s| s.kind == SEC_BLOCKS && s.version == 1) else { return Ok(None) };
    let index = secs.iter().find(|s| s.kind == SEC_INDEX).ok_or("missing SEC_INDEX")?;
    Ok(Some(CountIndex { off: index.off, len: index.len, blocks: blocks.off..blocks.off + blocks.len }))
}

impl CountIndex {
    pub fn decode(&self, bytes: &[u8]) -> Result<Vec<(BlockInfo, (usize, usize))>, String> {
        if bytes.len() != self.len { return Err("truncated block index".into()); }
        let raw = BlockDecoder::new().decompress_frame(bytes, 64 << 20)?;
        let (entries, _) = TslogObject::read_block_index(raw, false)?;
        entries.into_iter().map(|e| {
            let end = e.block_off.checked_add(e.block_len).ok_or("block range overflow")?;
            let (off, len) = e.ts_range;
            if e.block_off < self.blocks.start || end > self.blocks.end || e.min_t > e.max_t ||
                (len != 0 && (off < e.block_off || off.checked_add(len).is_none_or(|v| v > end))) {
                return Err("invalid block or timestamp range in count index".into());
            }
            Ok((BlockInfo { labels: e.labels, min_t: e.min_t, max_t: e.max_t,
                rows: e.count, off: e.block_off, len: e.block_len }, e.ts_range))
        }).collect()
    }
}

/// A block's timestamps (in the object's unit), messages and field columns, columns by name.
pub type BlockRows = (Vec<i64>, Vec<Vec<u8>>, Vec<(String, Vec<Vec<u8>>)>);

/// What a read ordered by time takes from a block: of the rows it would read, at most `rows`,
/// the newest (or oldest), each at a time `admits` passes.
pub struct Edge<'a> {
    pub newest: bool,
    pub rows: usize,
    pub admits: &'a (dyn Fn(i64) -> bool + Sync),
}

/// Rows of a block an `Edge` left for a later read, and the time of the first of them.
pub type Left = (i64, Vec<usize>);

impl Edge<'_> {
    /// Cuts the rows of a block that `keep` marks (all when None) down to those the edge takes.
    fn take(&self, ts: &[i64], keep: Option<&[bool]>) -> (Option<Vec<usize>>, Option<Left>) {
        let mut take: Vec<usize> = (0..ts.len()).filter(|&r| keep.is_none_or(|k| k[r]) && (self.admits)(ts[r])).collect();
        if take.len() == ts.len() && take.len() <= self.rows {
            return (None, None);
        }
        let mut left = Vec::new();
        if take.len() > self.rows {
            take.select_nth_unstable_by_key(self.rows - 1, |r| if self.newest { !ts[*r] } else { ts[*r] });
            left = take.split_off(self.rows);
            take.sort_unstable();
            left.sort_unstable();
        }
        let first = left.iter().map(|&r| ts[r]);
        let first = if self.newest { first.max() } else { first.min() };
        (Some(take), first.map(|t| (t, left)))
    }
}

/// An object of `size` bytes holding its non-block region and whichever blocks were filled in.
/// The rest is zeroes nothing reads; untouched pages of the buffer are never faulted in.
/// A line needle: its bytes, whether it is a whole word, and whether it ignores ASCII case (then
/// the bytes are lowercase and hold a letter).
pub type Line<'a> = (&'a [u8], bool, bool);

pub struct NativeView {
    buf: Vec<u8>,
    pub blocks: Vec<BlockInfo>,
    /// Which blocks' bytes are in the buffer.
    pub loaded: Vec<bool>,
    /// End of the last indexed block. Small timestamp-only block regions can be fetched in one read.
    pub block_data_end: usize,
    /// Where the sections read at open begin: after the blocks and any routing or term sections.
    pub meta_off: usize,
    /// False for hot/cold or projected layouts, whose blocks are not contiguous: use `whole`.
    pub sparse_ok: bool,
    pub fields_stored: bool,
    index: std::sync::Arc<super::ObjectIndex>,
    /// Exact matches by needle and whether it was matched as a word. They survive object
    /// reopening, and the substring ones are reused during row decoding.
    line_matches: std::sync::Mutex<std::collections::HashMap<(Vec<u8>, bool), LineMatches>>,
    /// Rows (ascending) a query's term-index lookups narrowed blocks to; a view lives for one query.
    pub narrowed: std::collections::HashMap<usize, Vec<usize>>,
    /// For a view opened from an `OpenPlan`, the parts it reads on demand.
    lazy: Option<Lazy>,
}

/// The blocks searched for a substring and the rows of them that hold it.
type LineMatches = std::sync::Arc<(Vec<bool>, super::lines::RowSet)>;

/// Bytes of an object a view may find already cached, by offset and length.
pub type Cached = Box<dyn Fn(usize, usize) -> Option<resource_budget::cache::Piece> + Send + Sync>;

impl NativeView {
    pub fn has_lines(&self) -> bool {
        self.object().is_ok_and(|o| o.lines.is_some())
    }

    pub fn block_ts_range(&self, b: usize) -> Option<(usize, usize)> {
        self.object().ok().and_then(|o| o.entries.get(b).map(|e| e.ts_range)).filter(|r| r.1 != 0)
    }
    /// Timestamp columns in physical block order.
    pub fn timestamp_ranges(&self) -> Result<Vec<(usize, usize)>, String> {
        Ok(self.object()?.entries.iter().map(|e| e.ts_range).collect())
    }

    /// A view over `meta`, the object's bytes from `meta_off` to its end; `blocks_end` is where
    /// its blocks stop (`meta_bounds`). Bytes between the two stay unread.
    pub fn open(size: usize, blocks_end: usize, meta_off: usize, meta: &[u8]) -> Result<Self, String> {
        if meta_off < blocks_end || meta_off + meta.len() != size {
            return Err("native meta region does not end the object".into());
        }
        let mut buf = vec![0u8; size];
        buf[meta_off..].copy_from_slice(meta);
        Self::from_buf(buf, meta_off, false, None)
    }

    /// A view over `tail`, the object's bytes from `plan.tail_off`, and `pieces`, its bytes at
    /// `plan.ranges`; what the rest holds besides blocks is read on demand (`take_missing`).
    pub fn open_planned(size: usize, plan: &OpenPlan, tail: &[u8], pieces: &[&[u8]], cached: Cached, lines: Option<&LineFile>) -> Result<Self, String> {
        if plan.tail_off + tail.len() != size || pieces.len() != plan.ranges.len() {
            return Err("native open plan does not match its reads".into());
        }
        let mut buf = vec![0u8; size];
        buf[plan.tail_off..].copy_from_slice(tail);
        for (&(off, len), p) in plan.ranges.iter().zip(pieces) {
            if p.len() != len {
                return Err(format!("range at {off} is {len} bytes, got {}", p.len()));
            }
            buf[off..off + len].copy_from_slice(p);
        }
        let mut view = Self::from_buf(buf, plan.meta_off, false, lines)?;
        let (slots, ident) = TslogObject::lazy_parts(&view.buf)?;
        let n = slots.len();
        view.lazy = Some(Lazy {
            slots,
            bytes: (0..n).map(|_| std::sync::OnceLock::new()).collect(),
            ident,
            cached,
            missing: std::sync::Mutex::new((Vec::new(), vec![false; n])),
            ranges: Default::default(),
        });
        Ok(view)
    }

    /// The object's zform file as opened, which a later `open_planned` of the object can take.
    pub fn line_file(&self) -> Option<LineFile> {
        self.index.line_file()
    }

    pub fn logical_field_names(&self) -> Result<Option<Vec<String>>, String> {
        super::logical_field_names(&self.buf)
    }

    pub fn whole(data: Vec<u8>) -> Result<Self, String> {
        let (_, meta) = meta_bounds(&data, data.len())?.ok_or("native section directory out of reach")?;
        Self::from_buf(data, meta, true, None)
    }

    /// Whether a call since the last `take_missing` lacked bytes the view reads on demand; its
    /// result is then incomplete, and the call must run again once they are `put`.
    pub fn missed(&self) -> bool {
        self.lazy.as_ref().is_some_and(Lazy::missed)
    }

    /// The (offset, length) ranges calls lacked, ascending.
    pub fn take_missing(&self) -> Vec<(u64, u64)> {
        self.lazy.as_ref().map_or(Vec::new(), |l| l.take_missing().into_iter().map(|(o, l)| (o as u64, l as u64)).collect())
    }

    pub fn put(&self, off: u64, bytes: resource_budget::cache::Piece) -> Result<(), String> {
        self.lazy.as_ref().ok_or("view reads nothing on demand")?.put(off as usize, bytes)
    }

    /// Keeps `piece`, the object's bytes at `off`, for the view's life (see `held`).
    pub fn keep(&self, off: u64, piece: resource_budget::cache::Piece) {
        if let Some(lazy) = &self.lazy { lazy.ranges.lock().unwrap().keep(off as usize, &piece) }
    }

    /// Buffers the view keeps from its reads on demand that overlap `[off, off + len)`, as
    /// (offset, bytes).
    pub fn held(&self, off: u64, len: u64) -> Vec<(u64, resource_budget::cache::Piece)> {
        let Some(lazy) = &self.lazy else { return Vec::new() };
        lazy.ranges.lock().unwrap().overlapping(off as usize, len as usize).into_iter().map(|(o, p)| (o as u64, p)).collect()
    }

    fn from_buf(buf: Vec<u8>, meta_off: usize, loaded: bool, lines: Option<&LineFile>) -> Result<Self, String> {
        let mut zdec = BlockDecoder::new();
        let obj = TslogObject::open_with(&buf, &mut zdec, lines)?;
        let blocks: Vec<BlockInfo> = obj
            .entries
            .iter()
            .map(|e| BlockInfo {
                labels: e.labels.clone(),
                min_t: e.min_t,
                max_t: e.max_t,
                rows: e.count,
                off: e.block_off,
                len: e.block_len,
            })
            .collect();
        let sparse_ok = obj.region_map.is_none();
        let fields_stored = obj.fields_stored;
        let index = obj.index;
        Ok(NativeView {
            fields_stored,
            index,
            loaded: vec![loaded; blocks.len()],
            block_data_end: blocks.iter().map(|b| b.off + b.len).max().unwrap_or(0),
            buf,
            blocks,
            meta_off,
            sparse_ok,
            line_matches: Default::default(),
            narrowed: Default::default(),
            lazy: None,
        })
    }

    pub fn fill(&mut self, b: usize, bytes: &[u8]) -> Result<(), String> {
        let blk = &self.blocks[b];
        if bytes.len() != blk.len {
            return Err(format!("block {b} is {} bytes, got {}", blk.len, bytes.len()));
        }
        self.buf[blk.off..blk.off + blk.len].copy_from_slice(bytes);
        self.loaded[b] = true;
        Ok(())
    }

    /// Offset and length of the object's term index (`term_index::SECTION`) if it has one this
    /// build reads; the section lies before `meta_off`, so it is read by range.
    pub fn term_section(&self) -> Result<Option<(u64, u64)>, String> {
        let secs = parse_section_directory(&self.buf[..self.buf.len() - FOOTER_LEN], self.buf.len())?;
        let s = secs.iter().find(|s| s.kind == term_index::SECTION && s.version <= term_index::SECTION_VERSION);
        Ok(s.map(|s| (s.off as u64, s.len as u64)))
    }

    /// Ranked postings are read only on demand, from a range disjoint from every named section.
    pub fn ranked_section(&self) -> Result<Option<(usize, usize)>, String> {
        let end = self.buf.len() - FOOTER_LEN;
        let sections = parse_section_directory(&self.buf[..end], self.buf.len())?;
        ranked_range(&self.buf[..end], &sections)
    }

    pub fn ranked_fields(&self) -> Result<crate::ranked_index::FieldDirectory, String> {
        let end = self.buf.len() - FOOTER_LEN;
        let sections = parse_section_directory(&self.buf[..end], self.buf.len())?;
        field_directory(&self.buf[..end], &sections)
    }

    pub fn vector_fields(&self) -> Result<crate::vector_index::VectorDirectory, String> {
        let end = self.buf.len() - FOOTER_LEN;
        let sections = parse_section_directory(&self.buf[..end], self.buf.len())?;
        vector_directory(&self.buf[..end], &sections)
    }

    /// True when `SEC_FIELDS` v2 certifies the object has zero logical fields beyond the message,
    /// so `line_only` and aggregate BM25 postings are identical.
    pub fn logical_fields_empty(&self) -> Result<bool, String> {
        let end = self.buf.len() - FOOTER_LEN;
        let sections = parse_section_directory(&self.buf[..end], self.buf.len())?;
        let Some(sec) = sections.iter().find(|s| s.kind == super::format::SEC_FIELDS && s.version == 2) else {
            return Ok(false);
        };
        let bytes = self.buf.get(sec.off..sec.off + sec.len).ok_or("invalid fields section")?;
        let mut pos = 0;
        let n = super::wire::read_count(bytes, &mut pos)?;
        Ok(n == 0 && pos == bytes.len())
    }

    /// True when any block in the object carries a stored column named `name`.
    pub fn has_stored_column(&self, name: &str) -> bool {
        self.object()
            .is_ok_and(|o| o.entries.iter().any(|e| e.col_ranges.contains_key(name)))
    }

    /// Per block of `within`: whether it may hold every needle, using indexes and compressed
    /// matches. Other blocks are not searched and come back false. With `word` a needle counts
    /// only where no word byte adjoins it, as a JSON value lies in its line.
    pub fn may_contain_all(&self, within: &[bool], needles: &[&[u8]], word: bool) -> Result<Vec<bool>, String> {
        if within.len() != self.blocks.len() { return Err("block selection length mismatch".into()); }
        let mut pass = within.to_vec();
        if needles.is_empty() {
            return Ok(pass);
        }
        // Load the identifier filter only for substrings it indexes. Other needles
        // go straight to the message reader, including when they share this scan.
        let identifiers = if needles.iter().any(|n| super::ident_index::answers(n)) {
            let sections = parse_section_directory(&self.buf[..self.buf.len() - FOOTER_LEN], self.buf.len())?;
            let section = sections.iter().find(|s| s.kind == super::ident_index::SECTION && s.version == super::ident_index::VERSION);
            match (section, &self.lazy) {
                (Some(_), Some(l)) => l.section(l.ident).map(|s| s.ok_or("identifier section not read")).transpose()?,
                (Some(s), None) => Some(&self.buf[s.off..s.off + s.len]),
                _ => None,
            }
        } else {
            None
        };
        for needle in needles {
            let mut candidates = pass.clone();
            if let Some(bytes) = identifiers.filter(|_| super::ident_index::answers(needle)) {
                let mut pos = 0;
                let count = super::read_uvarint(bytes, &mut pos)? as usize;
                if count != pass.len() { return Err("identifier block count mismatch".into()); }
                for p in &mut candidates {
                    let len = super::read_uvarint(bytes, &mut pos)? as usize;
                    let end = pos.checked_add(len).ok_or("identifier index overflow")?;
                    let block = bytes.get(pos..end).ok_or("truncated identifier block")?;
                    *p = *p && super::ident_index::may_contain(block, needle)?;
                    pos = end;
                }
            }

            let obj = self.object()?;
            if let Some(lines) = &obj.lines {
                // A search of other blocks says nothing about these.
                let key = (needle.to_vec(), word);
                let cached = self.line_matches.lock().unwrap().get(&key).filter(|m| pass.iter().zip(&m.0).all(|(p, had)| !p || *had)).cloned();
                let found = match cached {
                    Some(found) => found,
                    None => {
                        let mut rows = super::lines::RowSet::default();
                        for (b, &candidate) in candidates.iter().enumerate() {
                            if candidate { rows.push_range(lines.starts[b], lines.starts[b + 1]); }
                        }
                        let found = std::sync::Arc::new((pass.clone(), lines.matching(needle, word, &rows)?));
                        self.line_matches.lock().unwrap().insert(key, found.clone());
                        found
                    }
                };
                for (b, p) in pass.iter_mut().enumerate() {
                    *p = *p && !found.1.intersect(&lines.rows(b, None)).is_empty();
                }
            } else {
                for (b, p) in pass.iter_mut().enumerate() {
                    *p &= candidates[b];
                    if *p && obj.entries[b].col_ranges.contains_key("_msg") {
                        *p = block_may_match(&obj, b, needle, false, false);
                    }
                }
            }
        }
        Ok(pass)
    }

    /// Per block: whether it stores a field column whose name passes `named`.
    pub fn stores_field(&self, named: &dyn Fn(&str) -> bool) -> Result<Vec<bool>, String> {
        let obj = self.object()?;
        Ok(obj.entries.iter().map(|e| e.col_ranges.keys().any(|k| named(k))).collect())
    }

    /// Narrows the `keep` blocks to the rows `may_contain_all` found to hold every one of
    /// `needles`, so a reader knows how few rows a block can yield before it fetches it.
    pub fn narrow_to_matches(&mut self, keep: &[bool], needles: &[&[u8]], word: bool) -> Result<(), String> {
        let found: Vec<LineMatches> = {
            let matches = self.line_matches.lock().unwrap();
            needles.iter().filter_map(|n| matches.get(&(n.to_vec(), word)).cloned()).collect()
        };
        let obj = self.object()?;
        let Some(lines) = obj.lines.as_ref().filter(|_| !found.is_empty()) else { return Ok(()) };
        let mut rows: Vec<(usize, Vec<usize>)> = Vec::new();
        for b in (0..self.blocks.len()).filter(|&b| keep[b]) {
            let all = lines.rows(b, None);
            for found in found.iter().filter(|found| found.0[b]) {
                rows.push((b, found.1.intersect(&all).iter().map(|r| (r - lines.starts[b]) as usize).collect()));
            }
        }
        drop(obj);
        for (b, sel) in rows {
            match self.narrowed.get_mut(&b) {
                Some(prev) => prev.retain(|r| sel.binary_search(r).is_ok()),
                None => drop(self.narrowed.insert(b, sel)),
            }
        }
        Ok(())
    }

    /// Candidate rows for equality or IN on derived JSON scalars. Ambiguous paths and
    /// older objects keep any row whose raw text or an escape could supply the value.
    pub fn match_derived(&self, keep: &[bool], key: Option<&str>, values: &[&[u8]]) -> Result<Vec<(usize, Option<Vec<usize>>)>, String> {
        if keep.len() != self.blocks.len() { return Err("block selection length mismatch".into()); }
        let obj = self.object()?;
        let path = key.filter(|k| k.split('.').count() <= 2 && k.split('.').all(|part|
            !part.is_empty() && part.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')));
        let mut fallback = keep.to_vec();
        let mut out = Vec::new();
        if let (Some(key), Some(lines)) = (path, &obj.lines) {
            let blocks = (0..keep.len()).filter(|&b| keep[b] && obj.entries[b].plain_field_paths);
            let mut within = super::lines::RowSet::default();
            for b in blocks.clone() {
                fallback[b] = false;
                for &(start, end) in lines.rows(b, self.narrowed.get(&b).map(Vec::as_slice)).ranges() {
                    within.push_range(start, end);
                }
            }
            if !within.is_empty() {
                let hits = lines.matching_field(&format!("$.{key}"), values, &within)?;
                for b in blocks {
                    let rows = hits.intersect(&lines.rows(b, None));
                    if !rows.is_empty() {
                        let partial = rows.len() < self.blocks[b].rows as u64;
                        out.push((b, partial.then(|| rows.iter().map(|r| (r - lines.starts[b]) as usize).collect())));
                    }
                }
            }
        }
        if fallback.contains(&true) {
            out.extend(self.match_line_terms(&fallback, values, true)?);
        }
        Ok(out)
    }

    /// Candidate blocks for a literal disjunction, with row offsets where the line index
    /// resolves a partial block. Older objects can rule out blocks through their blooms.
    pub fn match_any(&self, keep: &[bool], terms: &[String]) -> Result<Vec<(usize, Option<Vec<usize>>)>, String> {
        let terms: Vec<_> = terms.iter().map(String::as_bytes).collect();
        self.match_line_terms(keep, &terms, false)
    }

    fn match_line_terms(&self, keep: &[bool], terms: &[&[u8]], word: bool) -> Result<Vec<(usize, Option<Vec<usize>>)>, String> {
        let obj = self.object()?;
        if keep.len() != self.blocks.len() { return Err("block selection length mismatch".into()); }
        let blocks = (0..self.blocks.len()).filter(|&b| keep[b]);
        let Some(lines) = &obj.lines else {
            return Ok(blocks.filter(|&b| !obj.entries[b].col_ranges.contains_key("_msg")
                || (word && block_may_match(&obj, b, br"\", false, false))
                || terms.iter().any(|s| block_may_match(&obj, b, s, false, false)))
                .map(|b| (b, None)).collect());
        };
        let mut within = super::lines::RowSet::default();
        for b in blocks.clone() {
            for &(start, end) in lines.rows(b, self.narrowed.get(&b).map(Vec::as_slice)).ranges() {
                within.push_range(start, end);
            }
        }
        let hits = lines.matching_any(terms, word, &within)?;
        let mut out = Vec::new();
        for b in blocks {
            let selected = hits.intersect(&lines.rows(b, None));
            if !selected.is_empty() {
                let partial = selected.len() < self.blocks[b].rows as u64;
                out.push((b, partial.then(|| selected.iter().map(|r| (r - lines.starts[b]) as usize).collect())));
            }
        }
        Ok(out)
    }

    /// Per block: whether field column `col` may hold exactly `value`. False when the block has
    /// no such column.
    pub fn column_may_hold(&self, col: &str, value: &[u8]) -> Result<Vec<bool>, String> {
        self.column_may_hold_any(col, &[value])
    }

    /// `column_may_hold` for any of `values`.
    pub fn column_may_hold_any(&self, col: &str, values: &[&[u8]]) -> Result<Vec<bool>, String> {
        let obj = self.object()?;
        let hs: Vec<u64> = values.iter().map(|v| xxh64(v)).collect();
        Ok((0..obj.entries.len())
            .map(|b| {
                if !obj.entries[b].col_ranges.contains_key(col) {
                    return false;
                }
                match obj.bloom_dir.as_ref().and_then(|bd| bd.get_blooms(obj.data, b, col)) {
                    Some((tok, _)) => hs.iter().any(|&h| bloom_may_contain(tok, h)),
                    None => true,
                }
            })
            .collect())
    }

    /// Per block: whether field column `col` may hold a number passing `test`, given the span of
    /// the block's values; true when the block lacks the column or its span is not recorded.
    pub fn column_may_pass(&self, col: &str, test: &dyn Fn(f64, f64) -> bool) -> Result<Vec<bool>, String> {
        let obj = self.object()?;
        Ok(obj.entries.iter().map(|e| e.col_nums.get(col).is_none_or(|&(lo, hi)| test(lo, hi))).collect())
    }

    /// Decodes `blocks`, which must be loaded, in the order given, until `f` returns false.
    pub fn decode(&self, blocks: &[usize], mut f: impl FnMut(usize, BlockRows) -> bool) -> Result<(), String> {
        self.decode_where(blocks, &[], &[], &[], (i64::MIN, i64::MAX), None, None, |b, rows, _| f(b, rows))
    }

    /// Asks for the line ranges `decode_where` will read for `blocks` when it tests no stored
    /// column and no line but for the substrings `needles`, so that they can be fetched while
    /// the blocks load. A block whose rows only a scan would tell is left out.
    pub fn want_lines(&self, blocks: &[usize], needles: &[&[u8]]) -> Result<(), String> {
        if self.lazy.is_none() {
            return Ok(());
        }
        let obj = self.object()?;
        let Some(lines) = &obj.lines else { return Ok(()) };
        let matches = self.line_matches.lock().unwrap();
        'blocks: for &b in blocks {
            let mut rows = lines.rows(b, self.narrowed.get(&b).map(Vec::as_slice));
            for needle in needles {
                let Some(found) = matches.get(&(needle.to_vec(), false)).filter(|m| m.0[b]) else { continue 'blocks };
                rows = rows.intersect(&found.1);
            }
            lines.want(&rows);
        }
        Ok(())
    }

    /// `decode` narrowed to the rows whose stored `eqs` columns hold the value, and `nums` columns
    /// a number passing the test, or are empty (a block without the column keeps every row for
    /// it), to `narrowed`, to rows whose line holds
    /// every `lines` needle (see `Line`) where a planned line can be
    /// scanned without rebuilding it, to rows timed within `span` (inclusive), and to the columns
    /// named in `cols` when given, the line among them as `_msg`. Under `edge` only the rows it
    /// takes of those are read, and `f` is told the rows left. A block left with no row still
    /// reaches `f`, with none. From the first block that lacks bytes read on demand (`missed`),
    /// none reaches `f`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_where(
        &self,
        blocks: &[usize],
        eqs: &[(&str, &[u8])],
        nums: &[(&str, &dyn Fn(f64) -> bool)],
        lines: &[Line],
        span: (i64, i64),
        cols: Option<&[&str]>,
        edge: Option<&Edge>,
        mut f: impl FnMut(usize, BlockRows, Option<Left>) -> bool,
    ) -> Result<(), String> {
        if blocks.is_empty() {
            return Ok(());
        }
        if let Some(&b) = blocks.iter().find(|&&b| !self.loaded[b]) {
            return Err(format!("block {b} not loaded"));
        }
        let mut zdec = BlockDecoder::new();
        let mut obj = self.object()?;
        let mut scratch = Vec::new();
        #[cfg(any(test, feature = "test-support"))]
        let lines = if LEAF_SCAN.with(|c| c.get()) { lines } else { &[] };
        let wants_msg = |b: usize| cols.is_none_or(|c| c.contains(&"_msg")) && obj.entries[b].col_ranges.contains_key("_msg");
        // By block, the rows it keeps (all when None) and the equality columns those rows all match.
        let mut sels: Vec<Result<(Option<Vec<usize>>, Option<Left>, Vec<(&str, &[u8])>), String>> = Vec::with_capacity(blocks.len());
        // The lines of every block's rows when they were read already.
        let mut read: Vec<Option<Vec<Vec<u8>>>> = vec![None; blocks.len()];
        for (i, &b) in blocks.iter().enumerate() {
            let read = &mut read[i];
            sels.push((|| {
                let rows = obj.entries[b].count;
                let mut known = Vec::new();
                let mut keep: Option<Vec<bool>> = self.narrowed.get(&b).map(|sel| {
                    let mut k = vec![false; rows];
                    sel.iter().for_each(|&r| k[r] = true);
                    k
                });
                for (col, v) in eqs {
                    let Some(cr) = obj.entries[b].col_ranges.get(*col).copied() else { continue };
                    let raw = obj.column_bytes(b, cr, &mut scratch, &mut zdec)?;
                    let k = keep.get_or_insert_with(|| vec![true; rows]);
                    let mut deferred = false;
                    column_rows_eq(&raw, rows, v, &mut zdec, k, (!self.fields_stored).then_some(&mut deferred))?;
                    if !deferred { known.push((*col, *v)); }
                }
                let info = &self.blocks[b];
                let outside = info.min_t < span.0 || info.max_t > span.1;
                let ts = match outside || edge.is_some() {
                    true => {
                        let e = &obj.entries[b];
                        decode_timestamps(obj.read_range(e.ts_range.0, e.ts_range.1, &mut scratch), rows, &mut zdec)?
                    }
                    false => Vec::new(),
                };
                if outside {
                    let k = keep.get_or_insert_with(|| vec![true; rows]);
                    k.iter_mut().zip(&ts).for_each(|(k, &t)| *k &= t >= span.0 && t <= span.1);
                }
                for (col, test) in nums {
                    let Some(cr) = obj.entries[b].col_ranges.get(*col).copied() else { continue };
                    let raw = obj.column_bytes(b, cr, &mut scratch, &mut zdec)?;
                    let k = keep.get_or_insert_with(|| vec![true; rows]);
                    column_rows_num(&raw, rows, *test, &mut zdec, k, (!self.fields_stored).then_some(&mut false))?;
                }
                // Filter compressed columns before reconstructing the selected messages.
                if !lines.is_empty() && keep.as_ref().is_none_or(|k| k.contains(&true)) && obj.lines.is_some() {
                    for &(needle, word, fold) in lines {
                        let cached = (!word && !fold).then(|| self.line_matches.lock().unwrap().get(&(needle.to_vec(), false)).filter(|m| m.0[b]).cloned()).flatten();
                        let hits = match (cached, &obj.lines) {
                            (Some(found), Some(lines)) => found.1.intersect(&lines.rows(b, None)).iter().map(|r| (r - lines.starts[b]) as usize).collect(),
                            _ => block_needle_rows(&obj, b, needle, word, fold, &mut zdec, &mut scratch)?,
                        };
                        let k = keep.get_or_insert_with(|| vec![true; rows]);
                        let mut hit = vec![false; rows];
                        hits.into_iter().for_each(|r| hit[r] = true);
                        k.iter_mut().zip(hit).for_each(|(k, h)| *k &= h);
                    }
                }
                // A block without planned lines is tested on its decoded `_msg` column, which
                // then gives the kept rows their lines: one decode, and no copy of the rest.
                let mut msg = None;
                if !lines.is_empty() && obj.lines.is_none() && keep.as_ref().is_none_or(|k| k.contains(&true))
                    && let Some(&cr) = obj.entries[b].col_ranges.get("_msg") {
                    let col = open_column(obj.column(b, cr, &mut scratch)?, rows)?;
                    let k = keep.get_or_insert_with(|| vec![true; rows]);
                    let mut cell = Vec::new();
                    for (r, k) in k.iter_mut().enumerate().filter(|(_, k)| **k) {
                        let line = col.get(r, &mut cell).map_err(|e| e.to_string())?;
                        *k = lines.iter().all(|&(n, word, fold)| needle_in(line, n, word, fold));
                    }
                    msg = Some(col);
                }
                let (sel, left) = match edge {
                    Some(edge) => edge.take(&ts, keep.as_deref()),
                    None => (keep.map(|k| (0..rows).filter(|&r| k[r]).collect()), None),
                };
                if let (Some(col), true) = (msg, wants_msg(b)) {
                    let mut cell = Vec::new();
                    let mut line = |r: usize| col.get(r, &mut cell).map(<[u8]>::to_vec).map_err(|e| e.to_string());
                    *read = Some(match &sel {
                        Some(sel) => sel.iter().map(|&r| line(r)).collect::<Result<_, _>>()?,
                        None => (0..rows).map(line).collect::<Result<_, _>>()?,
                    });
                }
                Ok((sel, left, known))
            })());
        }
        // The lines of every block's rows in one read, so a zform block that several of the
        // object's blocks share is decoded once.
        if let Some(lines) = &obj.lines {
            let (mut ranges, mut parts) = (Vec::new(), Vec::new());
            for (i, (&b, sel)) in blocks.iter().zip(&sels).enumerate() {
                if let (Ok((sel, _, _)), true) = (sel, wants_msg(b)) {
                    ranges.extend_from_slice(lines.rows(b, sel.as_deref()).ranges());
                    parts.push((lines.starts[b], i));
                }
            }
            ranges.sort_unstable();
            let mut all = super::lines::RowSet::default();
            ranges.into_iter().for_each(|(s, e)| all.push_range(s, e));
            if parts.len() > 1 && !all.is_empty() {
                parts.sort_unstable();
                let mut got: Vec<(u64, Vec<u8>)> = Vec::with_capacity(all.len() as usize);
                match lines.each(&all, |row, rec| got.push((row, rec.to_vec()))) {
                    Ok(()) => {
                        let mut got = got.into_iter().peekable();
                        for (k, &(_, i)) in parts.iter().enumerate() {
                            let end = parts.get(k + 1).map_or(u64::MAX, |p| p.0);
                            read[i] = Some(std::iter::from_fn(|| got.next_if(|g| g.0 < end)).map(|g| g.1).collect());
                        }
                    }
                    // The pass reaches no `f`: rebuilding lines a block at a time would be wasted.
                    Err(_) if self.missed() => parts.iter().for_each(|&(_, i)| read[i] = Some(Vec::new())),
                    Err(e) => return Err(e),
                }
            }
        }
        for ((&b, sel), read) in blocks.iter().zip(sels).zip(read) {
            let decoded = sel.and_then(|(sel, left, known)| {
                decode_block_rows_read(&mut obj, b, sel.as_deref(), cols, &mut zdec, read, &known).map(|rows| (rows, left))
            });
            let (rows, left) = match decoded {
                Ok(rows) => rows,
                Err(_) if self.missed() => continue,
                Err(e) => return Err(e),
            };
            // Once bytes are missing, later blocks are decoded only to report what they lack.
            if !self.missed() && !f(b, rows, left) {
                break;
            }
        }
        Ok(())
    }

    /// `visit_fields` for one column.
    pub fn visit_field(
        &self,
        blocks: &[usize],
        col: &str,
        eqs: &[(&str, &[u8])],
        nums: &[(&str, &dyn Fn(f64) -> bool)],
        t: (i64, i64),
        mut f: impl FnMut(usize, i64, &[u8]) -> bool,
    ) -> Result<(Vec<usize>, bool, usize), String> {
        self.visit_fields(blocks, &[col], eqs, &[], nums, t, |b, t, v| f(b, t, v[0]))
    }

    /// Calls `f(block, t, values)` with columns `cols`' values (the line as `_msg`, a missing
    /// field empty) for each row of `blocks`, which must be loaded, within `t` whose stored
    /// `eqs` columns hold the value and `nums` columns hold a number passing the test; stops
    /// when `f` returns false. Returns the blocks it left to the row path instead, where a test
    /// or a value may come from the line: the block lacks a tested column or one of `cols`, a
    /// tested value is empty, or a value is empty on a row whose line is a JSON object; and
    /// whether `f` wants more; and how many of `blocks` it finished, fewer when one lacked bytes
    /// read on demand (`missed`).
    pub fn visit_fields(
        &self,
        blocks: &[usize],
        cols: &[&str],
        eqs: &[(&str, &[u8])],
        ins: &[(&str, &[&[u8]])],
        nums: &[(&str, &dyn Fn(f64) -> bool)],
        t: (i64, i64),
        f: impl FnMut(usize, i64, &[&[u8]]) -> bool,
    ) -> Result<(Vec<usize>, bool, usize), String> {
        self.visit_fields_with_line_eq(blocks, cols, None, eqs, ins, nums, t, f)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn visit_fields_with_line_eq(
        &self,
        blocks: &[usize],
        cols: &[&str],
        line_eq: Option<&[u8]>,
        eqs: &[(&str, &[u8])],
        ins: &[(&str, &[&[u8]])],
        nums: &[(&str, &dyn Fn(f64) -> bool)],
        t: (i64, i64),
        mut f: impl FnMut(usize, i64, &[&[u8]]) -> bool,
    ) -> Result<(Vec<usize>, bool, usize), String> {
        if let Some(&b) = blocks.iter().find(|&&b| !self.loaded[b]) {
            return Err(format!("block {b} not loaded"));
        }
        let mut zdec = BlockDecoder::new();
        let obj = self.object()?;
        let mut scratch = Vec::new();
        let mut rows_path = Vec::new();
        // The same test as `auto_extract_json_fields`: Unicode trim, then braces.
        let json = |line: &[u8]| std::str::from_utf8(line).is_ok_and(|s| s.trim().starts_with('{') && s.trim().ends_with('}'));
        // Finish all range discovery, but emit only the prefix before the first miss.
        let mut done = None;
        for (i, &b) in blocks.iter().enumerate() {
            let skip = |rows_path: &mut Vec<usize>| {
                if !self.missed() {
                    rows_path.push(b);
                }
            };
            let result = (|| -> Result<bool, String> {
                let e = &obj.entries[b];
                let rows = e.count;
                let tested = eqs.iter().map(|(c, _)| *c)
                    .chain(ins.iter().map(|(c, _)| *c))
                    .chain(nums.iter().map(|(c, _)| *c));
                let range = |c: &str| e.col_ranges.get(c).copied();
                if line_eq.is_some() && (obj.lines.is_some() || range("_msg").is_none()) {
                    skip(&mut rows_path);
                    return Ok(true);
                }
                if self.fields_stored && tested.clone().any(|c| range(c).is_none()) {
                    return Ok(true);
                }
                if !self.fields_stored && tested.chain(cols.iter().copied()).any(|c| range(c).is_none()) {
                    skip(&mut rows_path);
                    return Ok(true);
                }
                let ts_raw = obj.read_range(e.ts_range.0, e.ts_range.1, &mut scratch).to_vec();
                let ts = decode_timestamps(&ts_raw, rows, &mut zdec)?;
                let mut keep: Vec<bool> = ts.iter().map(|&x| x >= t.0 && x <= t.1).collect();
                let mut deferred = false;
                // A column tested here is read again for its values without a second decode.
                let mut opened: Vec<(String, Col)> = Vec::new();
                if let Some(target) = line_eq {
                    let i = opened_col(&obj, b, "_msg", &mut opened, &mut scratch)?;
                    let matches = zform::column::matching(&opened[i].1, |x| x == target).map_err(|e| e.to_string())?;
                    for (k, m) in keep.iter_mut().zip(matches) { *k &= m; }
                }
                for (c, v) in eqs {
                    if deferred {
                        break;
                    }
                    let i = opened_col(&obj, b, c, &mut opened, &mut scratch)?;
                    col_rows_where(&opened[i].1, &|x| x == *v, &mut keep, (!self.fields_stored).then_some(&mut deferred))?;
                }
                for (c, vs) in ins {
                    if deferred {
                        break;
                    }
                    let set: super::ByteSet<&[u8]> = vs.iter().copied().collect();
                    let i = opened_col(&obj, b, c, &mut opened, &mut scratch)?;
                    col_rows_where(&opened[i].1, &|x| set.contains(x), &mut keep, (!self.fields_stored).then_some(&mut deferred))?;
                }
                for (c, test) in nums {
                    if deferred {
                        break;
                    }
                    let cr = range(c).unwrap();
                    let raw = obj.column_bytes(b, cr, &mut scratch, &mut zdec)?;
                    column_rows_num(&raw, rows, *test, &mut zdec, &mut keep, (!self.fields_stored).then_some(&mut deferred))?;
                }
                if deferred {
                    skip(&mut rows_path);
                    return Ok(true);
                }
                let sel: Vec<usize> = (0..rows).filter(|&r| keep[r]).collect();
                if sel.is_empty() {
                    return Ok(true);
                }
                // Resolve peer columns up front so their target column (such as `span_id`) is
                // opened once in `opened` rather than decoded twice.
                for &col in cols {
                    if range(col).is_some_and(|cr| cr.mode == COL_PEER) {
                        opened_col(&obj, b, col, &mut opened, &mut scratch)?;
                    }
                }
                // Each column's selected values, flat, with the end of each value.
                let mut data: Vec<Vec<u8>> = vec![Vec::new(); cols.len()];
                let mut ends: Vec<Vec<usize>> = vec![Vec::with_capacity(sel.len()); cols.len()];
                let mut empty = vec![false; sel.len()];
                for (c, col) in cols.iter().enumerate() {
                    let Some(cr) = range(col) else {
                        ends[c].resize(sel.len(), 0);
                        continue;
                    };
                    let (d, en) = (&mut data[c], &mut ends[c]);
                    if cr.mode == COL_PEER || opened.iter().any(|(n, _)| n == col) {
                        let i = opened_col(&obj, b, col, &mut opened, &mut scratch)?;
                        let column = &opened[i].1;
                        let mut cell = Vec::new();
                        for &r in &sel {
                            d.extend_from_slice(column.get(r, &mut cell).map_err(|e| e.to_string())?);
                            en.push(d.len());
                        }
                    } else {
                        let raw = obj.column_bytes(b, cr, &mut scratch, &mut zdec)?;
                        visit_column_rows(&raw, rows, Some(&sel), &mut zdec, |_, v| {
                            d.extend_from_slice(v);
                            en.push(d.len());
                        })?;
                    }
                    if en.len() != sel.len() {
                        return Err("column shorter than its block".into());
                    }
                    for (i, w) in en.windows(2).enumerate() {
                        empty[i + 1] |= w[0] == w[1];
                    }
                    empty[0] |= en[0] == 0;
                }
                let value = |c: usize, i: usize| -> &[u8] { &data[c][if i == 0 { 0 } else { ends[c][i - 1] }..ends[c][i]] };
                if !self.fields_stored && empty.contains(&true) {
                    // Projection can resolve missing fields without rebuilding codec-backed lines.
                    if obj.lines.is_some() && !cols.contains(&"_msg") {
                        skip(&mut rows_path);
                        return Ok(true);
                    }
                    let derived = match cols.iter().position(|c| *c == "_msg") {
                        Some(m) => (0..sel.len()).any(|i| empty[i] && json(value(m, i))),
                        None => match range("_msg") {
                            None => false,
                            Some(cr) => {
                                let esel: Vec<usize> = (0..sel.len()).filter(|&i| empty[i]).map(|i| sel[i]).collect();
                                let raw = obj.column_bytes(b, cr, &mut scratch, &mut zdec)?;
                                let mut any = false;
                                visit_column_rows(&raw, rows, Some(&esel), &mut zdec, |_, v| any |= json(v))?;
                                any
                            }
                        },
                    };
                    if derived {
                        skip(&mut rows_path);
                        return Ok(true);
                    }
                }
                if self.missed() {
                    return Ok(true);
                }
                let mut row = Vec::with_capacity(cols.len());
                for (j, &r) in sel.iter().enumerate() {
                    row.clear();
                    row.extend((0..cols.len()).map(|c| value(c, j)));
                    if !f(b, ts[r], &row) {
                        return Ok(false);
                    }
                }
                Ok(true)
            })();
            if self.missed() {
                done.get_or_insert(i);
                continue;
            }
            if !result? {
                return Ok((rows_path, false, i + 1));
            }
        }
        Ok((rows_path, true, done.unwrap_or(blocks.len())))
    }

    /// Visits `blocks` with native compressed `BlockCol`s (`Col::Dict`, `Col::Const`, `Col::Flat`,
    /// `BlockCol::Int`) intact for objects with `fields_stored` (such as `.tspan`), avoiding
    /// per-row byte-slice materialization and integer formatting.
    #[allow(clippy::too_many_arguments)]
    pub fn visit_columns(
        &self,
        blocks: &[usize],
        cols: &[&str],
        line_eq: Option<&[u8]>,
        eqs: &[(&str, &[u8])],
        ins: &[(&str, &[&[u8]])],
        nums: &[(&str, &dyn Fn(f64) -> bool)],
        t: (i64, i64),
        mut f: impl FnMut(usize, &[i64], &[usize], &[BlockCol]) -> bool,
    ) -> Result<(Vec<usize>, bool, usize), String> {
        if let Some(&b) = blocks.iter().find(|&&b| !self.loaded[b]) {
            return Err(format!("block {b} not loaded"));
        }
        let mut zdec = BlockDecoder::new();
        let obj = self.object()?;
        let mut scratch = Vec::new();
        let mut rows_path = Vec::new();
        let json = |line: &[u8]| std::str::from_utf8(line).is_ok_and(|s| s.trim().starts_with('{') && s.trim().ends_with('}'));
        let mut done = None;
        for (i, &b) in blocks.iter().enumerate() {
            let result = (|| -> Result<bool, String> {
                let e = &obj.entries[b];
                let rows = e.count;
                let mut tested = eqs.iter().map(|(c, _)| *c)
                    .chain(ins.iter().map(|(c, _)| *c))
                    .chain(nums.iter().map(|(c, _)| *c));
                let range = |c: &str| e.col_ranges.get(c).copied();
                if (!self.fields_stored || line_eq.is_some() || cols.contains(&"_msg")) && obj.lines.is_some() {
                    if !self.missed() { rows_path.push(b); }
                    return Ok(true);
                }
                if line_eq.is_some() && range("_msg").is_none() {
                    return Ok(true);
                }
                if tested.any(|c| range(c).is_none()) {
                    if !self.fields_stored && !self.missed() { rows_path.push(b); }
                    return Ok(true);
                }
                let ts_raw = obj.read_range(e.ts_range.0, e.ts_range.1, &mut scratch).to_vec();
                let ts = decode_timestamps(&ts_raw, rows, &mut zdec)?;
                let mut keep: Vec<bool> = ts.iter().map(|&x| x >= t.0 && x <= t.1).collect();
                if !keep.contains(&true) {
                    return Ok(true);
                }
                let mut deferred = false;
                let mut opened: Vec<(String, Col)> = Vec::new();
                if let Some(target) = line_eq {
                    let idx = opened_col(&obj, b, "_msg", &mut opened, &mut scratch)?;
                    let matches = zform::column::matching(&opened[idx].1, |x| x == target).map_err(|e| e.to_string())?;
                    for (k, m) in keep.iter_mut().zip(matches) { *k &= m; }
                    if !keep.contains(&true) { return Ok(true); }
                }
                for (c, v) in eqs {
                    if deferred { break; }
                    let idx = opened_col(&obj, b, c, &mut opened, &mut scratch)?;
                    col_rows_where(&opened[idx].1, &|x| x == *v, &mut keep, (!self.fields_stored).then_some(&mut deferred))?;
                }
                for (c, vs) in ins {
                    if deferred { break; }
                    let set: super::ByteSet<&[u8]> = vs.iter().copied().collect();
                    let idx = opened_col(&obj, b, c, &mut opened, &mut scratch)?;
                    col_rows_where(&opened[idx].1, &|x| set.contains(x), &mut keep, (!self.fields_stored).then_some(&mut deferred))?;
                }
                let mut opened_ints: Vec<(String, Vec<i64>)> = Vec::new();
                for (c, test) in nums {
                    if deferred { break; }
                    let cr = range(c).unwrap();
                    let raw = obj.column_bytes(b, cr, &mut scratch, &mut zdec)?;
                    if let Some((&super::COL_INTEGER, payload)) = raw.split_first() {
                        let ints = super::columns::decode_integers(payload, rows)?;
                        for (k, &x) in keep.iter_mut().zip(&ints) { *k &= test(x as f64); }
                        opened_ints.push(((*c).to_string(), ints));
                    } else {
                        column_rows_num(&raw, rows, *test, &mut zdec, &mut keep, (!self.fields_stored).then_some(&mut deferred))?;
                    }
                }
                if deferred {
                    if !self.missed() { rows_path.push(b); }
                    return Ok(true);
                }
                let sel: Vec<usize> = (0..rows).filter(|&r| keep[r]).collect();
                if sel.is_empty() {
                    return Ok(true);
                }
                for &col in cols {
                    if range(col).is_some_and(|cr| cr.mode == COL_PEER) {
                        opened_col(&obj, b, col, &mut opened, &mut scratch)?;
                    }
                }
                let mut out_cols = Vec::with_capacity(cols.len());
                for &col in cols {
                    let Some(cr) = range(col) else {
                        out_cols.push(BlockCol::Missing);
                        continue;
                    };
                    if let Some(pos) = opened_ints.iter().position(|(n, _)| n == col) {
                        out_cols.push(BlockCol::Int(opened_ints.swap_remove(pos).1));
                        continue;
                    }
                    if let Some(pos) = opened.iter().position(|(n, _)| n == col) {
                        out_cols.push(BlockCol::Col(opened[pos].1.clone()));
                        continue;
                    }
                    if cr.mode == super::COL_INTEGER {
                        let raw = obj.column_bytes(b, cr, &mut scratch, &mut zdec)?;
                        let payload = raw.get(1..).ok_or("empty integer column")?;
                        out_cols.push(BlockCol::Int(super::columns::decode_integers(payload, rows)?));
                    } else {
                        let idx = opened_col(&obj, b, col, &mut opened, &mut scratch)?;
                        out_cols.push(BlockCol::Col(opened[idx].1.clone()));
                    }
                }
                if !self.fields_stored && range("_msg").is_some() {
                    let msg_idx = match opened.iter().position(|(n, _)| n == "_msg") {
                        Some(idx) => idx,
                        None => opened_col(&obj, b, "_msg", &mut opened, &mut scratch)?,
                    };
                    let has_json = match &opened[msg_idx].1 {
                        Col::Const { val, .. } => json(val),
                        Col::Dict { dict, .. } => (0..dict.len()).any(|o| dict.get(o).is_some_and(json)),
                        Col::Flat(c) => sel.iter().any(|&r| c.get(r).is_some_and(json)),
                        other => sel.iter().any(|&r| other.get(r, &mut scratch).is_ok_and(json)),
                    };
                    if has_json {
                        if !self.missed() { rows_path.push(b); }
                        return Ok(true);
                    }
                }
                if self.missed() {
                    return Ok(true);
                }
                Ok(f(b, &ts, &sel, &out_cols))
            })();
            if self.missed() {
                done.get_or_insert(i);
                continue;
            }
            if !result? {
                return Ok((rows_path, false, i + 1));
            }
        }
        Ok((rows_path, true, done.unwrap_or(blocks.len())))
    }

    fn object(&self) -> Result<TslogObject<'_>, String> {
        let mut obj = TslogObject::from_index(&self.buf, self.index.clone())?;
        if let Some(l) = &self.lazy {
            obj.attach(l);
        }
        Ok(obj)
    }

    /// Per loaded block in `blocks`, the stored columns named in `cols` (None where the block
    /// lacks one), without timestamps, the line or derived fields.
    pub fn columns_each(&self, blocks: &[usize], cols: &[&str], mut f: impl FnMut(Vec<Option<Vec<Vec<u8>>>>)) -> Result<(), String> {
        if let Some(&b) = blocks.iter().find(|&&b| !self.loaded[b]) {
            return Err(format!("block {b} not loaded"));
        }
        let mut zdec = BlockDecoder::new();
        let obj = self.object()?;
        let mut scratch = Vec::new();
        for &b in blocks {
            let rows = obj.entries[b].count;
            let mut stored = Vec::with_capacity(cols.len());
            for col in cols {
                stored.push(match obj.entries[b].col_ranges.get(*col).copied() {
                    Some(cr) => {
                        let raw = obj.column_bytes(b, cr, &mut scratch, &mut zdec)?;
                        Some(decode_any_column(&raw, rows, &mut zdec)?)
                    }
                    None => None,
                });
            }
            f(stored);
        }
        Ok(())
    }

    /// Loaded block `b`'s timestamps; per name in `cols`, its stored column if the block has one;
    /// per key in `keys`, each row's JSON text at that key of the compressed `_msg`.
    /// None when the block requires row parsing to preserve field semantics.
    pub fn project(&self, b: usize, cols: &[&str], keys: &[&str]) -> Result<Option<Projection>, String> {
        if !self.loaded[b] {
            return Err(format!("block {b} not loaded"));
        }
        let mut zdec = BlockDecoder::new();
        let mut obj = self.object()?;
        Self::project_object(&mut obj, b, cols, keys, &mut zdec)
    }

    /// Fast single-field raw JSON lexeme projection for grouped counting: decodes `_ts` first,
    /// restricts to `span`, and returns `(ts, arena, spans)` when the block holds no stored
    /// override for `stored_col` or `whole_col`.
    pub fn project_single_field_arena(
        &self,
        b: usize,
        span: (i64, i64),
        stored_col: &str,
        whole_col: &str,
        key: &str,
    ) -> Result<Option<(Vec<i64>, Vec<u8>, Vec<(u32, u32)>)>, String> {
        if !self.loaded[b] {
            return Err(format!("block {b} not loaded"));
        }
        if key.split('.').count() > 2 || key.split('.').any(|p| !path_key_plain(p.as_bytes())) {
            return Ok(None);
        }
        let mut zdec = BlockDecoder::new();
        let obj = self.object()?;
        let e = &obj.entries[b];
        if !e.plain_field_paths || e.col_ranges.contains_key(stored_col) || e.col_ranges.contains_key(whole_col) {
            return Ok(None);
        }
        let Some(lines) = &obj.lines else { return Ok(None) };
        let mut scratch = Vec::new();
        if !e.col_ranges.contains_key("_msg") {
            return Ok(None);
        }
        let rows = e.count;
        let ts_raw = obj.read_range(e.ts_range.0, e.ts_range.1, &mut scratch).to_vec();
        let ts = decode_timestamps(&ts_raw, rows, &mut zdec)?;
        let outside = self.blocks[b].min_t < span.0 || self.blocks[b].max_t > span.1;
        let (sel, ts): (Option<Vec<usize>>, Vec<i64>) = if outside {
            let s: Vec<usize> = (0..rows).filter(|&r| ts[r] >= span.0 && ts[r] <= span.1).collect();
            if s.is_empty() {
                return Ok(Some((Vec::new(), Vec::new(), Vec::new())));
            }
            let filtered_ts = s.iter().map(|&r| ts[r]).collect();
            (Some(s), filtered_ts)
        } else {
            (None, ts)
        };
        let Some((arena, spans)) = lines.project_single_arena(b, sel.as_deref(), &format!("$.{key}"))? else {
            return Ok(None);
        };
        Ok(Some((ts, arena, spans)))
    }

    /// Projects loaded blocks in order, batching missing ranges across the remaining blocks.
    /// Returns whether the callback wants more and the number of blocks consumed. A retry
    /// must start after that prefix so aggregates never see the same row twice.
    pub fn project_each(
        &self,
        blocks: &[usize],
        cols: &[&str],
        keys: &[&str],
        mut f: impl FnMut(usize, Option<Projection>) -> bool,
    ) -> Result<(bool, usize), String> {
        if let Some(&b) = blocks.iter().find(|&&b| !self.loaded[b]) {
            return Err(format!("block {b} not loaded"));
        }
        let mut zdec = BlockDecoder::new();
        let mut obj = self.object()?;
        let mut done = None;
        for (i, &b) in blocks.iter().enumerate() {
            let projected = Self::project_object(&mut obj, b, cols, keys, &mut zdec);
            if self.missed() {
                done.get_or_insert(i);
                continue;
            }
            if !f(b, projected?) {
                return Ok((false, i + 1));
            }
        }
        Ok((true, done.unwrap_or(blocks.len())))
    }

    fn project_object(
        obj: &mut TslogObject<'_>,
        b: usize,
        cols: &[&str],
        keys: &[&str],
        zdec: &mut BlockDecoder,
    ) -> Result<Option<Projection>, String> {
        let e = &obj.entries[b];
        let rows = e.count;
        let mut scratch = Vec::new();
        // With no key asked for, no message is read, whatever form the block keeps it in.
        let derived = if keys.is_empty() {
            Vec::new()
        } else if let Some(lines) = obj.lines.as_ref().filter(|_| e.plain_field_paths) {
            if keys.iter().any(|key| key.split('.').count() > 2 || key.split('.').any(|part| !path_key_plain(part.as_bytes()))) {
                return Ok(None);
            }
            let paths: Vec<String> = keys.iter().map(|k| format!("$.{k}")).collect();
            let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
            let Some(values) = lines.project(b, &refs)? else { return Ok(None) };
            values
        } else {
            return Ok(None);
        };
        let ts_range = obj.entries[b].ts_range;
        let ts_raw = obj.read_range(ts_range.0, ts_range.1, &mut scratch).to_vec();
        let ts = decode_timestamps(&ts_raw, rows, zdec)?;
        let mut stored = Vec::with_capacity(cols.len());
        for col in cols {
            stored.push(match obj.entries[b].col_ranges.get(*col).copied() {
                Some(cr) => {
                    let raw = obj.column_bytes(b, cr, &mut scratch, zdec)?;
                    Some(decode_any_column(&raw, rows, zdec)?)
                }
                None => None,
            });
        }
        Ok(Some(Projection { ts, stored, derived }))
    }
}

/// `NativeView::project`'s output, indexed like its arguments.
pub struct Projection {
    pub ts: Vec<i64>,
    pub stored: Vec<Option<Vec<Vec<u8>>>>,
    pub derived: Vec<Vec<(ProjText, Vec<u8>)>>,
}

/// Builds one unplanned (stage-1) object in memory.
pub struct RawBuilder {
    rows: RowSpool,
    labels: Vec<(String, String)>,
}

impl Default for RawBuilder {
    fn default() -> Self {
        RawBuilder { rows: RowSpool::new(Spool::memory()), labels: Vec::new() }
    }
}

pub struct RawObject {
    pub data: Vec<u8>,
    pub min_t: i64,
    pub max_t: i64,
}

impl RawBuilder {
    pub fn set_field_names(&mut self, names: Vec<String>) { self.rows.field_names = Some(names); }

    /// Field keys must be unique, non-empty and not `_msg`.
    pub fn push(
        &mut self,
        labels: &[(String, String)],
        ts: i64,
        msg: &[u8],
        fields: &[(&str, &[u8])],
    ) -> Result<(), String> {
        let labels = if labels.windows(2).all(|w| w[0].0 < w[1].0) {
            labels
        } else {
            self.labels = labels.to_vec();
            self.labels.sort();
            self.labels.dedup_by(|a, b| a.0 == b.0);
            &self.labels
        };
        self.rows.push(labels, ts, msg, fields)?;
        Ok(())
    }

    pub fn finish(mut self, zstd_level: i32) -> Result<Option<RawObject>, String> {
        let mut zenc = BlockEncoder::new(zstd_level);
        Ok(encode_raw_object(&mut self.rows, &mut zenc, true, false)?
            .map(|o| RawObject { data: o.data, min_t: o.min_t, max_t: o.max_t }))
    }
}

/// Bytes per section and per column (summed over blocks), and the column's encodings.
#[derive(Debug, Default)]
pub struct Inspection {
    pub blocks: usize,
    pub rows: usize,
    pub sections: Vec<(&'static str, usize)>,
    /// `(name, bytes, blocks holding it, encodings)`, largest first. `_ts` is the timestamps.
    pub columns: Vec<(String, usize, usize, Vec<&'static str>)>,
}

fn mode_name(mode: u8) -> &'static str {
    match mode {
        super::COL_RAW => "values",
        super::COL_GRAPH => "zform",
        super::COL_ZLINE => "zform-lines",
        super::COL_LINE_REF => "line-ref",
        super::COL_PEER => "peer",
        super::COL_INTEGER => "integer",
        super::COL_HEX => "hex",
        _ => "other",
    }
}

/// The embedded index's answer for one case-sensitive word. A hit refers to a fingerprint,
/// so verifying the word in the actual rows is necessary for an exact count.
#[derive(Debug, PartialEq, Eq)]
pub enum TermInspection {
    NoIndex,
    UnsupportedVersion(u16),
    IdentifierSkipped,
    Miss,
    Hit { rows: u64, blocks: Vec<u32>, merged: bool },
}

pub fn inspect_term(data: &[u8], word: &[u8]) -> Result<TermInspection, String> {
    if word.is_empty() || !word.iter().copied().all(super::text_search::is_word_byte) {
        return Err("expected one word of ASCII letters, digits or underscores".into());
    }
    if !has_native_footer(data) { return Err("bad object footer".into()); }
    let sections = parse_section_directory(&data[..data.len() - FOOTER_LEN], data.len())?;
    let Some(section) = sections.iter().find(|s| s.kind == term_index::SECTION) else {
        return Ok(TermInspection::NoIndex);
    };
    if section.version > term_index::SECTION_VERSION {
        return Ok(TermInspection::UnsupportedVersion(section.version));
    }
    let bytes = &data[section.off..section.off + section.len];
    let header = term_index::read_header(bytes)?;
    if header.skips_identifiers && term_index::is_identifier(word) {
        return Ok(TermInspection::IdentifierSkipped);
    }
    let Some(hit) = term_index::lookup(bytes, &header, word)? else { return Ok(TermInspection::Miss) };
    let (blocks, counts, _) = term_index::load_blocks(bytes, &header, &hit, &mut BlockDecoder::new())?;
    if counts.iter().map(|&n| u64::from(n)).sum::<u64>() != hit.df {
        return Err("term-index block counts disagree with the fingerprint row count".into());
    }
    Ok(TermInspection::Hit { rows: hit.df, blocks, merged: hit.merged })
}

fn ranked_range(body: &[u8], sections: &[super::format::Section]) -> Result<Option<(usize, usize)>, String> {
    let mut matches = sections.iter().filter(|s| s.kind == super::format::SEC_RANKED);
    let Some(s) = matches.next() else { return Ok(None) };
    if matches.next().is_some() { return Err("duplicate ranked index descriptor".into()); }
    if s.version != 1 { return Ok(None); }
    if s.len != 16 || s.off + s.len > body.len() { return Err("invalid ranked index descriptor".into()); }
    let descriptor = &body[s.off..s.off + s.len];
    let read = |bytes: &[u8]| usize::try_from(u64::from_le_bytes(bytes.try_into().unwrap())).map_err(|_| "ranked range overflow");
    let off = read(&descriptor[..8])?;
    let len = read(&descriptor[8..])?;
    let stop = off.checked_add(len).ok_or("ranked range overflow")?;
    if len == 0 || stop > s.off || sections.iter().any(|p| p.len != 0 && p.off < stop && off < p.off + p.len) {
        return Err("invalid ranked postings range".into());
    }
    Ok(Some((off, len)))
}

fn field_directory(
    body: &[u8], sections: &[super::format::Section],
) -> Result<crate::ranked_index::FieldDirectory, String> {
    let mut matches = sections.iter().filter(|s| s.kind == crate::format::SEC_RANKED_FIELDS);
    let Some(s) = matches.next() else { return Ok(Default::default()); };
    if matches.next().is_some() { return Err("duplicate ranked field directory".into()); }
    if s.version != 1 { return Ok(Default::default()); }
    let dir = body.get(s.off..s.off + s.len).ok_or("invalid ranked field directory")?;
    let prefix = dir.get(..8).ok_or("missing ranked field base offset")?;
    let start = usize::try_from(u64::from_le_bytes(prefix.try_into().unwrap())).map_err(|_| "ranked range overflow")?;
    if start >= s.off || sections.iter().any(|p| p.off <= start && start < p.off + p.len) {
        return Err("invalid ranked field offset".into());
    }
    let bound = sections.iter().filter(|p| p.len > 0 && p.off >= start)
        .map(|p| p.off).min().ok_or("invalid ranked field range")?;
    crate::ranked_index::FieldDirectory::decode(dir, start, bound)
}

fn vector_directory(
    body: &[u8], sections: &[super::format::Section],
) -> Result<crate::vector_index::VectorDirectory, String> {
    let mut matches = sections.iter().filter(|s| s.kind == crate::format::SEC_VECTOR_FIELDS);
    let Some(s) = matches.next() else { return Ok(Default::default()); };
    if matches.next().is_some() { return Err("duplicate vector field directory".into()); }
    if s.version != 1 { return Ok(Default::default()); }
    let dir = body.get(s.off..s.off + s.len).ok_or("invalid vector field directory")?;
    let prefix = dir.get(..8).ok_or("missing vector field base offset")?;
    let start = usize::try_from(u64::from_le_bytes(prefix.try_into().unwrap())).map_err(|_| "vector range overflow")?;
    if start >= s.off || sections.iter().any(|p| p.off <= start && start < p.off + p.len) {
        return Err("invalid vector field offset".into());
    }
    let bound = sections.iter().filter(|p| p.len > 0 && p.off >= start)
        .map(|p| p.off).min().ok_or("invalid vector field range")?;
    crate::vector_index::VectorDirectory::decode(dir, start, bound)
}

/// Parses the optional `SEC_VECTOR_FIELDS` directory directly from an in-memory object buffer.
pub fn vector_directory_from_bytes(
    data: &[u8],
) -> Result<crate::vector_index::VectorDirectory, String> {
    let Some(end) = data.len().checked_sub(FOOTER_LEN) else {
        return Ok(Default::default());
    };
    if !data.ends_with(b"TSL3") {
        return Ok(Default::default());
    }
    let secs = parse_section_directory(&data[..end], data.len())?;
    vector_directory(&data[..end], &secs)
}

pub fn inspect(data: &[u8]) -> Result<Inspection, String> {
    let mut zdec = BlockDecoder::new();
    let obj = TslogObject::open(data, &mut zdec)?;
    let end = data.len() - FOOTER_LEN;
    let secs = parse_section_directory(&data[..end], data.len())?;
    let mut out = Inspection { blocks: obj.entries.len(), ..Default::default() };
    let aggregate = ranked_range(&data[..end], &secs)?;
    if let Some((_, len)) = aggregate {
        out.sections.push(("ranked postings", len));
    }
    let directory = field_directory(&data[..end], &secs)?;
    if let Some(postings) = directory.aggregate {
        out.sections.push(("ranked postings", postings.stored));
    }
    if let Some((_, len, _)) = directory.ids {
        out.sections.push(("ranked row IDs", len));
        for (name, postings) in directory.fields {
            let section = if name.is_empty() { "ranked line postings" } else { "ranked field postings" };
            out.sections.push((section, postings.stored));
        }
    }
    let vectors = vector_directory(&data[..end], &secs)?;
    for (name, range) in vectors.fields {
        let section = if name.is_empty() { "vector line chunks" } else { "vector field chunks" };
        out.sections.push((section, range.len));
    }
    for s in &secs {
        let name = match s.kind {
            SEC_BLOCKS => "blocks",
            SEC_BLOOMS => "blooms",
            SEC_ROUTING => "routing",
            SEC_INDEX => "index",
            SEC_PROFILE => "profile",
            super::SEC_FIELDS => "fields",
            SEC_NUMRANGE => "numranges",
            term_index::SECTION => "terms",
            super::format::SEC_RANKED => "ranked index descriptor",
            super::format::SEC_RANKED_FIELDS => "ranked field directory",
            super::format::SEC_VECTOR_FIELDS => "vector field directory",
            super::ident_index::SECTION => "identifiers",
            super::SEC_ZLINES => "line data",
            super::SEC_ZINDEX => "line index",
            super::SEC_ZROOT => "index root",
            _ => "other",
        };
        out.sections.push((name, s.len));
    }
    let mut cols: std::collections::BTreeMap<String, (usize, usize, Vec<&'static str>)> = Default::default();
    for e in &obj.entries {
        out.rows += e.count;
        let ts = cols.entry("_ts".into()).or_default();
        ts.0 += e.ts_range.1;
        ts.1 += 1;
        for (name, cr) in &e.col_ranges {
            let c = cols.entry(name.clone()).or_default();
            c.0 += cr.len;
            c.1 += 1;
            let m = mode_name(cr.mode);
            if !c.2.contains(&m) {
                c.2.push(m);
            }
        }
    }
    out.columns = cols.into_iter().map(|(n, (b, k, m))| (n, b, k, m)).collect();
    out.columns.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(rows: &[(i64, &str, &str)]) -> Vec<u8> {
        let mut w = RawBuilder::default();
        for &(t, svc, msg) in rows {
            let labels = vec![("service".to_string(), svc.to_string())];
            w.push(&labels, t, msg.as_bytes(), &[("level", b"info")]).unwrap();
        }
        w.finish(1).unwrap().unwrap().data
    }

    #[test]
    fn sparse_view_decodes_filled_blocks_from_the_meta_region() {
        let data = object(&[(3, "b", "gamma"), (1, "a", "alpha"), (2, "a", "beta")]);
        let (end, meta) = meta_bounds(&data, data.len()).unwrap().unwrap();
        let mut v = NativeView::open(data.len(), end, meta, &data[meta..]).unwrap();
        assert!(v.sparse_ok);
        let labels: Vec<&str> = v.blocks.iter().map(|b| b.labels[0].1.as_str()).collect();
        assert_eq!(labels, ["a", "b"]);
        let b = &v.blocks[1];
        let (off, len) = (b.off, b.len);
        v.fill(1, &data[off..off + len]).unwrap();
        let mut got = Vec::new();
        v.decode(&[1], |_, (ts, msgs, cols)| {
            got.push((ts, msgs, cols));
            true
        })
        .unwrap();
        assert_eq!(got[0].0, [3]);
        assert_eq!(got[0].1, [b"gamma".to_vec()]);
        assert_eq!(got[0].2, [("level".to_string(), vec![b"info".to_vec()])]);
        assert_eq!(v.column_may_hold("level", b"info").unwrap(), [true, true]);
        assert_eq!(v.column_may_hold("nope", b"info").unwrap(), [false, false]);
        let mut cols = Vec::new();
        v.columns_each(&[1], &["level", "nope"], |c| cols.push(c)).unwrap();
        assert_eq!(cols, [vec![Some(vec![b"info".to_vec()]), None]]);
        assert!(v.columns_each(&[0], &["level"], |_| ()).is_err(), "unloaded block");
        // A short tail stops before the directory.
        assert_eq!(blocks_end(&data[data.len() - 16..], data.len()).unwrap(), None);

        assert_eq!(inspect_term(&data, b"gamma").unwrap(), TermInspection::NoIndex);
        let ins = inspect(&data).unwrap();
        assert_eq!((ins.blocks, ins.rows), (2, 3));
        assert!(ins.columns.iter().any(|c| c.0 == "_msg"));
    }
}

fn path_key_plain(key: &[u8]) -> bool {
    !key.is_empty()
        && key
            .iter()
            .all(|&c| !(c <= b' ' || c == b'.' || c == b'[' || c == b']' || c == b'"' || c == b'\\' || c == 0x7f))
}

/// Index in `opened` of block `b`'s column `name`, opened there if absent; a peer column's peer
/// is opened there too.
pub(super) fn opened_col(obj: &TslogObject, b: usize, name: &str, opened: &mut Vec<(String, Col)>, scratch: &mut Vec<u8>) -> Result<usize, String> {
    if let Some(i) = opened.iter().position(|(n, _)| n == name) {
        return Ok(i);
    }
    let range = |c: &str| obj.entries[b].col_ranges.get(c).copied().ok_or_else(|| format!("block {b} lacks column {c}"));
    let cr = range(name)?;
    let col = obj.open_col(b, cr, scratch, &mut |peer| {
        if range(peer)?.mode == COL_PEER {
            return Err("cyclic or chained peer columns".into());
        }
        let i = opened_col(obj, b, peer, opened, &mut Vec::new())?;
        opened[i].1.to_cells().map(Arc::new).map_err(|e| e.to_string())
    })?;
    opened.push((name.to_string(), col));
    Ok(opened.len() - 1)
}
