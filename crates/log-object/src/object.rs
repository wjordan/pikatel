use super::platform::{BlockDecoder};
use super::wire::{read_string, read_uvarint, read_varint};
use super::format::{BloomDir, ColRange, RegionMap, SEC_BLOCKS, SEC_INDEX, SEC_NUMRANGE, SEC_ZINDEX, SEC_ZLINES, SEC_ZROOT, Section, StreamEntry, parse_section_directory};
use super::lazy::Lazy;
use super::columns::{COL_PEER, COL_LINE_REF, COL_ZLINE, open_column, unpack_leaf_frame};
use super::lines::{LineBytes, LineFile, Lines};
use super::ident_index;
use std::sync::Arc;
use std::collections::{HashMap};

// ---- TSL3 Object Opening ----------------------------------------------------

pub struct TslogObject<'a> {
    pub data: &'a [u8],
    pub(super) index: Arc<ObjectIndex>,
    /// The lines, for an object that keeps them in a zform file.
    pub lines: Option<Lines<'a>>,
    pub(super) lazy: Option<&'a Lazy>,
}

impl std::ops::Deref for TslogObject<'_> {
    type Target = ObjectIndex;
    fn deref(&self) -> &Self::Target { &self.index }
}

/// Parsed immutable directories, reusable when a reader fills additional byte ranges.
pub struct ObjectIndex {
    /// The zform file's sections, and the file as opened: each `TslogObject` reopens it.
    lines: Option<([Section; 3], LineFile)>,
    /// An object with only stored fields can answer equality with the column Bloom alone.
    pub(super) fields_stored: bool,
    pub entries: Vec<StreamEntry>,
    pub bloom_dir: Option<BloomDir>,
    pub region_map: Option<RegionMap>,
}

fn line_bytes(data: &[u8], [d, p, r]: [Section; 3]) -> LineBytes<'_> {
    let sec = |s: Section| &data[s.off..s.off + s.len];
    LineBytes { data: sec(d), pages: sec(p), root: sec(r) }
}

impl ObjectIndex {
    /// The object's zform file as opened, for a host to keep.
    pub fn line_file(&self) -> Option<LineFile> {
        self.lines.as_ref().map(|(_, file)| file.again())
    }
}

impl<'a> TslogObject<'a> {
    pub(super) fn read_block_index(idx_raw: Vec<u8>, grouped: bool) -> Result<(Vec<StreamEntry>, Option<BloomDir>), String> {
        let mut pos = 0usize;

        // 1. Symbol table
        let n_sym = crate::wire::read_count(&idx_raw, &mut pos)?;
        let mut syms = Vec::with_capacity(n_sym);
        for _ in 0..n_sym {
            syms.push(read_string(&idx_raw, &mut pos)?);
        }

        // 2. Stream entries
        let n_entries = crate::wire::read_count(&idx_raw, &mut pos)?;
        let mut entries = Vec::with_capacity(n_entries);
        for _ord in 0..n_entries {
            let n_pairs = crate::wire::read_count(&idx_raw, &mut pos)?;
            let mut labels = Vec::with_capacity(n_pairs);
            let mut type_label = String::new();
            for _ in 0..n_pairs {
                let k = syms.get(read_uvarint(&idx_raw, &mut pos)? as usize).ok_or("symbol out of bounds")?.clone();
                let v = syms.get(read_uvarint(&idx_raw, &mut pos)? as usize).ok_or("symbol out of bounds")?.clone();
                if k == "type" {
                    type_label = v.clone();
                }
                labels.push((k, v));
            }
            let block_off = read_uvarint(&idx_raw, &mut pos)? as usize;
            let block_len = read_uvarint(&idx_raw, &mut pos)? as usize;
            let min_t = read_varint(&idx_raw, &mut pos)?;
            let max_t = read_varint(&idx_raw, &mut pos)?;
            let count = read_uvarint(&idx_raw, &mut pos)? as usize;
            block_off.checked_add(block_len).ok_or("block range overflow")?;
            entries.push(StreamEntry {
                type_label,
                labels,
                block_off,
                block_len,
                min_t,
                max_t,
                count,
                unique: false,
                plain_field_paths: false,
                hot: 0,
                ts_range: (0, 0),
                col_ranges: HashMap::new(),
                col_nums: HashMap::new(),
            });
        }

        // 3. Postings
        let n_post = crate::wire::read_count(&idx_raw, &mut pos)?;
        for _ in 0..n_post {
            let _ns = read_uvarint(&idx_raw, &mut pos)?;
            let _vs = read_uvarint(&idx_raw, &mut pos)?;
            let n_ord = crate::wire::read_count(&idx_raw, &mut pos)?;
            for _ in 0..n_ord {
                let _d = read_uvarint(&idx_raw, &mut pos)?;
            }
        }

        // 4. Bloom directory (`parseBloomDirPrefix`)
        let mut bloom_dir = None;
        if pos < idx_raw.len() {
            let n_cols = crate::wire::read_count(&idx_raw, &mut pos)?;
            let mut cols = Vec::with_capacity(n_cols);
            let mut col_index = HashMap::with_capacity(n_cols);
            for c in 0..n_cols {
                let s = read_string(&idx_raw, &mut pos)?;
                col_index.insert(s.clone(), c);
                cols.push(s);
            }
            let bloom_sec_off = read_uvarint(&idx_raw, &mut pos)? as usize;
            let cells = n_entries.checked_mul(n_cols).ok_or("directory size overflow")?;
            if cells > idx_raw.len().saturating_sub(pos) { return Err("truncated column directory".into()); }
            let mut tok_len = vec![-1i32; cells];
            let mut tok_off = vec![0usize; cells];
            let mut tri_len = vec![0i32; cells];
            let mut tri_off = vec![0usize; cells];

            for b in 0..n_entries {
                let flags = read_uvarint(&idx_raw, &mut pos)?;
                entries[b].unique = (flags & 1) != 0;
                entries[b].plain_field_paths = (flags & 2) != 0;
                for c in 0..n_cols {
                    let tok = read_uvarint(&idx_raw, &mut pos)?;
                    let idx = b * n_cols + c;
                    if tok == 0 {
                        tok_len[idx] = -1;
                        tri_len[idx] = 0;
                    } else {
                        tok_len[idx] = (tok - 1) as i32;
                        tri_len[idx] = read_uvarint(&idx_raw, &mut pos)? as i32;
                    }
                }
            }

            let mut cur_bloom = bloom_sec_off;
            for c in 0..n_cols {
                for b in 0..n_entries {
                    let idx = b * n_cols + c;
                    if tok_len[idx] >= 0 {
                        tok_off[idx] = cur_bloom;
                        cur_bloom = cur_bloom.checked_add(tok_len[idx] as usize).ok_or("bloom range overflow")?;
                    }
                }
                for b in 0..n_entries {
                    let idx = b * n_cols + c;
                    if tok_len[idx] >= 0 {
                        tri_off[idx] = cur_bloom;
                        cur_bloom = cur_bloom.checked_add(tri_len[idx] as usize).ok_or("bloom range overflow")?;
                    }
                }
            }

            // 5. Column directory (`parseColumnDirectory`)
            if pos < idx_raw.len() {
                for b in 0..n_entries {
                    let b_off = entries[b].block_off;
                    let ts_rel = read_uvarint(&idx_raw, &mut pos)? as usize;
                    let ts_len = read_uvarint(&idx_raw, &mut pos)? as usize;
                    entries[b].ts_range = (b_off.checked_add(ts_rel).ok_or("timestamp offset overflow")?, ts_len);
                    if grouped {
                        entries[b].hot = read_uvarint(&idx_raw, &mut pos)? as usize;
                    }
                    for c in 0..n_cols {
                        if tok_len[b * n_cols + c] >= 0 {
                            let col_rel = read_uvarint(&idx_raw, &mut pos)? as usize;
                            let col_len = read_uvarint(&idx_raw, &mut pos)? as usize;
                            let mode = read_uvarint(&idx_raw, &mut pos)? as u8;
                            entries[b].col_ranges.insert(
                                cols[c].clone(),
                                ColRange {
                                    off: b_off.checked_add(col_rel).ok_or("column offset overflow")?,
                                    len: col_len,
                                    mode,
                                },
                            );
                        }
                    }
                }
            }

            bloom_dir = Some(BloomDir {
                cols,
                col_index,
                tok_len,
                tok_off,
                tri_len,
                tri_off,
            });
        }
        Ok((entries, bloom_dir))
    }

    pub fn open(data: &'a [u8], zdec: &mut BlockDecoder) -> Result<Self, String> {
        Self::open_with(data, zdec, None)
    }

    /// `open`, taking the zform file from `kept` (`ObjectIndex::line_file`) instead of parsing it.
    pub fn open_with(data: &'a [u8], zdec: &mut BlockDecoder, kept: Option<&LineFile>) -> Result<Self, String> {
        if data.len() < 12 {
            return Err("object too small".into());
        }
        let end = data.len() - 12;
        let footer = &data[end..];
        if &footer[8..12] != b"TSL3" {
            return Err("bad magic (expected TSL3)".into());
        }
        let actual_len = u64::from_le_bytes(footer[0..8].try_into().unwrap()) as usize;
        if actual_len > end {
            return Err("corrupt footer actual_len".into());
        }
        let region = end - actual_len;
        let span = &data[region..end];

        let sections = parse_section_directory(span, data.len())?;
        let find_sec = |k: u16| sections.iter().find(|s| s.kind == k).copied();

        let blocks_sec = find_sec(SEC_BLOCKS).ok_or("missing SEC_BLOCKS")?;
        let grouped = blocks_sec.version == 2;

        let idx_sec = find_sec(SEC_INDEX).ok_or("missing SEC_INDEX")?;
        let idx_compressed = &data[idx_sec.off..idx_sec.off + idx_sec.len];
        let idx_raw = zdec.decompress_frame(idx_compressed, 64 << 20)?;
        let (mut entries, bloom_dir) = Self::read_block_index(idx_raw, grouped)?;
        if let (Some(sec), Some(bd)) = (find_sec(SEC_NUMRANGE), bloom_dir.as_ref()) {
            let b = &data[sec.off..sec.off + sec.len];
            let mut pos = 0;
            for _ in 0..read_uvarint(b, &mut pos)? {
                let blk = read_uvarint(b, &mut pos)? as usize;
                let c = read_uvarint(b, &mut pos)? as usize;
                if pos + 16 > b.len() || blk >= entries.len() || c >= bd.cols.len() {
                    return Err("corrupt SEC_NUMRANGE".into());
                }
                let lo = f64::from_le_bytes(b[pos..pos + 8].try_into().unwrap());
                let hi = f64::from_le_bytes(b[pos + 8..pos + 16].try_into().unwrap());
                pos += 16;
                entries[blk].col_nums.insert(bd.cols[c].clone(), (lo, hi));
            }
        }

        let region_map = if grouped {
            Some(RegionMap::from_grouped(&entries, blocks_sec.len))
        } else {
            None
        };

        let lines = match (find_sec(SEC_ZLINES), find_sec(SEC_ZINDEX), find_sec(SEC_ZROOT)) {
            (Some(d), Some(p), Some(r)) => {
                let file = match kept {
                    Some(kept) => kept.again(),
                    None => LineFile::open(&line_bytes(data, [d, p, r]))?,
                };
                Some(([d, p, r], file))
            }
            _ => None,
        };
        let index = Arc::new(ObjectIndex {
            lines,
            fields_stored: find_sec(super::SEC_FIELDS).is_some_and(|s| s.version == 2),
            entries,
            bloom_dir,
            region_map,
        });
        Self::from_index(data, index)
    }

    pub(super) fn from_index(data: &'a [u8], index: Arc<ObjectIndex>) -> Result<Self, String> {
        let lines = match &index.lines {
            Some((secs, file)) => Some(Lines::open(line_bytes(data, *secs), file, index.entries.iter().map(|e| e.count))?),
            None => None,
        };
        Ok(Self { data, index, lines, lazy: None })
    }

    /// Reads dictionary pages and the postings through `l`, built by `lazy_parts` from an open
    /// of the same bytes.
    pub(super) fn attach(&mut self, l: &'a Lazy) {
        self.lazy = Some(l);
        if let Some(lines) = &mut self.lines {
            lines.attach(l, self.data);
        }
    }

    pub(super) fn lazy_parts(data: &[u8]) -> Result<(Vec<(usize, usize)>, Option<usize>), String> {
        let sections = parse_section_directory(&data[..data.len() - 12], data.len())?;
        let slots: Vec<_> = sections.iter().filter(|s| s.kind == ident_index::SECTION && s.len > 0).map(|s| (s.off, s.len)).collect();
        let ident = (!slots.is_empty()).then_some(0);
        Ok((slots, ident))
    }

    #[inline]
    pub fn read_range<'b>(&self, off: usize, len: usize, scratch: &'b mut Vec<u8>) -> &'b [u8]
    where
        'a: 'b,
    {
        if let Some(rm) = &self.region_map {
            rm.read(self.data, off, len, scratch)
        } else {
            &self.data[off..off + len]
        }
    }

    /// Block `b`'s column `cr` as a column decoder reads it: its stored bytes, or for a column
    /// kept in the lines, its values read from them.
    pub fn column<'b>(&self, b: usize, cr: ColRange, scratch: &'b mut Vec<u8>) -> Result<&'b [u8], String>
    where
        'a: 'b,
    {
        if cr.mode == COL_PEER {
            let bytes = self.read_range(cr.off, cr.len, scratch).to_vec();
            let mut pos = 1;
            let name = read_string(&bytes, &mut pos)?;
            let peer = self.entries[b].col_ranges.get(&name).copied().ok_or("missing peer column")?;
            if peer.mode == COL_PEER { return Err("cyclic or chained peer columns".into()); }
            let raw = self.column(b, peer, scratch)?;
            let cells = open_column(raw, self.entries[b].count)?.to_cells().map_err(|e| e.to_string())?;
            let col = zform::column::decode(&bytes[pos..], self.entries[b].count, &[Arc::new(cells)], &zform::DecodeBudget::default()).map_err(|e| e.to_string())?;
            let cells = col.to_cells().map_err(|e| e.to_string())?;
            *scratch = super::lines::plain_column(cells.iter());
            return Ok(scratch);
        }
        if !matches!(cr.mode, COL_ZLINE | COL_LINE_REF) {
            return Ok(self.read_range(cr.off, cr.len, scratch));
        }
        let lines = self.lines.as_ref().ok_or("column refers to lines the object lacks")?;
        *scratch = if cr.mode == COL_ZLINE {
            lines.line_column(b)?
        } else {
            let (_, payload) = unpack_leaf_frame(&self.data[cr.off..cr.off + cr.len], &mut BlockDecoder::new())?;
            lines.ref_column(b, &payload)?
        };
        Ok(scratch)
    }

    /// Block `b`'s column `cr` opened for reading cells. A peer column decodes against
    /// `peer(name)`, its peer's cells, instead of being written out and read back.
    pub fn open_col(&self, b: usize, cr: ColRange, scratch: &mut Vec<u8>, peer: &mut dyn FnMut(&str) -> Result<Arc<zform::cells::Cells>, String>) -> Result<zform::cells::Col, String> {
        if cr.mode != COL_PEER {
            return open_column(self.column(b, cr, scratch)?, self.entries[b].count);
        }
        let bytes = self.read_range(cr.off, cr.len, scratch).to_vec();
        let mut pos = 1;
        let name = read_string(&bytes, &mut pos)?;
        let cells = peer(&name)?;
        zform::column::decode(&bytes[pos..], self.entries[b].count, &[cells], &zform::DecodeBudget::default()).map_err(|e| e.to_string())
    }

    /// The rows of block `b` whose column `cr` equals `value`, when the lines answer that
    /// without the column's values.
    pub fn line_term_rows(&self, b: usize, cr: ColRange, value: &[u8]) -> Option<Result<Vec<usize>, String>> {
        let lines = self.lines.as_ref().filter(|_| cr.mode == COL_LINE_REF && !value.is_empty())?;
        Some(
            unpack_leaf_frame(&self.data[cr.off..cr.off + cr.len], &mut BlockDecoder::new())
                .and_then(|(_, payload)| lines.ref_eq(b, &payload, value)),
        )
    }

    /// Calls `f` with each value of block `b`'s column `cr` in row order, when the lines hold
    /// them.
    pub fn line_values(&self, b: usize, cr: ColRange, f: impl FnMut(&[u8])) -> Option<Result<(), String>> {
        let lines = self.lines.as_ref().filter(|_| cr.mode == COL_LINE_REF)?;
        Some(
            unpack_leaf_frame(&self.data[cr.off..cr.off + cr.len], &mut BlockDecoder::new())
                .and_then(|(_, payload)| lines.ref_values(b, &payload, f)),
        )
    }

    pub(super) fn column_bytes(&self, b: usize, cr: ColRange, scratch: &mut Vec<u8>, _zdec: &mut BlockDecoder) -> Result<Vec<u8>, String> {
        Ok(self.column(b, cr, scratch)?.to_vec())
    }
}
