//! Compaction working set kept off the heap. Rows are read one block at a time, so a day's rows
//! need only a small in-memory index plus a temp file.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::Path;

use super::ingest_raw::{append_bytes, append_uvarint};
use super::{read_uvarint, xxh64};

/// A transient grouping key. Ordinary labels keep their existing order. A NUL prefix
/// distinguishes the length-prefixed form when a label contains a delimiter.
pub fn stream_key(labels: &[(String, String)]) -> String {
    let mut key = String::with_capacity(labels.iter().map(|(k,v)| k.len()+v.len()+2).sum());
    write_stream_key(&mut key, labels);
    key
}

fn write_stream_key<K: AsRef<str>, V: AsRef<str>>(key: &mut String, labels: &[(K,V)]) {
    key.clear();
    for (k,v) in labels {
        let (k,v) = (k.as_ref(),v.as_ref());
        if k.bytes().any(|b| b == b'=' || b == 0) || v.as_bytes().contains(&0) {
            return write_escaped_stream_key(key, labels);
        }
        key.push_str(k);
        key.push('=');
        key.push_str(v);
        key.push('\0');
    }
}

#[cold]
fn write_escaped_stream_key<K: AsRef<str>, V: AsRef<str>>(key: &mut String, labels: &[(K,V)]) {
    let mut len = itoa::Buffer::new();
    key.clear();
    key.push('\0');
    for (k,v) in labels {
        for part in [k.as_ref(),v.as_ref()] {
            key.push_str(len.format(part.len()));
            key.push(':');
            key.push_str(part);
        }
    }
}

const FLUSH_BYTES: usize = 1 << 20;

/// Keeps budget refusals (`WouldBlock`) under the "resource exhausted:" prefix that
/// callers map to backpressure instead of corruption.
pub fn io_msg(context: &str, e: std::io::Error) -> String {
    let msg = e.to_string();
    if msg.starts_with("resource exhausted:") { msg }
    else if e.kind() == std::io::ErrorKind::WouldBlock { format!("resource exhausted: {context}: {msg}") }
    else { format!("{context}: {msg}") }
}

/// Append-only bytes, in a file that's already unlinked so a crash leaves nothing behind.
pub struct Spool {
    file: Option<File>,
    buf: Vec<u8>,
    flushed: u64,
    bounded: Option<(resource_budget::SpillBuffer, std::path::PathBuf)>,
}

impl Spool {
    pub fn bounded(dir: &Path, pool: resource_budget::ScratchPool, memory_limit: u64) -> Self {
        Self { file: None, buf: Vec::new(), flushed: 0,
            bounded: Some((resource_budget::SpillBuffer::new(pool, memory_limit), dir.to_path_buf())) }
    }

    pub fn memory() -> Self {
        Spool { file: None, buf: Vec::new(), flushed: 0, bounded: None }
    }

    /// Empties a memory spool, keeping its buffer: refilling fresh pages costs a fault each.
    pub fn clear(&mut self) {
        assert!(self.bounded.is_none(), "bounded spools are not cleared");
        assert!(self.file.is_none(), "only memory spools are cleared");
        self.buf.clear();
    }

    pub fn temp(path: &Path) -> Result<Self, String> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| format!("spool {path:?}: {e}"))?;
        fs::remove_file(path).map_err(|e| e.to_string())?;
        Ok(Spool { file: Some(file), buf: Vec::with_capacity(FLUSH_BYTES), flushed: 0, bounded: None })
    }

    pub fn append(&mut self, b: &[u8]) -> Result<u64, String> {
        if let Some((buffer, dir)) = &mut self.bounded {
            let off = buffer.len();
            buffer.append(dir, b).map_err(|e| io_msg("spool", e))?;
            return Ok(off);
        }
        let off = self.flushed + self.buf.len() as u64;
        self.buf.extend_from_slice(b);
        if self.file.is_some() && self.buf.len() >= FLUSH_BYTES {
            self.flush()?;
        }
        Ok(off)
    }

    fn flush(&mut self) -> Result<(), String> {
        if let Some(f) = &mut self.file {
            f.write_all(&self.buf).map_err(|e| format!("spool write: {e}"))?;
            self.flushed += self.buf.len() as u64;
            self.buf.clear();
        }
        Ok(())
    }

    pub fn read(&mut self, off: u64, out: &mut [u8]) -> Result<(), String> {
        if let Some((buffer, _)) = &mut self.bounded {
            return buffer.read_at(off, out).map_err(|e| io_msg("spool read", e));
        }
        if off + out.len() as u64 > self.flushed {
            self.flush()?;
        }
        match &self.file {
            Some(f) => f.read_exact_at(out, off).map_err(|e| format!("spool read: {e}")),
            None => {
                out.copy_from_slice(&self.buf[off as usize..off as usize + out.len()]);
                Ok(())
            }
        }
    }
}

/// One row's record in the spool: `uvarint(msg_len) msg`, then `uvarint(key_id) uvarint(len) value`
/// per field. `bytes` is the block-size charge: message plus each non-empty field's key and value.
/// `id` hashes the message and non-empty fields, whatever order the fields came in.
#[derive(Clone, Copy)]
pub struct SpoolRow {
    pub ts: i64,
    pub off: u64,
    pub len: u32,
    pub bytes: u32,
    pub id: u64,
}

impl SpoolRow {
    pub fn block_bytes(&self) -> usize {
        self.bytes as usize
    }

    /// Bound the spool read even when one record exceeds the remaining sample budget.
    pub(super) fn sample_message<'a>(&self, spool: &mut Spool, max: usize, record: &'a mut Vec<u8>) -> Result<Option<&'a [u8]>, String> {
        record.resize((self.len as usize).min(max + 10), 0);
        spool.read(self.off, record)?;
        let mut pos = 0;
        let len = read_uvarint(record, &mut pos)? as usize;
        if len > max { return Ok(None); }
        record.get(pos..pos + len).map(Some).ok_or_else(|| "short spooled message".into())
    }

    /// The value of field `key`, empty when the row lacks it.
    pub fn load_field(&self, spool: &mut Spool, key: u32) -> Result<Vec<u8>, String> {
        let mut buf = vec![0u8; self.len as usize];
        spool.read(self.off, &mut buf)?;
        let mut out = Vec::new();
        for_each_field(&buf, |k, v| {
            if k == key {
                out = v.to_vec();
            }
        })?;
        Ok(out)
    }
}

/// Calls `f(key_id, value)` for each field of a record; returns the message's range.
fn for_each_field(rec: &[u8], mut f: impl FnMut(u32, &[u8])) -> Result<(usize, usize), String> {
    let mut pos = 0usize;
    let msg_len = read_uvarint(rec, &mut pos)? as usize;
    let msg = (pos, pos + msg_len);
    pos += msg_len;
    while pos < rec.len() {
        let k = read_uvarint(rec, &mut pos)? as u32;
        let n = read_uvarint(rec, &mut pos)? as usize;
        f(k, &rec[pos..pos + n]);
        pos += n;
    }
    Ok(msg)
}

/// A record's message and non-empty fields in key order: with the stream and timestamp, what
/// makes two rows the same row.
fn row_identity(rec: &[u8]) -> Result<(&[u8], Vec<(u32, &[u8])>), String> {
    let mut pos = 0usize;
    let n = read_uvarint(rec, &mut pos)? as usize;
    let msg = &rec[pos..pos + n];
    pos += n;
    let mut fields = Vec::new();
    while pos < rec.len() {
        let k = read_uvarint(rec, &mut pos)? as u32;
        let n = read_uvarint(rec, &mut pos)? as usize;
        if n > 0 {
            fields.push((k, &rec[pos..pos + n]));
        }
        pos += n;
    }
    fields.sort_unstable();
    Ok((msg, fields))
}

/// Drops each row of one stream's time-sorted `rows` that repeats an earlier row's timestamp,
/// message and non-empty fields: one row stored twice, as a retried write or a replayed WAL
/// leaves it. Returns how many went.
pub fn drop_repeats(rows: &mut Vec<SpoolRow>, spool: &mut Spool) -> Result<usize, String> {
    let mut dead: Vec<usize> = Vec::new();
    let (mut order, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
    let mut i = 0usize;
    while i < rows.len() {
        let mut j = i + 1;
        while j < rows.len() && rows[j].ts == rows[i].ts {
            j += 1;
        }
        if j - i > 1 {
            order.clear();
            order.extend(i..j);
            order.sort_unstable_by_key(|&k| (rows[k].id, k));
            // Equal hashes sit together, earliest first; bytes confirm before a row is dropped.
            let mut kept = order[0];
            for &k in &order[1..] {
                if rows[k].id == rows[kept].id {
                    a.resize(rows[kept].len as usize, 0);
                    spool.read(rows[kept].off, &mut a)?;
                    b.resize(rows[k].len as usize, 0);
                    spool.read(rows[k].off, &mut b)?;
                    if row_identity(&a)? == row_identity(&b)? {
                        dead.push(k);
                        continue;
                    }
                }
                kept = k;
            }
        }
        i = j;
    }
    if !dead.is_empty() {
        dead.sort_unstable();
        let (mut at, mut next) = (0usize, 0usize);
        rows.retain(|_| {
            let gone = dead.get(next) == Some(&at);
            next += usize::from(gone);
            at += 1;
            !gone
        });
    }
    Ok(dead.len())
}

/// One stream's rows and the field keys any of them carried.
pub struct SpoolStream {
    pub labels: Vec<(String, String)>,
    keys: Vec<u64>, // bitset over key ids
    pub rows: Vec<SpoolRow>,
}

impl SpoolStream {
    pub fn has_key(&self, id: u32) -> bool {
        self.keys.get(id as usize / 64).is_some_and(|w| w & (1 << (id % 64)) != 0)
    }
}

/// Rows grouped by stream, their bytes in a `Spool`. Field keys are interned to ids.
pub struct RowSpool {
    pub field_names: Option<Vec<String>>,
    pub spool: Spool,
    pub streams: BTreeMap<String, SpoolStream>,
    pub keys: Vec<String>,
    key_ids: HashMap<String, u32>,
    stream_key: String,
    rec: Vec<u8>,
    ids: Vec<u32>,
}

/// Field columns of one stream: names in byte order, and each key id's column (`u32::MAX`: none).
pub struct Columns {
    pub names: Vec<String>,
    col_of: Vec<u32>,
}

impl RowSpool {
    pub fn new(spool: Spool) -> Self {
        RowSpool {
            field_names: None,
            spool,
            streams: BTreeMap::new(),
            keys: Vec::new(),
            key_ids: HashMap::new(),
            stream_key: String::new(),
            rec: Vec::new(),
            ids: Vec::new(),
        }
    }

    pub fn key_id(&mut self, k: &str) -> u32 {
        if let Some(&id) = self.key_ids.get(k) {
            return id;
        }
        let id = self.keys.len() as u32;
        self.keys.push(k.to_string());
        self.key_ids.insert(k.to_string(), id);
        id
    }

    pub fn find_key(&self, k: &str) -> Option<u32> {
        self.key_ids.get(k).copied()
    }

    /// `labels` must be sorted by key. A field present with an empty value still gives its stream
    /// the column. Returns whether the row started a new stream.
    pub fn push<K: AsRef<str>, V: AsRef<str>>(
        &mut self,
        labels: &[(K, V)],
        ts: i64,
        msg: &[u8],
        fields: &[(&str, &[u8])],
    ) -> Result<bool, String> {
        let (mut rec, mut ids) = (std::mem::take(&mut self.rec), std::mem::take(&mut self.ids));
        rec.clear();
        ids.clear();
        append_bytes(&mut rec, msg);
        let mut bytes = msg.len();
        let mut row_id = xxh64(msg);
        for (k, v) in fields {
            let id = self.key_id(k);
            ids.push(id);
            append_uvarint(&mut rec, id as u64);
            append_bytes(&mut rec, v);
            if !v.is_empty() {
                bytes += k.len() + v.len();
                // Summed, so field order does not matter.
                row_id = row_id.wrapping_add((xxh64(v) ^ (id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xFF51_AFD7_ED55_8CCD));
            }
        }
        let off = self.spool.append(&rec)?;
        let row = SpoolRow { ts, off, len: rec.len() as u32, bytes: bytes as u32, id: row_id };

        let key = &mut self.stream_key;
        // Rows from one input block share labels. Keep its encoded key and reuse the
        // stream directly until a different label set arrives.
        let (s, new) = if let Some(previous) = self.streams.get_mut(key.as_str())
            && previous.labels.len() == labels.len()
            && previous.labels.iter().zip(labels).all(|((k, v), (key, value))| k == key.as_ref() && v == value.as_ref())
        {
            (previous, false)
        } else {
            write_stream_key(key, labels);
            if let Some(known) = self.streams.get_mut(key.as_str()) {
                (known, false)
            } else {
                let labels = labels.iter().map(|(k, v)| (k.as_ref().to_owned(), v.as_ref().to_owned())).collect();
                let stream = SpoolStream { labels, keys: Vec::new(), rows: Vec::new() };
                (self.streams.entry(key.clone()).or_insert(stream), true)
            }
        };
        for &id in &ids {
            let w = id as usize / 64;
            if s.keys.len() <= w {
                s.keys.resize(w + 1, 0);
            }
            s.keys[w] |= 1 << (id % 64);
        }
        s.rows.push(row);
        (self.rec, self.ids) = (rec, ids);
        Ok(new)
    }

    pub fn columns(&self, s: &SpoolStream) -> Columns {
        columns(&self.keys, s)
    }

    /// Drops every row of a memory spool, keeping buffers and key ids.
    pub fn clear(&mut self) {
        self.spool.clear();
        self.streams.clear();
    }
}

pub fn columns(keys: &[String], s: &SpoolStream) -> Columns {
    let mut ids: Vec<u32> = (0..keys.len() as u32).filter(|&id| s.has_key(id)).collect();
    ids.sort_by(|&a, &b| keys[a as usize].cmp(&keys[b as usize]));
    let mut col_of = vec![u32::MAX; keys.len()];
    for (c, &id) in ids.iter().enumerate() {
        col_of[id as usize] = c as u32;
    }
    Columns { names: ids.iter().map(|&id| keys[id as usize].clone()).collect(), col_of }
}

/// One block's rows, columnar, all bytes in one buffer. A row without a field reads it as empty.
pub struct BlockRows {
    pub ts: Vec<i64>,
    pub names: Vec<String>,
    buf: Vec<u8>,
    msg: Vec<(u32, u32)>,
    cols: Vec<Vec<(u32, u32)>>,
}

impl BlockRows {
    pub fn load(rows: &[SpoolRow], cols: &Columns, spool: &mut Spool) -> Result<Self, String> {
        let n = rows.len();
        let total: usize = rows.iter().map(|r| r.len as usize).sum();
        let mut b = BlockRows {
            ts: Vec::with_capacity(n),
            names: cols.names.clone(),
            buf: vec![0; total],
            msg: Vec::with_capacity(n),
            cols: vec![vec![(0, 0); n]; cols.names.len()],
        };
        // Time-ordered rows often occupy consecutive records. Read each contiguous run once;
        // reordered or interleaved streams still load in the requested row order.
        let (mut first, mut base) = (0, 0);
        while first < n {
            let mut end = first + 1;
            let mut len = rows[first].len as usize;
            while end < n && rows[end].off == rows[first].off + len as u64 {
                len += rows[end].len as usize;
                end += 1;
            }
            spool.read(rows[first].off, &mut b.buf[base..base + len])?;
            base += len;
            first = end;
        }
        let mut base = 0;
        for (i, r) in rows.iter().enumerate() {
            let rec = &b.buf[base..base + r.len as usize];
            let block_cols = &mut b.cols;
            let (m0, m1) = for_each_field(rec, |k, v| {
                let c = cols.col_of.get(k as usize).copied().unwrap_or(u32::MAX);
                if c != u32::MAX {
                    let s = (v.as_ptr() as usize - rec.as_ptr() as usize + base) as u32;
                    block_cols[c as usize][i] = (s, s + v.len() as u32);
                }
            })?;
            b.msg.push(((base + m0) as u32, (base + m1) as u32));
            b.ts.push(r.ts);
            base += r.len as usize;
        }
        Ok(b)
    }

    pub fn len(&self) -> usize {
        self.ts.len()
    }

    pub fn msg(&self, i: usize) -> &[u8] {
        let (s, e) = self.msg[i];
        &self.buf[s as usize..e as usize]
    }

    pub fn msgs(&self) -> Vec<&[u8]> {
        (0..self.len()).map(|i| self.msg(i)).collect()
    }

    pub fn val(&self, c: usize, i: usize) -> &[u8] {
        let (s, e) = self.cols[c][i];
        &self.buf[s as usize..e as usize]
    }

    pub fn col(&self, c: usize) -> Vec<&[u8]> {
        (0..self.len()).map(|i| self.val(c, i)).collect()
    }

    pub fn col_index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// Whether two rows share a timestamp, message and every field value.
    pub fn has_duplicates(&self) -> bool {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let same = |a: usize, b: usize| {
            self.msg(a) == self.msg(b) && (0..self.cols.len()).all(|c| self.val(c, a) == self.val(c, b))
        };
        let mut seen = std::collections::HashSet::new();
        let mut i = 0usize;
        while i < self.len() {
            let mut j = i + 1;
            while j < self.len() && self.ts[j] == self.ts[i] {
                j += 1;
            }
            // Rows sharing a timestamp: pairwise for a few, hashed for a burst.
            if j - i <= 32 {
                if (i..j).any(|a| (a + 1..j).any(|b| same(a, b))) {
                    return true;
                }
            } else {
                seen.clear();
                for a in i..j {
                    let mut h = DefaultHasher::new();
                    self.msg(a).hash(&mut h);
                    (0..self.cols.len()).for_each(|c| self.val(c, a).hash(&mut h));
                    if !seen.insert(h.finish()) && (i..a).any(|b| same(a, b)) {
                        return true;
                    }
                }
            }
            i = j;
        }
        false
    }
}

/// One key's slot values, each stored once, numbered in first-seen order. An occurrence costs 4 bytes.
#[derive(Clone, Default)]
pub struct Interner {
    bytes: Vec<u8>,
    ends: Vec<u64>,
    table: Vec<u32>, // id + 1, 0 = empty; power-of-two length, at most half full
}

impl Interner {
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn get(&self, id: u32) -> &[u8] {
        let i = id as usize;
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.bytes[start..self.ends[i] as usize]
    }

    pub fn bytes_len(&self) -> usize {
        self.bytes.len()
    }

    /// The id of a value already interned; needs the table, so not valid after `seal`.
    pub fn find(&self, v: &[u8]) -> Option<u32> {
        if self.table.is_empty() {
            return None;
        }
        let mask = self.table.len() - 1;
        let mut slot = xxh64(v) as usize & mask;
        loop {
            match self.table[slot] {
                0 => return None,
                t if self.get(t - 1) == v => return Some(t - 1),
                _ => slot = (slot + 1) & mask,
            }
        }
    }

    pub fn intern(&mut self, v: &[u8]) -> u32 {
        if (self.len() + 1) * 2 > self.table.len() {
            self.grow();
        }
        let mask = self.table.len() - 1;
        let mut slot = xxh64(v) as usize & mask;
        loop {
            match self.table[slot] {
                0 => break,
                t if self.get(t - 1) == v => return t - 1,
                _ => slot = (slot + 1) & mask,
            }
        }
        self.bytes.extend_from_slice(v);
        self.ends.push(self.bytes.len() as u64);
        let id = self.ends.len() as u32 - 1;
        self.table[slot] = id + 1;
        id
    }

    fn grow(&mut self) {
        let cap = (self.table.len() * 2).max(64);
        let mask = cap - 1;
        let mut table = vec![0u32; cap];
        for id in 0..self.len() as u32 {
            let mut slot = xxh64(self.get(id)) as usize & mask;
            while table[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            table[slot] = id + 1;
        }
        self.table = table;
    }

    pub fn shrink(&mut self) {
        self.bytes.shrink_to_fit();
        self.ends.shrink_to_fit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interner_numbers_values_in_first_seen_order() {
        let mut it = Interner::default();
        let vals: Vec<Vec<u8>> = (0..1000).map(|i| format!("v{}", i % 300).into_bytes()).collect();
        let ids: Vec<u32> = vals.iter().map(|v| it.intern(v)).collect();
        assert_eq!(it.intern(b""), 300);
        assert_eq!(it.get(300), b"");
        assert_eq!(it.len(), 301);
        assert_eq!(it.find(b"v299"), Some(299));
        assert_eq!(it.find(b"missing"), None);
        assert_eq!(&ids[..3], &[0, 1, 2]);
        for (v, &id) in vals.iter().zip(&ids) {
            assert_eq!(it.get(id), v.as_slice());
        }
    }

    #[test]
    fn file_and_memory_spools_round_trip_unflushed_and_flushed_rows() {
        let path = std::env::temp_dir().join(format!("tslog-spool-{}", std::process::id()));
        for spool in [Spool::memory(), Spool::temp(&path).unwrap()] {
            let mut rows = RowSpool::new(spool);
            let big = vec![7u8; FLUSH_BYTES + 5];
            let t = [("type", "T")];
            assert!(rows.push(&t, 1, &big, &[("b", b"a"), ("a", b"rr")]).unwrap());
            assert!(!rows.push(&t, 2, b"m", &[("a", b"r"), ("c", b"ooo"), ("b", b"")]).unwrap());
            assert!(!path.exists());
            let s = &rows.streams["type=T\0"];
            let cols = rows.columns(s);
            assert_eq!(cols.names, ["a", "b", "c"]);
            let [first, second] = s.rows[..] else { panic!() };
            assert_eq!((first.block_bytes(), second.block_bytes()), (big.len() + 5, 1 + 2 + 4));
            let mut sample = Vec::new();
            assert_eq!(first.sample_message(&mut rows.spool, 1, &mut sample).unwrap(), None);
            assert!(sample.len() <= 11);
            assert_eq!(second.sample_message(&mut rows.spool, 1, &mut sample).unwrap(), Some(&b"m"[..]));
            let b = BlockRows::load(&s.rows, &cols, &mut rows.spool).unwrap();
            assert_eq!((b.ts.as_slice(), b.msg(0), b.msg(1)), (&[1, 2][..], &big[..], &b"m"[..]));
            assert_eq!(b.col(0), [&b"rr"[..], b"r"]);
            assert_eq!(b.col(1), [&b"a"[..], b""]);
            assert_eq!(b.col(2), [&b""[..], b"ooo"]);
            let a = rows.find_key("a").unwrap();
            assert_eq!(second.load_field(&mut rows.spool, a).unwrap(), b"r");
            let reordered = BlockRows::load(&[second, first, second], &cols, &mut rows.spool).unwrap();
            assert_eq!(reordered.ts, [2, 1, 2]);
            assert_eq!(reordered.msgs(), [&b"m"[..], &big[..], &b"m"[..]]);
            assert_eq!(reordered.col(0), [&b"r"[..], b"rr", b"r"]);
            assert_eq!(reordered.col(2), [&b"ooo"[..], b"", b"ooo"]);
            assert_eq!(BlockRows::load(&[], &cols, &mut rows.spool).unwrap().len(), 0);
        }
    }

    #[test]
    fn repeated_rows_are_dropped_and_near_repeats_kept() {
        let mut rows = RowSpool::new(Spool::memory());
        let t: [(&str, &str); 0] = [];
        rows.push(&t, 1, b"m", &[("a", b"x"), ("b", b"y")]).unwrap();
        rows.push(&t, 1, b"m", &[("a", b"x")]).unwrap();
        // The first row again, its fields in another order and an empty one added.
        rows.push(&t, 1, b"m", &[("b", b"y"), ("c", b""), ("a", b"x")]).unwrap();
        rows.push(&t, 2, b"m", &[("a", b"x"), ("b", b"y")]).unwrap();
        // A burst at one timestamp holding each row twice.
        for i in 0..200u32 {
            rows.push(&t, 5, (i % 100).to_string().as_bytes(), &[]).unwrap();
        }
        let RowSpool { mut spool, mut streams, .. } = rows;
        let s = &mut streams.get_mut("").unwrap().rows;
        assert_eq!(drop_repeats(s, &mut spool).unwrap(), 101);
        assert_eq!(s.iter().map(|r| r.ts).collect::<Vec<_>>(), [vec![1, 1, 2], vec![5; 100]].concat());
        assert_eq!(drop_repeats(s, &mut spool).unwrap(), 0);
    }

    #[test]
    fn duplicates_need_equal_time_message_and_fields() {
        let mut rows = RowSpool::new(Spool::memory());
        let t: [(&str, &str); 0] = [];
        rows.push(&t, 1, b"m", &[("a", b"x")]).unwrap();
        rows.push(&t, 1, b"m", &[("a", b"y")]).unwrap();
        rows.push(&t, 2, b"m", &[("a", b"y")]).unwrap();
        let load = |rows: &mut RowSpool| {
            let cols = rows.columns(&rows.streams[""]);
            let s = rows.streams.get("").unwrap().rows.clone();
            BlockRows::load(&s, &cols, &mut rows.spool).unwrap()
        };
        assert!(!load(&mut rows).has_duplicates());
        rows.push(&t, 2, b"m", &[("a", b"y")]).unwrap();
        assert!(load(&mut rows).has_duplicates());

        // A burst at one timestamp takes the hashed path.
        let mut rows = RowSpool::new(Spool::memory());
        for i in 0..100u32 {
            rows.push(&t, 5, b"m", &[("a", i.to_string().as_bytes())]).unwrap();
        }
        assert!(!load(&mut rows).has_duplicates());
        rows.push(&t, 5, b"m", &[("a", b"42")]).unwrap();
        assert!(load(&mut rows).has_duplicates());
    }
}
