use resource_budget::cache::Piece;
use std::sync::OnceLock;

/// Whole buffers read for ranges, kept for the view's life so any later range inside one is
/// read from it, however differently the reads that brought it in were cut.
#[derive(Default)]
pub(super) struct RangeReads {
    bytes: std::collections::BTreeMap<(usize, usize), Piece>,
    pending: std::collections::BTreeSet<(usize, usize)>,
    max_len: usize,
}

impl RangeReads {
    pub(super) fn find(&self, off: usize, len: usize) -> Option<&[u8]> {
        let first = off.saturating_sub(self.max_len);
        self.bytes.range((first, 0)..=(off, usize::MAX)).rev().find_map(|(&(start, _), bytes)| {
            let at = off - start;
            bytes.get(at..at.checked_add(len)?)
        })
    }

    pub(super) fn keep(&mut self, off: usize, piece: &Piece) {
        let (whole, at) = piece.whole();
        self.max_len = self.max_len.max(whole.len());
        self.bytes.entry((off - at, whole.len())).or_insert_with(|| whole.clone().into());
    }

    /// The kept buffers overlapping `[off, off + len)`, as (offset, bytes).
    pub(super) fn overlapping(&self, off: usize, len: usize) -> Vec<(usize, Piece)> {
        let first = off.saturating_sub(self.max_len);
        self.bytes.range((first, 0)..(off.saturating_add(len), 0))
            .filter(|((start, n), _)| start + n > off).map(|(&(start, _), p)| (start, p.clone())).collect()
    }
}

/// The identifier section and zform ranges of a partly read object are fetched on demand. A pass reading one that is not in the cache gets None and has it recorded;
/// its caller fetches what was recorded in one batch (`take_missing`, `put`) and runs it again.
pub(crate) struct Lazy {
    /// (offset, length), ascending; `bytes` holds those read so far.
    pub(super) slots: Vec<(usize, usize)>,
    pub(super) bytes: Vec<OnceLock<Piece>>,
    pub(super) ident: Option<usize>,
    pub(super) cached: Box<dyn Fn(usize, usize) -> Option<Piece> + Send + Sync>,
    /// Slots wanted and not yet fetched, and per slot whether the cache was asked.
    pub(super) missing: std::sync::Mutex<(Vec<usize>, Vec<bool>)>,
    /// Codec ranges are discovered from index pages, after the object has been opened.
    pub(super) ranges: std::sync::Mutex<RangeReads>,
}

impl Lazy {
    pub(super) fn request(&self, off: usize, len: usize) -> bool {
        let mut ranges = self.ranges.lock().unwrap();
        let key = (off, len);
        if ranges.find(off, len).is_some() { return true; }
        if ranges.pending.contains(&key) { return false; }
        if let Some(bytes) = (self.cached)(off, len).filter(|c| c.len() == len) {
            ranges.keep(off, &bytes);
            true
        } else {
            ranges.pending.insert(key);
            false
        }
    }

    pub(super) fn get(&self, slot: usize) -> Option<&[u8]> {
        if let Some(c) = self.bytes[slot].get() {
            return Some(c);
        }
        let mut m = self.missing.lock().unwrap();
        if self.bytes[slot].get().is_none() && !m.1[slot] {
            m.1[slot] = true;
            let (off, len) = self.slots[slot];
            match (self.cached)(off, len).filter(|c| c.len() == len) {
                Some(c) => drop(self.bytes[slot].set(c)),
                None => m.0.push(slot),
            }
        }
        self.bytes[slot].get().map(|c| &c[..])
    }

    pub(super) fn section(&self, slot: Option<usize>) -> Option<Option<&[u8]>> {
        slot.map(|s| self.get(s))
    }

    /// Whether a pass since the last `take_missing` wanted bytes it lacked.
    pub(crate) fn missed(&self) -> bool {
        !self.missing.lock().unwrap().0.is_empty() || !self.ranges.lock().unwrap().pending.is_empty()
    }

    /// The ranges passes wanted and lacked, ascending.
    pub(crate) fn take_missing(&self) -> Vec<(usize, usize)> {
        let mut m = self.missing.lock().unwrap();
        let mut slots = std::mem::take(&mut m.0);
        slots.sort_unstable();
        slots.dedup();
        let mut out: Vec<_> = slots.into_iter().map(|s| self.slots[s]).collect();
        out.extend(self.ranges.lock().unwrap().pending.iter().copied());
        out.sort_unstable();
        out.dedup();
        out
    }

    pub(crate) fn put(&self, off: usize, bytes: Piece) -> Result<(), String> {
        let mut ranges = self.ranges.lock().unwrap();
        if ranges.pending.remove(&(off, bytes.len())) {
            ranges.keep(off, &bytes);
            return Ok(());
        }
        drop(ranges);
        let s = self.slots.binary_search_by_key(&off, |s| s.0).map_err(|_| format!("no lazy range at {off}"))?;
        if bytes.len() != self.slots[s].1 {
            return Err(format!("range at {off} is {} bytes, got {}", self.slots[s].1, bytes.len()));
        }
        let _ = self.bytes[s].set(bytes);
        Ok(())
    }
}

