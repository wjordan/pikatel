//! An object's lines as a zform file. Rows are numbered in block order, so a block's lines are
//! the zform rows from the sum of the counts of the blocks before it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub use zform::file::RowSet;
use zform::file::{ByteRange, File, RangeCache, Region, Session, Source, Step, Writer, directories_offset, drive};
use zform::{DecodeBudget, Dictionary, DictionaryBuilder, PackOptions, Predicate, Profile, logical};

use super::access::{MADV_WILLNEED, advise_range};
use super::columns::COL_RAW;
use super::ingest_raw::{append_bytes, append_uvarint};
use super::spool::Spool;
use super::training_policy::PlanFit;
use super::wire::{read_bytes, read_string, read_uvarint};

fn err(e: zform::Error) -> String {
    format!("lines: {e}")
}

/// How compaction writes lines.
#[derive(Clone, Debug, Default)]
pub struct LineOpts {
    /// A tenant profile. Without one compaction trains on the object being written.
    pub profile: Option<Vec<u8>>,
    /// A later merge replaces the object, so it goes without a dictionary of the values its
    /// blocks share, which costs more to build than the bytes it saves meanwhile.
    pub draft: bool,
}

/// A stored column as its decoders read it: every value behind its length.
pub(super) fn plain_column<'v>(values: impl IntoIterator<Item = &'v [u8]>) -> Vec<u8> {
    let mut payload = Vec::new();
    for v in values {
        append_bytes(&mut payload, v);
    }
    let mut out = vec![COL_RAW];
    out.extend_from_slice(&payload);
    out
}

// ---- Writing ----------------------------------------------------------------

/// The most an object's dictionary holds: the values its zform blocks share, which a reader of
/// any of them loads whole.
const DICTIONARY_BYTES: usize = 32 << 20;
/// Blocks encoding at once. Each holds about 25 MiB while it encodes; on the GH Archive hour
/// two cut the lines' wall a third, while four cut a little more for twice the memory.
const ENCODE_THREADS: usize = 2;
/// Rows a writer without a profile trains on.
const UNPROFILED_SAMPLE_ROWS: usize = 2048;

/// The pass over an object's lines before they are written. Under a profile it chooses the
/// dictionary.
pub(super) struct LineSurvey {
    po: PackOptions,
    dict: Option<DictionaryBuilder>,
}

impl LineSurvey {
    pub fn new(opts: &LineOpts, local: Option<Profile>, level: i32, block_bytes: usize) -> Result<Self, String> {
        let mut po = PackOptions { level, block_bytes, ..PackOptions::default() };
        po.profile = match &opts.profile {
            Some(p) => Some(Profile::from_bytes(p, &DecodeBudget::default()).map_err(err)?),
            None => local,
        };
        po.allow_drift_retrain = po.profile.is_none();
        // Without a profile the writer trains on its first block, which for a small object is
        // every row: a sample finds the same shapes.
        po.train.max_sample_rows = po.train.max_sample_rows.min(UNPROFILED_SAMPLE_ROWS);
        po.threads = po.threads.min(ENCODE_THREADS);
        // A tenant dictionary is shared across all blocks and must be fetched in full on a
        // cold read. An object-local profile keeps each block independently readable.
        let dict = opts.profile.as_ref().filter(|_| !opts.draft).and_then(|_| DictionaryBuilder::new(&po, DICTIONARY_BYTES));
        Ok(Self { po, dict })
    }

    /// Whether the pass has a use for the lines.
    pub fn reads(&self) -> bool {
        self.dict.is_some()
    }

    /// Takes lines in the order the writer will.
    pub fn add(&mut self, msgs: &[&[u8]]) {
        if let Some(dict) = &mut self.dict {
            msgs.iter().for_each(|m| dict.push(m));
        }
    }

    pub fn writer(mut self) -> LineWriter {
        self.po.dictionary = self.dict.and_then(DictionaryBuilder::finish).map(Arc::new);
        LineWriter { w: Writer::new(Vec::new(), self.po), off: 0, len: 0, fit: PlanFit::default() }
    }
}

/// How well `profile` places length-framed `sample` messages, encoding them as compaction would.
pub fn profile_fit(profile: &[u8], sample: &[u8]) -> Result<PlanFit, String> {
    let po = PackOptions {
        profile: Some(Profile::from_bytes(profile, &DecodeBudget::default()).map_err(err)?),
        allow_drift_retrain: false,
        threads: 1,
        ..PackOptions::default()
    };
    let mut lines = LineWriter { w: Writer::new(Vec::new(), po), off: 0, len: 0, fit: PlanFit::default() };
    let mut rest = sample;
    while let [a, b, c, d, tail @ ..] = rest {
        let n = u32::from_le_bytes([*a, *b, *c, *d]) as usize;
        let (msg, next) = tail.split_at(n.min(tail.len()));
        let fit = lines.w.push(msg).map_err(err)?;
        lines.note(fit);
        rest = next;
    }
    let fit = lines.w.cut().map_err(err)?;
    lines.note(fit);
    Ok(lines.fit)
}

/// Writes lines into `spool`, where the data region waits until the object's blocks are out.
pub(super) struct LineWriter {
    w: Writer<Vec<u8>>,
    /// The data region's place in the spool.
    off: u64,
    len: u64,
    fit: PlanFit,
}

/// A finished zform file: the data region in the spool, the index region here.
pub(super) struct WrittenLines {
    pub off: u64,
    pub len: u64,
    pub index: Vec<u8>,
    pub fit: PlanFit,
    file: File,
    paths: Vec<String>,
    /// By field: the paths found to hold it, the latest first.
    found: HashMap<String, Vec<String>>,
    searches: HashMap<String, usize>,
}

impl LineWriter {
    fn note(&mut self, fit: Option<zform::FrameFit>) {
        if let Some(f) = fit {
            self.fit.add(&PlanFit {
                rows: f.rows as u64,
                residual_rows: f.residual_rows as u64,
                bytes: f.bytes as u64,
                residual_bytes: f.residual_bytes as u64,
            });
        }
    }

    fn drain(&mut self, spool: &mut Spool) -> Result<(), String> {
        let out = self.w.sink_mut();
        if out.is_empty() {
            return Ok(());
        }
        let at = spool.append(out)?;
        if self.len == 0 {
            self.off = at;
        } else if at != self.off + self.len {
            return Err("lines: the spool took other bytes between zform blocks".into());
        }
        self.len += out.len() as u64;
        out.clear();
        Ok(())
    }

    pub fn push(&mut self, msgs: &[&[u8]], spool: &mut Spool) -> Result<(), String> {
        for m in msgs {
            let fit = self.w.push(m).map_err(err)?;
            self.note(fit);
        }
        self.drain(spool)
    }

    pub fn finish(mut self, spool: &mut Spool) -> Result<WrittenLines, String> {
        let fit = self.w.cut().map_err(err)?;
        self.note(fit);
        self.drain(spool)?;
        let (_, index) = self.w.finish().map_err(err)?;
        let src = SpoolSource { spool: std::cell::RefCell::new(spool), off: self.off, index: &index };
        let file = src.run(|c| File::open(c, index.len() as u64, DecodeBudget::default()))?;
        let paths = file.paths();
        Ok(WrittenLines {
            off: self.off,
            len: self.len,
            index,
            fit: self.fit,
            file,
            paths,
            found: HashMap::new(),
            searches: HashMap::new(),
        })
    }
}

/// The written file read back: data from the spool, index from memory.
struct SpoolSource<'s> {
    spool: std::cell::RefCell<&'s mut Spool>,
    off: u64,
    index: &'s [u8],
}

impl SpoolSource<'_> {
    fn run<T>(&self, op: impl FnMut(&RangeCache) -> zform::Result<Step<T>>) -> Result<T, String> {
        let fetch = |ranges: &[ByteRange]| {
            let mut out = Vec::with_capacity(ranges.len());
            for r in ranges {
                let mut buf = vec![0u8; r.len as usize];
                match r.region {
                    Region::Index => {
                        let part = self.index.get(r.off as usize..r.end() as usize);
                        buf.copy_from_slice(part.ok_or_else(|| zform::Error::Io("index range out of bounds".into()))?);
                    }
                    Region::Data => self.spool.borrow_mut().read(self.off + r.off, &mut buf).map_err(zform::Error::Io)?,
                }
                out.push(buf);
            }
            Ok(out)
        };
        drive(&mut RangeCache::default(), fetch, op).map_err(err)
    }
}

/// What the line holds at `path` on each of `rows`: its first value there as text, or nothing.
/// Also whether some row holds several.
fn path_values(s: &mut Session<'_>, src: &dyn Source, path: &str, rows: &RowSet) -> zform::Result<Step<(Vec<Vec<u8>>, bool)>> {
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(rows.len() as usize);
    let (mut last, mut several) = (u64::MAX, false);
    let step = s.fields(src, &[path], rows, |row, _, v| {
        if row != last {
            last = row;
            out.push(v.map_or(Vec::new(), |v| logical(v).into_owned()));
        } else {
            several = true;
        }
        Ok(())
    })?;
    Ok(match step {
        Step::Ready(()) => Step::Ready((out, several)),
        Step::Missing(m) => Step::Missing(m),
    })
}

/// Over this share of rows differing from the line, a column is stored instead.
const MAX_DIFF_SHARE: usize = 4;
/// Rows a search for a field's path compares, and how many searches a field gets per object.
const SEARCH_ROWS: usize = 8;
const MAX_SEARCHES: usize = 16;

impl WrittenLines {
    /// `vals`, the values of field `name` on the rows from `first`, as a reference to the line:
    /// the path that holds them and the rows that differ. `None` if no path does. A path with
    /// several values on a row is not used, so a row passes an equality test on the path exactly
    /// when its one value there does.
    pub fn line_ref(&mut self, spool: &mut Spool, name: &str, vals: &[&[u8]], first: u64) -> Result<Option<Vec<u8>>, String> {
        if vals.iter().all(|v| v.is_empty()) {
            return Ok(None);
        }
        let src = SpoolSource { spool: std::cell::RefCell::new(spool), off: self.off, index: &self.index };
        let rows = RowSet::range(first, first + vals.len() as u64);
        let mut session = self.file.session();
        let try_path = |session: &mut Session<'_>, path: &str| -> Result<Option<Vec<u8>>, String> {
            let (line, several) = src.run(|c| path_values(session, c, path, &rows))?;
            let diff: Vec<usize> = (0..vals.len()).filter(|&i| line[i] != vals[i]).collect();
            if several || diff.len() * MAX_DIFF_SHARE > vals.len() {
                return Ok(None);
            }
            let mut b = Vec::new();
            append_bytes(&mut b, path.as_bytes());
            append_uvarint(&mut b, diff.len() as u64);
            let mut at = 0usize;
            for i in diff {
                append_uvarint(&mut b, (i - at) as u64);
                append_bytes(&mut b, vals[i]);
                at = i;
            }
            Ok(Some(b))
        };
        let known = self.found.get(name).cloned().unwrap_or_default();
        for (k, path) in known.iter().enumerate() {
            if let Some(b) = try_path(&mut session, path)? {
                self.found.get_mut(name).unwrap()[..=k].rotate_right(1);
                return Ok(Some(b));
            }
        }
        let searches = self.searches.entry(name.to_string()).or_default();
        if *searches >= MAX_SEARCHES {
            return Ok(None);
        }
        *searches += 1;
        // The paths that hold the field's value on most of a few rows that have one.
        let filled: Vec<usize> = (0..vals.len()).filter(|&i| !vals[i].is_empty()).collect();
        let sample: Vec<usize> = filled.iter().copied().step_by((filled.len() / SEARCH_ROWS).max(1)).take(SEARCH_ROWS).collect();
        let sample_rows = RowSet::from_sorted(sample.iter().map(|&i| first + i as u64));
        let paths: Vec<&str> = self.paths.iter().map(String::as_str).filter(|p| !known.iter().any(|k| k == p)).collect();
        let mut agree = vec![0usize; paths.len()];
        src.run(|c| {
            agree.fill(0);
            let (mut last, mut at) = ((u64::MAX, usize::MAX), 0usize);
            session.fields(c, &paths, &sample_rows, |row, p, v| {
                if (row, p) != last {
                    at += usize::from(row != last.0 && last.0 != u64::MAX);
                    last = (row, p);
                    agree[p] += usize::from(v.is_some_and(|v| logical(v).as_ref() == vals[sample[at]]));
                }
                Ok(())
            })
        })?;
        let mut likely: Vec<usize> = (0..paths.len()).filter(|&p| agree[p] * MAX_DIFF_SHARE >= sample.len() * (MAX_DIFF_SHARE - 1)).collect();
        likely.sort_by_key(|&p| std::cmp::Reverse(agree[p]));
        for p in likely {
            if let Some(b) = try_path(&mut session, paths[p])? {
                self.found.entry(name.to_string()).or_default().insert(0, paths[p].to_string());
                return Ok(Some(b));
            }
        }
        Ok(None)
    }
}

// ---- Reading ----------------------------------------------------------------

/// The three sections of an object's zform file.
#[derive(Clone, Copy)]
pub struct LineBytes<'a> {
    pub data: &'a [u8],
    /// The index region up to its directory pages, and from them on.
    pub pages: &'a [u8],
    pub root: &'a [u8],
}

impl Source for LineBytes<'_> {
    fn get(&self, r: ByteRange) -> Option<&[u8]> {
        let (off, end) = (r.off as usize, r.end() as usize);
        match r.region {
            Region::Data => self.data.get(off..end),
            Region::Index if end <= self.pages.len() => self.pages.get(off..end),
            Region::Index => self.root.get(off.checked_sub(self.pages.len())?..end - self.pages.len()),
        }
    }
}

/// Splits a zform index region where an object does: `(pages, root)`.
pub(super) fn split_index(index: &[u8]) -> Result<(&[u8], &[u8]), String> {
    Ok(index.split_at(directories_offset(index).map_err(err)? as usize))
}

/// An object's zform file as opened. A host keeps it to spare later views of the object its parse.
pub struct LineFile(pub(super) File);

impl LineFile {
    pub(super) fn open(bytes: &LineBytes) -> Result<Self, String> {
        let index_len = (bytes.pages.len() + bytes.root.len()) as u64;
        Ok(Self(ready(File::open(bytes, index_len, DecodeBudget::default()))?))
    }

    /// The same file, holding no dictionary.
    pub(super) fn again(&self) -> Self {
        Self(self.0.reopen())
    }

    /// About the memory it holds.
    pub fn mem_bytes(&self) -> usize {
        self.0.mem_bytes()
    }
}

/// An object's lines, opened.
pub struct Lines<'a> {
    pub bytes: LineBytes<'a>,
    pub file: File,
    /// By block of the object: its first row, and the row count after the last.
    pub starts: Vec<u64>,
    /// The same for the zform file's blocks, which are cut apart from the object's.
    zstarts: Vec<u64>,
    /// By zform block, the rows passing the test last asked for. Blocks of the object overlap
    /// zform's, and this keeps a zform block from being tested once for each.
    tested: Mutex<(String, HashMap<usize, Tested>)>,
    lazy: Option<(&'a super::lazy::Lazy, [usize; 2])>,
    /// Whether `DICTIONARIES` has the file's.
    kept: AtomicBool,
}

/// The dictionaries of the objects read last, the latest last. An object is opened many times,
/// and expanding its dictionary costs more than a selective read.
static DICTIONARIES: Mutex<Vec<Arc<Dictionary>>> = Mutex::new(Vec::new());
const KEPT_DICTIONARY_BYTES: usize = 64 << 20;
static EXPANDING: Mutex<()> = Mutex::new(());

fn kept_dictionary(id: u64) -> Option<Arc<Dictionary>> {
    let mut kept = DICTIONARIES.lock().unwrap();
    let at = kept.iter().position(|d| d.id() == id)?;
    let dict = kept.remove(at);
    kept.push(dict.clone());
    Some(dict)
}

fn keep_dictionary(dict: &Arc<Dictionary>) {
    let mut kept = DICTIONARIES.lock().unwrap();
    if kept.iter().all(|d| d.id() != dict.id()) {
        kept.push(dict.clone());
        while kept.len() > 1 && kept.iter().map(|d| d.len()).sum::<usize>() > KEPT_DICTIONARY_BYTES {
            kept.remove(0);
        }
    }
}

type Tested = Arc<OnceLock<Result<RowSet, String>>>;

/// A test on lines that zform answers from its columns.
#[derive(Debug)]
pub enum LineTest<'q> {
    /// The line holds these bytes, as a word if set (`contains_word_bytes`).
    Needle(&'q [u8], bool),
    /// The line's value at this path is this text.
    Eq(&'q str, &'q [u8]),
}

/// The sections as an operation sees them: a range only once it has asked for it. Asking starts
/// the range's read-ahead, so a cold mapped object is read in a few large reads instead of a
/// page per fault.
struct Asked<'a> {
    bytes: LineBytes<'a>,
    /// By region, the ranges asked for: ascending, apart.
    asked: std::cell::RefCell<[Vec<(u64, u64)>; 2]>,
}

struct Fetched<'a> {
    bytes: LineBytes<'a>,
    bases: [usize; 2],
    ranges: std::sync::MutexGuard<'a, super::lazy::RangeReads>,
}

impl Source for Fetched<'_> {
    fn get(&self, r: ByteRange) -> Option<&[u8]> {
        if r.region == Region::Index && r.off >= self.bytes.pages.len() as u64 {
            return self.bytes.get(r);
        }
        let off = self.bases[r.region as usize].checked_add(usize::try_from(r.off).ok()?)?;
        self.ranges.find(off, usize::try_from(r.len).ok()?)
    }
}

/// A source without the data region: an operation over it only finds what to ask for.
struct IndexOnly<'a>(Fetched<'a>);

impl Source for IndexOnly<'_> {
    fn get(&self, r: ByteRange) -> Option<&[u8]> {
        (r.region != Region::Data).then(|| self.0.get(r)).flatten()
    }
}

impl Source for Asked<'_> {
    fn get(&self, r: ByteRange) -> Option<&[u8]> {
        let asked = &self.asked.borrow()[r.region as usize];
        let i = asked.partition_point(|a| a.0 <= r.off).checked_sub(1)?;
        (r.end() <= asked[i].1).then(|| self.bytes.get(r)).flatten()
    }
}

impl Asked<'_> {
    fn ask(&self, r: ByteRange) -> Result<(), String> {
        let part = self.bytes.get(r).ok_or("lines: a range past its section")?;
        advise_range(part, 0, part.len(), MADV_WILLNEED);
        let asked = &mut self.asked.borrow_mut()[r.region as usize];
        let (mut lo, mut hi) = (r.off, r.end());
        let from = asked.partition_point(|a| a.1 < lo);
        let to = asked.partition_point(|a| a.0 <= hi);
        if from < to {
            (lo, hi) = (lo.min(asked[from].0), hi.max(asked[to - 1].1));
        }
        asked.splice(from..to, [(lo, hi)]);
        Ok(())
    }
}

fn ready<T>(step: zform::Result<Step<T>>) -> Result<T, String> {
    match step.map_err(err)? {
        Step::Ready(v) => Ok(v),
        Step::Missing(_) => Err("lines: bytes of the zform file are not loaded".into()),
    }
}

fn line_predicate(needle: &[u8], word: bool) -> Predicate {
    let substring = Predicate::Contains(needle.to_vec());
    if word && !substring.filtered() { Predicate::Word(needle.to_vec()) } else { substring }
}

impl<'a> Lines<'a> {
    /// The lines of `bytes`, whose zform file `opened` is.
    pub fn open(bytes: LineBytes<'a>, opened: &LineFile, counts: impl Iterator<Item = usize>) -> Result<Self, String> {
        let file = opened.0.reopen();
        let mut starts = vec![0u64];
        for c in counts {
            starts.push(starts[starts.len() - 1] + c as u64);
        }
        if *starts.last().unwrap() != file.rows() {
            return Err(format!("lines: {} rows in blocks, {} in the zform file", starts.last().unwrap(), file.rows()));
        }
        let zstarts = file.blocks().map(|b| b.0).chain([file.rows()]).collect();
        let kept = file.dictionary_id().and_then(kept_dictionary);
        let lines = Self { bytes, file, starts, zstarts, tested: Mutex::default(), lazy: None, kept: kept.is_some().into() };
        kept.map_or(Ok(()), |d| lines.file.set_dictionary(d)).map_err(err)?;
        Ok(lines)
    }

    pub(super) fn attach(&mut self, lazy: &'a super::lazy::Lazy, object: &[u8]) {
        let base = object.as_ptr() as usize;
        self.lazy = Some((lazy, [self.bytes.data.as_ptr() as usize - base, self.bytes.pages.as_ptr() as usize - base]));
    }

    /// Runs `op` to its end, giving it each range it asks for.
    fn run<T>(&self, op: impl FnMut(&dyn Source) -> zform::Result<Step<T>>) -> Result<T, String> {
        self.dictionary()?;
        self.drive(op)
    }

    /// Gives the file its dictionary, or asks for its bytes when no reader holds it.
    fn dictionary(&self) -> Result<(), String> {
        if let Some(id) = self.file.dictionary_id().filter(|_| !self.kept.load(Ordering::Relaxed)) {
            // One reader expands a dictionary nobody holds; the others wait for it.
            let _one = EXPANDING.lock().unwrap_or_else(|e| e.into_inner());
            match kept_dictionary(id) {
                Some(dict) => self.file.set_dictionary(dict).map_err(err)?,
                // Without its bytes at hand this asks for them, and an operation for its own in the same pass.
                None => drop(self.drive(|src| self.file.load_dictionary(src))),
            }
            if let Some(dict) = self.file.dictionary() {
                keep_dictionary(dict);
                self.kept.store(true, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// Asks for what reading the lines of `rows` lacks, as far as the index at hand tells,
    /// decoding nothing: the caller fetches it along with whatever else it is about to read.
    pub(super) fn want(&self, rows: &RowSet) {
        let Some((lazy, bases)) = self.lazy else { return };
        if self.dictionary().is_err() {
            return;
        }
        let mut s = self.file.session();
        // An index page, then the data it points to; a page in the cache leads straight on.
        for _ in 0..4 {
            let src = IndexOnly(Fetched { bytes: self.bytes, bases, ranges: lazy.ranges.lock().unwrap() });
            let step = s.records(&src, rows, |_, _| Ok(()));
            drop(src);
            let Ok(Step::Missing(missing)) = step else { return };
            let mut more = true;
            for r in missing {
                if self.bytes.get(r).is_none() {
                    return;
                }
                let held = lazy.request(bases[r.region as usize] + r.off as usize, r.len as usize);
                more &= held && r.region == Region::Index;
            }
            if !more {
                return;
            }
        }
    }

    fn drive<T>(&self, mut op: impl FnMut(&dyn Source) -> zform::Result<Step<T>>) -> Result<T, String> {
        if let Some((lazy, bases)) = self.lazy {
            loop {
                let src = Fetched { bytes: self.bytes, bases, ranges: lazy.ranges.lock().unwrap() };
                let step = op(&src).map_err(err)?;
                drop(src);
                match step {
                    Step::Ready(v) => return Ok(v),
                    Step::Missing(missing) => {
                        let mut ready = true;
                        for r in missing {
                            if self.bytes.get(r).is_none() {
                                return Err("lines: a range past its section".into());
                            }
                            ready &= lazy.request(bases[r.region as usize] + r.off as usize, r.len as usize);
                        }
                        if !ready {
                            return Err("lines: ranges not read".into());
                        }
                    }
                }
            }
        }
        let src = Asked { bytes: self.bytes, asked: Default::default() };
        loop {
            let missing = match op(&src).map_err(err)? {
                Step::Ready(v) => return Ok(v),
                Step::Missing(m) => m,
            };
            if missing.iter().all(|&r| src.get(r).is_some()) {
                return Err("lines: zform asked again for ranges it has".into());
            }
            for r in missing {
                src.ask(r)?;
            }
        }
    }

    /// How many blocks the zform file has, and the rows of one.
    pub fn zblocks(&self) -> usize {
        self.zstarts.len() - 1
    }

    pub fn zrows(&self, zb: usize) -> RowSet {
        RowSet::range(self.zstarts[zb], self.zstarts[zb + 1])
    }

    /// The object's blocks that share rows with zform block `zb`.
    pub fn blocks_of(&self, zb: usize) -> std::ops::Range<usize> {
        let (lo, hi) = (self.zstarts[zb], self.zstarts[zb + 1]);
        self.starts.partition_point(|&s| s <= lo).saturating_sub(1)..self.starts.partition_point(|&s| s < hi).min(self.starts.len() - 1)
    }

    /// Searches candidate rows together so missing ranges across codec blocks share a fetch round.
    /// A `word` has no word byte on either side. It is searched for as one only when the block
    /// filters could rule nothing out for it as a substring: zform takes about a quarter longer
    /// over a block for a word.
    pub(super) fn matching(&self, needle: &[u8], word: bool, within: &RowSet) -> Result<RowSet, String> {
        let mut session = self.file.session();
        let pred = line_predicate(needle, word);
        self.run(|src| session.matches(src, &pred, Some(within)))
    }

    /// Matches printable, nonnumeric values against a projected JSON scalar. The common
    /// case compares borrowed bytes. Only an escaped string needs the database's JSON decoder.
    pub(super) fn matching_field(&self, path: &str, values: &[&[u8]], within: &RowSet) -> Result<RowSet, String> {
        let mut session = self.file.session();
        let mut hits = RowSet::default();
        let set = (values.len() > 8).then(|| values.iter().copied().collect::<std::collections::HashSet<_>>());
        let matches = |v: &[u8]| set.as_ref().map_or_else(|| values.contains(&v), |set| set.contains(v));
        self.run(|src| session.fields(src, &[path], within, |row, _, value| {
            if let Some(raw) = value {
                let hit = match raw {
                    [b'"', inner @ .., b'"'] => matches(inner) || (inner.contains(&b'\\')
                        && super::json::parse_json_str(raw, &mut 0).is_ok_and(|s| matches(s.as_bytes()))),
                    _ => matches(raw),
                };
                if hit { hits.push_range(row, row + 1); }
            }
            Ok(())
        }))?;
        Ok(hits)
    }

    pub(super) fn matching_any(&self, terms: &[&[u8]], word: bool, within: &RowSet) -> Result<RowSet, String> {
        let mut predicates: Vec<_> = terms.iter().map(|&term| line_predicate(term, word)).collect();
        if word { predicates.push(Predicate::Contains(vec![b'\\'])); }
        let pred = Predicate::Or(predicates);
        let mut session = self.file.session();
        self.run(|src| session.matches(src, &pred, Some(within)))
    }

    /// The rows of zform block `zb` that pass `test`.
    pub fn passing(&self, zb: usize, test: &LineTest<'_>) -> Result<RowSet, String> {
        let key = format!("{test:?}");
        let slot = {
            let mut t = self.tested.lock().unwrap();
            if t.0 != key {
                *t = (key, HashMap::new());
            }
            t.1.entry(zb).or_default().clone()
        };
        slot.get_or_init(|| {
            let within = self.zrows(zb);
            // A field test comes after the field's own bloom, which zform's filter would repeat.
            let s = self.file.session();
            let mut s = if matches!(test, LineTest::Eq(..)) { s.without_filters() } else { s };
            let pred = match *test {
                // No line holds the empty word.
                LineTest::Needle(b"", true) => return Ok(RowSet::default()),
                LineTest::Needle(needle, true) => Predicate::Word(needle.to_vec()),
                LineTest::Needle(needle, false) => Predicate::Contains(needle.to_vec()),
                LineTest::Eq(path, value) => Predicate::FieldEq { field: path.to_string(), value: value.to_vec() },
            };
            self.run(|src| s.matches(src, &pred, Some(&within)))
        })
        .clone()
    }

    /// The rows of the object's block `b` that pass `test`, counted from the block's first.
    pub fn block_passing(&self, b: usize, test: &LineTest<'_>) -> Result<Vec<usize>, String> {
        let (lo, hi) = (self.starts[b], self.starts[b + 1]);
        let mut out = Vec::new();
        for zb in self.zstarts.partition_point(|&s| s <= lo).saturating_sub(1)..self.zstarts.partition_point(|&s| s < hi).min(self.zblocks()) {
            out.extend(self.passing(zb, test)?.intersect(&RowSet::range(lo, hi)).iter().map(|r| (r - lo) as usize));
        }
        Ok(out)
    }

    /// Calls `f` with the line of each row of `rows`, in order.
    pub fn each(&self, rows: &RowSet, mut f: impl FnMut(u64, &[u8])) -> Result<(), String> {
        let mut s = self.file.session();
        // Nothing is called until every block of `rows` is at hand.
        self.run(|src| {
            s.records(src, rows, |row, rec| {
                f(row, rec);
                Ok(())
            })
        })
    }

    /// Calls `f` for each row of `rows` in order with the first value the line holds at `path`,
    /// as the line writes it.
    pub fn each_value(&self, path: &str, rows: &RowSet, mut f: impl FnMut(Option<&[u8]>)) -> Result<(), String> {
        let (mut s, mut last) = (self.file.session(), u64::MAX);
        self.run(|src| {
            s.fields(src, &[path], rows, |row, _, v| {
                if row != last {
                    last = row;
                    f(v);
                }
                Ok(())
            })
        })
    }

    pub(super) fn project(&self, b: usize, paths: &[&str]) -> Result<Option<Vec<Vec<(super::ProjText, Vec<u8>)>>>, String> {
        // No path reads no part of the file, nor its dictionary.
        if paths.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let target = self.rows(b, None);
        if target.is_empty() {
            return Ok(Some(vec![Vec::new(); paths.len()]));
        }
        let mut session = self.file.session();
        let mut out = vec![Vec::new(); paths.len()];
        let mut last = vec![None; paths.len()];
        let mut repeated = false;
        self.run(|src| session.fields(src, paths, &target, |row, p, value| {
            if last[p] == Some(row) {
                repeated = true;
            } else {
                out[p].push(match value {
                    Some(v) => (super::ProjText::Json, v.to_vec()),
                    None => (super::ProjText::Absent, Vec::new()),
                });
                last[p] = Some(row);
            }
            Ok(())
        }))?;
        Ok((!repeated).then_some(out))
    }

    /// Projects one path into a byte arena and one span per selected row. Multiple
    /// values for a row need the row parser to resolve the field.
    pub(super) fn project_single_arena(
        &self, b: usize, sel: Option<&[usize]>, path: &str,
    ) -> Result<Option<(Vec<u8>, Vec<(u32, u32)>)>, String> {
        let target = self.rows(b, sel);
        if target.is_empty() { return Ok(Some((Vec::new(), Vec::new()))); }
        let n = target.len() as usize;
        let mut session = self.file.session();
        let mut arena = Vec::with_capacity(n * 16);
        let mut spans = Vec::with_capacity(n);
        let mut last = None;
        let mut repeated = false;
        self.run(|src| session.fields(src, &[path], &target, |row, _, value| {
            if last == Some(row) { repeated = true; }
            last = Some(row);
            if !repeated {
                let span = value.map_or((0, 0), |v| {
                    let start = arena.len() as u32;
                    arena.extend_from_slice(v);
                    (start, arena.len() as u32)
                });
                spans.push(span);
            }
            Ok(())
        }))?;
        Ok((!repeated).then_some((arena, spans)))
    }

    /// The rows of block `b` whose column held as a line reference equals `value`, which must
    /// not be empty: an absent value reads as empty text.
    pub(super) fn ref_eq(&self, b: usize, payload: &[u8], value: &[u8]) -> Result<Vec<usize>, String> {
        let mut pos = 0usize;
        let path = read_string(payload, &mut pos)?;
        let mut rows = self.block_passing(b, &LineTest::Eq(&path, value))?;
        // A row stored apart from the line has the value stored for it.
        let (mut at, mut apart, mut equal) = (0usize, Vec::new(), Vec::new());
        for _ in 0..read_uvarint(payload, &mut pos)? {
            at += read_uvarint(payload, &mut pos)? as usize;
            apart.push(at);
            if read_bytes(payload, &mut pos)? == value {
                equal.push(at);
            }
        }
        if !apart.is_empty() {
            rows.retain(|r| apart.binary_search(r).is_err());
            rows.extend(equal);
            rows.sort_unstable();
        }
        Ok(rows)
    }

    /// Rows `sel` of block `b`, or all of them, as zform rows.
    pub fn rows(&self, b: usize, sel: Option<&[usize]>) -> RowSet {
        match sel {
            Some(sel) => RowSet::from_sorted(sel.iter().map(|&r| self.starts[b] + r as u64)),
            None => RowSet::range(self.starts[b], self.starts[b + 1]),
        }
    }

    /// The lines of `rows`, in order.
    pub fn records(&self, rows: &RowSet) -> Result<Vec<Vec<u8>>, String> {
        let mut out = Vec::with_capacity(rows.len() as usize);
        self.each(rows, |_, rec| out.push(rec.to_vec()))?;
        Ok(out)
    }

    /// Block `b`'s lines as a stored column.
    pub(super) fn line_column(&self, b: usize) -> Result<Vec<u8>, String> {
        let recs = self.records(&self.rows(b, None))?;
        Ok(plain_column(recs.iter().map(Vec::as_slice)))
    }

    /// Calls `f` with each value, in row order, of a column of block `b` held as a line
    /// reference: what the line holds at the path, or what is stored for a row apart from it.
    pub(super) fn ref_values(&self, b: usize, payload: &[u8], mut f: impl FnMut(&[u8])) -> Result<(), String> {
        let mut pos = 0usize;
        let path = read_string(payload, &mut pos)?;
        let mut apart = Vec::new();
        let mut at = 0usize;
        for _ in 0..read_uvarint(payload, &mut pos)? {
            at += read_uvarint(payload, &mut pos)? as usize;
            apart.push((at, read_bytes(payload, &mut pos)?));
        }
        let (mut row, mut next) = (0usize, 0usize);
        self.each_value(&path, &self.rows(b, None), |v| {
            match apart.get(next).filter(|a| a.0 == row) {
                Some(a) => {
                    next += 1;
                    f(a.1)
                }
                None => f(&v.map(logical).unwrap_or_default()),
            }
            row += 1;
        })
    }

    /// A column of block `b` held as a line reference, as a plain column.
    pub(super) fn ref_column(&self, b: usize, payload: &[u8]) -> Result<Vec<u8>, String> {
        let mut vals = Vec::new();
        self.ref_values(b, payload, |v| append_bytes(&mut vals, v))?;
        let mut out = vec![COL_RAW];
        out.extend_from_slice(&vals);
        Ok(out)
    }
}
