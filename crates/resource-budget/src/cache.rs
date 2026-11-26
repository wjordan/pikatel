//! Thread-safe byte-bounded LRU cache with single-flight concurrent cold misses.
//!
//! Immutable bytes and typed decoded values share the same retained-byte budget.

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

// One allocation per entry; a cache hit is a single Arc clone.
struct Tracked<T> { value: T, _charge: crate::Reservation }
/// A shared cache value whose live-memory charge survives cache eviction.
pub struct CacheRef<T>(Arc<Tracked<T>>);
impl<T> Clone for CacheRef<T> {
    fn clone(&self) -> Self { Self(self.0.clone()) }
}
impl<T> std::ops::Deref for CacheRef<T> { type Target = T; fn deref(&self) -> &T { &self.0.value } }
impl<T> AsRef<T> for CacheRef<T> { fn as_ref(&self) -> &T { &self.0.value } }
impl<T: std::fmt::Debug> std::fmt::Debug for CacheRef<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { self.0.value.fmt(f) }
}
impl<T> CacheRef<T> {
    pub fn ptr_eq(&self, other: &Self) -> bool { Arc::ptr_eq(&self.0, &other.0) }
}

/// Part of a cached buffer, sharing it.
#[derive(Clone)]
pub struct Piece { buf: CacheRef<Vec<u8>>, at: usize, len: usize }
impl Piece {
    pub fn new(buf: CacheRef<Vec<u8>>, at: usize, len: usize) -> Self {
        assert!(at.checked_add(len).is_some_and(|end| end <= buf.len()), "piece outside its buffer");
        Self { buf, at, len }
    }
    /// The whole buffer this piece is part of, and where the piece starts in it.
    pub fn whole(&self) -> (&CacheRef<Vec<u8>>, usize) { (&self.buf, self.at) }
}
impl From<CacheRef<Vec<u8>>> for Piece {
    fn from(buf: CacheRef<Vec<u8>>) -> Self { let len = buf.len(); Self { buf, at: 0, len } }
}
impl std::ops::Deref for Piece { type Target = [u8]; fn deref(&self) -> &[u8] { &self.buf[self.at..self.at + self.len] } }
impl std::fmt::Debug for Piece {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "Piece({} bytes)", self.len) }
}

type Cached = Arc<dyn Any + Send + Sync>;
type LoadResult = Result<(Cached, bool), String>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub loads: u64,
    pub evictions: u64,
    pub cur_bytes: usize,
    pub max_bytes: usize,
    pub entries: usize,
}

struct Entry {
    key: Arc<str>,
    /// Shared with readers; more than one holder means pinned.
    value: Cached,
    bytes: usize,
    /// For a piece of an object: the object and the piece's offset in it.
    piece: Option<(Arc<str>, u64)>,
    previous: Option<usize>,
    next: Option<usize>,
}

#[derive(Default)]
struct LruState {
    cur_bytes: usize,
    front: Option<usize>,
    back: Option<usize>,
    entries: Vec<Option<Entry>>,
    free: Vec<usize>,
    map: HashMap<Arc<str>, usize>,
    /// By object, its cached pieces: offset to (length, slot). Pieces of an object never overlap.
    pieces: HashMap<Arc<str>, BTreeMap<u64, (u64, usize)>>,
    flights: HashMap<String, Arc<Flight>>,
}

impl LruState {
    fn detach(&mut self, slot: usize) {
        let entry = self.entries[slot].as_ref().unwrap();
        let (previous, next) = (entry.previous, entry.next);
        if let Some(previous) = previous { self.entries[previous].as_mut().unwrap().next = next; }
        else { self.front = next; }
        if let Some(next) = next { self.entries[next].as_mut().unwrap().previous = previous; }
        else { self.back = previous; }
    }

    fn promote(&mut self, slot: usize) {
        if self.front == Some(slot) { return; }
        self.detach(slot);
        self.push_front(slot);
    }

    fn push_front(&mut self, slot: usize) {
        let entry = self.entries[slot].as_mut().unwrap();
        entry.previous = None;
        entry.next = self.front;
        if let Some(front) = self.front { self.entries[front].as_mut().unwrap().previous = Some(slot); }
        else { self.back = Some(slot); }
        self.front = Some(slot);
    }

    fn remove(&mut self, slot: usize) -> Entry {
        self.detach(slot);
        let entry = self.entries[slot].take().unwrap();
        self.map.remove(entry.key.as_ref());
        if let Some((object, off)) = &entry.piece {
            let pieces = self.pieces.get_mut(object).unwrap();
            pieces.remove(off);
            if pieces.is_empty() { self.pieces.remove(object); }
        }
        self.cur_bytes -= entry.bytes;
        self.free.push(slot);
        entry
    }

    /// A value a reader holds stays: evicting it would free nothing, and the reader may ask
    /// for it again. Without room among the rest, `value` is not retained.
    fn insert(&mut self, key: &str, value: Cached, bytes: usize, max_bytes: usize) -> (bool, u64) {
        self.insert_piece(key, value, bytes, max_bytes, None)
    }

    fn insert_piece(&mut self, key: &str, value: Cached, bytes: usize, max_bytes: usize, piece: Option<(&str, u64, u64)>) -> (bool, u64) {
        if bytes == usize::MAX || bytes > max_bytes || self.map.contains_key(key) { return (false, 0); }
        if piece.is_some_and(|(object, off, len)| self.piece_overlaps(object, off, len)) { return (false, 0); }
        let mut evictions = 0;
        let mut unvisited = self.map.len();
        // Evict before adding so accounting cannot overflow at a usize-sized budget.
        while self.cur_bytes > max_bytes - bytes {
            if unvisited == 0 { return (false, evictions); }
            unvisited -= 1;
            let slot = self.back.unwrap();
            if Arc::strong_count(&self.entries[slot].as_ref().unwrap().value) > 1 {
                self.promote(slot);
                continue;
            }
            self.remove(slot);
            evictions += 1;
        }
        let key: Arc<str> = Arc::from(key);
        let slot = self.free.pop().unwrap_or_else(|| {
            self.entries.push(None);
            self.entries.len() - 1
        });
        self.map.insert(key.clone(), slot);
        let piece = piece.map(|(object, off, len)| {
            let object = self.pieces.get_key_value(object).map_or_else(|| Arc::from(object), |(k, _)| k.clone());
            self.pieces.entry(object.clone()).or_default().insert(off, (len, slot));
            (object, off)
        });
        self.entries[slot] = Some(Entry { key, value, bytes, piece, previous: None, next: None });
        self.push_front(slot);
        self.cur_bytes += bytes;
        (true, evictions)
    }

    fn piece_overlaps(&self, object: &str, off: u64, len: u64) -> bool {
        let Some(pieces) = self.pieces.get(object) else { return false };
        let before = pieces.range(..=off).next_back().is_some_and(|(o, (l, _))| o + l > off);
        before || pieces.range(off..off.saturating_add(len)).next().is_some()
    }
}

struct Flight {
    type_id: TypeId,
    state: Mutex<FlightOutcome>,
    cv: Condvar,
}

#[derive(Clone)]
enum FlightOutcome {
    InProgress,
    Done(LoadResult),
}

pub struct ObjectCache {
    max_bytes: usize,
    live: Arc<crate::Budget>,
    /// Shared by every handle `share` made from the same cache.
    inner: Arc<Mutex<LruState>>,
    hits: AtomicU64,
    misses: AtomicU64,
    loads: AtomicU64,
    evictions: AtomicU64,
}

impl std::fmt::Debug for ObjectCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectCache").field("max_bytes", &self.max_bytes).finish_non_exhaustive()
    }
}

impl crate::Reclaim for ObjectCache {
    fn reclaim_one(&self) -> bool {
        let entry = {
            let mut state = self.inner.lock().unwrap();
            // Evicting a pinned entry frees nothing: its readers keep the charge alive.
            let mut cursor = state.back;
            while let Some(slot) = cursor {
                let entry = state.entries[slot].as_ref().unwrap();
                if Arc::strong_count(&entry.value) == 1 { break; }
                cursor = entry.previous;
            }
            let Some(slot) = cursor else { return false };
            state.remove(slot)
        };
        self.evictions.fetch_add(1, Ordering::Relaxed);
        // Typed values may have destructors that call back into a cache.
        drop(entry);
        true
    }
}

// A panicking loader must not strand concurrent waiters or future loads of its key.
struct FlightGuard<'a> {
    cache: &'a ObjectCache,
    key: &'a str,
    flight: Arc<Flight>,
    complete: bool,
}
impl FlightGuard<'_> {
    fn publish(&self, result: LoadResult) {
        let mut cache = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = self.flight.state.lock().unwrap_or_else(|e| e.into_inner());
        *state = FlightOutcome::Done(result);
        cache.flights.remove(self.key);
        self.flight.cv.notify_all();
    }
    fn finish(mut self, result: LoadResult) {
        self.publish(result);
        self.complete = true;
    }
}
impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
        if !self.complete { self.publish(Err("cache loader panicked".into())); }
    }
}

fn downcast<T: Any + Send + Sync>(value: Cached) -> Result<CacheRef<T>, String> {
    value.downcast::<Tracked<T>>().map(CacheRef).map_err(|_| "cache key has a different value type".into())
}

impl ObjectCache {
    /// Standalone cache: `max_bytes` is the only bound.
    pub fn new(max_bytes: usize) -> Arc<Self> {
        Self::with_budget(max_bytes, crate::Budget::new(u64::MAX))
    }
    pub fn with_budget(max_bytes: usize, live: Arc<crate::Budget>) -> Arc<Self> {
        Self::handle(max_bytes, live, Arc::default())
    }

    /// Another handle on the same entries and bound, counting its own hits, misses and loads.
    pub fn share(&self) -> Arc<Self> {
        Self::handle(self.max_bytes, self.live.clone(), self.inner.clone())
    }

    fn handle(max_bytes: usize, live: Arc<crate::Budget>, inner: Arc<Mutex<LruState>>) -> Arc<Self> {
        let cache = Arc::new(Self {
            live: live.clone(),
            max_bytes,
            inner,
            hits: AtomicU64::new(0), misses: AtomicU64::new(0),
            loads: AtomicU64::new(0), evictions: AtomicU64::new(0),
        });
        let reclaimer: Arc<dyn crate::Reclaim> = cache.clone();
        live.register_reclaimer(Arc::downgrade(&reclaimer));
        cache
    }

    /// Looks up byte data and promotes it to most-recently-used on a hit.
    pub fn get(&self, key: &str) -> Option<CacheRef<Vec<u8>>> { self.get_typed(key) }

    /// `get` for a value `load_typed` stored.
    pub fn get_typed<T: Any + Send + Sync>(&self, key: &str) -> Option<CacheRef<T>> {
        let mut state = self.inner.lock().unwrap();
        if let Some(&slot) = state.map.get(key) {
            if let Ok(value) = downcast(state.entries[slot].as_ref().unwrap().value.clone()) {
                state.promote(slot);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some(value);
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Whether `key` is resident, without touching recency or hit counters.
    pub fn contains(&self, key: &str) -> bool { self.inner.lock().unwrap().map.contains_key(key) }

    /// Removes byte data and returns it: for an entry whose only use is a one-time read.
    pub fn take(&self, key: &str) -> Option<CacheRef<Vec<u8>>> {
        let mut state = self.inner.lock().unwrap();
        let slot = *state.map.get(key)?;
        let value = downcast(state.entries[slot].as_ref().unwrap().value.clone()).ok()?;
        state.remove(slot);
        Some(value)
    }

    /// Pieces of `object` cached by `put_piece` that overlap `[off, off + len)`, ascending, as
    /// (offset, bytes). They become most-recently-used.
    pub fn pieces(&self, object: &str, off: u64, len: u64) -> Vec<(u64, CacheRef<Vec<u8>>)> {
        let end = off.saturating_add(len);
        let mut state = self.inner.lock().unwrap();
        let Some(pieces) = state.pieces.get(object) else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return Vec::new();
        };
        let first = pieces.range(..=off).next_back().filter(|(o, (l, _))| *o + *l > off).map(|(&o, _)| o).unwrap_or(off);
        let found: Vec<(u64, usize)> = pieces.range(first..end).map(|(&o, &(_, slot))| (o, slot)).collect();
        let mut out = Vec::with_capacity(found.len());
        for (o, slot) in found {
            if let Ok(value) = downcast(state.entries[slot].as_ref().unwrap().value.clone()) {
                state.promote(slot);
                out.push((o, value));
            }
        }
        let counter = if out.is_empty() { &self.misses } else { &self.hits };
        counter.fetch_add(1, Ordering::Relaxed);
        out
    }

    /// Caches `data`, the bytes of `object` at `off`, as a piece `pieces` finds. It is not
    /// retained where it would overlap a piece already cached.
    pub fn put_piece(&self, object: &str, off: u64, data: Vec<u8>) -> Result<CacheRef<Vec<u8>>, String> {
        let (len, bytes) = (data.len() as u64, data.capacity());
        let value: Cached = Arc::new(Tracked { value: data, _charge: self.reserve_live(bytes as u64)? });
        let key = format!("{object}@{off}:{len}");
        let (_, evictions) = self.inner.lock().unwrap().insert_piece(&key, value.clone(), bytes, self.max_bytes, Some((object, off, len)));
        self.evictions.fetch_add(evictions, Ordering::Relaxed);
        downcast(value)
    }

    /// `data` charged to the live budget for as long as it is held, and never retained.
    pub fn hold(&self, data: Vec<u8>) -> Result<CacheRef<Vec<u8>>, String> {
        let charge = self.reserve_live(data.capacity() as u64)?;
        Ok(CacheRef(Arc::new(Tracked { value: data, _charge: charge })))
    }

    /// Admits a short-lived buffer against the live budget for as long as the reservation is held.
    pub fn reserve_transient(&self, bytes: u64) -> Result<crate::Reservation, String> { self.reserve_live(bytes) }

    /// Inserts byte data; existing keys are immutable and oversized values are not retained.
    pub fn put(&self, key: &str, value: Arc<Vec<u8>>) -> bool {
        let bytes = value.capacity();
        let Ok(charge) = self.reserve_live(bytes as u64) else { return false };
        let value = Arc::try_unwrap(value).unwrap_or_else(|shared| (*shared).clone());
        let value: Cached = Arc::new(Tracked { value, _charge: charge });
        let (retained, evictions) = self.inner.lock().unwrap().insert(key, value, bytes, self.max_bytes);
        self.evictions.fetch_add(evictions, Ordering::Relaxed);
        retained
    }

    /// Retains speculative data only when both budgets already have room. A read can always
    /// discard these bytes and fetch them again, so admission must never evict another entry.
    pub fn put_if_spare(&self, key: &str, data: Vec<u8>) -> bool {
        let bytes = data.capacity();
        let mut state = self.inner.lock().unwrap();
        if bytes > self.max_bytes.saturating_sub(state.cur_bytes) || state.map.contains_key(key) {
            return false;
        }
        let Ok(charge) = self.live.reserve(bytes as u64) else { return false };
        let value: Cached = Arc::new(Tracked { value: data, _charge: charge });
        state.insert(key, value, bytes, self.max_bytes).0
    }

    /// Loads immutable byte data once across concurrent misses of the same key.
    pub fn load<F>(&self, key: &str, loader: F) -> Result<(CacheRef<Vec<u8>>, bool), String>
    where F: FnOnce() -> Result<Vec<u8>, String>, {
        self.load_sized(key, 0, loader)
    }
    /// Reserves known object bytes before fetching.
    pub fn load_sized<F>(&self, key: &str, bytes: u64, loader: F) -> Result<(CacheRef<Vec<u8>>, bool), String>
    where F: FnOnce() -> Result<Vec<u8>, String>, {
        self.load_typed_reserved(key, bytes, || {
            let value = loader()?;
            let bytes = value.capacity();
            Ok((value, bytes))
        })
    }

    fn reserve_live(&self, bytes: u64) -> Result<crate::Reservation, String> {
        if bytes > self.live.limit() { return Err("resource exhausted: value exceeds live cache memory budget".into()); }
        self.live.reserve_reclaiming(bytes).map_err(|_| "resource exhausted: live cache memory budget".into())
    }

    pub fn live_bytes(&self) -> u64 { self.live.used() }

    /// Loads a typed immutable value under the shared byte budget. The loader returns
    /// the value and its retained memory charge, including owned nested allocations.
    /// A charge of `usize::MAX` explicitly bypasses retention.
    /// Keys must identify both the immutable source and the decoded value type.
    pub fn load_typed<T, F>(&self, key: &str, loader: F) -> Result<(CacheRef<T>, bool), String>
    where T: Any + Send + Sync, F: FnOnce() -> Result<(T, usize), String>, {
        self.load_typed_reserved(key, 0, loader)
    }
    pub fn load_typed_reserved<T, F>(&self, key: &str, expected: u64, loader: F) -> Result<(CacheRef<T>, bool), String>
    where T: Any + Send + Sync, F: FnOnce() -> Result<(T, usize), String>, {
        self.load_typed_accounted(key, expected, |_| loader())
    }

    pub fn reserve_construction(&self, charge: &mut crate::Reservation, bytes: usize) -> Result<(), String> {
        charge.absorb(self.reserve_live(bytes as u64)?);
        Ok(())
    }

    /// The loader reserves construction allocations before making them. Its reservation
    /// transfers to the returned value, avoiding an uncharged gap or double admission.
    pub fn load_typed_accounted<T, F>(&self, key: &str, expected: u64, loader: F) -> Result<(CacheRef<T>, bool), String>
    where T: Any + Send + Sync, F: FnOnce(&mut crate::Reservation) -> Result<(T, usize), String>, {
        let (flight, is_leader) = {
            let mut state = self.inner.lock().unwrap();
            if let Some(&slot) = state.map.get(key) {
                let value = downcast(state.entries[slot].as_ref().unwrap().value.clone())?;
                state.promote(slot);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok((value, true));
            }
            self.misses.fetch_add(1, Ordering::Relaxed);
            if let Some(flight) = state.flights.get(key).cloned() {
                if flight.type_id != TypeId::of::<T>() { return Err("cache key has a different value type".into()); }
                (flight, false)
            } else {
                let flight = Arc::new(Flight { type_id: TypeId::of::<T>(), state: Mutex::new(FlightOutcome::InProgress), cv: Condvar::new() });
                state.flights.insert(key.to_string(), flight.clone());
                (flight, true)
            }
        };
        if !is_leader {
            let mut state = flight.state.lock().unwrap();
            while let FlightOutcome::InProgress = *state { state = flight.cv.wait(state).unwrap(); }
            if let FlightOutcome::Done(result) = &*state {
                let (value, retained) = result.clone()?;
                return Ok((downcast(value)?, retained));
            }
            unreachable!()
        }
        let guard = FlightGuard { cache: self, key, flight, complete: false };
        self.loads.fetch_add(1, Ordering::Relaxed);
        let result: LoadResult = (|| {
            let mut charge = self.reserve_live(expected)?;
            let (value, bytes) = loader(&mut charge)?;
            let charge_bytes = if bytes == usize::MAX { std::mem::size_of::<T>() } else { bytes };
            if charge_bytes as u64 > charge.bytes() {
                charge.absorb(self.reserve_live(charge_bytes as u64 - charge.bytes())?);
            } else { charge.shrink_to(charge_bytes as u64); }
            let value: Cached = Arc::new(Tracked { value, _charge: charge });
            let mut state = self.inner.lock().unwrap();
            if let Some(&slot) = state.map.get(key) {
                if !state.entries[slot].as_ref().unwrap().value.is::<Tracked<T>>() {
                    return Err("cache key has a different value type".into());
                }
            }
            let (retained, evictions) = state.insert(key, value.clone(), bytes, self.max_bytes);
            self.evictions.fetch_add(evictions, Ordering::Relaxed);
            Ok((value, retained))
        })();
        guard.finish(result.clone());
        let (value, retained) = result?;
        Ok((downcast(value)?, retained))
    }

    /// Reads and caches a byte range `[off, off + len)` for an immutable object key.
    pub fn get_range<F>(&self, key: &str, off: u64, len: u64, fetch_range: F) -> Result<CacheRef<Vec<u8>>, String>
    where F: FnOnce(u64, u64) -> Result<Vec<u8>, String>, {
        let range_key = format!("{}@{}:{}", key, off, len);
        let (arc, _) = self.load_sized(&range_key, len, || {
            let bytes = fetch_range(off, len)?;
            if bytes.len() as u64 != len { return Err("object range length mismatch".into()); }
            Ok(bytes)
        })?;
        Ok(arc)
    }

    pub fn stats(&self) -> CacheStats {
        let state = self.inner.lock().unwrap();
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed), misses: self.misses.load(Ordering::Relaxed),
            loads: self.loads.load(Ordering::Relaxed), evictions: self.evictions.load(Ordering::Relaxed),
            cur_bytes: state.cur_bytes, max_bytes: self.max_bytes, entries: state.map.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::thread;

    #[test]
    fn aggregate_pressure_reclaims_cache_for_other_work() {
        let root = crate::Budget::new(16);
        let cache = ObjectCache::with_budget(16, crate::Budget::child(root.clone(), 16));
        drop(cache.load_sized("idle", 16, || Ok(vec![7; 16])).unwrap());
        let work = crate::Budget::child(root.clone(), 8);
        let charge = work.reserve_reclaiming(8).unwrap();
        assert!(cache.get("idle").is_none());
        assert_eq!(root.used(), 8);
        drop(charge);
        assert_eq!(root.used(), 0);
    }

    #[test]
    fn concurrent_reclamation_preserves_shared_ceiling_and_budget_isolation() {
        let budget = crate::Budget::new(128);
        let caches: Vec<_> = (0..4).map(|_| ObjectCache::with_budget(128, budget.clone())).collect();
        let independent = ObjectCache::with_budget(128, crate::Budget::new(128));
        drop(independent.load_sized("keep", 128, || Ok(vec![0; 128])).unwrap());
        std::thread::scope(|scope| {
            for cache in &caches {
                scope.spawn(move || {
                    for i in 0..100 {
                        if let Ok((value, _)) = cache.load_sized(&i.to_string(), 32, || Ok(vec![7; 32])) {
                            assert_eq!(&**value, &[7; 32]);
                        }
                    }
                });
            }
        });
        assert!(budget.peak_used() <= 128);
        assert!(independent.get("keep").is_some());
        drop(caches);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn shared_live_budget_reclaims_other_signal_cache() {
        let budget = crate::Budget::new(16);
        let first = ObjectCache::with_budget(16, budget.clone());
        let second = ObjectCache::with_budget(16, budget.clone());
        let (pinned, _) = first.load_sized("first", 16, || Ok(vec![1; 16])).unwrap();
        assert!(second.load_sized("second", 16, || panic!("must reject before loading")).is_err());
        assert_eq!(budget.used(), 16);
        drop(pinned);
        drop(first.load_sized("first", 16, || Ok(vec![1; 16])).unwrap());
        let (value, _) = second.load_sized("second", 16, || Ok(vec![2; 16])).unwrap();
        assert_eq!(&**value, &[2; 16]);
        assert!(first.get("first").is_none());
        assert_eq!(budget.used(), 16);
        drop(value);
        drop(first);
        drop(second);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn reclamation_skips_pinned_entries_and_evicts_older_free_ones() {
        let budget = crate::Budget::new(8);
        let cache = ObjectCache::with_budget(64, budget.clone());
        drop(cache.get_range("free", 0, 4, |_, _| Ok(vec![1; 4])).unwrap());
        let pinned = cache.get_range("pinned", 0, 4, |_, _| Ok(vec![2; 4])).unwrap();
        // "free" is the LRU tail's predecessor; "pinned" sits at the tail but cannot free bytes.
        cache.get("pinned@0:4");
        cache.get("free@0:4");
        let c = cache.get_range("c", 0, 4, |_, _| Ok(vec![3; 4])).unwrap();
        assert!(cache.get("free@0:4").is_none());
        assert!(cache.get("pinned@0:4").is_some());
        assert_eq!(budget.used(), 8);
        drop((pinned, c));
        assert_eq!(budget.used(), 8);
        drop(cache);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn held_values_stay_and_crowd_out_new_ones() {
        let budget = crate::Budget::new(8);
        let cache = ObjectCache::with_budget(4, budget.clone());
        let a = cache.get_range("a", 0, 4, |_, _| Ok(vec![1; 4])).unwrap();
        let b = cache.get_range("b", 0, 4, |_, _| Ok(vec![2; 4])).unwrap();
        assert!(cache.contains("a@0:4") && !cache.contains("b@0:4"));
        assert_eq!(budget.used(), 8);
        assert!(cache.get_range("c", 0, 1, |_, _| panic!("fetch before admission")).is_err());
        drop(b);
        assert_eq!(budget.used(), 4);
        drop(a);
        let c = cache.get_range("c", 0, 1, |_, _| Ok(vec![3])).unwrap();
        assert!(!cache.contains("a@0:4") && cache.contains("c@0:1"));
        assert_eq!(budget.used(), 1);
        drop(c);
        drop(cache);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn shared_handles_bound_their_entries_together_and_count_apart() {
        let one = ObjectCache::new(8);
        let two = one.share();
        drop(one.get_range("a", 0, 4, |_, _| Ok(vec![1; 4])).unwrap());
        drop(two.get_range("b", 0, 8, |_, _| Ok(vec![2; 8])).unwrap());
        assert!(one.get("a@0:4").is_none() && one.get("b@0:8").is_some());
        assert_eq!((one.stats().loads, two.stats().loads, two.stats().cur_bytes), (1, 1, 8));
    }

    #[test]
    fn pieces_are_found_by_overlap_and_never_overlap_each_other() {
        let cache = ObjectCache::new(100);
        cache.put_piece("o", 10, vec![1; 10]).unwrap();
        cache.put_piece("o", 30, vec![2; 10]).unwrap();
        cache.put_piece("o", 35, vec![3; 10]).unwrap();
        cache.put_piece("p", 0, vec![4; 10]).unwrap();
        let at = |off, len| cache.pieces("o", off, len).into_iter().map(|(o, b)| (o, b.len())).collect::<Vec<_>>();
        assert_eq!(at(15, 20), [(10, 10), (30, 10)]);
        assert_eq!(at(20, 10), []);
        assert_eq!(at(0, 11), [(10, 10)]);
        assert_eq!(cache.stats().cur_bytes, 30);
        assert!(cache.put_piece("o", 40, vec![5; 60]).is_ok());
        assert_eq!(at(0, 100).len(), 3, "an overlapping piece is not retained");
        cache.put_piece("o", 100, vec![5; 100]).unwrap();
        assert!(at(0, 100).is_empty(), "evicted pieces leave the index");
        assert_eq!(cache.stats().entries, 1);
    }

    #[test]
    fn test_lru_eviction_and_recency() {
        let cache = ObjectCache::new(100);
        assert!(cache.put("a", Arc::new(vec![1u8; 40])));
        assert!(cache.put("b", Arc::new(vec![2u8; 40])));
        // Touch "a" so "b" becomes least-recently-used
        assert!(cache.get("a").is_some());
        // Insert "c" (40 bytes) -> total 120 > 100 -> "b" must be evicted
        assert!(cache.put("c", Arc::new(vec![3u8; 40])));
        assert!(cache.get("a").is_some());
        assert!(cache.get("b").is_none());
        assert!(cache.get("c").is_some());

        let st = cache.stats();
        assert_eq!(st.evictions, 1);
        assert_eq!(st.cur_bytes, 80);
    }

    #[test]
    fn test_single_flight_concurrent_loads() {
        let cache = ObjectCache::new(1024);
        let barrier = Arc::new(Barrier::new(8));
        let counter = Arc::new(AtomicU64::new(0));

        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = cache.clone();
            let b = barrier.clone();
            let cnt = counter.clone();
            handles.push(thread::spawn(move || {
                b.wait();
                c.load("shared-obj", || {
                    cnt.fetch_add(1, Ordering::SeqCst);
                    Ok(vec![42u8; 64])
                })
                .unwrap()
            }));
        }

        for h in handles {
            let (val, cached) = h.join().unwrap();
            assert!(cached);
            assert_eq!(val.len(), 64);
            assert_eq!(val[0], 42);
        }
        assert_eq!(counter.load(Ordering::SeqCst), 1);
        assert_eq!(cache.stats().loads, 1);
    }
}

#[cfg(test)]
mod typed_tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread;

    #[test]
    fn decoded_values_and_bytes_share_one_budget() {
        let cache = ObjectCache::new(100);
        assert!(cache.put("bytes", Arc::new(vec![0; 80])));
        let (index, retained) = cache.load_typed("index", || Ok((vec![String::from("label")], 40))).unwrap();
        assert!(retained);
        assert_eq!(cache.stats().cur_bytes, 40);
        assert!(cache.get("bytes").is_none());
        let (again, retained) = cache.load_typed::<Vec<String>, _>("index", || panic!("cached loader ran")).unwrap();
        assert!(retained && index.ptr_eq(&again));
        assert_eq!(cache.stats().loads, 1);
        assert!(cache.load_typed::<u64, _>("index", || Ok((1, 8))).is_err());
        assert!(cache.get("index").is_none());
        let (large, retained) = cache.load_typed("large", || Ok((vec![1u64; 20], 160))).unwrap();
        assert!(!retained);
        assert_eq!(large.len(), 20);
        assert_eq!(cache.stats().cur_bytes, 40);
        // A value a caller holds keeps its place.
        assert!(!cache.put("replacement", Arc::new(vec![0; 80])));
        drop((index, again));
        assert!(cache.put("replacement", Arc::new(vec![0; 80])));
        assert_eq!(cache.stats().evictions, 2);
    }

    #[test]
    fn reused_slots_keep_recency_and_accounting_consistent() {
        let cache = ObjectCache::new(17);
        let mut order: Vec<(String, usize)> = Vec::new();
        let mut seed = 17u64;
        for _ in 0..2000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let key = format!("k{}", seed % 19);
            if seed & 32 == 0 {
                let actual = cache.get(&key).is_some();
                let position = order.iter().position(|(k, _)| k == &key);
                assert_eq!(actual, position.is_some());
                if let Some(pos) = position { let item = order.remove(pos); order.insert(0, item); }
            } else {
                let size = 1 + (seed >> 8) as usize % 11;
                let expected = !order.iter().any(|(k, _)| k == &key);
                assert_eq!(cache.put(&key, Arc::new(vec![0; size])), expected);
                if expected {
                    while order.iter().map(|(_, n)| n).sum::<usize>() + size > 17 { order.pop(); }
                    order.insert(0, (key, size));
                }
            }
            let state = cache.inner.lock().unwrap();
            assert_eq!(state.cur_bytes, order.iter().map(|(_, n)| n).sum::<usize>());
            assert_eq!(state.map.len(), order.len());
            let mut cursor = state.front;
            let mut previous = None;
            for (key, size) in &order {
                let slot = cursor.expect("missing LRU entry");
                let entry = state.entries[slot].as_ref().unwrap();
                assert_eq!(entry.key.as_ref(), key);
                assert_eq!(entry.bytes, *size);
                assert_eq!(entry.previous, previous);
                previous = Some(slot);
                cursor = entry.next;
            }
            assert_eq!(cursor, None);
            assert_eq!(state.back, previous);
            assert_eq!(state.entries.len(), state.map.len() + state.free.len());
        }
    }

    #[test]
    fn inflight_type_conflicts_fail_and_loader_errors_are_retryable() {
        let cache = ObjectCache::new(100);
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let worker_cache = cache.clone();
        let worker = thread::spawn(move || worker_cache.load_typed::<u64, _>("key", || {
            started_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            Err("injected failure".into())
        }));
        started_rx.recv().unwrap();
        assert!(cache.load("key", || Ok(vec![1])).unwrap_err().contains("different value type"));
        release_tx.send(()).unwrap();
        assert!(worker.join().unwrap().is_err());
        assert_eq!(*cache.load_typed("key", || Ok((42u64, 8))).unwrap().0, 42);
        assert_eq!(cache.stats().loads, 2);
    }

    #[test]
    fn short_range_responses_are_not_cached() {
        let cache = ObjectCache::new(100);
        assert!(cache.get_range("object", 0, 3, |_, _| Ok(vec![1, 2])).is_err());
        assert_eq!(cache.stats().cur_bytes, 0);
        assert_eq!(*cache.get_range("object", 0, 3, |_, _| Ok(vec![1, 2, 3])).unwrap(), vec![1, 2, 3]);
        assert_eq!(cache.stats().loads, 2);
    }

    #[test]
    fn a_panicking_loader_releases_its_flight() {
        let cache = ObjectCache::new(100);
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cache.load("panic", || panic!("injected panic")).unwrap();
        }));
        assert!(failed.is_err());
        assert!(cache.inner.lock().unwrap().flights.is_empty());
        assert_eq!(*cache.load("panic", || Ok(vec![7])).unwrap().0, vec![7]);
    }
}
