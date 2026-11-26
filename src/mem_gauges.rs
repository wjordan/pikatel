//! Process-wide gauges for the jemalloc stats line, so each sample says what the heap holds.
//! Detached bytes are as counted at detach; persist frees them before the gauge drops.
//! Relaxed and summed over every logs store (traces included); never read for decisions.
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

pub static LIVE_HEAD_BYTES: AtomicI64 = AtomicI64::new(0);
pub static DETACHED_HEADS: AtomicI64 = AtomicI64::new(0);
pub static DETACHED_BYTES: AtomicI64 = AtomicI64::new(0);
pub static ENCODING: AtomicI64 = AtomicI64::new(0);
pub static MAINTAINING: AtomicI64 = AtomicI64::new(0);

pub fn add(g: &AtomicI64, n: i64) { g.fetch_add(n, Relaxed); }

/// Holds `g` incremented for its lifetime.
pub struct Active(&'static AtomicI64);
impl Active {
    pub fn new(g: &'static AtomicI64) -> Self { add(g, 1); Self(g) }
}
impl Drop for Active {
    fn drop(&mut self) { add(self.0, -1); }
}

pub fn line() -> String {
    let g = |a: &AtomicI64| a.load(Relaxed);
    format!("head={} detached={}/{} encoding={} maintain={}", g(&LIVE_HEAD_BYTES), g(&DETACHED_HEADS),
        g(&DETACHED_BYTES), g(&ENCODING), g(&MAINTAINING))
}
