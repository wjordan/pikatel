//! Read-ahead and decoding concurrency controls.
use super::platform::{madvise};
use super::platform::BlockDecoder;
use super::format::ColRange;
use super::object::{TslogObject};
use std::sync::atomic::{AtomicUsize};

pub const MADV_NORMAL: i32 = 0;
pub const MADV_RANDOM: i32 = 1;
pub const MADV_WILLNEED: i32 = 3;
pub(super) const WILLNEED_CHUNK: usize = 128 << 10;

pub fn advise_range(data: &[u8], off: usize, len: usize, advice: i32) {
    if len == 0 {
        return;
    }
    let base = data.as_ptr() as usize;
    let start = (base + off) & !4095;
    let end = base + off + len;
    // The kernel silently truncates one WILLNEED to the device readahead limit.
    let step = if advice == MADV_WILLNEED { WILLNEED_CHUNK } else { end - start };
    for chunk in (start..end).step_by(step) {
        unsafe { madvise(chunk as *mut u8, step.min(end - chunk), advice) };
    }
}

// Turns off read-around, so a cold query reads only what it prefetches and touches. Logical
// offsets of region-mapped objects aren't prefetched, so those keep read-around.
pub fn open_exact<'a>(data: &'a [u8], zdec: &mut BlockDecoder) -> Result<TslogObject<'a>, String> {
    advise_range(data, 0, data.len(), MADV_RANDOM);
    let obj = TslogObject::open(data, zdec)?;
    if obj.region_map.is_some() {
        advise_range(data, 0, data.len(), MADV_NORMAL);
    }
    Ok(obj)
}

// Read the stored column's contiguous bytes under open_exact.
pub fn prefetch_msg_start(data: &[u8], cr: &ColRange) {
    advise_range(data, cr.off, cr.len, MADV_WILLNEED);
}

// 16 threads doubled CPU over 8 with no wall gain on the GH Archive day.
pub static QUERY_THREADS: AtomicUsize = AtomicUsize::new(8);
