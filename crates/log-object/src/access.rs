//! Read-ahead for memory-mapped line data.
use super::platform::madvise;

const MADV_WILLNEED: i32 = 3;
const WILLNEED_CHUNK: usize = 128 << 10;

pub(super) fn prefetch(data: &[u8]) {
    let len = data.len();
    if len == 0 {
        return;
    }
    let base = data.as_ptr() as usize;
    let start = base & !4095;
    let end = base + len;
    // The kernel silently truncates one WILLNEED to the device readahead limit.
    for chunk in (start..end).step_by(WILLNEED_CHUNK) {
        unsafe { madvise(chunk as *mut u8, WILLNEED_CHUNK.min(end - chunk), MADV_WILLNEED) };
    }
}
