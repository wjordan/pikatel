use std::path::{Path};
use std::fs;

// ---- FFI: libc ----------------------------------------------------

unsafe extern "C" {
    pub(super) fn memmem(
        haystack: *const u8,
        haystacklen: usize,
        needle: *const u8,
        needlelen: usize,
    ) -> *const u8;
    pub fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    pub fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    pub fn munmap(addr: *mut u8, len: usize) -> i32;
}

pub struct MmapBytes {
    pub(super) ptr: *mut u8,
    pub(super) len: usize,
}

unsafe impl Send for MmapBytes {}
unsafe impl Sync for MmapBytes {}

impl MmapBytes {
    pub fn open(path: &Path) -> Result<Self, String> {
        let f = fs::File::open(path).map_err(|e| e.to_string())?;
        Self::from_file(&f)
    }

    pub fn from_file(f: &fs::File) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        let len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
            });
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, f.as_raw_fd(), 0) };
        if (ptr as isize) == -1 {
            return Err("mmap failed".into());
        }
        Ok(Self { ptr, len })
    }
}

impl std::ops::Deref for MmapBytes {
    type Target = [u8];
    #[inline(always)]
    fn deref(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl Drop for MmapBytes {
    fn drop(&mut self) {
        if self.len > 0 && !self.ptr.is_null() {
            unsafe {
                munmap(self.ptr, self.len);
            }
        }
    }
}

#[derive(Default)]
pub struct BlockDecoder;
impl BlockDecoder {
    pub fn new() -> Self { Self }
    pub fn decompress_exact(&mut self, src: &[u8], size: usize) -> Result<Vec<u8>, String> {
        zform::bytes::decode_exact(src, size).map_err(|e| e.to_string())
    }
    pub(super) fn decompress_frame(&mut self, src: &[u8], limit: usize) -> Result<Vec<u8>, String> {
        zform::bytes::decode(src, limit).map_err(|e| e.to_string())
    }
}
