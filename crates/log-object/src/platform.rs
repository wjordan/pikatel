use std::path::{Path};
use std::fs;

// ---- FFI: libc ----------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(super) struct Timeval {
    pub(super) tv_sec: i64,
    pub(super) tv_usec: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(super) struct Rusage {
    pub(super) ru_utime: Timeval,
    pub(super) ru_stime: Timeval,
    pub(super) ru_maxrss: i64,
    pub(super) ru_ixrss: i64,
    pub(super) ru_idrss: i64,
    pub(super) ru_isrss: i64,
    pub(super) ru_minflt: i64,
    pub(super) ru_majflt: i64,
    pub(super) ru_nswap: i64,
    pub(super) ru_inblock: i64,
    pub(super) ru_oublock: i64,
    pub(super) ru_msgsnd: i64,
    pub(super) ru_msgrcv: i64,
    pub(super) ru_nsignals: i64,
    pub(super) ru_nvcsw: i64,
    pub(super) ru_nivcsw: i64,
}

unsafe extern "C" {
    pub(super) fn memmem(
        haystack: *const u8,
        haystacklen: usize,
        needle: *const u8,
        needlelen: usize,
    ) -> *const u8;
    pub(super) fn getrusage(who: i32, usage: *mut Rusage) -> i32;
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

    pub(super) fn from_file(f: &fs::File) -> Result<Self, String> {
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

pub(super) fn get_rusage() -> (f64, f64, f64) {
    let mut ru = Rusage::default();
    unsafe {
        getrusage(0, &mut ru);
    }
    let user_s = (ru.ru_utime.tv_sec as f64) + (ru.ru_utime.tv_usec as f64) * 1e-6;
    let sys_s = (ru.ru_stime.tv_sec as f64) + (ru.ru_stime.tv_usec as f64) * 1e-6;
    let max_rss_mib = (ru.ru_maxrss as f64) / 1024.0;
    (user_s, sys_s, max_rss_mib)
}

pub fn cpu_seconds() -> f64 {
    let (u, s, _) = get_rusage();
    u + s
}

pub fn cpu_time_sec() -> f64 {
    cpu_seconds()
}

pub fn peak_rss_bytes() -> u64 {
    let mut ru = Rusage::default();
    unsafe {
        getrusage(0, &mut ru);
    }
    (ru.ru_maxrss as u64) * 1024
}
