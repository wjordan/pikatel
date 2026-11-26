//! jemalloc counters for RSS attribution: live bytes (`allocated`) vs allocator retention.
use tikv_jemalloc_sys::mallctl;

fn read_u64(name: &str) -> u64 {
    let name = format!("{name}\0");
    let mut v: usize = 0;
    let mut len = std::mem::size_of::<usize>();
    let rc = unsafe { mallctl(name.as_ptr().cast(), (&raw mut v).cast(), &mut len, std::ptr::null_mut(), 0) };
    if rc == 0 { v as u64 } else { 0 }
}

/// `[allocated, active, resident, mapped, retained]` in bytes, after refreshing the stats epoch.
pub fn snapshot() -> [u64; 5] {
    let mut e: u64 = 1;
    unsafe { mallctl(c"epoch".as_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), (&raw mut e).cast(), 8) };
    ["stats.allocated", "stats.active", "stats.resident", "stats.mapped", "stats.retained"].map(read_u64)
}

/// Prints one `jemalloc ...` line to stderr per second when `PIKATEL_JEMALLOC_STATS=1`, or
/// every N ms with `=N` (N > 1); `hwm` is the process peak RSS so far.
pub fn spawn_reporter_from_env() {
    let Ok(v) = std::env::var("PIKATEL_JEMALLOC_STATS") else { return };
    let ms = match v.parse::<u64>() { Ok(1) => 1000, Ok(n) if n > 1 => n, _ => return };
    let start = std::time::Instant::now();
    std::thread::spawn(move || loop {
        let [a, ac, r, m, re] = snapshot();
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let kb = |key: &str| status.lines().find_map(|l| l.strip_prefix(key)?.trim().strip_suffix(" kB")?.parse::<u64>().ok())
            .unwrap_or(0) * 1024;
        eprintln!("jemalloc t={:.1} allocated={a} active={ac} resident={r} mapped={m} retained={re} rss={} hwm={} {}",
            start.elapsed().as_secs_f64(), kb("VmRSS:"), kb("VmHWM:"), crate::mem_gauges::line());
        std::thread::sleep(std::time::Duration::from_millis(ms));
    });
}
