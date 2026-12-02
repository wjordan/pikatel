//! One immutable budget tree per runtime. Configuring a category changes its
//! numeric ceiling; callers cannot replace a category with an unrelated pool.
use super::{Budget, ScratchPool};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceLimits {
    pub memory_bytes: u64,
    pub temporary_disk_bytes: u64,
    pub scratch_memory_bytes: u64,
    pub scratch_disk_bytes: u64,
    pub compaction_memory_bytes: u64,
    pub cache_live_memory_bytes: u64,
    pub request_memory_bytes: u64,
}
impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            memory_bytes: 512 << 20,
            temporary_disk_bytes: 4 << 30,
            scratch_memory_bytes: 32 << 20,
            scratch_disk_bytes: 4 << 30,
            compaction_memory_bytes: 256 << 20,
            cache_live_memory_bytes: 256 << 20,
            request_memory_bytes: 128 << 20,
        }
    }
}

/// Parses a nonnegative byte count with optional binary (KiB, MiB, GiB, TiB, K, M, G, T)
/// or decimal (B, KB, MB, GB, TB) suffix. Case-insensitive.
pub fn parse_byte_size(s: &str) -> Result<u64, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("expected a byte size (e.g. 64MiB, 4GiB, or 1048576)".into());
    }
    let split = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let (num_str, unit) = s.split_at(split);
    if num_str.is_empty() {
        return Err(format!("invalid byte size '{s}' (e.g. 64MiB, 4GiB, or 1048576)"));
    }
    let n: u64 = num_str.parse().map_err(|_| format!("invalid byte size '{s}'"))?;
    let mult: u64 = match unit.to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "k" | "ki" | "kib" => 1 << 10,
        "m" | "mi" | "mib" => 1 << 20,
        "g" | "gi" | "gib" => 1 << 30,
        "t" | "ti" | "tib" => 1 << 40,
        "kb" => 1_000,
        "mb" => 1_000_000,
        "gb" => 1_000_000_000,
        "tb" => 1_000_000_000_000,
        _ => {
            return Err(format!(
                "unknown size unit '{unit}' in '{s}' (use B, KiB, MiB, GiB, TiB, KB, MB, GB, or TB)"
            ));
        }
    };
    n.checked_mul(mult).ok_or_else(|| format!("byte size '{s}' overflows u64"))
}

impl ResourceLimits {
    /// Limits from the `--*-bytes` flags `serve` documents; `flag` looks one up by its `--name=`
    /// prefix. Offline commands take the same flags, so a compaction runs under the budgets a
    /// server's maintenance would.
    pub fn from_flags(flag: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let mut limits = Self::default();
        for (name, field) in [
            ("--memory-bytes=", &mut limits.memory_bytes),
            ("--temporary-disk-bytes=", &mut limits.temporary_disk_bytes),
            ("--scratch-memory-bytes=", &mut limits.scratch_memory_bytes),
            ("--scratch-disk-bytes=", &mut limits.scratch_disk_bytes),
            ("--compaction-memory-bytes=", &mut limits.compaction_memory_bytes),
            ("--cache-live-memory-bytes=", &mut limits.cache_live_memory_bytes),
            ("--request-memory-bytes=", &mut limits.request_memory_bytes),
        ] {
            if let Some(v) = flag(name) {
                *field = parse_byte_size(&v)
                    .map_err(|e| format!("{}: {e}", name.trim_end_matches('=')))?;
            }
        }
        Ok(limits)
    }
}

#[derive(Debug)]
pub struct RuntimeResources {
    limits: ResourceLimits,
    memory: Arc<Budget>,
    temporary_disk: Arc<Budget>,
    scratch: ScratchPool,
    compaction: Arc<Budget>,
    cache: Arc<Budget>,
    requests: Arc<Budget>,
}
impl RuntimeResources {
    pub fn new(limits: ResourceLimits) -> Arc<Self> {
        let memory = Budget::new(limits.memory_bytes);
        let temporary_disk = Budget::new(limits.temporary_disk_bytes);
        Arc::new(Self {
            limits,
            scratch: ScratchPool {
                memory: Budget::child(memory.clone(), limits.scratch_memory_bytes),
                disk: Budget::child(temporary_disk.clone(), limits.scratch_disk_bytes),
            },
            compaction: Budget::child(memory.clone(), limits.compaction_memory_bytes),
            cache: Budget::child(memory.clone(), limits.cache_live_memory_bytes),
            requests: Budget::child(memory.clone(), limits.request_memory_bytes),
            memory, temporary_disk,
        })
    }
    pub fn limits(&self) -> ResourceLimits { self.limits }
    pub fn memory(&self) -> &Arc<Budget> { &self.memory }
    pub fn temporary_disk(&self) -> &Arc<Budget> { &self.temporary_disk }
    pub fn scratch(&self) -> &ScratchPool { &self.scratch }
    pub fn compaction(&self) -> &Arc<Budget> { &self.compaction }
    pub fn cache(&self) -> &Arc<Budget> { &self.cache }
    pub fn requests(&self) -> &Arc<Budget> { &self.requests }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn limits_parse_from_flags() {
        let args = ["--scratch-disk-bytes=7", "--memory-bytes=9MiB"];
        let flag = |name: &str| args.iter().find_map(|a| a.strip_prefix(name)).map(String::from);
        let limits = ResourceLimits::from_flags(flag).unwrap();
        assert_eq!((limits.scratch_disk_bytes, limits.memory_bytes), (7, 9 << 20));
        assert_eq!(limits.temporary_disk_bytes, ResourceLimits::default().temporary_disk_bytes);
        assert!(ResourceLimits::from_flags(|name| (name == "--memory-bytes=").then(|| "-1".into())).is_err());
    }

    #[test]
    fn byte_size_parses_raw_and_suffixed_values() {
        assert_eq!(parse_byte_size("0").unwrap(), 0);
        assert_eq!(parse_byte_size("1024").unwrap(), 1024);
        assert_eq!(parse_byte_size("512KiB").unwrap(), 512 << 10);
        assert_eq!(parse_byte_size("64m").unwrap(), 64 << 20);
        assert_eq!(parse_byte_size("4GiB").unwrap(), 4 << 30);
        assert_eq!(parse_byte_size("2TiB").unwrap(), 2u64 << 40);
        assert_eq!(parse_byte_size("10MB").unwrap(), 10_000_000);
        assert_eq!(parse_byte_size("5GB").unwrap(), 5_000_000_000);
        for bad in ["", "-1", "+1", "MiB", "1.5GiB", "10XB", "999999999TiB"] {
            assert!(parse_byte_size(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn every_memory_category_charges_the_same_root() {
        let runtime = RuntimeResources::new(ResourceLimits { memory_bytes: 80, ..Default::default() });
        let clone = runtime.clone();
        let categories = [runtime.scratch().memory.clone(), runtime.compaction().clone(),
            runtime.cache().clone(), runtime.requests().clone()];
        let charges: Vec<_> = categories.iter().map(|budget| budget.reserve(20).unwrap()).collect();
        assert_eq!(clone.memory().used(), 80);
        for budget in &categories { assert!(budget.reserve(1).is_err()); }
        assert_eq!(clone.memory().used(), 80);
        drop(charges);
        assert_eq!(clone.memory().used(), 0);
    }

    #[test]
    fn category_limits_and_temporary_disk_limit_both_apply() {
        let runtime = RuntimeResources::new(ResourceLimits {
            memory_bytes: 100, request_memory_bytes: 10,
            temporary_disk_bytes: 100, scratch_disk_bytes: 80, ..Default::default()
        });
        assert!(runtime.requests().reserve(11).is_err());
        assert_eq!(runtime.memory().used(), 0);
        let spill = runtime.scratch().disk.reserve(80).unwrap();
        assert!(runtime.scratch().disk.reserve(1).is_err());
        assert_eq!(runtime.temporary_disk().used(), 80);
        drop(spill);
        assert_eq!(runtime.temporary_disk().used(), 0);
    }
}
