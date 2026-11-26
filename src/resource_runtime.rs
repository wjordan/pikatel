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
                *field = v.parse().map_err(|_| format!("{name} requires a nonnegative byte count"))?;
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
        let args = ["--scratch-disk-bytes=7", "--memory-bytes=9"];
        let flag = |name: &str| args.iter().find_map(|a| a.strip_prefix(name)).map(String::from);
        let limits = ResourceLimits::from_flags(flag).unwrap();
        assert_eq!((limits.scratch_disk_bytes, limits.memory_bytes), (7, 9));
        assert_eq!(limits.temporary_disk_bytes, ResourceLimits::default().temporary_disk_bytes);
        assert!(ResourceLimits::from_flags(|name| (name == "--memory-bytes=").then(|| "-1".into())).is_err());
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
