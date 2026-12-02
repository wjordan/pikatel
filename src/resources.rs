//! Database resource policy over reusable byte budgets.
pub use resource_budget::*;
use std::sync::{Arc, Mutex, atomic::{AtomicU64, Ordering}};
#[path = "resource_runtime.rs"]
mod runtime;
pub use runtime::{ResourceLimits, RuntimeResources, parse_byte_size};

/// Reservations outlive intermediate containers and stay attached to the query response.
/// Retained allocations are charged cumulatively; temporary work uses scoped reservations.
#[derive(Clone, Debug)]
pub(crate) struct QueryMemory {
    budget: Arc<Budget>,
    retained: Arc<Retained>,
    slab: u64,
}

#[derive(Debug)]
struct Retained { reservation: Mutex<Reservation>, spare: AtomicU64 }

/// Parallel workers charge per series; a slab turns most of those into one local atomic.
const SLAB_BYTES: u64 = 1 << 20;

impl QueryMemory {
    pub(crate) fn new(budget: Arc<Budget>) -> Self {
        let reservation = Mutex::new(budget.reserve(0).expect("zero reservation"));
        Self { budget, retained: Arc::new(Retained { reservation, spare: AtomicU64::new(0) }), slab: 0 }
    }

    /// Temporary batches release their charges while sharing the query admission limit.
    pub(crate) fn scoped(&self) -> Self { Self::new(self.budget.clone()) }

    /// A scope that charges the budget a slab at a time while one fits, exactly otherwise.
    /// It may hold up to a slab more than it was charged until it drops.
    pub(crate) fn batched(&self) -> Self { self.scoped().slabbed() }

    /// This query's retained charges, taken from the budget a slab at a time for parallel workers.
    pub(crate) fn slabbed(&self) -> Self { Self { slab: SLAB_BYTES, ..self.clone() } }

    pub(crate) fn reserve(&self, bytes: usize) -> Result<Reservation, String> {
        self.budget.reserve_reclaiming(bytes as u64)
            .map_err(|e| format!("resource exhausted: metrics query memory: {e}"))
    }

    pub(crate) fn charge(&self, bytes: usize) -> Result<(), String> {
        let take = |spare: u64| spare.checked_sub(bytes as u64);
        if self.slab != 0 && self.retained.spare.try_update(Ordering::AcqRel, Ordering::Acquire, take).is_ok() { return Ok(()); }
        if let Some(slab) = (self.slab > bytes as u64).then(|| self.budget.reserve(self.slab).ok()).flatten() {
            self.retained.reservation.lock().unwrap().absorb(slab);
            self.retained.spare.fetch_add(self.slab - bytes as u64, Ordering::AcqRel);
            return Ok(());
        }
        self.retained.reservation.lock().unwrap().absorb(self.reserve(bytes)?);
        Ok(())
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scoped_batches_release_without_releasing_response_memory() {
        let budget = Budget::new(100);
        let response = QueryMemory::new(budget.clone());
        response.charge(20).unwrap();
        {
            let batch = response.scoped();
            batch.charge(80).unwrap();
            assert!(response.charge(1).is_err());
        }
        assert_eq!(budget.used(), 20);
        response.charge(80).unwrap();
        drop(response);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn batched_scopes_charge_in_slabs_and_stay_exact_when_a_slab_does_not_fit() {
        let budget = Budget::new(SLAB_BYTES + 100);
        let batch = QueryMemory::new(budget.clone()).batched();
        batch.charge(10).unwrap();
        batch.charge(SLAB_BYTES as usize - 10).unwrap();
        assert_eq!(budget.used(), SLAB_BYTES);
        batch.charge(60).unwrap();
        assert_eq!(budget.used(), SLAB_BYTES + 60);
        assert!(batch.charge(41).is_err());
        drop(batch);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn slabbed_handles_keep_charges_with_the_query() {
        let budget = Budget::new(4 * SLAB_BYTES);
        let query = QueryMemory::new(budget.clone());
        { let worker = query.slabbed(); worker.charge(10).unwrap(); worker.charge(20).unwrap(); }
        assert_eq!(budget.used(), SLAB_BYTES);
        drop(query);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn queries_share_limit_and_hold_charges_until_last_owner_drops() {
        let budget = Budget::new(100);
        let first = QueryMemory::new(budget.clone());
        let response = first.clone();
        let second = QueryMemory::new(budget.clone());
        first.charge(60).unwrap();
        let scratch = second.reserve(40).unwrap();
        assert!(second.charge(1).unwrap_err().starts_with("resource exhausted:"));
        assert!(first.charge(usize::MAX).is_err());
        drop(first);
        assert_eq!(budget.used(), 100);
        drop(scratch);
        second.charge(40).unwrap();
        drop(response);
        assert_eq!(budget.used(), 40);
        drop(second);
        assert_eq!(budget.used(), 0);
    }

}
