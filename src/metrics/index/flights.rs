use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Condvar, Mutex};

/// Claim all misses before doing I/O. A batch must publish its own reads before waiting on
/// another batch, since overlapping batches can each own a read the other one needs.
pub(super) struct Flights<K, V> {
    pending: Mutex<HashMap<K, Arc<Pending<V>>>>,
}

struct Pending<V> {
    result: Mutex<Option<Result<V, String>>>,
    ready: Condvar,
}

impl<K, V> Default for Flights<K, V> {
    fn default() -> Self { Self { pending: Mutex::new(HashMap::new()) } }
}

pub(super) struct Claim<'a, K: Eq + Hash, V> {
    flights: &'a Flights<K, V>,
    key: K,
    pending: Arc<Pending<V>>,
    leader: bool,
}

impl<K: Eq + Hash + Clone, V: Clone> Flights<K, V> {
    pub fn claim(&self, keys: &[K]) -> Vec<Claim<'_, K, V>> {
        let mut pending = self.pending.lock().unwrap();
        keys.iter().map(|key| {
            let leader = !pending.contains_key(key);
            let entry = pending.entry(key.clone()).or_insert_with(|| Arc::new(Pending {
                result: Mutex::new(None), ready: Condvar::new(),
            })).clone();
            Claim { flights: self, key: key.clone(), pending: entry, leader }
        }).collect()
    }
}

impl<K: Eq + Hash, V> Claim<'_, K, V> {
    pub fn is_leader(&self) -> bool { self.leader }

    pub fn publish(&mut self, result: Result<V, String>) {
        assert!(self.leader);
        // Match claim's lock order. Removing a flight never removes a newer retry.
        let mut pending = self.flights.pending.lock().unwrap();
        *self.pending.result.lock().unwrap() = Some(result);
        pending.remove(&self.key);
        self.leader = false;
        self.pending.ready.notify_all();
    }

    pub fn wait(&self) -> Result<V, String> where V: Clone {
        assert!(!self.leader, "publish owned reads before waiting");
        let mut result = self.pending.result.lock().unwrap();
        while result.is_none() { result = self.pending.ready.wait(result).unwrap(); }
        result.as_ref().unwrap().clone()
    }
}

impl<K: Eq + Hash, V> Drop for Claim<'_, K, V> {
    fn drop(&mut self) {
        if self.leader { self.publish(Err("metrics batch read abandoned".into())); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_batches_publish_before_waiting_and_release_values() {
        let flights = Flights::default();
        let value = Arc::new(42);
        let mut first = flights.claim(&[1, 2]);
        let mut second = flights.claim(&[2, 3]);
        assert!(!second[0].is_leader());
        assert!(second[1].is_leader());
        first[0].publish(Ok(value.clone()));
        second[1].publish(Ok(value.clone()));
        std::thread::scope(|s| {
            let waiter = s.spawn(|| second[0].wait().unwrap());
            first[1].publish(Ok(value.clone()));
            assert!(Arc::ptr_eq(&waiter.join().unwrap(), &value));
        });
        drop((first, second));
        assert!(flights.pending.lock().unwrap().is_empty());
        assert_eq!(Arc::strong_count(&value), 1);
    }

    #[test]
    fn failures_and_abandoned_batches_wake_waiters_and_allow_retry() {
        let flights = Flights::<_, ()>::default();
        let mut first = flights.claim(&[1, 2]);
        let second = flights.claim(&[1, 2]);
        first[0].publish(Err("read failed".into()));
        drop(first);
        assert_eq!(second[0].wait(), Err("read failed".into()));
        assert_eq!(second[1].wait(), Err("metrics batch read abandoned".into()));
        assert!(flights.claim(&[1, 2]).iter().all(Claim::is_leader));
    }
}
