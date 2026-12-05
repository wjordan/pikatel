//! Bounded CPU work within one query's memory allowance.
use std::cell::Cell;
use crate::resources::QueryMemory;

const MAX_WORKERS: usize = 8;
const STACK_BYTES: usize = 512 << 10;
thread_local! { static ACTIVE: Cell<bool> = const { Cell::new(false) }; }

pub(crate) fn is_active() -> bool { ACTIVE.with(Cell::get) }

/// `available_parallelism` reads the cgroup hierarchy on every call (about 30 syscalls);
/// queries ask for it, so it is read once.
pub(crate) fn processors() -> usize {
    static PROCESSORS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PROCESSORS.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from))
}

struct Active(bool);
impl Active {
    fn enter() -> Self { Self(ACTIVE.with(|active| active.replace(true))) }
}
impl Drop for Active {
    fn drop(&mut self) { ACTIVE.with(|active| active.set(self.0)); }
}

/// Contiguous chunks and ordered joins keep floating-point reductions deterministic.
/// Nested calls and queries without enough stack allowance stay on the calling thread.
pub(crate) fn map_chunks<T: Sync, R: Send>(items: &[T], min_chunk: usize, memory: &QueryMemory,
    f: impl Fn(&[T]) -> Result<R, String> + Sync) -> Result<Vec<R>, String> {
    let workers = processors().min(MAX_WORKERS).min(items.len() / min_chunk.max(1)).max(1);
    if workers == 1 || is_active() {
        let _active = Active::enter();
        return f(items).map(|result| vec![result]);
    }
    let Ok(_stacks) = memory.reserve((workers - 1) * STACK_BYTES) else {
        let _active = Active::enter();
        return f(items).map(|result| vec![result]);
    };
    std::thread::scope(|scope| {
        let mut chunks = items.chunks(items.len().div_ceil(workers));
        let first = chunks.next().unwrap();
        let mut handles = Vec::new();
        for chunk in chunks {
            let f = &f;
            handles.push(std::thread::Builder::new().stack_size(STACK_BYTES).spawn_scoped(scope, move || {
                let _active = Active::enter();
                f(chunk)
            }).map_err(|error| format!("query worker: {error}"))?);
        }
        let _active = Active::enter();
        let mut results = vec![f(first)];
        for handle in handles {
            results.push(handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)));
        }
        results.into_iter().collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::Budget;

    #[test]
    fn ordered_chunks_share_budget_and_disable_nested_fanout() {
        let budget = Budget::new(8 << 20);
        let memory = QueryMemory::new(budget.clone());
        let input: Vec<_> = (0..128).collect();
        let output = map_chunks(&input, 16, &memory, |chunk| {
            let nested = map_chunks(chunk, 1, &memory, |rows| Ok(rows.to_vec()))?;
            assert_eq!(nested.len(), 1);
            Ok(nested.into_iter().flatten().collect::<Vec<_>>())
        }).unwrap().into_iter().flatten().collect::<Vec<_>>();
        assert_eq!(output, input);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn errors_and_low_stack_allowance_release_reservations() {
        let budget = Budget::new(8 << 20);
        let memory = QueryMemory::new(budget.clone());
        let failed = map_chunks(&[0; 128], 16, &memory, |_| {
            let _scratch = memory.reserve(10)?;
            Err::<(), _>("test failure".into())
        });
        assert_eq!(failed.unwrap_err(), "test failure");
        assert_eq!(budget.used(), 0);
        let tiny = Budget::new(64);
        let memory = QueryMemory::new(tiny.clone());
        assert_eq!(map_chunks(&[1; 128], 16, &memory, |rows| Ok(rows.len())).unwrap(), vec![128]);
        assert_eq!(tiny.used(), 0);
    }
}
