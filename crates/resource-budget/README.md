# resource budget

Hierarchical byte reservations, tracked buffers, spill files and a bounded cache.
No default application limits or command-line parsing.

`Budget::child` charges its ancestors. `Reservation` releases its charge on drop.
`CacheRef` keeps a value charged while a reader retains it after cache eviction.
`ScratchPool`, `SpillBuffer`, `MemoryBuffer` and `StagingFile` share explicit memory
and disk budgets; a category can reclaim cached allocations before rejecting work.

These limits cover participating allocations, not process RSS. Converting a tracked
buffer into an untracked vector transfers accounting responsibility to the caller.
Scratch files use Unix unlink semantics. Internal workspace crate; not published.
