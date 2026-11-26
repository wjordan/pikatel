# metric payload selection

Zform owns scalar prediction, scaling, exceptions, entropy coding and numeric decode
programs. The database supplies sample columns and bounded per-series hints. New
numeric compression work belongs in zform.

The database still decides object layout: regular grids omit repeated timestamps,
irregular clocks can be shared, identical chunks can alias one physical range, and
histogram families can reference the preceding bucket. These choices use measured
encoded byte sizes and retain the eight-member histogram dependency bound.

Queries retain label/time pruning, batched range reads, shared-clock reuse, one decode
per selected physical range, and time-window output selection. See the
[object format](metrics-tsm2.md).
