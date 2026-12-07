//! Batched reads of the logical rows referenced by ranked search hits.
use super::*;
use crate::resources::{Budget, Reservation};
use std::borrow::Cow;

pub(crate) type SourceRefs = BTreeMap<i64, HashSet<[u8; 32]>>;
pub(crate) fn group_source_refs(refs: impl IntoIterator<Item = ([u8; 32], i64)>) -> SourceRefs {
    let mut wanted = SourceRefs::new();
    for (id, t) in refs {
        wanted.entry(t).or_default().insert(id);
    }
    wanted
}

pub(crate) struct SourceRow {
    pub(crate) labels: Labels,
    pub(crate) entry: LogEntry,
    _memory: Reservation,
}
type SourceRows = HashMap<[u8; 32], SourceRow>;

impl LogEntry {
    fn needs_source_normalization(&self) -> bool {
        self.fields.iter().any(|(k, v)| {
            k.is_empty()
                || v.is_empty()
                || matches!(k, WHOLE_FIELDS | MSG_FIELD | log_object::vector_index::BYOV_COLUMN)
        })
    }
    fn normalized_source<'a>(&'a self, derived: &mut BTreeMap<String, String>) -> Cow<'a, Self> {
        let mut entry = Cow::Borrowed(self);
        if self.needs_source_normalization() {
            entry.to_mut().normalize_source_fields(derived);
        }
        entry
    }
    pub(super) fn normalize_source_fields(&mut self, derived: &mut BTreeMap<String, String>) {
        if self.needs_source_normalization() {
            let byov = self.fields.byov_bytes().to_vec();
            let mut stored = Vec::new();
            stored_fields(self, derived, &mut stored);
            self.fields = logical_fields(&self.line, stored.into_iter(), None)
                .into_iter()
                .collect();
            if !byov.is_empty() {
                self.fields.set_byov(&byov);
            }
        }
    }
}

pub(super) fn snapshot_source_stream(
    tenant: &str,
    stream: &StreamData,
    wanted: &SourceRefs,
    copied: &mut HashSet<[u8; 32]>,
    budget: &mut crate::fleet::SnapshotBudget,
) -> Result<Option<StreamData>, StoreError> {
    let mut entries = Vec::new();
    let mut derived = BTreeMap::new();
    for e in &stream.entries {
        let Some(ids) = wanted.get(&e.t) else {
            continue;
        };
        let id = e
            .normalized_source(&mut derived)
            .digest(tenant, &stream.labels);
        if ids.contains(&id) && copied.insert(id) {
            if entries.is_empty() {
                budget.reserve(crate::ingestion::stream_bytes(&stream.labels))?;
            }
            budget.reserve(crate::ingestion::entry_bytes(e))?;
            // Preserve the raw head representation. An empty logical field map can be an
            // explicit override of JSON-derived fields when the snapshot is replayed.
            entries.push(e.clone());
        }
    }
    Ok((!entries.is_empty()).then(|| StreamData {
        labels: stream.labels.clone(),
        entries,
    }))
}

fn collect_source(
    tenant: &str,
    wanted: &SourceRefs,
    labels: &Labels,
    entry: Cow<'_, LogEntry>,
    found: &mut SourceRows,
    budget: &Arc<Budget>,
) -> Result<(), String> {
    if let Some(ids) = wanted.get(&entry.t) {
        let id = entry.digest(tenant, labels);
        if ids.contains(&id) && !found.contains_key(&id) {
            // A worker retains its rows until all object reads finish. Keep the reservation
            // with the row across the merge and while a slow client streams repeated refs.
            let bytes = crate::ingestion::entry_bytes(&entry)
                + crate::ingestion::stream_bytes(labels)
                + 2 * std::mem::size_of::<([u8; 32], SourceRow)>() as u64;
            let memory = budget
                .reserve_reclaiming(bytes)
                .map_err(|e| format!("resource exhausted: source read memory: {e}"))?;
            found.insert(
                id,
                SourceRow {
                    labels: labels.clone(),
                    entry: entry.into_owned(),
                    _memory: memory,
                },
            );
        }
    }
    Ok(())
}

impl LogsStore {
    /// `t` is the exact nanosecond timestamp returned alongside `id`. It locates
    /// candidate blocks, while the digest distinguishes tenants, streams and collisions.
    pub(crate) fn read_sources(
        &self,
        tenant: &str,
        refs: &[([u8; 32], i64)],
    ) -> Result<SourceRows, String> {
        if refs.is_empty() {
            return Ok(HashMap::new());
        }
        let budget = self.engine.config().resources.requests();
        // One B-tree entry and a small hash set per distinct timestamp.
        let _requests = budget
            .reserve_reclaiming(512 + 384u64.saturating_mul(refs.len() as u64))
            .map_err(|e| format!("resource exhausted: source reference memory: {e}"))?;
        for attempt in 0..2 {
            let mut wanted = group_source_refs(refs.iter().copied());
            let first = *wanted.first_key_value().unwrap().0;
            let last = *wanted.last_key_value().unwrap().0;
            let mut revision = self.engine.revision(tenant);
            let plan = || self.engine.plan_read_objects(tenant, first, last, &[]);
            let mut objects = plan()?;
            let mut found = SourceRows::new();
            {
                let head = self.head.lock().unwrap();
                let current = self.engine.revision(tenant);
                if current != revision {
                    revision = current;
                    objects = plan()?;
                }
                let pending = self.pending.lock().unwrap();
                let mut derived = BTreeMap::new();
                for h in pending
                    .get(tenant)
                    .into_iter()
                    .flatten()
                    .map(Arc::as_ref)
                    .chain(head.get(tenant))
                {
                    for stream in h.streams.values() {
                        for e in &stream.entries {
                            if wanted.contains_key(&e.t) {
                                let entry = e.normalized_source(&mut derived);
                                collect_source(
                                    tenant,
                                    &wanted,
                                    &stream.labels,
                                    entry,
                                    &mut found,
                                    budget,
                                )?;
                            }
                        }
                    }
                }
            }
            // A row may be visible in a flushing head and an object at once.
            if !found.is_empty() {
                wanted.retain(|t, ids| {
                    ids.retain(|id| found.get(id).is_none_or(|row| row.entry.t != *t));
                    !ids.is_empty()
                });
            }
            objects.retain(|om| wanted.range(om.min_t..=om.max_t).next().is_some());
            let reads = self.engine.config().fetch().each(&objects, |om| {
                self.read_sources_in_object(tenant, om, &wanted)
            });
            match reads {
                Ok(batches) => {
                    for batch in batches {
                        found.extend(batch);
                    }
                    return Ok(found);
                }
                Err(_) if attempt == 0 && revision != self.engine.revision(tenant) => continue,
                Err(e) => return Err(e),
            }
        }
        unreachable!()
    }

    fn read_sources_in_object(
        &self,
        tenant: &str,
        om: &ObjMeta,
        wanted: &SourceRefs,
    ) -> Result<SourceRows, String> {
        let mut view = self.open_object(om)?;
        let blocks = match self.cached_ranked_selection(om, &mut view, wanted) {
            Some(blocks) => blocks,
            None => self.source_blocks_by_time(om, &mut view, wanted)?,
        };
        let mut found = SourceRows::new();
        let mut result = Ok(());
        self.read_blocks(
            om,
            &mut view,
            &blocks,
            None,
            None,
            &mut |labels, entries, _| {
                result = entries.into_iter().try_for_each(|e| {
                    collect_source(
                        tenant,
                        wanted,
                        labels,
                        Cow::Owned(e),
                        &mut found,
                        self.engine.config().resources.requests(),
                    )
                });
                result.is_ok()
            },
        )?;
        result.map(|()| found)
    }

    fn source_blocks_by_time(
        &self,
        om: &ObjMeta,
        view: &mut NativeView,
        wanted: &SourceRefs,
    ) -> Result<Vec<usize>, String> {
        let mut blocks = Vec::new();
        let mut columns = Vec::new();
        let ts_ranges = view.timestamp_ranges()?;
        for (b, (block, (off, len))) in view.blocks.iter().zip(ts_ranges).enumerate() {
            if wanted.range(block.min_t..=block.max_t).next().is_none() {
                continue;
            }
            if block.min_t != block.max_t && len != 0 {
                columns.push((off as u64, len as u64, b));
            } else {
                // A constant-time block, or an older object without a column directory.
                blocks.push(b);
            }
        }
        columns.sort_unstable_by_key(|&(off, _, _)| off);
        let ranges: Vec<_> = columns.iter().map(|&(off, len, _)| (off, len)).collect();
        let mut decoder = crate::text::BlockDecoder::new();
        for ((_, _, b), bytes) in columns.into_iter().zip(self.fetch_ranges(om, &ranges)?) {
            let times = crate::text::decode_timestamps(&bytes, view.blocks[b].rows, &mut decoder)?;
            let rows: Vec<_> = times
                .iter()
                .enumerate()
                .filter_map(|(i, t)| wanted.contains_key(t).then_some(i))
                .collect();
            if !rows.is_empty() {
                blocks.push(b);
                view.narrowed.insert(b, rows);
            }
        }
        blocks.sort_unstable();
        Ok(blocks)
    }
}
