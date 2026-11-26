use super::*;
use crate::resources::Budget;
use crate::storage::MemBucket;

fn store() -> MetricsStore {
    MetricsStore::new(MemBucket::new(), EngineConfig {
        owner: "stream-test".into(), manifest_interval: 0, compact_grace: 0,
        retire_delay: 0, ..Default::default()
    }, 1 << 20)
}

fn row(id: usize) -> SeriesData {
    SeriesData {
        labels: vec![("__name__".into(), "probe".into()), ("id".into(), format!("{id:04}")),
            ("zone".into(), (id % 3).to_string())],
        samples: (0..4).map(|t| Sample { t, v: (id * 10 + t as usize) as f64 }).collect(),
    }
}

#[test]
fn streamed_projection_keeps_original_order_and_distinct_members() {
    let store = store();
    let mut rows: Vec<_> = (0..600).rev().map(row).collect();
    rows[17].samples.retain(|s| s.t != 1);
    store.append("t", &rows);
    store.flush("t").unwrap();
    let expected: Vec<_> = store.select("t", 1, 1, &[]).unwrap().into_iter().map(|mut row| {
        row.labels.retain(|(name, _)| name == "zone");
        (row.labels, row.samples[0].v.to_bits())
    }).collect();
    let budget = Budget::new(16 << 20);
    let memory = QueryMemory::new(budget.clone());
    let actual = store.map_projected_accounted("t", 1, 1, &[], &|name| name == "zone", &memory,
        |row| {
            memory.charge(labels_memory(&row.labels) + 64).map_err(corrupt)?;
            Ok((row.labels, row.samples[0].v.to_bits()))
        }).unwrap();
    assert_eq!(actual, expected);
    drop(actual);
    drop(memory);
    assert_eq!(budget.used(), 0);
}

#[test]
fn streamed_series_match_select_across_objects_repeated_records_and_head() {
    let store = store();
    let shifted = |id: usize, by: i64| {
        let mut row = row(id);
        for sample in &mut row.samples { sample.t += by; sample.v += by as f64 / 8.; }
        row
    };
    store.append("t", &(0..300).map(row).collect::<Vec<_>>());
    store.flush("t").unwrap();
    store.append("t", &(100..400).map(|id| shifted(id, 2)).collect::<Vec<_>>());
    store.flush("t").unwrap();
    // Standalone encoded objects can contain repeated series records.
    let mut rows: Vec<_> = (0..260).map(|id| shifted(id, 4)).collect();
    rows.insert(256, rows[255].clone());
    let bytes = store.codec.encode("t", &rows).unwrap();
    store.engine.write_object("t", LEVEL_RAW, &bytes, 4, 7).unwrap();
    store.append("t", &(250..450).map(|id| shifted(id, 6)).collect::<Vec<_>>());
    let bits = |row: SeriesData| (row.labels, row.samples.iter().map(|s| (s.t, s.v.to_bits())).collect::<Vec<_>>());
    let expected: Vec<_> = store.select("t", 1, 8, &[]).unwrap().into_iter().map(|mut row| {
        row.labels.retain(|(name, _)| name == "zone");
        bits(row)
    }).collect();
    let budget = Budget::new(16 << 20);
    let actual = store.map_projected_accounted("t", 1, 8, &[], &|name| name == "zone",
        &QueryMemory::new(budget.clone()), |row| Ok(bits(row))).unwrap();
    assert_eq!(actual.len(), 450);
    assert_eq!(actual, expected);
    assert_eq!(budget.used(), 0);
}

#[test]
fn reducer_errors_release_workspace() {
    let store = store();
    store.append("t", &[row(0)]);
    store.flush("t").unwrap();
    let budget = Budget::new(16 << 20);
    let memory = QueryMemory::new(budget.clone());
    let result = store.map_projected_accounted("t", 0, 3, &[], &|_| true, &memory,
        |_| Err::<(), _>(StoreError::ResourceExhausted("reducer limit".into())));
    assert!(matches!(result, Err(StoreError::ResourceExhausted(_))));
    assert_eq!(budget.used(), 0);
}

#[test]
fn reducer_sees_persisted_snapshot_without_holding_ingestion_lock() {
    let store = store();
    store.append("t", &[row(0)]);
    store.flush("t").unwrap();
    let actual = store.map_projected_accounted("t", 0, 3, &[], &|_| true, &store.query_memory(),
        |series| {
            store.append("t", &[row(1)]);
            Ok(series.samples.len())
        }).unwrap();
    assert_eq!(actual, vec![4]);
    assert_eq!(store.select("t", 0, 3, &[]).unwrap().len(), 2);
}
