//! Replay-only row batches. Search indexes belong in flushed objects, not the WAL.
use crate::logs::{FieldsBuilder, LogEntry, StreamData};
use crate::compression::{compress as compress_block, decompress_exact as decompress_block_exact};
use crate::resources::{Budget, Reservation};
use std::sync::Arc;

const MAGIC: &[u8; 4] = b"TLW1";
const MAGIC_V2: &[u8; 4] = b"TLW2";
const MAX_BYTES: usize = 64 << 20;

fn reserve(memory: &Arc<Budget>, bytes: usize) -> Result<Reservation, String> {
    memory.reserve_reclaiming(bytes as u64).map_err(|e| format!("resource exhausted: log WAL: {e}"))
}

pub(crate) fn encode(streams: &[StreamData], memory: &Arc<Budget>) -> Result<(Vec<u8>, Reservation), String> {
    encode_fields(streams, memory, true)
}

/// Log replay extracts fields from the original line when a row carries no explicit fields.
pub(crate) fn encode_fields(streams: &[StreamData], memory: &Arc<Budget>, explicit: bool) -> Result<(Vec<u8>, Reservation), String> {
    let has_byov = streams
        .iter()
        .flat_map(|s| &s.entries)
        .any(|e| !e.fields.byov_bytes().is_empty());
    let mut size = 4usize;
    let mut add = |n: usize| -> Result<(), String> {
        size = size.checked_add(n).filter(|&n| n <= MAX_BYTES).ok_or("log WAL batch exceeds 64 MiB; split batch")?;
        Ok(())
    };
    for s in streams {
        add(8)?;
        for (k, v) in &s.labels { add(8 + k.len() + v.len())?; }
        for e in &s.entries {
            add(16 + e.line.len())?;
            if explicit { for (k, v) in &e.fields { add(8 + k.len() + v.len())?; } }
            if has_byov { add(4 + e.fields.byov_bytes().len())?; }
        }
    }
    // Both the row bytes and compression output coexist until compression completes.
    let _working = reserve(memory, size * 2 + (size >> 8) + 65536)?;
    let mut raw = Vec::with_capacity(size);
    fn number(out: &mut Vec<u8>, n: usize) { out.extend_from_slice(&(n as u32).to_le_bytes()); }
    fn string(out: &mut Vec<u8>, s: &str) { number(out, s.len()); out.extend_from_slice(s.as_bytes()); }
    number(&mut raw, streams.len());
    for s in streams {
        number(&mut raw, s.labels.len());
        for (k, v) in &s.labels { string(&mut raw, k); string(&mut raw, v); }
        number(&mut raw, s.entries.len());
        for e in &s.entries {
            raw.extend_from_slice(&e.t.to_le_bytes());
            string(&mut raw, &e.line);
            if explicit {
                number(&mut raw, e.fields.len());
                for (k, v) in &e.fields { string(&mut raw, k); string(&mut raw, v); }
            } else {
                number(&mut raw, 0);
            }
            if has_byov {
                let byov = e.fields.byov_bytes();
                number(&mut raw, byov.len());
                raw.extend_from_slice(byov);
            }
        }
    }
    let compressed = compress_block(&raw, 1)?;
    let mut out = Vec::with_capacity(8 + compressed.len());
    let charge = reserve(memory, out.capacity())?;
    out.extend_from_slice(if has_byov { MAGIC_V2 } else { MAGIC });
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&compressed);
    Ok((out, charge))
}

pub(crate) fn is_row_batch(data: &[u8]) -> bool {
    data.starts_with(MAGIC) || data.starts_with(MAGIC_V2)
}

pub(crate) fn decode(data: &[u8], memory: &Arc<Budget>) -> Result<(Vec<StreamData>, Reservation), String> {
    if data.len() < 8 || !is_row_batch(data) { return Err("invalid log WAL header".into()); }
    let has_byov = data.starts_with(MAGIC_V2);
    let size = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    if size > MAX_BYTES { return Err("log WAL decoded batch exceeds 64 MiB".into()); }
    let _raw_charge = reserve(memory, size)?;
    let raw = decompress_block_exact(&data[8..], size)?;
    struct Reader<'a> { data: &'a [u8], memory: &'a Arc<Budget>, charge: Reservation }
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
            if n > self.data.len() { return Err("truncated log WAL batch".into()); }
            let (v, rest) = self.data.split_at(n); self.data = rest; Ok(v)
        }
        fn number(&mut self) -> Result<usize, String> {
            Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
        }
        fn count(&mut self, min_bytes: usize, heap_bytes: usize) -> Result<usize, String> {
            let n = self.number()?;
            if n > self.data.len() / min_bytes { return Err("invalid log WAL count".into()); }
            self.charge.absorb(reserve(self.memory, n.checked_mul(heap_bytes).ok_or("log WAL size overflow")?)?);
            Ok(n)
        }
        fn text(&mut self) -> Result<&'a str, String> {
            let n = self.number()?;
            if n > self.data.len() { return Err("truncated log WAL string".into()); }
            self.charge.absorb(reserve(self.memory, n)?);
            std::str::from_utf8(self.take(n)?).map_err(|e| e.to_string())
        }
        fn bytes(&mut self) -> Result<&'a [u8], String> {
            let n = self.number()?;
            if n > self.data.len() { return Err("truncated log WAL bytes".into()); }
            self.charge.absorb(reserve(self.memory, n)?);
            self.take(n)
        }
        fn string(&mut self) -> Result<String, String> { self.text().map(str::to_owned) }
    }
    let mut r = Reader { data: &raw, memory, charge: reserve(memory, 0)? };
    let n = r.count(8, std::mem::size_of::<StreamData>())?;
    let mut streams = Vec::with_capacity(n);
    for _ in 0..n {
        let n = r.count(8, std::mem::size_of::<(String, String)>())?;
        let mut labels = Vec::with_capacity(n);
        for _ in 0..n { labels.push((r.string()?, r.string()?)); }
        let n = r.count(16, std::mem::size_of::<LogEntry>())?;
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            let t = i64::from_le_bytes(r.take(8)?.try_into().unwrap());
            let line = r.string()?;
            // Field bytes are charged as read; each field adds two packed u32 ends.
            let n = r.count(8, 8)?;
            let mut fields = FieldsBuilder::default();
            for _ in 0..n { fields.push(r.text()?, r.text()?); }
            let (mut fields, repeated) = fields.finish();
            if repeated { return Err("duplicate log WAL field".into()); }
            if has_byov {
                let byov = r.bytes()?;
                if !byov.is_empty() {
                    fields.set_byov(byov);
                }
            }
            entries.push(LogEntry { t, line, fields });
        }
        streams.push(StreamData { labels, entries });
    }
    if !r.data.is_empty() { return Err("trailing log WAL bytes".into()); }
    Ok((streams, r.charge))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_recovers_omitted_fields_and_keeps_explicit_overrides() {
        let line = r#"{"user":{"id":72},"events":[{"state":"ok"}],"age":2}"#;
        let stream = StreamData { labels: vec![], entries: vec![LogEntry {
            t: 1, line: line.to_owned(), fields: Default::default(),
        }] };
        let memory = Budget::new(1 << 20);
        let mut batch = vec![stream];
        for explicit in [false, true] {
            if explicit { batch[0].entries[0].fields.insert("user.id", "override"); }
            let keep = crate::logs::LogsStore::prepare_fields(&mut batch);
            assert_eq!(keep, explicit);
            let (wire, _charge) = encode_fields(&batch, &memory, keep).unwrap();
            let (mut restored, _charge) = decode(&wire, &memory).unwrap();
            assert_eq!(restored[0].entries[0].fields.is_empty(), !explicit);
            crate::logs::LogsStore::prepare_fields(&mut restored);
            assert_eq!(restored, batch);
        }
    }

    #[test]
    fn replay_rows_preserves_order_fields_and_nanoseconds() {
        let rows = vec![StreamData { labels: vec![("host".into(), "é\0".into())], entries: vec![
            LogEntry { t: i64::MAX, line: "\nλ".into(), fields: crate::logs::Fields::from([("a", ""), ("b", "null")]) },
            LogEntry { t: i64::MIN, line: "".into(), fields: Default::default() },
        ] }, StreamData { labels: vec![], entries: vec![] }];
        let memory = Budget::new(1 << 20);
        let (bytes, _charge) = encode(&rows, &memory).unwrap();
        assert_eq!(decode(&bytes, &memory).unwrap().0, rows);
        for n in 0..bytes.len() { assert!(decode(&bytes[..n], &memory).is_err()); }
        assert!(decode(&bytes, &Budget::new(1)).is_err());
        assert!(encode(&rows, &Budget::new(1)).is_err());
    }
    #[test]
    fn malformed_counts_and_lengths_are_rejected_before_allocation() {
        let memory = Budget::new(1 << 20);
        for raw in [vec![255; 4], vec![1, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0]] {
            let mut data = MAGIC.to_vec(); data.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            data.extend(compress_block(&raw, 1).unwrap());
            assert!(decode(&data, &memory).is_err());
        }
        let mut oversized = MAGIC.to_vec(); oversized.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode(&oversized, &memory).is_err());
    }

    #[test]
    fn wal_v2_preserves_byov_blobs_and_v1_stays_default_without_byov() {
        let memory = Budget::new(1 << 20);
        let plain = vec![StreamData {
            labels: vec![("service".into(), "api".into())],
            entries: vec![LogEntry {
                t: 10,
                line: "hello".into(),
                fields: Default::default(),
            }],
        }];
        let (v1_bytes, _) = encode(&plain, &memory).unwrap();
        assert_eq!(&v1_bytes[..4], MAGIC);

        let blob = log_object::vector_index::encode_row_byov(4, &[("", 0, 5, &[1.0, 0.0, 0.0, 0.0])]).unwrap();
        let mut f_only_byov = crate::logs::Fields::default();
        f_only_byov.set_byov(&blob);
        let mut f_both = crate::logs::Fields::from([("note", "disk full")]);
        f_both.set_byov(&blob);
        let with_byov = vec![StreamData {
            labels: vec![("service".into(), "api".into())],
            entries: vec![
                LogEntry { t: 10, line: "hello".into(), fields: f_only_byov },
                LogEntry { t: 20, line: "world".into(), fields: f_both },
                LogEntry { t: 30, line: "plain".into(), fields: Default::default() },
            ],
        }];
        let (v2_bytes, _) = encode(&with_byov, &memory).unwrap();
        assert_eq!(&v2_bytes[..4], MAGIC_V2);
        let (decoded, _) = decode(&v2_bytes, &memory).unwrap();
        assert_eq!(decoded, with_byov);
        assert_eq!(decoded[0].entries[0].fields.byov_bytes(), blob.as_slice());
        assert_eq!(decoded[0].entries[1].fields.byov_bytes(), blob.as_slice());
        assert!(decoded[0].entries[2].fields.byov_bytes().is_empty());
    }
}
