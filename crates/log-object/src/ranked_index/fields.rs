//! Aggregate, line and named-field BM25 postings share physical source row ordinals.
//! The compact directory lives in the normal metadata read. An empty key denotes
//! the message itself. Only the selected postings range needs to be fetched.
//! The directory holds a little-endian u64 base offset, the aggregate range,
//! then a count of (name, range) pairs. Each range gives stored/decoded varint
//! lengths for consecutive framed payloads. The row-ID range follows them,
//! with its varint length and a CRC32 each for the IDs and directory.
use super::{Builder, BuilderMemory, corrupt, too_large};
use crate::text_search::crc32_ieee;
use crate::wire::{read_count, read_string, read_uvarint};
use resource_budget::Budget;
use std::{
    collections::BTreeMap,
    io::{self, BufWriter, Write},
    sync::Arc,
};

pub struct FieldBuilders {
    aggregate: Builder,
    fields: BTreeMap<String, Builder>,
    ids: Vec<[u8; 32]>,
    memory: BuilderMemory,
}

impl FieldBuilders {
    pub(crate) fn new(budget: &Arc<Budget>, names: &[String]) -> Result<Self, String> {
        let mut memory = BuilderMemory {
            budget: Some(budget.clone()),
            charge: None,
        };
        let mut fields = BTreeMap::new();
        if !names.is_empty() {
            for name in std::iter::once("").chain(names.iter().map(String::as_str)) {
                memory.reserve(2 * std::mem::size_of::<(String, Builder)>() + name.len())?;
                fields.insert(name.to_owned(), Builder::with_budget(Some(budget.clone())));
            }
        }
        Ok(Self {
            aggregate: Builder::with_budget(Some(budget.clone())),
            fields,
            ids: Vec::new(),
            memory,
        })
    }

    pub fn push_projected(
        &mut self,
        line: &[u8],
        fields: &BTreeMap<String, String>,
        id: impl FnOnce() -> [u8; 32],
    ) -> Result<(), String> {
        let parts = fields
            .iter()
            .filter(|(key, value)| !key.is_empty() && !value.is_empty());
        if self.fields.is_empty() {
            return self
                .aggregate
                .push_parts(std::iter::once(line).chain(parts.map(|(_, value)| value.as_bytes())));
        }
        let mut aggregate = self.aggregate.begin_row()?;
        // Feed each normalized token to both indexes while it is borrowed from the analyzer.
        // The aggregate also consumes values that have no independent field index.
        for (key, part) in std::iter::once(("", line))
            .chain(parts.map(|(key, value)| (key.as_str(), value.as_bytes())))
        {
            if let Some(builder) = self.fields.get_mut(key) {
                let mut projected = builder.begin_row()?;
                super::visit_tokens(part, |term| {
                    projected.add(term)?;
                    aggregate.add(term)
                })?;
                projected.finish()?;
            } else {
                super::visit_tokens(part, |term| aggregate.add(term))?;
            }
        }
        for builder in self.fields.values_mut() {
            if builder.lengths.len() == self.ids.len() {
                builder.push_missing()?;
            }
        }
        aggregate.finish()?;
        self.memory.grow(&mut self.ids, 1)?;
        self.ids.push(id());
        Ok(())
    }

    pub(crate) fn write(self, sink: &mut impl Write, at: &mut usize) -> Result<Descriptor, String> {
        let start = *at;
        if self.fields.is_empty() {
            let len = self.aggregate.finish_to(sink)?;
            *at = at.checked_add(len).ok_or_else(too_large)?;
            return Ok(Descriptor::Aggregate { offset: start, len });
        }
        // One fixed-size raw frame, its packed copy and the byte codec's scratch.
        let mut memory = self.memory;
        memory.reserve(FRAME * 4)?;
        let mut dir = (start as u64).to_le_bytes().to_vec();
        let mut append = |field: Builder, dir: &mut Vec<u8>| -> Result<(), String> {
            let mut writer = BufWriter::with_capacity(
                FRAME,
                Frames {
                    sink: &mut *sink,
                    written: 0,
                },
            );
            let decoded = field.finish_to(&mut writer)?;
            writer.flush().map_err(|e| e.to_string())?;
            let len = writer.get_ref().written;
            crate::ingest_raw::append_uvarint(dir, len as u64);
            crate::ingest_raw::append_uvarint(dir, decoded as u64);
            *at = at.checked_add(len).ok_or_else(too_large)?;
            Ok(())
        };
        append(self.aggregate, &mut dir)?;
        crate::ingest_raw::append_uvarint(&mut dir, self.fields.len() as u64);
        for (name, field) in self.fields {
            crate::ingest_raw::append_bytes(&mut dir, name.as_bytes());
            append(field, &mut dir)?;
        }
        let bytes = self.ids.as_flattened();
        sink.write_all(bytes)
            .map_err(|e| format!("ranked row IDs: {e}"))?;
        *at = at.checked_add(bytes.len()).ok_or_else(too_large)?;
        crate::ingest_raw::append_uvarint(&mut dir, bytes.len() as u64);
        dir.extend_from_slice(&crc32_ieee(bytes).to_le_bytes());
        dir.extend_from_slice(&crc32_ieee(&dir).to_le_bytes());
        Ok(Descriptor::Fields(dir))
    }
}

pub(crate) enum Descriptor {
    Aggregate { offset: usize, len: usize },
    Fields(Vec<u8>),
}

const FRAME: usize = 64 << 10;

struct Frames<'a, W> {
    sink: &'a mut W,
    written: usize,
}

impl<W: Write> Write for Frames<'_, W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let n = data.len().min(FRAME);
        if n == 0 {
            return Ok(0);
        }
        let packed = zform::bytes::encode(&data[..n], 3);
        self.sink.write_all(&(packed.len() as u32).to_le_bytes())?;
        self.sink.write_all(&packed)?;
        self.written = self
            .written
            .checked_add(4 + packed.len())
            .ok_or_else(|| io::Error::other(too_large()))?;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.sink.flush()
    }
}

#[derive(Clone, Copy)]
pub struct FieldPostings {
    pub offset: usize,
    pub stored: usize,
    decoded: Option<usize>,
}

impl FieldPostings {
    pub fn raw(offset: usize, stored: usize) -> Self {
        Self {
            offset,
            stored,
            decoded: None,
        }
    }

    pub fn read_budget(self) -> usize {
        let decoded = self.decoded.unwrap_or(0);
        self.stored
            .saturating_add(decoded)
            .saturating_add(decoded.min(FRAME))
    }

    /// The caller reserves both the encoded range and decoded bytes before reading.
    pub fn unpack(self, bytes: Vec<u8>) -> Result<Vec<u8>, String> {
        let Some(decoded) = self.decoded else {
            return Ok(bytes);
        };
        let mut packed = bytes.as_slice();
        let mut raw = Vec::new();
        raw.try_reserve_exact(decoded).map_err(|e| e.to_string())?;
        while !packed.is_empty() {
            let prefix = packed.get(..4).ok_or_else(corrupt)?;
            let len = u32::from_le_bytes(prefix.try_into().unwrap()) as usize;
            let frame = packed[4..].get(..len).ok_or_else(corrupt)?;
            let limit = FRAME.min(decoded - raw.len());
            let piece = zform::bytes::decode(frame, limit).map_err(|e| e.to_string())?;
            if piece.is_empty() {
                return Err(corrupt());
            }
            raw.extend_from_slice(&piece);
            packed = &packed[4 + len..];
        }
        if raw.len() != decoded {
            return Err(corrupt());
        }
        Ok(raw)
    }
}

#[derive(Default)]
pub struct FieldDirectory {
    pub aggregate: Option<FieldPostings>,
    pub fields: BTreeMap<String, FieldPostings>,
    pub ids: Option<(usize, usize, u32)>,
}

impl FieldDirectory {
    pub(crate) fn decode(bytes: &[u8], mut off: usize, bound: usize) -> Result<Self, String> {
        let end = bytes.len().checked_sub(4).ok_or_else(corrupt)?;
        if crc32_ieee(&bytes[..end]) != u32::from_le_bytes(bytes[end..].try_into().unwrap()) {
            return Err(corrupt());
        }
        let data = &bytes[..end];
        let mut pos = 8;
        let mut fields = BTreeMap::new();
        let range = |off: &mut usize, len: u64| -> Result<(usize, usize), String> {
            let len = usize::try_from(len).map_err(|_| corrupt())?;
            let start = *off;
            *off = off
                .checked_add(len)
                .filter(|&e| e <= bound)
                .ok_or_else(corrupt)?;
            Ok((start, len))
        };
        let postings = |off: &mut usize, pos: &mut usize| -> Result<FieldPostings, String> {
            let (offset, stored) = range(off, read_uvarint(data, pos)?)?;
            let decoded = usize::try_from(read_uvarint(data, pos)?).map_err(|_| corrupt())?;
            if stored == 0 || decoded == 0 {
                return Err(corrupt());
            }
            Ok(FieldPostings {
                offset,
                stored,
                decoded: Some(decoded),
            })
        };
        let aggregate = Some(postings(&mut off, &mut pos)?);
        let count = read_count(data, &mut pos)?;
        for _ in 0..count {
            let name = read_string(data, &mut pos)?;
            let section = postings(&mut off, &mut pos)?;
            if fields.insert(name, section).is_some() {
                return Err(corrupt());
            }
        }
        let (start, len) = range(&mut off, read_uvarint(data, &mut pos)?)?;
        if !fields.contains_key("") || len % 32 != 0 || data.len() - pos != 4 {
            return Err(corrupt());
        }
        let crc = u32::from_le_bytes(data[pos..].try_into().unwrap());
        Ok(Self {
            aggregate,
            fields,
            ids: Some((start, len, crc)),
        })
    }

    pub fn valid_ids(bytes: &[u8], crc: u32) -> bool {
        crc32_ieee(bytes) == crc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ranked_index::{Index, Query};

    #[test]
    fn field_ranges_and_ids_are_checked_independently() {
        let budget = Budget::new(2 << 20);
        let mut builders = FieldBuilders::new(&budget, &["user".into()]).unwrap();
        for i in 0..3 {
            let mut fields = BTreeMap::new();
            if i == 1 {
                fields.insert("user".into(), "exact".into());
            }
            builders
                .push_projected(b"line", &fields, || [i as u8; 32])
                .unwrap();
        }
        let mut bytes = vec![0; 150];
        let mut off = bytes.len();
        let Descriptor::Fields(dir) = builders.write(&mut bytes, &mut off).unwrap() else {
            panic!()
        };
        assert_eq!(budget.used(), 0);
        assert_eq!(off, bytes.len());
        let parsed = FieldDirectory::decode(&dir, 150, bytes.len()).unwrap();
        let postings = parsed.fields["user"];
        let encoded = bytes[postings.offset..postings.offset + postings.stored].to_vec();
        let raw = postings.unpack(encoded.clone()).unwrap();
        let query = Query::new("exact");
        let mut stats = query.stats();
        Index::admit(&raw)
            .unwrap()
            .add_stats(&query, &mut stats)
            .unwrap();
        assert_eq!(stats.documents, 1);
        assert_eq!(stats.tokens, 1);
        let (at, len, crc) = parsed.ids.unwrap();
        assert_eq!(len, 96);
        assert!(FieldDirectory::valid_ids(&bytes[at..at + len], crc));
        assert_eq!(&bytes[at + 32..at + 64], &[1; 32]);
        let mut broken = encoded;
        broken.truncate(broken.len() - 1);
        assert!(postings.unpack(broken).is_err());
        assert!(FieldDirectory::decode(&dir, 150, bytes.len() - 1).is_err());
        let mut bad = dir;
        bad[9] ^= 1;
        assert!(FieldDirectory::decode(&bad, 150, bytes.len()).is_err());
        bytes[at] ^= 1;
        assert!(!FieldDirectory::valid_ids(&bytes[at..at + len], crc));
    }

    #[test]
    fn long_projections_decode_with_bounded_frames() {
        let raw: Vec<_> = (0..FRAME * 2 + 7).map(|i| (i % 91) as u8).collect();
        let mut bytes = Vec::new();
        let mut writer = Frames {
            sink: &mut bytes,
            written: 0,
        };
        writer.write_all(&raw).unwrap();
        let postings = FieldPostings {
            offset: 0,
            stored: bytes.len(),
            decoded: Some(raw.len()),
        };
        assert!(bytes.len() < raw.len() / 4);
        assert_eq!(postings.unpack(bytes.clone()).unwrap(), raw);
        let smaller = FieldPostings {
            decoded: Some(raw.len() - 1),
            ..postings
        };
        assert!(smaller.unpack(bytes).is_err());
    }
}
