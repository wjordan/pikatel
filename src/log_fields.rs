//! A log row's fields in one allocation: the head holds millions of rows, and per-string
//! headers plus map nodes cost more than the field bytes themselves.
use std::cmp::Ordering;
use std::fmt;

/// Fields with sorted, unique keys, packed as `n: u32`, then per field the u32 ends of its key
/// and value within the string area, then the string area. Empty holds no allocation.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub struct Fields(Box<[u8]>);

fn word(b: &[u8], i: usize) -> usize {
    u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()) as usize
}

impl Fields {
    pub fn len(&self) -> usize {
        if self.0.is_empty() { 0 } else { word(&self.0, 0) }
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Total length of the keys and values.
    pub fn text_bytes(&self) -> usize {
        let n = self.len();
        if n == 0 { 0 } else { word(&self.0, 2 * n) }
    }

    /// Bytes this owns on the heap.
    pub fn heap_bytes(&self) -> usize {
        self.0.len()
    }

    fn parts(&self) -> (&[u8], &str) {
        let (ends, s) = self.0.get(4..).unwrap_or_default().split_at(8 * self.len());
        // SAFETY: the string area is built only from whole `&str`s laid back to back.
        (ends, unsafe { std::str::from_utf8_unchecked(s) })
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        let (ends, s) = self.parts();
        let (mut lo, mut hi) = (0, ends.len() / 8);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let start = if mid == 0 { 0 } else { word(ends, 2 * mid - 1) };
            let mid_end = word(ends, 2 * mid);
            match s[start..mid_end].cmp(key) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Some(&s[mid_end..word(ends, 2 * mid + 1)]),
            }
        }
        None
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    /// Pairs in key order.
    pub fn iter(&self) -> Iter<'_> {
        let (ends, s) = self.parts();
        Iter { ends, s, at: 0 }
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.iter().map(|(k, _)| k)
    }

    pub fn values(&self) -> impl Iterator<Item = &str> {
        self.iter().map(|(_, v)| v)
    }

    /// Sets `key`; rebuilds the row, so build many fields with `FieldsBuilder` instead.
    pub fn insert(&mut self, key: &str, value: &str) {
        self.extend([(key, value)]);
    }

    pub fn remove(&mut self, key: &str) -> Option<String> {
        let v = self.get(key)?.to_string();
        *self = self.iter().filter(|(k, _)| *k != key).collect();
        Some(v)
    }
}

pub struct Iter<'a> {
    ends: &'a [u8],
    s: &'a str,
    at: usize,
}

impl<'a> Iterator for Iter<'a> {
    type Item = (&'a str, &'a str);
    fn next(&mut self) -> Option<Self::Item> {
        let (e, rest) = self.ends.split_first_chunk::<8>()?;
        self.ends = rest;
        let (k, v) = (word(e, 0), word(e, 1));
        let out = (&self.s[self.at..k], &self.s[k..v]);
        self.at = v;
        Some(out)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.ends.len() / 8, Some(self.ends.len() / 8))
    }
}

impl ExactSizeIterator for Iter<'_> {}

impl<'a> IntoIterator for &'a Fields {
    type Item = (&'a str, &'a str);
    type IntoIter = Iter<'a>;
    fn into_iter(self) -> Iter<'a> {
        self.iter()
    }
}

impl fmt::Debug for Fields {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

/// A repeated key keeps its last value, as in a map.
impl<K: AsRef<str>, V: AsRef<str>> Extend<(K, V)> for Fields {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, it: I) {
        let mut b = FieldsBuilder::default();
        self.iter().for_each(|(k, v)| b.push(k, v));
        let n = b.spans.len();
        it.into_iter().for_each(|(k, v)| b.push(k.as_ref(), v.as_ref()));
        if b.spans.len() > n {
            *self = b.finish().0;
        }
    }
}

impl<K: AsRef<str>, V: AsRef<str>> FromIterator<(K, V)> for Fields {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(it: I) -> Self {
        let mut b = FieldsBuilder::default();
        it.into_iter().for_each(|(k, v)| b.push(k.as_ref(), v.as_ref()));
        b.finish().0
    }
}

impl<K: AsRef<str>, V: AsRef<str>, const N: usize> From<[(K, V); N]> for Fields {
    fn from(a: [(K, V); N]) -> Self {
        a.into_iter().collect()
    }
}

impl From<std::collections::BTreeMap<String, String>> for Fields {
    fn from(m: std::collections::BTreeMap<String, String>) -> Self {
        m.into_iter().collect()
    }
}

/// The key's first 8 bytes, zero-padded, big-endian: ordered as the keys are, ties aside.
fn prefix(key: &str) -> u64 {
    let mut p = [0u8; 8];
    let n = key.len().min(8);
    p[..n].copy_from_slice(&key.as_bytes()[..n]);
    u64::from_be_bytes(p)
}

/// Collects pairs in any order into `Fields` with one final allocation.
#[derive(Default)]
pub struct FieldsBuilder {
    buf: String,
    /// Key prefix, key start, key end (value start), value end in `buf`.
    spans: Vec<(u64, u32, u32, u32)>,
}

impl FieldsBuilder {
    pub fn with_capacity(bytes: usize, fields: usize) -> Self {
        Self { buf: String::with_capacity(bytes), spans: Vec::with_capacity(fields) }
    }

    pub fn push(&mut self, key: &str, value: &str) {
        let a = self.buf.len();
        self.buf.push_str(key);
        let b = self.buf.len();
        self.buf.push_str(value);
        assert!(self.buf.len() <= u32::MAX as usize, "log row fields exceed 4 GiB");
        self.spans.push((prefix(key), a as u32, b as u32, self.buf.len() as u32));
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.spans.iter().any(|&(_, a, b, _)| &self.buf[a as usize..b as usize] == key)
    }

    /// The fields, a repeated key keeping its last value; true when a key repeated.
    pub fn finish(self) -> (Fields, bool) {
        let FieldsBuilder { buf, mut spans } = self;
        if spans.is_empty() {
            return (Fields::default(), false);
        }
        let key = |&(_, a, b, _): &(u64, u32, u32, u32)| &buf[a as usize..b as usize];
        // Stable, so equal keys stay in push order and the swap below keeps the last. Most
        // keys differ in their prefixes, which spares the string comparisons.
        spans.sort_by(|x, y| x.0.cmp(&y.0).then_with(|| key(x).cmp(key(y))));
        let n = spans.len();
        spans.dedup_by(|later, kept| later.0 == kept.0 && key(later) == key(kept) && { std::mem::swap(later, kept); true });
        let bytes: usize = spans.iter().map(|&(_, a, _, c)| (c - a) as usize).sum();
        let mut out = Vec::with_capacity(4 + 8 * spans.len() + bytes);
        out.extend_from_slice(&(spans.len() as u32).to_le_bytes());
        let mut end = 0;
        for &(_, a, b, c) in &spans {
            end += b - a;
            out.extend_from_slice(&end.to_le_bytes());
            end += c - b;
            out.extend_from_slice(&end.to_le_bytes());
        }
        for &(_, a, _, c) in &spans {
            out.extend_from_slice(&buf.as_bytes()[a as usize..c as usize]);
        }
        (Fields(out.into_boxed_slice()), spans.len() != n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn matches_a_map() {
        let pairs = [("b", "2"), ("", "empty key"), ("a", "1"), ("ä", ""), ("b", "3"), ("ab", "x")];
        let want: BTreeMap<&str, &str> = pairs.into_iter().collect();
        let mut f: Fields = pairs.into_iter().collect();
        assert!(f.iter().eq(want.iter().map(|(k, v)| (*k, *v))));
        assert_eq!((f.len(), f.iter().len()), (5, 5));
        for k in ["", "a", "ab", "b", "ä", "c", "aa"] {
            assert_eq!(f.get(k), want.get(k).copied(), "{k}");
        }
        let (_, dup) = {
            let mut b = FieldsBuilder::default();
            pairs.iter().for_each(|(k, v)| b.push(k, v));
            b.finish()
        };
        assert!(dup);
        f.insert("c", "4");
        f.insert("a", "5");
        assert_eq!(f.remove("b").as_deref(), Some("3"));
        assert_eq!(format!("{f:?}"), r#"{"": "empty key", "a": "5", "ab": "x", "c": "4", "ä": ""}"#);
        let empty = Fields::default();
        assert!(empty.is_empty() && empty.get("").is_none() && empty.iter().next().is_none());
        assert_eq!(Fields::from([("x", "")]).remove("x").as_deref(), Some(""));
        assert_eq!(f.text_bytes(), "empty keya5abxc4ä".len());
        assert_eq!(f.heap_bytes(), 4 + 8 * 5 + f.text_bytes());
        // Keys that tie on, or end inside, their 8-byte prefixes.
        let long = [("abcdefghij", "1"), ("abcdefgh", "2"), ("abcdefgh\0", "3"), ("ab\0", "4"), ("ab", "5"), ("abcdefghi", "6"), ("abcdefgh", "7")];
        let want: BTreeMap<&str, &str> = long.into_iter().collect();
        assert!(Fields::from(long).iter().eq(want.iter().map(|(k, v)| (*k, *v))));
    }
}
