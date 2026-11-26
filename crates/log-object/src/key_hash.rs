//! Hash maps for byte keys in encoded columns.
use std::collections::HashMap;
use super::xxh64;
#[derive(Default)]
pub struct KeyHasher(u64);

pub type ByteMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<KeyHasher>>;
pub type ByteSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<KeyHasher>>;

impl std::hash::Hasher for KeyHasher {
    fn write(&mut self, bytes: &[u8]) {
        self.0 = xxh64(bytes);
    }
    fn write_usize(&mut self, _len_prefix: usize) {}
    fn finish(&self) -> u64 {
        self.0
    }
}
