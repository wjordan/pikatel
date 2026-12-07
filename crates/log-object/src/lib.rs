//! Log and span objects, indexes, row ordering and selective reads over zform payloads.
//! Storage lifecycle, tenant policy, query orchestration and serving belong to callers.
#![deny(private_interfaces)]

pub mod ident_index;
pub mod ingest_raw;
pub mod lines;
#[cfg(test)]
mod lines_tests;
pub mod training_policy;
pub mod object_write;
pub mod ranked_index;
pub mod spool;
pub mod store_view;
pub mod term_index;
pub mod vector_index;

/// Optional lexical index written when compacting logs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogIndexMode {
    /// Maximum number of matching row offsets to record per word and block.
    Words(u32),
    Ranked,
}

impl LogIndexMode {
    pub fn from_flag(value: Option<&str>) -> Result<Self, String> {
        match value {
            None => Ok(Self::Words(term_index::OFFSETS_K)),
            Some("counts") => Ok(Self::Words(0)),
            Some("ranked") => Ok(Self::Ranked),
            Some(v) => Err(format!("unknown log index mode {v:?} (expected counts, ranked, or no value)")),
        }
    }
}

pub mod platform;
pub use platform::*;
pub mod text_search;
pub use text_search::*;
pub mod wire;
pub use wire::*;
pub mod json;
pub use json::*;
pub mod format;
pub use format::*;
pub mod lazy;
pub(crate) use lazy::*;
pub mod object;
pub use object::*;
pub mod columns;
pub use columns::*;
pub mod projection;
pub use projection::*;

#[cfg(test)]
mod json_str_tests {
    #[test]
    fn crc32_matches_the_ieee_check_value() {
        assert_eq!(super::crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(super::crc32_ieee(b""), 0);
        // Long parts take the folding path; each length and split must match the tables.
        let data: Vec<u8> = (0..1100u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        for len in (0..400).chain([1023, 1100]) {
            let want = super::text_search::crc32_table(0, &data[..len]);
            assert_eq!(super::crc32_ieee(&data[..len]), want, "{len}");
            let (a, b) = data[..len].split_at(len / 3);
            assert_eq!(super::crc32_ieee_resume(super::crc32_ieee(a), &[b]), want, "{len}");
        }
    }

    #[test]
    fn token_hash_is_xxh64_of_name_nul_value_at_any_length() {
        for len in [0, 250, 251, 4000] {
            let value = vec![b'v'; len];
            let joined = [&b"name\0"[..], &value].concat();
            assert_eq!(super::token_hash(b"name", &value), super::xxh64(&joined));
        }
    }

    #[test]
    fn json_strings_keep_utf8_and_decode_escapes() {
        let s = |b: &[u8]| super::parse_json_str(b, &mut 0);
        assert_eq!(s("\"Zoë 日本 😀\"".as_bytes()).unwrap(), "Zoë 日本 😀");
        assert_eq!(s(br#""\u00eb\ud83d\ude00\/\"\\\n""#).unwrap(), "ë😀/\"\\\n");
        // Lone surrogates and non-UTF-8 bytes become U+FFFD instead of failing the parse.
        assert_eq!(s(br#""a\ud83dz\ude00""#).unwrap(), "a\u{FFFD}z\u{FFFD}");
        assert_eq!(s(br#""\ud83d\u0041""#).unwrap(), "\u{FFFD}A");
        assert_eq!(s(b"\"a\xffb\"").unwrap(), "a\u{FFFD}b");
        for bad in [&b"\"abc"[..], b"\"\\", b"\"\\u12", b"\"\\uzzzz\""] {
            assert!(s(bad).is_err(), "{bad:?}");
        }
    }
}

pub mod access;
pub mod key_hash;
pub mod scan;
pub use key_hash::*;
pub use scan::*;
