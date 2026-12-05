//! Engine adapters for log objects, compaction and compressed queries.
#![deny(private_interfaces)]
pub use log_object::*;
pub mod compaction;
pub mod ingest_raw;
pub mod object_write;
pub mod profile_store;
mod vector_namespace;
pub mod rows;
mod search_ext;
pub mod term_index;
pub use vector_namespace::*;
pub use rows::{
    CompactOpts, CompactReport, IngestOpts, RawWriter, Row, Target, TimeUnit, compact, ingest_rows,
    read_manifest, read_rows, write_manifest,
};
pub use search_ext::*;

use std::fmt::Write as _;

/// Appends `s` as a quoted JSON string, escaping quotes, backslashes and control bytes.
pub(crate) fn json_str(out: &mut String, s: &str) {
    out.push('"');
    let (bytes, mut start, mut i) = (s.as_bytes(), 0, 0);
    // Escapes are ASCII, so every cut falls on a character boundary.
    while i < bytes.len() {
        // Skip eight bytes at a time while none is a control byte, quote or backslash.
        if let Some(word) = bytes.get(i..i + 8) {
            const ONES: u64 = 0x0101_0101_0101_0101;
            let w = u64::from_le_bytes(word.try_into().unwrap());
            let zero = |v: u64| v.wrapping_sub(ONES) & !v;
            if (w.wrapping_sub(0x20 * ONES) & !w | zero(w ^ (b'"' as u64 * ONES)) | zero(w ^ (b'\\' as u64 * ONES))) & (0x80 * ONES) == 0 {
                i += 8;
                continue;
            }
        }
        let byte = bytes[i];
        i += 1;
        if byte >= 0x20 && byte != b'"' && byte != b'\\' { continue; }
        out.push_str(&s[start..i - 1]);
        match byte {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            byte => { let _ = write!(out, "\\u{byte:04x}"); }
        }
        start = i;
    }
    out.push_str(&s[start..]);
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::json_str;

    #[test]
    fn json_strings_escape_at_every_offset() {
        for special in ["\"", "\\", "\n", "\u{1f}", "é", "雪"] {
            for at in 0..20 {
                let text = format!("{}{special}{}", "a".repeat(at), "b".repeat(19 - at));
                let mut fast = String::new();
                json_str(&mut fast, &text);
                assert_eq!(serde_json::from_str::<String>(&fast).unwrap(), text);
            }
        }
    }
}

