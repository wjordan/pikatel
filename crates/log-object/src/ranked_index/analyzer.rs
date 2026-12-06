//! Version 1 term analysis: Unicode 6.1 word boundaries and simple folding, then Porter stemming.
use super::porter_rules::suffix_rules;
use super::unicode_table::RANGES;

fn vowel(c: u8, y: bool) -> bool {
    matches!(c, b'a' | b'e' | b'i' | b'o' | b'u') || c == b'y' && y
}
fn measure(s: &[u8]) -> usize {
    let mut count = 0;
    let mut cons = false;
    for (i, &c) in s.iter().enumerate() {
        let next = !vowel(c, cons);
        if i > 0 && next && !cons {
            count += 1;
        }
        cons = next;
    }
    count
}
fn has_vowel(s: &[u8]) -> bool {
    s.iter().enumerate().any(|(i, &c)| vowel(c, i > 0))
}
fn cvc(s: &[u8]) -> bool {
    if matches!(s.last(), Some(b'w' | b'x' | b'y')) {
        return false;
    }
    let mut mask = 0u8;
    for &c in s {
        mask = (mask << 1) | (!vowel(c, mask & 1 != 0)) as u8;
    }
    mask & 7 == 5
}
fn stem(w: &mut String) {
    if !(3..=64).contains(&w.len()) {
        return;
    }
    if w.ends_with("ies") && w.len() > 3 || w.ends_with("sses") && w.len() > 4 {
        w.truncate(w.len() - 2);
    } else if w.ends_with('s') && !w.ends_with("ss") {
        w.pop();
    }
    if w.ends_with("eed") && w.len() > 3 {
        if measure(&w.as_bytes()[..w.len() - 3]) > 0 {
            w.pop();
        }
    } else {
        let cut = if w.len() > 2 && w.ends_with("ed") {
            2
        } else if w.len() > 3 && w.ends_with("ing") {
            3
        } else {
            0
        };
        if cut != 0 && has_vowel(&w.as_bytes()[..w.len() - cut]) {
            w.truncate(w.len() - cut);
            if w.len() > 2 && (w.ends_with("at") || w.ends_with("bl") || w.ends_with("iz")) {
                w.push('e');
            } else {
                let bytes = w.as_bytes();
                let c = bytes[bytes.len() - 1];
                if bytes.len() > 1
                    && c.is_ascii()
                    && bytes[bytes.len() - 2] == c
                    && !vowel(c, false)
                    && !matches!(c, b'l' | b's' | b'z')
                {
                    w.pop();
                } else if measure(bytes) == 1 && cvc(bytes) {
                    w.push('e');
                }
            }
        }
    }
    if w.ends_with('y') && has_vowel(&w.as_bytes()[..w.len() - 1]) {
        w.pop();
        w.push('i');
    }
    for step in 2..=4 {
        if w.len() < 2 {
            break;
        }
        let c = w.as_bytes()[w.len() - 2];
        for &(suffix, replacement) in suffix_rules(step, c) {
            if w.len() <= suffix.len() || !w.ends_with(suffix) {
                continue;
            }
            let cut = w.len() - suffix.len();
            if measure(&w.as_bytes()[..cut]) >= (if step == 4 { 2 } else { 1 })
                && (suffix != "ion" || matches!(w.as_bytes()[cut - 1], b's' | b't'))
            {
                w.truncate(cut);
                w.push_str(replacement);
            }
            break;
        }
    }
    if w.ends_with('e') {
        let prefix = &w.as_bytes()[..w.len() - 1];
        let m = measure(prefix);
        if m > 1 || m == 1 && !cvc(prefix) {
            w.pop();
        }
    }
    if w.ends_with("ll") && measure(&w.as_bytes()[..w.len() - 1]) > 1 {
        w.pop();
    }
}
#[inline]
fn unicode61(c: char) -> (u8, Option<char>) {
    if c.is_ascii() {
        return (
            c.is_ascii_alphanumeric() as u8,
            Some(c.to_ascii_lowercase()),
        );
    }
    unicode61_table(c)
}
fn unicode61_table(c: char) -> (u8, Option<char>) {
    // FTS5's UTF-8 decoder maps the two BMP noncharacters to U+FFFD before classification.
    let cp = match c as u32 {
        0xfffe | 0xffff => 0xfffd,
        cp => cp,
    };
    let idx = RANGES.partition_point(|row| row.0 <= cp) - 1;
    let (_, class, delta) = RANGES[idx];
    let folded = if delta == -2000000 {
        None
    } else {
        char::from_u32((cp as i32 + delta) as u32)
    };
    (class, folded)
}
pub(super) fn tokens<E>(s: &str, mut consume: impl FnMut(&str) -> Result<(), E>) -> Result<(), E> {
    spans(s, |_| true, |term, _, _| consume(term))
}
/// Terms with the half-open range of characters (not bytes) each one came from.
/// Stemming keeps a word's first byte, so words whose first byte fails `wanted` are skipped
/// before the stemmer runs.
pub(super) fn spans<E>(
    s: &str,
    wanted: impl Fn(u8) -> bool,
    mut consume: impl FnMut(&str, usize, usize) -> Result<(), E>,
) -> Result<(), E> {
    let mut word = String::with_capacity(48);
    let (mut full, mut skip) = (false, false);
    let (mut start, mut len) = (0, 0);
    for (at, c) in s.chars().enumerate() {
        len = at + 1;
        let (class, folded) = unicode61(c);
        if class == 1 || class == 2 && !word.is_empty() {
            if word.is_empty() {
                start = at;
            }
            if let Some(f) = folded
                && !full
            {
                // Keep a UTF-8 prefix of long opaque values; scan the remainder
                // as the same token without retaining its original bytes.
                if word.is_empty() {
                    word.push(f);
                    skip = !wanted(word.as_bytes()[0]);
                    full = skip;
                } else if word.len() + f.len_utf8() <= 32_768 {
                    word.push(f);
                } else {
                    full = true;
                }
            }
        } else if !word.is_empty() {
            if !skip {
                stem(&mut word);
                consume(&word, start, at)?;
            }
            word.clear();
            full = false;
        }
    }
    if !word.is_empty() && !skip {
        stem(&mut word);
        consume(&word, start, len)?;
    }
    Ok(())
}
