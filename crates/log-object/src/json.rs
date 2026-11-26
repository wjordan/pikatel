use std::collections::{HashMap};

pub fn day_of_ms(ms: i64) -> String {
    let secs = ms.div_euclid(1000);
    let days = secs.div_euclid(86400);
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm)
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{:04}{:02}{:02}", year, m, d)
}

pub fn base64_decode(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut val = 0u32;
    let mut bits = 0i32;
    for b in s.bytes() {
        let d = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => continue,
        };
        val = (val << 6) | (d as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((val >> bits) & 0xff) as u8);
        }
    }
    out
}

// Minimal JSON parser for w0.json manifest and HTTP payloads
#[derive(Clone, Debug)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(i64, u64, f64), // signed, unsigned, and float representations
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_str(&self) -> Option<&str> {
        if let JsonVal::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let JsonVal::Bool(b) = self { Some(*b) } else { None }
    }
    pub fn as_i64(&self) -> Option<i64> {
        if let JsonVal::Num(i, _, _) = self { Some(*i) } else { None }
    }
    pub fn as_u64(&self) -> Option<u64> {
        if let JsonVal::Num(_, u, _) = self { Some(*u) } else { None }
    }
    pub fn as_f64(&self) -> Option<f64> {
        if let JsonVal::Num(_, _, f) = self { Some(*f) } else { None }
    }
    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        if let JsonVal::Arr(a) = self { Some(a) } else { None }
    }
    pub fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        if let JsonVal::Obj(o) = self { Some(o) } else { None }
    }
}

pub fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && matches!(b[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
}

pub fn parse_json_str(b: &[u8], pos: &mut usize) -> Result<String, String> {
    parse_string::<true>(b, pos)
}

fn parse_string<const KEEP: bool>(b: &[u8], pos: &mut usize) -> Result<String, String> {
    skip_ws(b, pos);
    if *pos >= b.len() || b[*pos] != b'"' {
        return Err("expected '\"'".into());
    }
    *pos += 1;
    // Collect bytes, not chars: unescaped runs are already UTF-8 and pass through untouched.
    let mut out: Vec<u8> = Vec::new();
    let hex4 = |b: &[u8], at: usize| -> Result<u32, String> {
        let h = b.get(at..at + 4).ok_or("EOF in \\u escape")?;
        u32::from_str_radix(std::str::from_utf8(h).map_err(|e| e.to_string())?, 16).map_err(|e| e.to_string())
    };
    loop {
        let run = b[*pos..].iter().position(|&c| c == b'"' || c == b'\\').ok_or("unterminated JSON string")?;
        if KEEP { out.extend_from_slice(&b[*pos..*pos + run]); }
        *pos += run;
        let c = b[*pos];
        *pos += 1;
        if c == b'"' {
            break;
        }
        let e = *b.get(*pos).ok_or("EOF in string escape")?;
        *pos += 1;
        let ch = match e {
            b'b' => '\x08',
            b'f' => '\x0c',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let mut code = hex4(b, *pos)?;
                *pos += 4;
                if (0xD800..0xDC00).contains(&code) && b.get(*pos..*pos + 2) == Some(b"\\u") {
                    if let Ok(lo @ 0xDC00..=0xDFFF) = hex4(b, *pos + 2) {
                        code = 0x10000 + ((code - 0xD800) << 10) + (lo - 0xDC00);
                        *pos += 6;
                    }
                }
                // A lone surrogate has no char; it becomes U+FFFD.
                char::from_u32(code).unwrap_or('\u{FFFD}')
            }
            // `"`, `\`, `/`, and (leniently) any other escaped byte stand for themselves.
            _ => {
                if KEEP { out.push(e); }
                continue;
            }
        };
        if KEEP { out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes()); }
    }
    // Input that is not UTF-8 (only possible from raw HTTP bodies or corrupt rows) is
    // replaced lossily rather than rejected.
    Ok(String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
}

pub fn parse_json_val(b: &[u8], pos: &mut usize) -> Result<JsonVal, String> {
    parse_json_depth(b, pos, 0)
}

/// A value inside a top-level object, under the same nesting limit `parse_json_val` applies.
pub fn parse_json_member(b: &[u8], pos: &mut usize) -> Result<JsonVal, String> {
    parse_json_depth(b, pos, 1)
}

pub(super) fn parse_json_depth(b: &[u8], pos: &mut usize, depth: usize) -> Result<JsonVal, String> {
    parse_value::<64>(b, pos, depth)
}

/// Parses the scalar fields of a log object and its immediate child objects. Deeper values and
/// arrays follow the same syntax and depth checks without materializing their contents.
pub fn parse_log_fields(b: &[u8], pos: &mut usize) -> Result<JsonVal, String> {
    parse_value::<2>(b, pos, 0)
}

fn parse_value<const KEEP_DEPTH: usize>(b: &[u8], pos: &mut usize, depth: usize) -> Result<JsonVal, String> {
    if depth >= 64 { return Err("JSON nesting exceeds 64 levels".into()); }
    skip_ws(b, pos);
    if *pos >= b.len() {
        return Err("EOF in JSON".into());
    }
    match b[*pos] {
        b'"' => {
            if depth <= KEEP_DEPTH { Ok(JsonVal::Str(parse_json_str(b, pos)?)) }
            else { parse_string::<false>(b, pos)?; Ok(JsonVal::Null) }
        }
        b'{' => {
            *pos += 1;
            let mut map = HashMap::new();
            skip_ws(b, pos);
            if *pos < b.len() && b[*pos] == b'}' {
                *pos += 1;
                return Ok(JsonVal::Obj(map));
            }
            loop {
                let k = if depth < KEEP_DEPTH { parse_json_str(b, pos)? } else { parse_string::<false>(b, pos)? };
                skip_ws(b, pos);
                if *pos >= b.len() || b[*pos] != b':' {
                    return Err("expected ':'".into());
                }
                *pos += 1;
                let v = parse_value::<KEEP_DEPTH>(b, pos, depth + 1)?;
                if depth < KEEP_DEPTH { map.insert(k, v); }
                skip_ws(b, pos);
                if *pos < b.len() && b[*pos] == b',' {
                    *pos += 1;
                    continue;
                }
                if *pos < b.len() && b[*pos] == b'}' {
                    *pos += 1;
                    break;
                }
                return Err("expected ',' or '}'".into());
            }
            Ok(JsonVal::Obj(map))
        }
        b'[' => {
            *pos += 1;
            let mut arr = Vec::new();
            skip_ws(b, pos);
            if *pos < b.len() && b[*pos] == b']' {
                *pos += 1;
                return Ok(JsonVal::Arr(arr));
            }
            loop {
                if KEEP_DEPTH == 64 {
                    arr.push(parse_value::<64>(b, pos, depth + 1)?);
                } else {
                    parse_value::<0>(b, pos, depth + 1)?;
                }
                skip_ws(b, pos);
                if *pos < b.len() && b[*pos] == b',' {
                    *pos += 1;
                    continue;
                }
                if *pos < b.len() && b[*pos] == b']' {
                    *pos += 1;
                    break;
                }
                return Err("expected ',' or ']'".into());
            }
            Ok(JsonVal::Arr(arr))
        }
        b't' => {
            *pos += 4;
            Ok(JsonVal::Bool(true))
        }
        b'f' => {
            *pos += 5;
            Ok(JsonVal::Bool(false))
        }
        b'n' => {
            *pos += 4;
            Ok(JsonVal::Null)
        }
        _ => {
            let start = *pos;
            while *pos < b.len() && matches!(b[*pos], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                *pos += 1;
            }
            if depth > KEEP_DEPTH { return Ok(JsonVal::Null); }
            let s = std::str::from_utf8(&b[start..*pos]).map_err(|e| e.to_string())?;
            let f = s.parse::<f64>().unwrap_or(0.0);
            let u = s.parse::<u64>().unwrap_or(f as u64);
            let i = s.parse::<i64>().unwrap_or(f as i64);
            Ok(JsonVal::Num(i, u, f))
        }
    }
}
