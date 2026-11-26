//! Shared OTLP JSON values and trace details used by ingestion, rows and responses.
use crate::text::JsonVal;
use crate::traces::{SpanEvent, SpanLink};
use std::fmt::Write as _;

pub(crate) fn extract_otlp_any_value(val: &JsonVal) -> String {
    if let Some(obj) = val.as_obj() {
        if let Some(s) = obj.get("stringValue").and_then(|v| v.as_str()) {
            return s.to_string();
        }
        if let Some(i) = obj.get("intValue") {
            if let Some(s) = i.as_str() {
                return s.to_string();
            }
            if let Some(n) = i.as_i64() {
                return n.to_string();
            }
        }
        if let Some(d) = obj.get("doubleValue").and_then(|v| v.as_f64()) {
            return d.to_string();
        }
        if let Some(b) = obj.get("boolValue").and_then(|v| v.as_bool()) {
            return if b { "true".into() } else { "false".into() };
        }
    }
    String::new()
}

pub(crate) fn extract_otlp_attributes(arr_val: Option<&JsonVal>) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Some(JsonVal::Arr(arr)) = arr_val {
        for item in arr {
            if let Some(obj) = item.as_obj() {
                let key = obj
                    .get("key")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if !key.is_empty() {
                    if let Some(v) = obj.get("value") {
                        out.push((key, extract_otlp_any_value(v)));
                    }
                }
            }
        }
    }
    out
}

pub(crate) fn parse_otlp_time_ns(val: Option<&JsonVal>) -> i64 {
    match val {
        Some(v) => v
            .as_str()
            .and_then(|s| s.parse::<i64>().ok())
            .or_else(|| v.as_i64())
            .unwrap_or(0),
        None => 0,
    }
}

pub(crate) fn push_js(o: &mut String, s: &str) {
    o.push('"');
    if !s.bytes().any(|b| b == b'"' || b == b'\\' || b < 0x20) {
        o.push_str(s);
    } else {
        for c in s.chars() {
            match c {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                '\r' => o.push_str("\\r"),
                '\t' => o.push_str("\\t"),
                c if (c as u32) < 0x20 => { let _ = write!(o, "\\u{:04x}", c as u32); }
                c => o.push(c),
            }
        }
    }
    o.push('"');
}

pub(crate) fn push_kvs(o: &mut String, kvs: &[(String, String)]) {
    for (i, (k, v)) in kvs.iter().enumerate() {
        o.push_str(if i == 0 { r#"{"key":"# } else { r#",{"key":"# });
        push_js(o, k);
        o.push_str(r#","value":{"stringValue":"#);
        push_js(o, v);
        o.push_str("}}");
    }
}


fn objects(value: Option<&JsonVal>) -> impl Iterator<Item = &std::collections::HashMap<String, JsonVal>> {
    value.and_then(JsonVal::as_arr).unwrap_or(&[]).iter().filter_map(JsonVal::as_obj)
}

pub(crate) fn events(value: Option<&JsonVal>) -> Vec<SpanEvent> {
    objects(value).map(|o| SpanEvent {
        time_ns: parse_otlp_time_ns(o.get("timeUnixNano").or_else(|| o.get("time_ns"))),
        name: o.get("name").and_then(JsonVal::as_str).unwrap_or("").into(),
        attributes: extract_otlp_attributes(o.get("attributes")),
    }).collect()
}

pub(crate) fn links(value: Option<&JsonVal>) -> Vec<SpanLink> {
    objects(value).map(|o| SpanLink {
        trace_id: o.get("traceId").or_else(|| o.get("trace_id")).and_then(JsonVal::as_str).unwrap_or("").into(),
        span_id: o.get("spanId").or_else(|| o.get("span_id")).and_then(JsonVal::as_str).unwrap_or("").into(),
        attributes: extract_otlp_attributes(o.get("attributes")),
    }).collect()
}

pub(crate) fn events_json(events: &[SpanEvent]) -> String {
    let mut out = String::from("[");
    for (i, event) in events.iter().enumerate() {
        if i > 0 { out.push(','); }
        let _ = write!(out, r#"{{"timeUnixNano":"{}","name":"#, event.time_ns);
        push_js(&mut out, &event.name);
        out.push_str(r#","attributes":["#);
        push_kvs(&mut out, &event.attributes);
        out.push_str("]}");
    }
    out.push(']');
    out
}

pub(crate) fn links_json(links: &[SpanLink]) -> String {
    let mut out = String::from("[");
    for (i, link) in links.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push_str(r#"{"traceId":"#);
        push_js(&mut out, &link.trace_id);
        out.push_str(r#","spanId":"#);
        push_js(&mut out, &link.span_id);
        out.push_str(r#","attributes":["#);
        push_kvs(&mut out, &link.attributes);
        out.push_str("]}");
    }
    out.push(']');
    out
}
