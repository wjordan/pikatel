//! Read-only MCP tools over the same tenant-scoped query engine as HTTP.
use crate::text::{JsonVal, parse_json_val};
use crate::server::Resp;
use crate::db::UnifiedDb;

fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn error(id: &str, code: i32, message: &str) -> Resp {
    Resp::json(200, format!(r#"{{"jsonrpc":"2.0","id":{id},"error":{{"code":{code},"message":{}}}}}"#, quote(message)))
}

pub(crate) fn route(db: &UnifiedDb, method: &str, tenant: &str, body: &[u8]) -> Resp {
    if method != "POST" { return Resp::json(405, String::new()); }
    let mut pos = 0;
    let value = match parse_json_val(body, &mut pos) {
        Ok(v) if body[pos..].iter().all(u8::is_ascii_whitespace) => v,
        _ => return error("null", -32700, "invalid JSON"),
    };
    let Some(obj) = value.as_obj() else { return error("null", -32600, "expected request object"); };
    let id = match obj.get("id") {
        Some(JsonVal::Str(s)) => quote(s),
        Some(JsonVal::Num(i, _, f)) if f.fract() == 0.0 => i.to_string(),
        None => "null".into(),
        _ => return error("null", -32600, "invalid request id"),
    };
    let Some(name) = obj.get("method").and_then(JsonVal::as_str) else {
        return error(&id, -32600, "missing method");
    };
    if obj.get("jsonrpc").and_then(JsonVal::as_str) != Some("2.0") {
        return error(&id, -32600, "expected JSON-RPC 2.0");
    }
    if !obj.contains_key("id") {
        return if name.starts_with("notifications/") { Resp::json(202, String::new()) }
            else { error("null", -32600, "request requires id") };
    }
    let result = match name {
        "initialize" => r#"{"protocolVersion":"2025-11-25","capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"pikatel","version":"0.1.0"}}"#.into(),
        "ping" => "{}".into(),
        "tools/list" => {
            let tools = [
                #[cfg(feature = "sql-datafusion")]
                ("sql", "Run read-only SQL over logs, metrics and spans.", "sql"),
                ("search", "Hybrid search of log messages.", "query"),
                ("trace", "Fetch a trace by ID, including spans.", "trace_id"),
                ("promql", "Evaluate a PromQL instant query.", "query"),
            ];
            let items: Vec<_> = tools.iter().map(|(name, description, arg)| format!(
                r#"{{"name":"{name}","description":{},"inputSchema":{{"type":"object","properties":{{"{arg}":{{"type":"string"}}}},"required":["{arg}"],"additionalProperties":false}},"annotations":{{"readOnlyHint":true}}}}"#, quote(description)
            )).collect();
            format!(r#"{{"tools":[{}]}}"#, items.join(","))
        }
        "tools/call" => {
            let Some(params) = obj.get("params").and_then(JsonVal::as_obj) else { return error(&id, -32602, "missing params"); };
            let tool = params.get("name").and_then(JsonVal::as_str).unwrap_or("");
            let arg_name = match tool {
                "sql" => "sql", "search" | "promql" => "query", "trace" => "trace_id",
                _ => return error(&id, -32602, "unknown tool"),
            };
            let Some(arg) = params.get("arguments").and_then(JsonVal::as_obj)
                .and_then(|a| a.get(arg_name)).and_then(JsonVal::as_str) else {
                    return error(&id, -32602, "missing string argument");
                };
            let answer = match tool {
                "sql" => db.query_sql(tenant, arg).map(|t| t.to_json()).map_err(|e| e.message),
                "search" => db.logs.hybrid_search(tenant, arg, i64::MIN, i64::MAX, &[], 20)
                    .map(|hits| format!(r#"{{"hits":[{}]}}"#, hits.iter().map(|h|
                        format!(r#"{{"t":{},"line":{},"score":{}}}"#, h.entry.t, quote(&h.entry.line), h.score)
                    ).collect::<Vec<_>>().join(","))).map_err(|e| e.to_string()),
                "trace" => {
                    if arg.is_empty() || !arg.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return error(&id, -32602, "trace_id must be hexadecimal");
                    }
                    response_text(crate::server::dispatch(db, "GET", &format!("/api/traces/{arg}"), "", tenant, "application/json", b""))
                },
                "promql" => {
                    let body = format!(r#"{{"query":{}}}"#, quote(arg));
                    response_text(crate::server::dispatch(db, "POST", "/api/v1/query", "", tenant, "", body.as_bytes()))
                }
                _ => unreachable!(),
            };
            let (text, failed) = match answer { Ok(s) => (s, false), Err(e) => (e, true) };
            format!(r#"{{"content":[{{"type":"text","text":{}}}],"isError":{failed}}}"#, quote(&text))
        }
        _ => return error(&id, -32601, "method not found"),
    };
    Resp::json(200, format!(r#"{{"jsonrpc":"2.0","id":{id},"result":{result}}}"#))
}

fn response_text(r: Resp) -> Result<String, String> {
    let text = String::from_utf8_lossy(&r.body).into_owned();
    if r.status == 200 { Ok(text) } else { Err(text) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "sql-datafusion")]
    fn planted_error_is_discoverable_through_mcp() {
        let dir = std::env::temp_dir().join(format!("pikatel-mcp-{}", std::process::id()));
        let db = UnifiedDb::new(crate::storage::MemBucket::new(), &dir, "mcp", 1 << 20).unwrap();
        db.ingest_ndjson("t", b"{\"message\":\"payment timeout incident42\",\"service\":\"checkout\"}\n").unwrap();
        let call = |body: &str| route(&db, "POST", "t", body.as_bytes());
        let initialized = call(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#);
        assert!(String::from_utf8(initialized.body).unwrap().contains("protocolVersion"));
        let listed = call(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#);
        let v = parse_json_val(&listed.body, &mut 0).unwrap();
        assert_eq!(v.as_obj().unwrap()["result"].as_obj().unwrap()["tools"].as_arr().unwrap().len(), 4);
        let result = call(r#"{"jsonrpc":"2.0","id":"find","method":"tools/call","params":{"name":"sql","arguments":{"sql":"SELECT line FROM logs LIMIT 10"}}}"#);
        let text = String::from_utf8(result.body).unwrap();
        assert!(text.contains("incident42"), "{text}");
        assert!(text.contains("\"isError\":false"));
        let isolated = route(&db, "POST", "other", br#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"sql","arguments":{"sql":"SELECT line FROM logs LIMIT 10"}}}"#);
        assert!(!String::from_utf8(isolated.body).unwrap().contains("incident42"));
        assert_eq!(call(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).status, 202);
        assert!(String::from_utf8(call("{").body).unwrap().contains("-32700"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn sql_tool_is_advertised_only_when_compiled_in() {
        let dir = std::env::temp_dir().join(format!("mcp-sql-feature-{}", std::process::id()));
        let db = UnifiedDb::new(crate::storage::MemBucket::new(), &dir, "w", 0).unwrap();
        let r = route(&db, "POST", "t", br#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#);
        let text = String::from_utf8(r.body).unwrap();
        assert_eq!(text.contains(r#""name":"sql""#), crate::sql_addon::AVAILABLE);
        for name in ["search", "trace", "promql"] { assert!(text.contains(&format!("\"name\":\"{name}\""))); }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn json_text_escapes_control_characters() {
        assert_eq!(quote("\u{1b}\"\n"), "\"\\u001b\\\"\\u000a\"");
    }
}
