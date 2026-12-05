use crate::{
    api_loki::json_pairs,
    text::json_str,
    logs::LogsStore,
};
use serde::Deserialize;
use std::fmt::Write;

#[derive(Deserialize)]
#[serde(untagged)]
enum Nanoseconds {
    Number(i64),
    Text(String),
}

#[derive(Deserialize)]
struct RowRef {
    id: String,
    t: Nanoseconds,
}

#[derive(Deserialize)]
struct Request {
    refs: Vec<RowRef>,
}

pub(crate) fn parse_refs(body: &[u8]) -> Result<Vec<([u8; 32], i64)>, String> {
    let req: Request = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    req.refs
        .into_iter()
        .map(|r| {
            let id: [u8; 32] = (r.id.len() == 64)
                .then(|| crate::digest::hex_decode(&r.id))
                .flatten()
                .and_then(|bytes| bytes.try_into().ok())
                .ok_or("source id must be a 64-digit hexadecimal SHA256 digest")?;
            let t = match r.t {
                Nanoseconds::Number(t) => t,
                Nanoseconds::Text(s) => s
                    .parse::<i64>()
                    .map_err(|_| "t must be an integer in nanoseconds")?,
            };
            Ok((id, t))
        })
        .collect()
}

pub(super) fn read(
    store: &LogsStore,
    tenant: &str,
    body: &[u8],
    memory: &crate::resources::QueryMemory,
) -> Result<super::Body, String> {
    let refs = parse_refs(body)?;
    memory.charge(
        refs.capacity()
            .saturating_mul(std::mem::size_of::<([u8; 32], i64)>()),
    )?;
    let found = store.read_sources(tenant, &refs)?;
    Ok(super::Body::Stream(Box::new(move |sink| {
        sink.out.push_str(r#"{"entries":["#);
        for (i, (id, t)) in refs.iter().enumerate() {
            let out = &mut sink.out;
            if i != 0 {
                out.push(',');
            }
            if let Some(row) = found.get(id).filter(|row| row.entry.t == *t) {
                let (labels, e) = (&row.labels, &row.entry);
                let id = crate::digest::hex_encode(id);
                write!(out, r#"{{"id":"{id}","t":"{t}","line":"#).unwrap();
                json_str(out, &e.line);
                out.push_str(r#","labels":"#);
                json_pairs(out, labels.iter().map(|(k, v)| (k.as_str(), v.as_str())));
                out.push_str(r#","fields":"#);
                json_pairs(out, e.fields.iter());
                out.push('}');
            } else {
                out.push_str("null");
            }
            sink.flush()?;
        }
        sink.out.push_str("]}");
        Ok(())
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{db::UnifiedDb, server::dispatch, storage::MemBucket};
    use serde_json::{Value, json};

    fn post(db: &UnifiedDb, tenant: &str, path: &str, body: Value) -> Value {
        let r = dispatch(
            db,
            "POST",
            path,
            "",
            tenant,
            "",
            &serde_json::to_vec(&body).unwrap(),
        );
        assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
        serde_json::from_slice(&r.body).unwrap()
    }

    #[test]
    fn source_read_rejects_malformed_refs_and_preserves_nanoseconds() {
        let id = "67".repeat(32);
        let first = json!({"id":id, "t":"9223372036854775807"});
        for bad in [
            json!({"id":id}),
            json!({"id":id, "t":1.5}),
            json!({"id":id, "t":"9223372036854775808"}),
            json!({"id":"z".repeat(64),"t":0}),
            json!({"id":"ab","t":0}),
        ] {
            assert!(
                parse_refs(&serde_json::to_vec(&json!({"refs":[first,bad]})).unwrap()).is_err()
            );
        }
        let refs = parse_refs(
            &serde_json::to_vec(&json!({"refs":[first,{"id":id,"t":i64::MIN}]})).unwrap(),
        )
        .unwrap();
        assert_eq!(refs, [([0x67; 32], i64::MAX), ([0x67; 32], i64::MIN)]);
    }

    #[test]
    fn source_read_holds_one_row_per_id_until_the_response_drops() {
        let dir =
            std::env::temp_dir().join(format!("pikatel-source-budget-{}", std::process::id()));
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w", 0).unwrap();
        db.logs
            .set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        let line = format!("blocked {}", "data ".repeat(3000));
        post(
            &db,
            "a",
            "/v1/logs/ingest",
            json!({"labels":{"app":"x"}, "entries":[{"t":1700000000, "line":line}]}),
        );
        let hit = &post(&db, "a", "/v1/logs/query", json!({"bm25":"blocked"}))["hits"][0];
        let reference = json!({"id":hit["id"], "t":hit["t"]});
        let budget = db.resources().requests();
        let baseline = budget.used();
        let retained = |n| {
            let request = json!({"refs":vec![reference.clone();n]});
            let r = crate::server::dispatch_stream(
                &db,
                "POST",
                "/v1/logs/read",
                "",
                "a",
                "",
                &serde_json::to_vec(&request).unwrap(),
            );
            assert_eq!(r.status, 200);
            let bytes = budget.used() - baseline;
            drop(r);
            assert_eq!(budget.used(), baseline);
            bytes
        };
        let one = retained(1);
        assert!(one >= line.len() as u64);
        assert!(retained(10) < one + line.len() as u64);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn source_refs_distinguish_streams_containing_label_delimiters() {
        let dir =
            std::env::temp_dir().join(format!("pikatel-source-labels-{}", std::process::id()));
        let db = UnifiedDb::new(MemBucket::new(), &dir, "w", 1 << 20).unwrap();
        db.logs
            .set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        db.logs.set_ranked_fields(vec!["user".into()]);
        let labels = [
            json!({"a=b":"c"}),
            json!({"a":"b=c"}),
            json!({"a":"b\0c=d"}),
            json!({"a":"b","c":"d"}),
        ];
        for label_set in &labels {
            post(
                &db,
                "a",
                "/v1/logs/ingest",
                json!({"labels":label_set,"entries":[{"line":"needle","t":1700000000}]}),
            );
        }
        let search = || {
            post(
                &db,
                "a",
                "/v1/logs/query",
                json!({"bm25":"needle","line_only":true,"refs_only":true}),
            )["hits"]
                .clone()
        };
        let refs = search();
        let check = || {
            assert_eq!(refs, search());
            let rows = post(&db, "a", "/v1/logs/read", json!({"refs":refs}))["entries"]
                .as_array()
                .unwrap()
                .clone();
            assert_eq!(rows.len(), labels.len());
            for label_set in &labels {
                assert!(rows.iter().any(|r| &r["labels"] == label_set));
            }
        };
        check();
        db.flush_logs("a").unwrap();
        check();
        db.maintain_all_ns("a", 1700172800000000000).unwrap();
        check();
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn source_read_recovers_exact_rows_through_compaction_and_reopen() {
        let dir = std::env::temp_dir().join(format!("pikatel-source-reads-{}", std::process::id()));
        let bucket = MemBucket::new();
        let open = || UnifiedDb::new(bucket.clone(), &dir, "w", 1 << 20).unwrap();
        let db = open();
        db.logs
            .set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
        db.logs.set_ranked_fields(vec!["task".into()]);
        let body = json!({"labels":{"app":"worker"},"entries":[
            {"t":1700000000,"line":"blocked \"task\"\n","fields":{"task":"alpha","empty":""}},
            {"t":1700000000,"line":"blocked \"task\"\n","fields":{"task":"b"}},
            {"t":1700000001,"line": "blocked next"}
        ]});
        for tenant in ["a", "b"] {
            post(&db, tenant, "/v1/logs/ingest", body.clone());
        }
        let hits = post(&db, "a", "/v1/logs/query", json!({"bm25":"blocked"}))["hits"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(hits.len(), 3);
        let refs: Vec<_> = hits
            .iter()
            .map(|h| json!({"t":h["t"].as_i64().unwrap().to_string(),"id":h["id"]}))
            .collect();
        let rows: Vec<_> = hits
            .iter()
            .map(|h| {
                let mut row = h.clone();
                row.as_object_mut().unwrap().remove("score");
                row["t"] = json!(h["t"].as_i64().unwrap().to_string());
                row
            })
            .collect();
        let request = json!({"refs":[refs[2],{"id":"0".repeat(64),"t":hits[0]["t"]}, refs[0], refs[2],
                                    {"id":refs[2]["id"],"t":100}, refs[1]]});
        let expected = json!({"entries":[rows[2],null,rows[0],rows[2],null,rows[1]]});
        let check = |db: &UnifiedDb| {
            assert_eq!(post(db, "a", "/v1/logs/read", request.clone()), expected);
            assert_eq!(
                post(db, "b", "/v1/logs/read", request.clone()),
                json!({"entries":[null,null,null,null,null,null]})
            );
            assert_eq!(
                post(db, "a", "/v1/logs/read", json!({"refs":[]})),
                json!({"entries":[]})
            );
        };
        check(&db);
        let pending = db.logs.detach("a", false).unwrap();
        check(&db);
        db.logs.persist("a", pending).unwrap();
        check(&db);
        db.maintain_all_ns("a", 1700172800000000000).unwrap();
        let field_hits = post(
            &db,
            "a",
            "/v1/logs/query",
            json!({"bm25":"alpha","field":"task","refs_only":true}),
        );
        assert_eq!(field_hits["hits"].as_array().unwrap().len(), 1);
        let matched = post(
            &db,
            "a",
            "/v1/logs/read",
            json!({"refs":field_hits["hits"]}),
        );
        assert_eq!(matched["entries"][0]["fields"]["task"], "alpha");
        assert_eq!(matched["entries"][0]["id"], field_hits["hits"][0]["id"]);
        check(&db);
        drop(db);
        let cfg = crate::storage::EngineConfig {
            owner: "w".into(),
            signal_retention: [("logs".into(), 1)].into(),
            ..Default::default()
        };
        let reopened = UnifiedDb::new_with_base_config(bucket, &dir, cfg, 1 << 20).unwrap();
        check(&reopened);
        reopened.maintain_all_ns("a", 1700172800000000000).unwrap();
        assert_eq!(
            post(&reopened, "a", "/v1/logs/read", request),
            json!({"entries":[null,null,null,null,null,null]})
        );
        drop(reopened);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
