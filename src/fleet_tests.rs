use super::*;
use crate::logs::{LogEntry, LogQuery, StreamData};
use crate::metrics::{LabelMatcher, Sample, SeriesData};
use crate::storage::{EngineConfig, MemBucket, MeteredStore, ObjectStore};
use std::net::TcpListener;

struct Dir(std::path::PathBuf);
impl Dir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(std::env::temp_dir().join(format!(
            "fleet-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn config(node: &str, role: &str, members: &[(&str, String)]) -> Vec<u8> {
    let nodes = members
        .iter()
        .map(|(id, url)| format!(r#"{{"id":{id:?},"url":{url:?}}}"#))
        .collect::<Vec<_>>()
        .join(",");
    let ids = members
        .iter()
        .map(|(id, _)| format!("{id:?}"))
        .collect::<Vec<_>>()
        .join(",");
    format!(r#"{{"node":{node:?},"role":{role:?},"peer_token":"peer-key","members":[{nodes}],"peer_timeout_ms":250,"tenants":[{{"id":"t","token":"tenant-key","writers":[{ids}]}}]}}"#).into_bytes()
}
fn config_with_default(node: &str, role: &str, members: &[(&str, String)]) -> serde_json::Value {
    let mut cfg: serde_json::Value = serde_json::from_slice(&config(node, role, members)).unwrap();
    cfg["default_tenant"] = serde_json::json!({
        "token": "service-key",
        "writers": cfg["tenants"][0]["writers"],
        "ingest_concurrency": 1
    });
    cfg
}
fn db(bucket: Arc<dyn ObjectStore>, dir: &Dir, owner: &str) -> Arc<UnifiedDb> {
    Arc::new(
        UnifiedDb::new_with_base_config(
            bucket,
            dir.0.join(owner),
            EngineConfig {
                owner: owner.into(),
                manifest_interval: 0,
                read_peers: false,
                ..Default::default()
            },
            1 << 20,
        )
        .unwrap(),
    )
}
fn metric(t: i64, v: f64) -> Vec<SeriesData> {
    vec![SeriesData {
        labels: vec![("__name__".into(), "up".into())],
        samples: vec![Sample { t, v }],
    }]
}
fn logs(t: i64) -> Vec<StreamData> {
    vec![StreamData {
        labels: vec![("app".into(), "api".into())],
        entries: vec![LogEntry {
            t,
            line: format!("row {t}"),
            fields: Default::default(),
        }],
    }]
}

#[test]
fn fleet_ranked_bm25_uses_rows_outside_the_time_filter_for_statistics() {
    let dir = Dir::new();
    let d = db(MemBucket::new(), &dir, "w");
    let f = Fleet::from_json(&config("w", "writer", &[("w", "http://127.0.0.1:1".into())])).unwrap();
    let t = 1_000_000_000;
    for i in 1..=4 {
        let mut stream = logs(i * t);
        stream[0].entries[0].line = if i == 1 { "marigold" } else { "weather" }.into();
        d.append_logs("t", &stream).unwrap();
    }
    d.logs.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
    let target = "/v1/logs/query?";
    let body = br#"{"bm25":"marigold","min_t":1,"max_t":1}"#;
    let view = f.query_view(&d, &f.tenants[0], 2, false, target, body).unwrap();
    let score = |db: &UnifiedDb| db.logs.bm25_search("t", "marigold", t, t, &[], 1).unwrap()[0].score;
    assert_eq!(score(&d), score(&view));

    d.logs.set_log_index_mode(None);
    let legacy = f.query_view(&d, &f.tenants[0], 2, false, target, body).unwrap();
    assert_eq!(legacy.logs.query("t", &LogQuery::default()).unwrap()[0].entries.len(), 1);
}

#[test]
fn fleet_source_reads_filter_exact_ids_before_snapshot_admission() {
    use serde_json::json;
    let dir = Dir::new();
    let bucket = MemBucket::new();
    let d = db(bucket.clone(), &dir, "w");
    let socket = TcpListener::bind("127.0.0.1:0").unwrap();
    let members = [("w", format!("http://{}", socket.local_addr().unwrap()))];
    let mut writer = Fleet::from_json(&config("w","writer",&members)).unwrap();
    Arc::get_mut(&mut writer).unwrap().max_snapshot_bytes = 2048;
    let mut rows = logs(1);
    let mut selected = rows[0].entries[0].clone();
    selected.line = r#"{"message":"needle"}"#.into();
    selected.fields.insert("empty", "");
    rows[0].entries[0].line = "large ".repeat(4096);
    rows[0].entries.push(selected.clone());
    rows[0].entries.push(selected);
    d.append_logs("t", &rows).unwrap();
    d.logs.set_log_index_mode(Some(log_object::LogIndexMode::Ranked));
    let hits = d.logs.bm25_search("t","needle",i64::MIN,i64::MAX,&[],1).unwrap();
    let id = hits[0].logical_id("t");
    let body = json!({"refs":[{"id":id,"t":"1"},{"id":"f".repeat(64),"t":1},{"id":id,"t":1}]}).to_string();
    let mask = query_mask("/v1/logs/read",body.as_bytes()).unwrap();
    assert_eq!(mask,2);
    let server = crate::server::HttpServer::new(d).with_fleet(writer).unwrap();
    let worker = std::thread::spawn(move || server.serve_listener(socket,Some(1)).unwrap());
    let f = Fleet::from_json(&config("g","gateway",&members)).unwrap();
    let view = f.query_view(&db(bucket,&dir,"g"), &f.tenants[0], mask, false, "/v1/logs/read?",body.as_bytes()).unwrap();
    assert_eq!(view.logs.query("t", &LogQuery::default()).unwrap()[0].entries.len(),1);
    let response = crate::server::dispatch(&view,"POST","/v1/logs/read","","t","",body.as_bytes());
    assert_eq!(response.status,200);
    let result: serde_json::Value = serde_json::from_slice(&response.body).unwrap();
    assert_eq!(result["entries"][0]["id"],id);
    assert_eq!(result["entries"][0]["fields"],json!({}));
    assert!(result["entries"][1].is_null());
    assert_eq!(result["entries"][2],result["entries"][0]);
    drop(f);
    worker.join().unwrap();
}

#[test]
fn strict_configuration_and_tenant_credentials() {
    let json = config("g", "gateway", &[("w", "http://127.0.0.1:1".into())]);
    let f = Fleet::from_json(&json).unwrap();
    assert!(f.authorize("Bearer tenant-key", None, false).is_ok());
    assert_eq!(
        f.authorize("Bearer tenant-key", Some("other"), false).err(),
        Some(403)
    );
    assert_eq!(
        f.authorize("Bearer peer-key", Some("t"), false).err(),
        Some(401)
    );
    assert_eq!(
        f.authorize("Bearer tenant-key", Some("t"), true).err(),
        Some(401)
    );
    assert!(f.authorize("Bearer peer-key", Some("t"), true).is_ok());
    let permits: Vec<_> = (0..4)
        .map(|_| f.admit(&f.tenants[0], false).unwrap())
        .collect();
    assert!(f.admit(&f.tenants[0], false).is_err());
    drop(permits);
    assert!(f.admit(&f.tenants[0], false).is_ok());
    for (from, to) in [
        ("peer_timeout_ms", "peer_timout_ms"),
        ("tenant-key", "peer-key"),
        ("\"writers\":[\"w\"]", "\"writers\":[\"missing\"]"),
        ("\"t\"", "\"../t\""),
    ] {
        assert!(
            Fleet::from_json(
                String::from_utf8(json.clone())
                    .unwrap()
                    .replace(from, to)
                    .as_bytes()
            )
            .is_err()
        );
    }
    assert!(Client::new("http://localhost/path", Duration::from_millis(1)).is_err());
}

#[test]
fn default_placement_requires_an_authorized_namespace() {
    use serde_json::json;

    let cfg = config_with_default("w", "writer", &[("w", "http://127.0.0.1:1".into())]);
    let parse = |cfg: &serde_json::Value| Fleet::from_json(&serde_json::to_vec(cfg).unwrap());
    let fleet = parse(&cfg).unwrap();
    let service = "Bearer service-key";
    let peer = "Bearer peer-key";
    let explicit = "Bearer tenant-key";
    for name in ["alpha", "beta"] {
        assert!(fleet.authorize(service, Some(name), false).is_ok());
        assert!(fleet.authorize(peer, Some(name), true).is_ok());
        assert!(fleet.authorize(explicit, Some(name), false).is_err());
        assert!(fleet.authorize(service, Some(name), true).is_err());
        assert!(fleet.authorize(peer, Some(name), false).is_err());
        assert!(fleet.authorize("Bearer unknown", Some(name), false).is_err());
    }
    let alpha = fleet.authorize(service, Some("alpha"), false).unwrap();
    let beta = fleet.authorize(service, Some("beta"), false).unwrap();
    let permit = fleet.admit(&alpha, true).unwrap();
    assert!(fleet.admit(&beta, true).is_err());
    assert!(fleet.admit(&fleet.tenants[0], true).is_ok());
    drop(permit);
    assert!(fleet.admit(&beta, true).is_ok());
    assert!(fleet.authorize(explicit, None, false).is_ok());
    assert!(fleet.authorize(service, Some("t"), false).is_err());
    for requested in [None, Some(""), Some("../escape")] {
        assert!(fleet.authorize(service, requested, false).is_err());
        assert!(fleet.authorize(peer, requested, true).is_err());
    }
    for (field, value) in [
        ("token", json!("peer-key")),
        ("token", json!("tenant-key")),
        ("id", json!("catch-all")),
        ("writers", json!(["unknown"])),
        ("archive_owners", json!(["w"])),
    ] {
        let mut bad = cfg.clone();
        bad["default_tenant"][field] = value;
        assert!(parse(&bad).is_err(), "{bad}");
    }
    let mut only_default = cfg;
    only_default.as_object_mut().unwrap().remove("tenants");
    let fleet = parse(&only_default).unwrap();
    assert_eq!(fleet.local_tenants().count(), 0);
    assert!(fleet.authorize(service, Some("alpha"), false).is_ok());
}

#[test]
fn live_two_writers_then_archive_without_discovery() {
    let dir = Dir::new();
    let bucket = MeteredStore::new(MemBucket::new());
    let listeners = [
        TcpListener::bind("127.0.0.1:0").unwrap(),
        TcpListener::bind("127.0.0.1:0").unwrap(),
    ];
    let members: Vec<_> = listeners
        .iter()
        .enumerate()
        .map(|(i, l)| {
            (
                if i == 0 { "w0" } else { "w1" },
                format!("http://{}", l.local_addr().unwrap()),
            )
        })
        .collect();
    let writers: Vec<_> = members
        .iter()
        .map(|(id, _)| db(bucket.clone(), &dir, id))
        .collect();
    let mut handles = Vec::new();
    for (i, l) in listeners.into_iter().enumerate() {
        writers[i].register_tenant("t").unwrap();
        writers[i]
            .append_metrics("t", &metric(i as i64, i as f64))
            .unwrap();
        writers[i].append_logs_owned("t", logs(i as i64)).unwrap();
        let server = crate::server::HttpServer::new(writers[i].clone())
            .with_fleet(Fleet::from_json(&config(members[i].0, "writer", &members)).unwrap())
            .unwrap();
        handles.push(std::thread::spawn(move || {
            server.serve_listener(l, Some(1)).unwrap()
        }));
    }
    let coordinator = db(bucket.clone(), &dir, "g");
    let fleet = Fleet::from_json(&config("g", "gateway", &members)).unwrap();
    let before = bucket.stats();
    for flushed in [false, true] {
        if flushed {
            for writer in &writers {
                writer.flush_all("t").unwrap();
            }
        }
        let view = fleet
            .query_view(&coordinator, &fleet.tenants[0], 3, false, "/v1/sql", b"")
            .unwrap();
        let rows = view.metrics.select("t", i64::MIN, i64::MAX, &[]).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].samples.len(), 2);
        assert_eq!(
            view.logs
                .query("t", &LogQuery::default())
                .unwrap()
                .iter()
                .map(|s| s.entries.len())
                .sum::<usize>(),
            2
        );
        // Repeated queries exercise manifest revisions and shared object caches.
        let again = fleet
            .query_view(&coordinator, &fleet.tenants[0], 3, false, "/v1/sql", b"")
            .unwrap();
        assert_eq!(
            again.metrics.select("t", 0, 1, &[]).unwrap()[0]
                .samples
                .len(),
            2
        );
    }
    let archive = fleet
        .query_view(&coordinator, &fleet.tenants[0], 3, true, "/v1/sql", b"")
        .unwrap();
    assert_eq!(
        archive.logs.query("t", &LogQuery::default()).unwrap()[0]
            .entries
            .len(),
        2
    );
    assert_eq!(bucket.stats().list, before.list);
    drop(fleet);
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn gateway_ownership_live_query_and_spoof_rejection_over_http() {
    let dir = Dir::new();
    let bucket = MemBucket::new();
    let writer_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let gateway_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let members = [(
        "w",
        format!("http://{}", writer_listener.local_addr().unwrap()),
    )];
    let writer = db(bucket.clone(), &dir, "w");
    let gateway = db(bucket, &dir, "g");
    let configured = |node, role| {
        let cfg = config_with_default(node, role, &members);
        Fleet::from_json(&serde_json::to_vec(&cfg).unwrap()).unwrap()
    };
    let wf = configured("w", "writer");
    let gf = configured("g", "gateway");
    let w = crate::server::HttpServer::new(writer.clone())
        .with_fleet(wf)
        .unwrap();
    let g = crate::server::HttpServer::new(gateway)
        .with_fleet(gf.clone())
        .unwrap();
    let url = format!("http://{}", gateway_listener.local_addr().unwrap());
    let wh = std::thread::spawn(move || w.serve_listener(writer_listener, Some(1)).unwrap());
    let gh = std::thread::spawn(move || g.serve_listener(gateway_listener, Some(2)).unwrap());
    let client = Client::new(&url, Duration::from_millis(300)).unwrap();
    let auth = [("Authorization", "Bearer tenant-key")];
    let r = client
        .request(
            "POST",
            "/v1/metrics/write",
            &auth,
            br#"{"series":[{"labels":{"__name__":"up"},"samples":[{"t":1000,"v":7}]}]}"#,
            1 << 20,
            false,
        )
        .unwrap();
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    assert_eq!(
        writer.metrics.select("t", 0, 1000, &[]).unwrap()[0].samples[0].v,
        7.0
    );
    assert!(
        writer
            .metrics
            .engine()
            .list_objects("t")
            .unwrap()
            .is_empty()
    );
    let r = client
        .request(
            "GET",
            "/api/v1/query?query=up&time=1",
            &auth,
            b"",
            1 << 20,
            true,
        )
        .unwrap();
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    assert!(String::from_utf8_lossy(&r.body).contains("\"7\""));
    let service = |name| [
        ("Authorization", "Bearer service-key"),
        ("X-Scope-OrgID", name),
    ];
    for (name, n) in [("alpha", 11), ("beta", 22)] {
        let body = serde_json::json!({"series":[{"labels":{"__name__":"up"},"samples":[{"t":1000,"v":n}]}]});
        let resp = client.request(
            "POST", "/v1/metrics/write", &service(name),
            &serde_json::to_vec(&body).unwrap(), 1 << 20, false,
        ).unwrap();
        assert_eq!(resp.status, 200, "{}", String::from_utf8_lossy(&resp.body));
    }
    for (name, n) in [("alpha", 11), ("beta", 22)] {
        assert_eq!(writer.metrics.select(name, 0, 1000, &[]).unwrap()[0].samples[0].v, n as f64);
        let resp = client.request(
            "GET", "/api/v1/query?query=up&time=1", &service(name), b"", 1 << 20, true,
        ).unwrap();
        assert_eq!(resp.status, 200, "{}", String::from_utf8_lossy(&resp.body));
        let body: serde_json::Value = serde_json::from_slice(&resp.body).unwrap();
        assert_eq!(body["data"]["result"][0]["value"], serde_json::json!([1, n.to_string()]));
    }
    let r = client
        .request(
            "GET",
            "/api/v1/query?query=up",
            &[
                ("Authorization", "Bearer tenant-key"),
                ("X-Scope-OrgID", "other"),
            ],
            b"",
            1 << 20,
            true,
        )
        .unwrap();
    assert_eq!(r.status, 403);
    let r = client.request(
        "GET", "/api/v1/query?query=up",
        &[("Authorization", "Bearer service-key"), ("X-Scope-OrgID", "alpha"), ("X-Tenant", "beta")],
        b"", 1 << 20, true,
    ).unwrap();
    assert_eq!(r.status, 400);
    drop(client);
    gh.join().unwrap();
    drop(gf);
    wh.join().unwrap();
}

#[test]
fn instant_and_range_batches_take_one_snapshot_per_writer() {
    use serde_json::{Value, json};

    let dir = Dir::new();
    let bucket = MemBucket::new();
    let listeners = ["w0", "w1"].map(|id| (id, TcpListener::bind("127.0.0.1:0").unwrap()));
    let members: Vec<_> = listeners
        .iter()
        .map(|(id, l)| (*id, format!("http://{}", l.local_addr().unwrap())))
        .collect();
    let mut workers = Vec::new();
    let mut writers = Vec::new();
    for (i, (id, listener)) in listeners.into_iter().enumerate() {
        let writer = db(bucket.clone(), &dir, id);
        let series = |name: &str, times: &[i64]| SeriesData {
            labels: vec![("__name__".into(), name.into()), ("host".into(), id.into())],
            samples: times
                .iter()
                .map(|&t| Sample {
                    t: t * 1000,
                    v: (t * (i as i64 + 1)) as f64,
                })
                .collect(),
        };
        writer
            .append_metrics(
                "t",
                &[
                    series("up", &[1, 8, 14, 19]),
                    series("events", &[1, 7, 8, 14, 19]),
                    series("unrelated", &(0..1024).collect::<Vec<_>>()),
                ],
            )
            .unwrap();
        // Fetching unrelated heads would exceed this writer's snapshot limit.
        let mut fleet = Fleet::from_json(&config(id, "writer", &members)).unwrap();
        Arc::get_mut(&mut fleet).unwrap().max_snapshot_bytes = 2048;
        let server = crate::server::HttpServer::new(writer.clone())
            .with_fleet(fleet)
            .unwrap();
        writers.push(writer);
        workers.push(std::thread::spawn(move || {
            server.serve_listener(listener, Some(1)).unwrap()
        }));
    }
    let fleet = Fleet::from_json(&config("g", "gateway", &members)).unwrap();
    let gateway = crate::server::HttpServer::new(db(bucket, &dir, "g"))
        .with_fleet(fleet.clone())
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = Client::new(
        &format!("http://{}", listener.local_addr().unwrap()),
        Duration::from_millis(250),
    )
    .unwrap();
    let worker = std::thread::spawn(move || gateway.serve_listener(listener, Some(1)).unwrap());
    let post = |path: &str, body: &Value| -> Value {
        let response = client
            .request(
                "POST",
                path,
                &[
                    ("Authorization", "Bearer tenant-key"),
                    ("Content-Type", "application/json"),
                ],
                &serde_json::to_vec(body).unwrap(),
                1 << 20,
                true,
            )
            .unwrap();
        assert_eq!(
            response.status,
            200,
            "{}",
            String::from_utf8_lossy(&response.body)
        );
        serde_json::from_slice(&response.body).unwrap()
    };
    let snapshots = || -> [u64; 2] {
        std::array::from_fn(|i| fleet.members[i].client.snapshot_requests.load(Ordering::Relaxed))
    };
    let queries = [
        ("load", "sum(up)", ["24", "42", "57"]),
        (
            "history",
            r#"sum(sum_over_time(events{host="w0"}[6s] offset 5s))"#,
            ["1", "15", "14"],
        ),
    ];
    let items = queries.map(|(id, query, _)| json!({"refId": id, "query": query}));
    for (path, window, range) in [
        ("/api/v1/query", json!({"time": 20}), false),
        ("/api/v1/query_range", json!({"start": 10, "end": 20, "step": 5}), true),
    ] {
        let mut body = window.clone();
        body["queries"] = json!(items);
        let before = snapshots();
        let batch = post("/api/v1/query_batch", &body);
        assert_eq!(snapshots(), before.map(|n| n + 1));
        let results = batch["results"].as_object().unwrap();
        assert_eq!(results.len(), queries.len());
        for (id, query, expected) in queries {
            let mut single = window.clone();
            single["query"] = json!(query);
            assert_eq!(results[id], post(path, &single), "{query}");
            let points = [10, 15, 20].into_iter().zip(expected).collect::<Vec<_>>();
            let row = if range {
                json!({"metric": {}, "values": points})
            } else {
                json!({"metric": {}, "value": points[2]})
            };
            assert_eq!(results[id]["data"]["result"], json!([row]), "{query}");
        }
        assert_eq!(snapshots(), before.map(|n| n + 1 + queries.len() as u64));
    }
    for writer in writers {
        writer.flush_metrics("t").unwrap();
    }
    let before = snapshots();
    let archive = post("/api/v1/query_batch?consistency=archive", &json!({"time":20, "queries":items}));
    for (id, _, expected) in queries {
        assert_eq!(archive["results"][id]["data"]["result"][0]["value"], json!([20, expected[2]]));
    }
    assert_eq!(snapshots(), before);
    drop(client);
    worker.join().unwrap();
    drop(fleet);
    for worker in workers {
        worker.join().unwrap();
    }
}

#[test]
fn loki_get_body_cannot_change_live_snapshot_pruning() {
    let dir = Dir::new();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let members = [("w", url.clone())];
    let writer = db(MemBucket::new(), &dir, "w");
    writer.append_logs_owned("t", logs(1)).unwrap();
    let server = crate::server::HttpServer::new(writer)
        .with_fleet(Fleet::from_json(&config("w", "writer", &members)).unwrap())
        .unwrap();
    let handle = std::thread::spawn(move || server.serve_listener(listener, Some(1)).unwrap());
    let client = Client::new(&url, Duration::from_millis(250)).unwrap();
    let target = "/loki/api/v1/query_range?query=%7Bapp%3D%22api%22%7D&end=1.0";
    let body = b"start=0.5";
    let headers = [
        ("Authorization", "Bearer tenant-key"),
        ("Content-Type", "application/x-www-form-urlencoded"),
    ];
    let get = client
        .request("GET", target, &headers, body, 1 << 20, true)
        .unwrap();
    assert_eq!(get.status, 200);
    assert!(String::from_utf8_lossy(&get.body).contains("row 1"));
    let post = client
        .request("POST", target, &headers, body, 1 << 20, true)
        .unwrap();
    assert_eq!(post.status, 200);
    let mut pos = 0;
    let value = parse_json_val(&post.body, &mut pos).unwrap();
    assert!(
        value.as_obj().unwrap()["data"].as_obj().unwrap()["result"]
            .as_arr()
            .unwrap()
            .is_empty()
    );
    drop(client);
    handle.join().unwrap();
}

#[test]
fn unreachable_live_owner_fails_closed_archive_remains_available() {
    let dir = Dir::new();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let members = [("w", format!("http://{}", listener.local_addr().unwrap()))];
    drop(listener);
    let f = Fleet::from_json(&config("g", "gateway", &members)).unwrap();
    let d = db(MemBucket::new(), &dir, "g");
    assert!(
        f.query_view(&d, &f.tenants[0], 1, false, "/api/v1/query?query=up", b"")
            .err()
            .unwrap()
            .contains("live query incomplete")
    );
    assert!(
        f.query_view(&d, &f.tenants[0], 1, true, "/api/v1/query?query=up", b"")
            .is_ok()
    );
}

#[test]
fn snapshot_prunes_before_copying_and_rejects_corruption() {
    let dir = Dir::new();
    let d = db(MemBucket::new(), &dir, "w");
    d.append_metrics("t", &metric(1000, 1.0)).unwrap();
    let mut other = metric(2000, 2.0);
    other[0].labels[0].1 = "other".into();
    d.append_metrics("t", &other).unwrap();
    d.append_logs_owned("t", logs(1)).unwrap();
    d.append_traces(
        "t",
        &[crate::traces::Span {
            trace_id: "00000000000000000000000000000001".into(),
            span_id: "0000000000000001".into(),
            parent_span_id: String::new(),
            name: "request".into(),
            kind: crate::traces::SpanKind::Server,
            start_ns: 1,
            end_ns: 2,
            status: crate::traces::StatusCode::Ok,
            status_message: String::new(),
            scope: String::new(),
            resource: vec![("service.name".into(), "api".into())],
            attributes: vec![],
            events: vec![],
            links: vec![],
        }],
    )
    .unwrap();
    let all = d
        .owned_snapshot("t", [0; 3], 7, &HeadFilter::default(), 1 << 20)
        .unwrap();
    let all = Snapshot::decode(
        &all.encode(&d.memory_budget(), 1 << 20).unwrap(),
        &d.memory_budget(),
        1 << 20,
    )
    .unwrap();
    let view = d.query_view("t", all);
    assert_eq!(
        view.traces
            .find_trace("t", "00000000000000000000000000000001")
            .unwrap()
            .unwrap()
            .spans
            .len(),
        1
    );
    assert_eq!(
        view.logs.query("t", &LogQuery::default()).unwrap()[0]
            .entries
            .len(),
        1
    );
    let trace_filter = HeadFilter::for_request("/api/traces/1", b"");
    assert_eq!(
        d.owned_snapshot("t", [0; 3], 4, &trace_filter, 1 << 20)
            .unwrap()
            .traces[0]
            .entries
            .len(),
        1
    );
    let trace_filter = HeadFilter::for_request("/api/traces/2", b"");
    assert!(
        d.owned_snapshot("t", [0; 3], 4, &trace_filter, 1 << 20)
            .unwrap()
            .traces
            .is_empty()
    );
    d.append_metrics("t", &metric(500, 0.5)).unwrap();
    let range = HeadFilter::for_request("/api/v1/query?query=up%5B5m%5D&time=1", b"");
    assert_eq!(
        d.owned_snapshot("t", [0; 3], 1, &range, 1 << 20)
            .unwrap()
            .metrics[0]
            .samples
            .len(),
        2
    );
    let filter = HeadFilter::for_request("/api/v1/query?query=up&time=1", b"");
    let snapshot = d.owned_snapshot("t", [0; 3], 1, &filter, 1 << 20).unwrap();
    assert_eq!(snapshot.metrics.len(), 1);
    assert_eq!(snapshot.metrics[0].samples.len(), 1);
    assert!(LabelMatcher::eq("__name__", "up").matches_labels(&snapshot.metrics[0].labels));
    let bytes = snapshot.encode(&d.memory_budget(), 1 << 20).unwrap();
    let decoded = Snapshot::decode(&bytes, &d.memory_budget(), 1 << 20).unwrap();
    assert_eq!(decoded.metrics, snapshot.metrics);
    assert!(Snapshot::decode(&bytes[..bytes.len() / 2], &d.memory_budget(), 1 << 20).is_err());
    assert!(Snapshot::decode(&bytes, &d.memory_budget(), 4).is_err());
    d.register_tenant("another").unwrap();
    let conditional = d
        .owned_snapshot("t", snapshot.revisions, 1, &filter, 1 << 20)
        .unwrap();
    assert!(conditional.objects[0].is_none());
    assert!(
        d.owned_snapshot("t", [0; 3], 3, &HeadFilter::default(), 1)
            .is_err()
    );
}

#[test]
fn snapshot_windows_preserve_latest_values_after_ordering_changes() {
    let dir = Dir::new();
    let d = db(MemBucket::new(), &dir, "w");
    for (t, v) in [(100, 1.), (200, 2.), (200, 3.), (300, 4.)] {
        d.append_metrics("t", &metric(t, v)).unwrap();
    }
    let samples = [Sample { t: 100, v: 1. }, Sample { t: 200, v: 2. }, Sample { t: 200, v: 3. }];
    for (window, expected) in [
        (r#""time":0.2"#, &samples[1..]),
        (r#""start":0.1,"end":0.2,"step":0.1"#, &samples[..]),
    ] {
        let body = format!(r#"{{{window},"queries":[{{"refId":"A","query":"up"}},{{"refId":"B","query":"other"}}]}}"#);
        let filter = HeadFilter::for_request("/api/v1/query_batch?now_ms=0", body.as_bytes());
        let snapshot = d.owned_snapshot("t", [0; 3], 1, &filter, 1 << 20).unwrap();
        assert_eq!(snapshot.metrics[0].samples, expected);
    }
    for stage in 0..3 {
        if stage == 1 {
            d.append_metrics("t", &metric(150, 5.)).unwrap();
        }
        if stage == 2 {
            d.append_metrics("t", &metric(200, 6.)).unwrap();
        }
        for time in [50, 150, 200, 300, 400] {
            let target = format!("/api/v1/query?query=up&time={}", time as f64 / 1000.);
            let filter = HeadFilter::for_request(&target, b"");
            let snapshot = d.owned_snapshot("t", [0; 3], 1, &filter, 1 << 20).unwrap();
            let expected = crate::promql::eval_range(
                &d.metrics,
                "t",
                &crate::promql::parse("up").unwrap(),
                time,
                time,
                1,
            )
            .unwrap();
            let view = d.query_view("t", snapshot);
            let actual = crate::promql::eval_range(
                &view.metrics,
                "t",
                &crate::promql::parse("up").unwrap(),
                time,
                time,
                1,
            )
            .unwrap();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn missing_object_is_an_error_instead_of_a_partial_log_result() {
    let dir = Dir::new();
    let bucket = MemBucket::new();
    let d = db(bucket.clone(), &dir, "w");
    d.append_logs_owned("t", logs(1)).unwrap();
    let object = d.flush_logs("t").unwrap().unwrap();
    bucket.delete(&object.key).unwrap();
    let snapshot = d
        .owned_snapshot("t", [0; 3], 2, &HeadFilter::default(), 1 << 20)
        .unwrap();
    assert!(
        d.query_view("t", snapshot)
            .logs
            .query("t", &LogQuery::default())
            .is_err()
    );
}

#[test]
fn concurrent_publications_cannot_overwrite_newer_metadata() {
    use crate::storage::{ObjectInfo, StoreError};
    use std::sync::{atomic::AtomicBool, mpsc};
    struct Gate {
        bucket: Arc<MemBucket>,
        first: AtomicBool,
        manifests: mpsc::Sender<()>,
        release: Mutex<mpsc::Receiver<()>>,
        uploads: mpsc::Sender<()>,
    }
    impl ObjectStore for Gate {
        fn get(&self, k: &str) -> Result<Vec<u8>, StoreError> {
            self.bucket.get(k)
        }
        fn get_range(&self, k: &str, o: u64, n: u64) -> Result<Vec<u8>, StoreError> {
            self.bucket.get_range(k, o, n)
        }
        fn put(&self, k: &str, v: &[u8]) -> Result<(), StoreError> {
            if k.contains("/_manifest/") {
                self.manifests.send(()).unwrap();
                if self.first.swap(false, Ordering::Relaxed) {
                    self.release
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_millis(500))
                        .unwrap();
                }
            } else {
                self.uploads.send(()).unwrap();
            }
            self.bucket.put(k, v)
        }
        fn list(&self, p: &str) -> Result<Vec<ObjectInfo>, StoreError> {
            self.bucket.list(p)
        }
        fn delete(&self, k: &str) -> Result<(), StoreError> {
            self.bucket.delete(k)
        }
        fn stat(&self, k: &str) -> Result<ObjectInfo, StoreError> {
            self.bucket.stat(k)
        }
    }
    let (tx, rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let (upload_tx, upload_rx) = mpsc::channel();
    let bucket = Arc::new(Gate {
        bucket: MemBucket::new(),
        first: AtomicBool::new(true),
        manifests: tx,
        release: Mutex::new(release_rx),
        uploads: upload_tx,
    });
    let dir = Dir::new();
    let d = db(bucket.clone(), &dir, "w");
    let write = |d: Arc<UnifiedDb>, t| {
        std::thread::spawn(move || {
            d.logs
                .engine()
                .write_object_summarized("t", "raw", b"x", t, t, 1, &HashSet::new())
                .unwrap()
        })
    };
    let first = write(d.clone(), 1);
    rx.recv_timeout(Duration::from_millis(100)).unwrap();
    upload_rx.recv_timeout(Duration::from_millis(100)).unwrap();
    let second = write(d.clone(), 2);
    upload_rx.recv_timeout(Duration::from_millis(100)).unwrap();
    assert!(
        rx.recv_timeout(Duration::from_millis(20)).is_err(),
        "second manifest bypassed publication serialization"
    );
    release_tx.send(()).unwrap();
    first.join().unwrap();
    second.join().unwrap();
    let manifest = bucket.get("logs/t/_manifest/w.json").unwrap();
    assert_eq!(
        storage::decode_manifest_doc(&manifest)
            .unwrap()
            .objects
            .len(),
        2
    );
}

#[test]
fn legacy_optional_index_hint_and_corrupt_manifest() {
    let bytes = br#"{"objects":[{"key":"logs/t/raw/w/object.tslog","level":"raw","minT":1,"maxT":2,"size":16}]}"#;
    let object = &storage::decode_manifest_doc(bytes).unwrap().objects[0];
    assert_eq!((object.idx_len, object.count_tail), (0, 0));
    assert!(storage::decode_manifest_doc(&bytes[..bytes.len() - 1]).is_err());
    assert!(storage::decode_manifest_doc(br#"{"objects":[{}]}"#).is_err());
}

#[test]
fn metrics_size_flush_detaches_without_waiting_for_the_periodic_worker() {
    let dir = Dir::new();
    let d = UnifiedDb::new_with_base_config(
        MemBucket::new(),
        dir.0.join("w"),
        EngineConfig {
            head_flush_bytes: 1,
            manifest_interval: 0,
            ..Default::default()
        },
        1 << 20,
    )
    .unwrap();
    d.append_metrics("t", &metric(1, 1.0)).unwrap();
    assert!(d.metrics.active_head_tenants().is_empty());
    d.flush_all("t").unwrap();
    assert_eq!(d.ingest_retained_bytes(), 0);
    assert_eq!(
        d.metrics.select("t", 0, 1, &[]).unwrap()[0].samples.len(),
        1
    );
}
