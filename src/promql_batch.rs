//! PromQL expressions sharing one tenant, evaluation window, and fleet view.

use crate::fleet::HeadSelection;
use crate::metrics::MetricsStore;
use crate::promql::{self, QueryWindow};
use crate::resources::QueryMemory;
use crate::server::{Body, STREAM_CHUNK, prom_error};
use serde::de::{self, MapAccess, SeqAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer};
use std::{collections::HashMap, fmt, marker::PhantomData, sync::Arc};

pub(crate) const PATH: &str = "/api/v1/query_batch";
const MAX_QUERIES: usize = 64;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Entry {
    ref_id: String,
    query: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(deserialize_with = "entries")]
    queries: Vec<Entry>,
    #[serde(default, deserialize_with = "parameter")]
    time: Option<String>,
    #[serde(default, deserialize_with = "parameter")]
    start: Option<String>,
    #[serde(default, deserialize_with = "parameter")]
    end: Option<String>,
    #[serde(default, deserialize_with = "parameter")]
    step: Option<String>,
}

// Serde also accepts positional arrays for structs. The API requires named JSON fields.
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Map<T>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for Map<T> {
            type Value = Object<T>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str("a JSON object") }
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                T::deserialize(MapAccessDeserializer::new(map)).map(Object)
            }
        }
        d.deserialize_map(Map(PhantomData))
    }
}

fn parameter<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Parameter { Text(String), Number(f64) }
    let value = match Parameter::deserialize(d)? {
        Parameter::Text(s) => s,
        Parameter::Number(n) => n.to_string(),
    };
    if value.trim().is_empty() { return Err(de::Error::custom("empty time parameter")); }
    if value.trim().parse::<f64>().is_ok_and(|n| !n.is_finite()) {
        return Err(de::Error::custom("time parameter must be finite"));
    }
    Ok(Some(value))
}

fn entries<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Entry>, D::Error> {
    struct Entries;
    impl<'de> Visitor<'de> for Entries {
        type Value = Vec<Entry>;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { write!(f, "1 to {MAX_QUERIES} queries") }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<Entry>, A::Error> {
            let mut entries: Vec<Entry> = Vec::new();
            while let Some(Object(entry)) = seq.next_element::<Object<Entry>>()? {
                if entries.len() == MAX_QUERIES {
                    return Err(de::Error::custom(format!("batch exceeds {MAX_QUERIES} queries")));
                }
                if entry.ref_id.trim().is_empty() || entry.query.trim().is_empty() {
                    return Err(de::Error::custom("refId and query must be nonempty"));
                }
                if entries.iter().any(|q| q.ref_id == entry.ref_id) {
                    return Err(de::Error::custom(format!("duplicate refId {:?}", entry.ref_id)));
                }
                entries.push(entry);
            }
            if entries.is_empty() { return Err(de::Error::custom("queries must be nonempty")); }
            Ok(entries)
        }
    }
    d.deserialize_seq(Entries)
}

#[derive(Debug)]
pub(crate) struct Batch {
    queries: Vec<Entry>,
    window: QueryWindow,
}

impl Batch {
    pub(crate) fn parse(body: &[u8], now_ms: i64) -> Result<Self, String> {
        let Object(request): Object<Request> = serde_json::from_slice(body).map_err(|e| e.to_string())?;
        let range = request.start.is_some() || request.end.is_some() || request.step.is_some();
        if range && request.time.is_some() {
            return Err("time cannot be combined with start, end, or step".into());
        }
        if range && request.step.is_none() { return Err("missing parameter \"step\"".into()); }
        let params: HashMap<_, _> = [("time", request.time), ("start", request.start), ("end", request.end), ("step", request.step)]
            .into_iter().filter_map(|(k, v)| v.map(|v| (k.to_owned(), v))).collect();
        let window = QueryWindow::parse(range, &params, || now_ms)?;
        Ok(Self { queries: request.queries, window })
    }

    pub(crate) fn head_selections(&self) -> Vec<HeadSelection> {
        self.queries.iter().filter_map(|entry| promql::parse(&entry.query).ok())
            .flat_map(|query| self.window.head_selections(&query)).collect()
    }

    pub(crate) fn evaluate(self, store: Arc<MetricsStore>, tenant: &str, memory: &QueryMemory) -> Body {
        let tenant = tenant.to_owned();
        let memory = memory.clone();
        Body::Stream(Box::new(move |sink| {
            sink.out.push_str("{\"results\":{");
            for (i, entry) in self.queries.into_iter().enumerate() {
                // Hold just this expression's workspace and rows while writing it to the shared sink.
                let item_memory = memory.scoped();
                let item = promql::parse_accounted(&entry.query, &item_memory)
                    .and_then(|query| promql::query_body(&store, &tenant, query, self.window, &item_memory));
                if i > 0 { sink.out.push(','); }
                crate::api_loki::json_str(&mut sink.out, &entry.ref_id);
                sink.out.push(':');
                match item {
                    Ok(Body::Stream(encode)) => encode(sink)?,
                    Ok(Body::Text(text)) => {
                        let mut rest = text.as_str();
                        while !rest.is_empty() {
                            let (chunk, tail) = rest.split_at(rest.floor_char_boundary(rest.len().min(STREAM_CHUNK)));
                            sink.out.push_str(chunk);
                            sink.flush()?;
                            rest = tail;
                        }
                    }
                    Err(e) => {
                        drop(item_memory);
                        let envelope = prom_error(e);
                        sink.out.push_str(std::str::from_utf8(&envelope.body).expect("JSON error body"));
                    }
                }
                sink.flush()?;
            }
            sink.out.push_str("}}");
            Ok(())
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::LabelMatcher;
    use crate::resources::Budget;
    use crate::server::collect;
    use crate::storage::{EngineConfig, MemBucket};
    use serde_json::{Value, json};

    #[test]
    fn validates_request_before_work_and_bounds_query_count() {
        let queries = json!([{"refId":"a", "query":"1"}]);
        for request in [
            json!({"queries":[]}), json!({"queries":null}), json!({"queries":[["a","1"]]}),
            json!({"queries":[{"refId":" ", "query":"1"}]}), json!({"queries":[{"refId":"A", "query":" "}]}),
            json!({"queries":[{"refId":"A", "query":"1"}, {"refId":"A", "query":"2"}]}),
            json!({"queries":queries, "time":null}), json!({"queries":queries, "time":{}}),
            json!({"queries":queries, "start":1, "end":2}), json!({"queries":queries, "start":1, "step":1}),
            json!({"queries":queries, "start":2, "end":1, "step":1}), json!({"queries":queries, "start":1, "end":2, "step":"0s"}),
            json!({"queries":queries, "start":0, "end":20000, "step":1}), json!({"queries":queries, "time":1, "start":1}),
            json!({"queries":queries, "tenant":"other"}), json!({"queries":[{"refId":"a", "query":"1", "time":3}]}),
        ] {
            assert!(Batch::parse(request.to_string().as_bytes(), 0).is_err(), "{request}");
        }
        for body in [r#"{"queries":[{"refId":"A","query":"1"}]} extra"#, r#"{"queries":[{"refId":"A","query":"1"}],"time":+}"#] {
            assert!(Batch::parse(body.as_bytes(), 0).is_err(), "{body}");
        }
        for count in [MAX_QUERIES, MAX_QUERIES + 1] {
            let queries: Vec<_> = (0..count).map(|i| json!({"refId":i.to_string(),"query":"up"})).collect();
            assert_eq!(Batch::parse(json!({"queries":queries}).to_string().as_bytes(), 0).is_ok(), count == MAX_QUERIES);
        }
    }

    #[test]
    fn union_prunes_each_selector_with_its_lookback_and_offset() {
        let body = br#"{"queries":[{"refId":"A","query":"last_sample"},{"refId":"B","query":"count_over_time(events[2m] offset 1m)"},{"refId":"C","query":"("}]}"#;
        let selections = Batch::parse(body, 600_000).unwrap().head_selections();
        assert_eq!(selections.len(), 2);
        let selected: Vec<_> = selections.iter().map(|s| (s.min_t, s.max_t, s.latest, s.matchers.clone())).collect();
        assert_eq!(selected, vec![
            (300_001, 600_000, true, vec![LabelMatcher::eq("__name__", "last_sample")]),
            (420_001, 540_000, false, vec![LabelMatcher::eq("__name__", "events")]),
        ]);
        let range = br#"{"start":500,"end":600,"step":5,"queries":[{"refId":"ok","query":"up"},{"refId":"bad","query":"events[1y]"}]}"#;
        let selectors = Batch::parse(range, 0).unwrap().head_selections();
        assert_eq!(selectors.len(), 1);
        assert_eq!(selectors[0].matchers, [LabelMatcher::eq("__name__", "up")]);
    }

    #[test]
    fn each_expression_releases_its_workspace_before_the_next() {
        let store = Arc::new(MetricsStore::new(MemBucket::new(), EngineConfig::default(), 4 << 20));
        let budget = Budget::new(10_000);
        let memory = QueryMemory::new(budget.clone());
        let expensive = " ".repeat(512) + "3";
        let request = json!({"queries":[
            {"refId":"a", "query":"1"}, {"refId":"big", "query":expensive}, {"refId":"b\n\"", "query":"2"}
        ]});
        let batch = Batch::parse(request.to_string().as_bytes(), 42_123).unwrap();
        let Body::Stream(encode) = batch.evaluate(store, "t", &memory) else { panic!("expected streamed batch") };
        let result: Value = serde_json::from_str(&collect(encode, Some(&memory)).unwrap()).unwrap();
        let results = &result["results"];
        assert_eq!(results["a"]["data"]["result"], json!([42.123, "1"]));
        assert_eq!(results["big"]["errorType"], "unavailable");
        assert_eq!(results["b\n\""]["data"]["result"], json!([42.123, "2"]));
        drop(memory);
        assert_eq!(budget.used(), 0);
    }
}
