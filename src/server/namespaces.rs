use crate::vectors::{ByovRecordInput, CmpOp, VectorFilter, VectorRank, VectorStore};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;

fn vector(value: &Value) -> Result<Vec<f32>, String> {
    let items = value
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or("expected a nonempty vector")?;
    items
        .iter()
        .map(|v| {
            v.as_f64()
                .map(|n| n as f32)
                .filter(|n| n.is_finite())
                .ok_or_else(|| "vector elements must be finite numbers".into())
        })
        .collect()
}

#[derive(Deserialize)]
struct Batch {
    #[serde(alias = "rows")]
    upserts: Vec<Record>,
}

#[derive(Deserialize)]
struct Record {
    id: Value,
    vector: Option<Value>,
    #[serde(alias = "_msg")]
    text: Option<String>,
    #[serde(default)]
    attributes: HashMap<String, Value>,
}

pub(super) fn upsert(
    store: &VectorStore,
    tenant: &str,
    ns: &str,
    body: &[u8],
) -> Result<String, String> {
    let batch: Batch = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    let mut records = Vec::with_capacity(batch.upserts.len());
    for record in batch.upserts {
        let id = match record.id {
            Value::String(id) => id,
            Value::Number(n) => n.to_string(),
            _ => return Err("id must be a string or number".into()),
        };
        let mut attributes = HashMap::new();
        for (key, value) in record.attributes {
            let text = match value {
                Value::String(s) => s,
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                _ => continue,
            };
            attributes.insert(key, text);
        }
        let text = record
            .text
            .or_else(|| {
                ["text", "body", "title"]
                    .iter()
                    .find_map(|k| attributes.get(*k).cloned())
            })
            .unwrap_or_default();
        records.push(ByovRecordInput {
            id,
            text,
            attributes,
            vector: record.vector.as_ref().map(vector).transpose()?,
        });
    }
    let (inserted, updated) = store.upsert_for_tenant(tenant, ns, records)?;
    Ok(
        json!({"status":"ok", "tenant":tenant, "inserted":inserted, "updated_tombstones":updated,
        "active_rows":store.active_rows_for_tenant(tenant, ns)?})
        .to_string(),
    )
}

fn filter(value: &Value) -> Result<VectorFilter, String> {
    let terms = value.as_array().ok_or("expected a filter array")?;
    let (first, rest) = terms.split_first().ok_or("empty filter")?;
    let name = first
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("expected a filter field or operator")?;
    if name.eq_ignore_ascii_case("and") || name.eq_ignore_ascii_case("or") {
        let children = match rest {
            [Value::Array(list)] if list.first().is_none_or(Value::is_array) => list.as_slice(),
            inline => inline,
        };
        if children.is_empty() {
            return Err("and/or filters require at least one child".into());
        }
        let children = children.iter().map(filter).collect::<Result<_, _>>()?;
        return Ok(if name.eq_ignore_ascii_case("and") {
            VectorFilter::And(children)
        } else {
            VectorFilter::Or(children)
        });
    }
    if name.eq_ignore_ascii_case("not") {
        let [child] = rest else {
            return Err("not requires one filter".into());
        };
        return Ok(VectorFilter::Not(Box::new(filter(child)?)));
    }
    let [Value::String(op), rhs] = rest else {
        return Err("expected [field, operator, value]".into());
    };
    let col = name.to_owned();
    let operand = || rhs.as_str().ok_or("expected a string filter operand");
    let op = match op.to_ascii_lowercase().as_str() {
        "in" => {
            let items = rhs.as_array().ok_or("in requires a list of strings")?;
            let vals = items
                .iter()
                .map(|v| v.as_str().map(str::to_owned).ok_or("in requires strings"))
                .collect::<Result<_, _>>()?;
            return Ok(VectorFilter::InList { col, vals });
        }
        "glob" | "like" => {
            return Ok(VectorFilter::Like {
                col,
                pattern: operand()?.replace('*', "%"),
            });
        }
        "regex" | "~" => {
            return Ok(VectorFilter::Regex {
                col,
                pattern: operand()?.to_owned(),
            });
        }
        "eq" | "=" | "==" => CmpOp::Eq,
        "noteq" | "!=" => CmpOp::Ne,
        "gt" | ">" => CmpOp::Gt,
        "gte" | ">=" => CmpOp::Ge,
        "lt" | "<" => CmpOp::Lt,
        "lte" | "<=" => CmpOp::Le,
        _ => return Err(format!("unknown filter operator {op}")),
    };
    match rhs {
        Value::Number(n) => Ok(VectorFilter::CmpNum {
            col,
            op,
            val: n.as_f64().ok_or("invalid numeric operand")?,
        }),
        Value::String(s) => Ok(VectorFilter::CmpStr {
            col,
            op,
            val: s.clone(),
        }),
        Value::Bool(b) => Ok(VectorFilter::CmpStr {
            col,
            op,
            val: b.to_string(),
        }),
        _ => Err("comparison requires a scalar operand".into()),
    }
}

#[derive(Deserialize)]
struct Query {
    rank_by: Option<(String, String, Value)>,
    vector: Option<Value>,
    query: Option<String>,
    semantic: Option<String>,
    filters: Option<Value>,
    top_k: Option<usize>,
}

pub(super) fn query(
    store: &VectorStore,
    tenant: &str,
    ns: &str,
    body: &[u8],
) -> Result<String, String> {
    let req: Query = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    let predicate = req.filters.as_ref().map(filter).transpose()?;
    let embed_text = |text: &str| -> Result<Vec<f32>, String> {
        let model = store
            .embedder()
            .ok_or_else(|| "semantic search requires --embed-model-dir".to_string())?;
        let mut buf = vec![0.0f32; model.dim];
        model.embed_str(text, &mut buf);
        Ok(buf)
    };
    let v;
    let rank = match (&req.rank_by, &req.vector, &req.query, &req.semantic) {
        (Some((col, op, value)), None, None, None)
            if col == "vector" && op.eq_ignore_ascii_case("ann") =>
        {
            v = vector(value)?;
            VectorRank::Ann(&v, 8)
        }
        (Some((col, op, value)), None, None, None)
            if matches!(col.as_str(), "text" | "_msg") && op.eq_ignore_ascii_case("bm25") =>
        {
            VectorRank::Bm25(value.as_str().ok_or("BM25 requires query text")?)
        }
        (Some((col, op, value)), None, None, None)
            if matches!(col.as_str(), "text" | "_msg") && op.eq_ignore_ascii_case("semantic") =>
        {
            let text = value.as_str().ok_or("semantic ranking requires query text")?;
            v = embed_text(text)?;
            VectorRank::Ann(&v, 8)
        }
        (None, Some(value), None, None) => {
            v = vector(value)?;
            VectorRank::Ann(&v, 8)
        }
        (None, None, Some(q), None) => VectorRank::Bm25(q),
        (None, None, None, Some(q)) => {
            v = embed_text(q)?;
            VectorRank::Ann(&v, 8)
        }
        (None, None, None, None) => VectorRank::FilterOnly,
        _ => return Err("expected one ANN vector, semantic, or BM25 text ranking".into()),
    };
    let mut rows = store.query_for_tenant(
        tenant,
        ns,
        rank,
        req.top_k.unwrap_or(10),
        predicate.as_ref(),
    )?;
    for h in &mut rows {
        h.score = ((h.score as f64 * 10000.).round_ties_even() / 10000.) as f32;
    }
    #[derive(serde::Serialize)]
    struct Response {
        rows: Vec<crate::vectors::VectorSearchHit>,
    }
    serde_json::to_string(&Response { rows }).map_err(|e| e.to_string())
}
