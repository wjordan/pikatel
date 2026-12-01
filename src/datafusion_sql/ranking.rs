//! Tenant-scoped table functions. Their k and search bounds define the relation;
//! ordinary SQL filters, limits, and joins operate on the returned hits.
use super::*;
use crate::{
    logs::ScoredLogHit,
    vectors::{CmpOp, VectorFilter, VectorSearchHit, VectorStore},
};
use datafusion::{
    arrow::{
        array::{Float32Array, MapBuilder},
        compute::cast,
    },
    catalog::{TableFunctionArgs, TableFunctionImpl, streaming::StreamingTable},
    physical_plan::streaming::PartitionStream,
};
use futures::TryStreamExt;

enum SearchStore {
    Logs(Arc<LogsStore>),
    Vectors(Arc<VectorStore>),
}

struct SearchFunction {
    store: SearchStore,
    tenant: String,
    memory: Arc<crate::resources::Budget>,
}

impl fmt::Debug for SearchFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self.store {
            SearchStore::Logs(_) => "search_logs",
            SearchStore::Vectors(_) => "search_vectors",
        })
    }
}

pub(super) fn register(ctx: &SessionContext, db: &UnifiedDb, tenant: &str) {
    for (name, store) in [
        ("search_logs", SearchStore::Logs(db.logs.clone())),
        ("search_vectors", SearchStore::Vectors(db.vectors.clone())),
    ] {
        ctx.register_udtf(
            name,
            Arc::new(SearchFunction {
                store,
                tenant: tenant.into(),
                memory: db.memory_budget(),
            }),
        );
    }
}

fn invalid(s: &str) -> DataFusionError {
    DataFusionError::Plan(s.to_owned())
}

fn text(expr: &Expr) -> DfResult<&str> {
    match expr {
        Expr::Literal(
            ScalarValue::Utf8(Some(v))
            | ScalarValue::Utf8View(Some(v))
            | ScalarValue::LargeUtf8(Some(v)),
            _,
        ) => Ok(v),
        _ => Err(invalid("expected a non-null text literal")),
    }
}

fn integer(expr: &Expr) -> DfResult<i64> {
    match expr {
        Expr::Literal(v, _) if v.data_type().is_integer() => match v.cast_to(&DataType::Int64)? {
            ScalarValue::Int64(Some(n)) => Ok(n),
            _ => Err(invalid("expected a non-null 64-bit integer")),
        },
        _ => Err(invalid("expected an integer literal")),
    }
}

fn count(expr: &Expr) -> DfResult<usize> {
    usize::try_from(integer(expr)?).map_err(|_| invalid("search k must be nonnegative"))
}

enum VectorQuery {
    Text(String),
    Ann(Vec<f32>),
}

fn vector_query(expr: &Expr) -> DfResult<VectorQuery> {
    if let Ok(q) = text(expr) {
        return Ok(VectorQuery::Text(q.to_owned()));
    }
    let Expr::Literal(ScalarValue::List(list), _) = expr else {
        return Err(invalid("search_vectors expects text or a numeric array"));
    };
    if list.is_null(0) {
        return Err(invalid("search vector must be non-null"));
    }
    let values = list.value(0);
    if values.is_empty() || !values.data_type().is_numeric() || values.null_count() > 0 {
        return Err(invalid(
            "search vector must contain one or more finite numbers",
        ));
    }
    let floats = cast(&values, &DataType::Float32)?;
    let floats = floats.as_any().downcast_ref::<Float32Array>().unwrap();
    if floats.null_count() != 0 || !floats.values().iter().all(|v| v.is_finite()) {
        return Err(invalid(
            "search vector contains a value outside the finite float32 range",
        ));
    }
    Ok(VectorQuery::Ann(floats.values().to_vec()))
}

fn canonical(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

impl TableFunctionImpl for SearchFunction {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let args = args.exprs();
        let tenant = self.tenant.clone();
        let search: Arc<dyn Fn() -> DfResult<Hits> + Send + Sync> = match &self.store {
            SearchStore::Logs(store) => {
                if !matches!(args.len(), 2 | 3 | 5 | 6) {
                    return Err(invalid(
                        "expected search_logs(query, k [, mode [, start_ns, end_ns [, service]]])",
                    ));
                }
                let query = text(&args[0])?.to_owned();
                let k = count(&args[1])?;
                let mode = args.get(2).map(text).transpose()?.unwrap_or("bm25");
                let hybrid = match mode {
                    "bm25" => false,
                    "hybrid" => true,
                    _ => return Err(invalid("search_logs mode must be 'bm25' or 'hybrid'")),
                };
                let (start, end) = if args.len() >= 5 {
                    (integer(&args[3])?, integer(&args[4])?)
                } else {
                    (i64::MIN, i64::MAX)
                };
                let labels = args
                    .get(5)
                    .map(text)
                    .transpose()?
                    .map(|s| LabelMatcher::eq("service", s))
                    .into_iter()
                    .collect::<Vec<_>>();
                let store = store.clone();
                Arc::new(move || {
                    let hits = if k == 0 || start > end {
                        Vec::new()
                    } else if hybrid {
                        store
                            .hybrid_search(&tenant, &query, start, end, &labels, k)
                            .map_err(|e| DataFusionError::Execution(e.to_string()))?
                    } else {
                        store
                            .bm25_search(&tenant, &query, start, end, &labels, k)
                            .map_err(|e| DataFusionError::Execution(e.to_string()))?
                    };
                    Ok(Hits::Logs(hits.into_iter()))
                })
            }
            SearchStore::Vectors(store) => {
                if !matches!(args.len(), 3 | 5) {
                    return Err(invalid(
                        "expected search_vectors(namespace, query, k [, filter_key, filter_value])",
                    ));
                }
                let ns = text(&args[0])?.to_owned();
                // The native API also accepts tenant-qualified names and normalizes punctuation.
                if !canonical(&tenant) || !canonical(&ns) {
                    return Err(invalid(
                        "vector tenant and namespace must use ASCII letters, digits, underscores or hyphens",
                    ));
                }
                let query = vector_query(&args[1])?;
                let k = count(&args[2])?;
                let filter = if args.len() == 5 {
                    Some(VectorFilter::CmpStr {
                        col: text(&args[3])?.into(),
                        op: CmpOp::Eq,
                        val: text(&args[4])?.into(),
                    })
                } else {
                    None
                };
                let store = store.clone();
                Arc::new(move || {
                    if !store.list_namespaces(&tenant).contains(&ns) {
                        return Err(invalid("unknown vector namespace"));
                    }
                    let handle = store
                        .get_or_create_tenant_namespace(&tenant, &ns, 0)
                        .map_err(DataFusionError::Execution)?;
                    let ns = handle.lock().unwrap();
                    let scores = match &query {
                        VectorQuery::Text(q) => ns.query_bm25(q, k, filter.as_ref()),
                        VectorQuery::Ann(v) => {
                            if v.len() != ns.dim {
                                return Err(invalid(&format!(
                                    "search vector has {} dimensions, namespace expects {}",
                                    v.len(),
                                    ns.dim
                                )));
                            }
                            ns.query_ann(v, k, 8, filter.as_ref())
                        }
                    };
                    let hits = scores
                        .into_iter()
                        .map(|(i, score)| VectorSearchHit {
                            id: ns.ids[i].clone(),
                            text: ns.texts[i].clone(),
                            attributes: ns.attrs[i].clone(),
                            score,
                        })
                        .collect::<Vec<_>>();
                    Ok(Hits::Vectors(hits.into_iter()))
                })
            }
        };
        let mut fields = match self.store {
            SearchStore::Logs(_) => vec![
                Field::new("timestamp", DataType::Int64, false),
                Field::new("line", DataType::Utf8, false),
                Field::new("service", DataType::Utf8, true),
                Field::new("level", DataType::Utf8, true),
            ],
            SearchStore::Vectors(_) => vec![
                Field::new("id", DataType::Utf8, false),
                Field::new("text", DataType::Utf8, false),
            ],
        };
        fields.push(Field::new(
            "attributes",
            attributes().finish().data_type().clone(),
            false,
        ));
        fields.push(Field::new("score", DataType::Float32, false));
        let schema = Arc::new(Schema::new(fields));
        let partition = RankedPartition {
            schema: schema.clone(),
            memory: self.memory.clone(),
            search,
        };
        let table = StreamingTable::try_new(schema, vec![Arc::new(partition)])?
            .with_sort_order(vec![datafusion::prelude::col("score").sort(false, false)]);
        Ok(Arc::new(table))
    }
}

enum Hits {
    Logs(std::vec::IntoIter<ScoredLogHit>),
    Vectors(std::vec::IntoIter<VectorSearchHit>),
}

fn attributes() -> MapBuilder<StringBuilder, StringBuilder> {
    MapBuilder::new(None, StringBuilder::new(), StringBuilder::new())
}

impl Hits {
    fn retained_bytes(&self) -> usize {
        match self {
            Self::Logs(rows) => rows
                .as_slice()
                .iter()
                .map(|hit| {
                    std::mem::size_of_val(hit)
                        + hit.entry.line.capacity()
                        + hit.entry.fields.heap_bytes()
                        + hit.labels.capacity() * std::mem::size_of::<(String, String)>()
                        + hit
                            .labels
                            .iter()
                            .map(|(k, v)| k.capacity() + v.capacity())
                            .sum::<usize>()
                })
                .sum(),
            Self::Vectors(rows) => rows
                .as_slice()
                .iter()
                .map(|hit| {
                    std::mem::size_of_val(hit)
                        + hit.id.capacity()
                        + hit.text.capacity()
                        + hit.attributes.capacity() * (1 + std::mem::size_of::<(String, String)>())
                        + hit
                            .attributes
                            .iter()
                            .map(|(k, v)| k.capacity() + v.capacity())
                            .sum::<usize>()
                })
                .sum(),
        }
    }

    fn next_batch(&mut self, schema: &SchemaRef) -> Option<DfResult<RecordBatch>> {
        let mut maps = attributes();
        let mut scores = Vec::new();
        let mut columns: Vec<ArrayRef> = match self {
            Self::Logs(iter) => {
                let mut timestamps = Vec::new();
                let (mut lines, mut services, mut levels) = (
                    StringBuilder::new(),
                    StringBuilder::new(),
                    StringBuilder::new(),
                );
                for hit in iter.take(BATCH_ROWS) {
                    timestamps.push(hit.entry.t);
                    lines.append_value(&hit.entry.line);
                    let lookup = |key| {
                        hit.labels
                            .iter()
                            .find(|(k, _)| k == key)
                            .map(|(_, v)| v.as_str())
                            .or_else(|| hit.entry.fields.get(key))
                    };
                    services.append_option(lookup("service"));
                    levels.append_option(lookup("level"));
                    for (key, value) in &hit.labels {
                        maps.keys().append_value(key);
                        maps.values().append_value(value);
                    }
                    for (key, value) in hit.entry.fields.iter() {
                        if !hit.labels.iter().any(|(k, _)| k == key) {
                            maps.keys().append_value(key);
                            maps.values().append_value(value);
                        }
                    }
                    maps.append(true).expect("one value per key");
                    scores.push(hit.score);
                }
                vec![
                    Arc::new(Int64Array::from(timestamps)),
                    Arc::new(lines.finish()),
                    Arc::new(services.finish()),
                    Arc::new(levels.finish()),
                ]
            }
            Self::Vectors(iter) => {
                let (mut ids, mut texts) = (StringBuilder::new(), StringBuilder::new());
                for hit in iter.take(BATCH_ROWS) {
                    ids.append_value(hit.id);
                    texts.append_value(hit.text);
                    for (k, v) in hit.attributes {
                        maps.keys().append_value(k);
                        maps.values().append_value(v);
                    }
                    maps.append(true).expect("one value per key");
                    scores.push(hit.score);
                }
                vec![Arc::new(ids.finish()), Arc::new(texts.finish())]
            }
        };
        if scores.is_empty() {
            return None;
        }
        columns.push(Arc::new(maps.finish()));
        columns.push(Arc::new(Float32Array::from(scores)));
        Some(RecordBatch::try_new(schema.clone(), columns).map_err(Into::into))
    }
}

struct RankedPartition {
    schema: SchemaRef,
    memory: Arc<crate::resources::Budget>,
    search: Arc<dyn Fn() -> DfResult<Hits> + Send + Sync>,
}

impl fmt::Debug for RankedPartition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RankedSearch")
    }
}

impl PartitionStream for RankedPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
        let search = self.search.clone();
        let schema = self.schema.clone();
        let budget = self.memory.clone();
        let stream = futures::stream::once(async move {
            let (mut hits, charge) = tokio::task::spawn_blocking(move || {
                let hits = search()?;
                let charge = budget
                    .reserve_reclaiming(hits.retained_bytes() as u64)
                    .map_err(|e| DataFusionError::ResourcesExhausted(e.to_string()))?;
                Ok::<_, DataFusionError>((hits, charge))
            })
            .await
            .map_err(|e| DataFusionError::Execution(e.to_string()))??;
            Ok::<_, DataFusionError>(futures::stream::iter(std::iter::from_fn(move || {
                let _keep_charge = &charge;
                hits.next_batch(&schema)
            })))
        })
        .try_flatten();
        Box::pin(RecordBatchStreamAdapter::new(self.schema.clone(), stream))
    }
}
