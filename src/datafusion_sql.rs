//! Experimental SQL execution over the native signal readers.
use crate::{
    logs::{BlockPlan, LogEntry, LogQuery, LogsStore},
    metrics::{LabelMatcher, MatchOp, MetricsStore, SeriesData},
    resources::QueryMemory,
    db::UnifiedDb,
    sql_addon::{SqlError, SqlResponse},
    traces::entry_to_span,
};
use async_trait::async_trait;
use datafusion::{
    arrow::{
        array::{Array, ArrayRef, Float64Array, Int64Array, StringArray, StringBuilder},
        datatypes::{DataType, Field, Schema, SchemaRef},
        record_batch::{RecordBatch, RecordBatchOptions},
        util::display::{ArrayFormatter, FormatOptions},
    },
    catalog::{MemoryCatalogProvider, SchemaProvider, Session, TableProvider},
    common::{DataFusionError, Result as DfResult, ScalarValue, tree_node::TreeNodeRecursion},
    datasource::TableType,
    execution::{
        SendableRecordBatchStream, SessionStateDefaults, TaskContext,
        disk_manager::{DiskManagerBuilder, DiskManagerMode},
        memory_pool::GreedyMemoryPool,
        runtime_env::RuntimeEnvBuilder,
        session_state::SessionStateBuilder,
    },
    logical_expr::{Expr, Operator, TableProviderFilterPushDown},
    physical_expr::{EquivalenceProperties, PhysicalExpr},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
        execution_plan::{Boundedness, EmissionType},
        stream::RecordBatchStreamAdapter,
    },
    prelude::{SessionConfig, SessionContext},
    sql::sqlparser::{
        ast::{self, Visit, Visitor},
        dialect::GenericDialect,
        parser::Parser,
    },
};
use futures::StreamExt;
use std::{
    borrow::Cow,
    collections::{BTreeSet, HashMap, VecDeque},
    fmt,
    ops::ControlFlow,
    sync::{Arc, Mutex, OnceLock},
    time::Instant,
};

const BATCH_ROWS: usize = 4096;
static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();

mod ranking;
mod text_filter;

fn error(status: u16, e: impl fmt::Display) -> SqlError {
    let message = e.to_string();
    let status = if message.to_ascii_lowercase().contains("resource")
        && message.to_ascii_lowercase().contains("exhaust")
    {
        503
    } else {
        status
    };
    SqlError { status, message }
}

fn statement(sql: &str) -> Result<ast::Statement, SqlError> {
    let mut statements = Parser::parse_sql(&GenericDialect {}, sql).map_err(|e| error(400, e))?;
    if statements.len() != 1 {
        return Err(error(400, "expected one read-only SQL query"));
    }
    let s = statements.remove(0);
    fn read_only(s: &ast::Statement) -> bool {
        match s {
            ast::Statement::Query(_)
            | ast::Statement::ShowTables { .. }
            | ast::Statement::ShowColumns { .. } => true,
            ast::Statement::Explain { statement, .. } => read_only(statement),
            _ => false,
        }
    }
    if !read_only(&s) {
        return Err(error(400, "only read-only SELECT queries are supported"));
    }
    Ok(s)
}

/// Includes every signal referenced by joins, subqueries and CTEs in a fleet snapshot.
pub(crate) fn signal_mask(sql: &str) -> Option<u8> {
    #[derive(Default)]
    struct Signals(u8);
    impl Visitor for Signals {
        type Break = ();

        fn pre_visit_table_factor(&mut self, table: &ast::TableFactor) -> ControlFlow<()> {
            let (name, function) = match table {
                ast::TableFactor::Table { name, args, .. } => (name, args.is_some()),
                ast::TableFactor::Function { name, .. } => (name, true),
                _ => return ControlFlow::Continue(()),
            };
            if function {
                // Regular and LATERAL table functions resolve names through different
                // planner paths. Vectors are outside the fleet's owner snapshots.
                for part in &name.0 {
                    if let Some(id) = part.as_ident() {
                        if id.value.eq_ignore_ascii_case("search_vectors") {
                            return ControlFlow::Break(());
                        }
                        if id.value.eq_ignore_ascii_case("search_logs") {
                            self.0 |= 2;
                        }
                    }
                }
            } else if let Some(id) = name.0.last().and_then(|part| part.as_ident()) {
                self.0 |= match id.value.to_ascii_lowercase().as_str() {
                    "metrics" => 1,
                    "logs" => 2,
                    "traces" => 4,
                    _ => 0,
                };
            }
            ControlFlow::Continue(())
        }
    }
    let mut signals = Signals::default();
    statement(sql).ok()?.visit(&mut signals).continue_value()?;
    Some(if signals.0 == 0 { 7 } else { signals.0 })
}

pub(crate) fn query(db: &UnifiedDb, tenant: &str, sql: &str) -> Result<SqlResponse, SqlError> {
    let start = Instant::now();
    statement(sql)?;
    let runtime = RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("SQL runtime")
    });
    runtime.block_on(async {
        let env = db
            .datafusion_runtime
            .get_or_init(|| {
                let env = RuntimeEnvBuilder::new()
                    .with_memory_pool(Arc::new(GreedyMemoryPool::new(
                        (db.resources().limits().memory_bytes / 4) as usize,
                    )))
                    .with_disk_manager_builder(
                        DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
                    )
                    .build_arc()
                    .map_err(|e| e.to_string())?;
                Ok(Arc::new(SqlRuntime {
                    env,
                    catalog: crate::cache::ObjectCache::with_budget(
                        16 << 20,
                        db.resources().cache().clone(),
                    ),
                }))
            })
            .as_ref()
            .map_err(|e| error(500, e))?
            .clone();
        // File formats and external table factories are unrelated to the native stores.
        let state = SessionStateBuilder::new()
            .with_config(
                SessionConfig::new()
                    .with_target_partitions(1)
                    .with_information_schema(true),
            )
            .with_runtime_env(env.env.clone())
            .with_expr_planners(SessionStateDefaults::default_expr_planners())
            .with_scalar_functions(SessionStateDefaults::default_scalar_functions())
            .with_aggregate_functions(SessionStateDefaults::default_aggregate_functions())
            .with_window_functions(SessionStateDefaults::default_window_functions())
            .build();
        let ctx = SessionContext::new_with_state(state);
        ranking::register(&ctx, db, tenant);
        let catalog = Arc::new(MemoryCatalogProvider::new());
        datafusion::catalog::CatalogProvider::register_schema(
            catalog.as_ref(),
            "public",
            Arc::new(SignalSchema {
                logs: db.logs.clone(),
                metrics: db.metrics.clone(),
                traces: db.traces.clone(),
                tenant: tenant.into(),
                memory: db.memory_budget(),
                catalog: env.catalog.clone(),
                tables: Mutex::new(HashMap::new()),
            }),
        )
        .map_err(|e| error(500, e))?;
        ctx.register_catalog("datafusion", catalog);
        ctx.register_udf(text_filter::has_word());
        let frame = ctx.sql(sql).await.map_err(|e| error(400, e))?;
        let columns = frame
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        let mut stream = frame.execute_stream().await.map_err(|e| error(500, e))?;
        let mut rows = Vec::new();
        let memory = QueryMemory::new(db.memory_budget());
        let opts = FormatOptions::default();
        while let Some(batch) = stream.next().await {
            let batch = batch.map_err(|e| {
                let status = if matches!(e.find_root(), DataFusionError::Plan(_)) { 400 } else { 500 };
                error(status, e)
            })?;
            let fs = batch
                .columns()
                .iter()
                .map(|a| ArrayFormatter::try_new(a.as_ref(), &opts))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| error(500, e))?;
            let nulls: Vec<_> = batch.columns().iter().map(|a| a.logical_nulls()).collect();
            for row in 0..batch.num_rows() {
                let mut cells = Vec::with_capacity(batch.num_columns());
                for (nulls, f) in nulls.iter().zip(&fs) {
                    let cell = if nulls.as_ref().is_some_and(|n| n.is_null(row)) {
                        None
                    } else {
                        Some(f.value(row).to_string())
                    };
                    memory
                        .charge(
                            std::mem::size_of::<Option<String>>()
                                + cell.as_ref().map_or(0, String::len),
                        )
                        .map_err(|e| error(503, e))?;
                    cells.push(cell);
                }
                memory
                    .charge(2 * std::mem::size_of_val(&cells))
                    .map_err(|e| error(503, e))?;
                rows.push(cells);
            }
        }
        Ok(SqlResponse {
            columns,
            rows,
            wall_ms: start.elapsed().as_secs_f64() * 1000.,
            memory: Some(memory),
        })
    })
}

pub(crate) struct SqlRuntime {
    pub env: Arc<datafusion::execution::runtime_env::RuntimeEnv>,
    pub catalog: Arc<crate::cache::ObjectCache>,
}

struct SignalSchema {
    logs: Arc<LogsStore>,
    metrics: Arc<MetricsStore>,
    traces: Arc<crate::traces::TracesStore>,
    tenant: String,
    memory: Arc<crate::resources::Budget>,
    catalog: Arc<crate::cache::ObjectCache>,
    tables: Mutex<HashMap<String, Arc<OnceLock<Result<Arc<dyn TableProvider>, String>>>>>,
}
impl fmt::Debug for SignalSchema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SignalSchema")
            .field("tenant", &self.tenant)
            .finish()
    }
}
#[async_trait]
impl SchemaProvider for SignalSchema {
    fn table_names(&self) -> Vec<String> {
        vec!["logs".into(), "metrics".into(), "traces".into()]
    }
    fn table_exist(&self, name: &str) -> bool {
        matches!(name, "logs" | "metrics" | "traces")
    }
    async fn table_type(&self, name: &str) -> DfResult<Option<TableType>> {
        Ok(self.table_exist(name).then_some(TableType::Base))
    }
    async fn table(&self, name: &str) -> DfResult<Option<Arc<dyn TableProvider>>> {
        let source = match name {
            "logs" => Source::Logs(self.logs.clone()),
            "metrics" => Source::Metrics(self.metrics.clone()),
            "traces" => Source::Spans(self.traces.clone()),
            _ => return Ok(None),
        };
        let (tenant, memory, catalog) = (
            self.tenant.clone(),
            self.memory.clone(),
            self.catalog.clone(),
        );
        let cell = self
            .tables
            .lock()
            .unwrap()
            .entry(name.into())
            .or_default()
            .clone();
        let table = tokio::task::spawn_blocking(move || {
            cell.get_or_init(|| {
                let mut names: BTreeSet<String> = match &source {
                    Source::Metrics(s) => s.sql_label_names(&tenant, &catalog)?,
                    Source::Logs(s) => s.sql_field_names(&tenant, &catalog)?,
                    Source::Spans(s) => s
                        .logs_store()
                        .sql_field_names(&tenant, &catalog)?
                        .into_iter()
                        .map(|n| {
                            n.strip_prefix(crate::traces::ATTR_PREFIX)
                                .unwrap_or(&n)
                                .to_owned()
                        })
                        .collect(),
                };
                names.retain(|n| !n.starts_with('\u{1}'));
                Ok::<_, String>(Arc::new(SignalTable {
                    schema: schema(&source, &names),
                    source,
                    tenant,
                    memory,
                }) as Arc<dyn TableProvider>)
            })
            .clone()
        })
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?
        .map_err(DataFusionError::Execution)?;
        Ok(Some(table))
    }
}

#[derive(Clone)]
enum Source {
    Logs(Arc<LogsStore>),
    Metrics(Arc<MetricsStore>),
    Spans(Arc<crate::traces::TracesStore>),
}
impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Logs(_) => "logs",
            Self::Metrics(_) => "metrics",
            Self::Spans(_) => "traces",
        })
    }
}

fn schema(source: &Source, names: &BTreeSet<String>) -> SchemaRef {
    let fixed: &[(&str, DataType)] = match source {
        Source::Logs(_) => &[
            ("timestamp", DataType::Int64),
            ("t", DataType::Int64),
            ("_time", DataType::Utf8),
            ("_msg", DataType::Utf8),
            ("line", DataType::Utf8),
            ("service", DataType::Utf8),
            ("level", DataType::Utf8),
        ],
        Source::Metrics(_) => &[
            ("timestamp", DataType::Int64),
            ("t", DataType::Int64),
            ("value", DataType::Float64),
            ("v", DataType::Float64),
            ("name", DataType::Utf8),
            ("__name__", DataType::Utf8),
        ],
        Source::Spans(_) => &[
            ("start_ns", DataType::Int64),
            ("end_ns", DataType::Int64),
            ("duration_ns", DataType::Int64),
            ("trace_id", DataType::Utf8),
            ("span_id", DataType::Utf8),
            ("parent_span_id", DataType::Utf8),
            ("name", DataType::Utf8),
            ("service", DataType::Utf8),
            ("status", DataType::Utf8),
            ("kind", DataType::Utf8),
        ],
    };
    let mut fields: Vec<Field> = fixed
        .iter()
        .map(|(n, t)| Field::new(*n, t.clone(), true))
        .collect();
    for n in names {
        if !fields.iter().any(|f| f.name() == n) {
            fields.push(Field::new(n, DataType::Utf8, true));
        }
    }
    Arc::new(Schema::new(fields))
}

#[derive(Debug)]
struct SignalTable {
    source: Source,
    schema: SchemaRef,
    tenant: String,
    memory: Arc<crate::resources::Budget>,
}
#[async_trait]
impl TableProvider for SignalTable {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn table_type(&self) -> TableType {
        TableType::Base
    }
    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        Ok(filters
            .iter()
            .map(|e| match pushed(&self.source, e) {
                Some(Push::Word(_) | Push::Substring(_)) => TableProviderFilterPushDown::Exact,
                Some(_) => TableProviderFilterPushDown::Inexact,
                None => TableProviderFilterPushDown::Unsupported,
            })
            .collect())
    }
    async fn scan(
        &self,
        _: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let schema = Arc::new(
            self.schema.project(
                &projection
                    .cloned()
                    .unwrap_or_else(|| (0..self.schema.fields().len()).collect()),
            )?,
        );
        Ok(Arc::new(SignalExec {
            source: self.source.clone(),
            tenant: self.tenant.clone(),
            schema: schema.clone(),
            filters: filters.to_vec(),
            limit,
            memory: self.memory.clone(),
            props: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Incremental,
                Boundedness::Bounded,
            )),
        }))
    }
}

#[derive(Debug)]
struct SignalExec {
    source: Source,
    tenant: String,
    schema: SchemaRef,
    filters: Vec<Expr>,
    limit: Option<usize>,
    memory: Arc<crate::resources::Budget>,
    props: Arc<PlanProperties>,
}
impl DisplayAs for SignalExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SignalScan: {:?}, columns={:?}, filters={:?}, limit={:?}",
            self.source,
            self.schema
                .fields()
                .iter()
                .map(|f| f.name())
                .collect::<Vec<_>>(),
            self.filters,
            self.limit
        )
    }
}
impl ExecutionPlan for SignalExec {
    fn name(&self) -> &str {
        "SignalScan"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }
    fn with_new_children(
        self: Arc<Self>,
        _: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DfResult<TreeNodeRecursion>,
    ) -> DfResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn execute(&self, _: usize, _: Arc<TaskContext>) -> DfResult<SendableRecordBatchStream> {
        let state = ScanState {
            source: self.source.clone(),
            tenant: self.tenant.clone(),
            schema: self.schema.clone(),
            query: native_query(&self.source, &self.filters),
            remaining: self.limit.unwrap_or(usize::MAX),
            plan: None,
            block: 0,
            pending: VecDeque::new(),
            series: VecDeque::new(),
            initialized: false,
            head: false,
            memory: QueryMemory::new(self.memory.clone()),
        };
        let stream = futures::stream::unfold(Some(state), |state| async move {
            let mut state = state?;
            // Native readers are blocking; storage I/O must not occupy an async executor worker.
            match tokio::task::spawn_blocking(move || {
                let batch = state.next_batch();
                (state, batch)
            })
            .await
            {
                Ok((state, Ok(Some(batch)))) => Some((Ok(batch), Some(state))),
                Ok((_, Ok(None))) => None,
                Ok((_, Err(e))) => Some((Err(e), None)),
                Err(e) => Some((Err(DataFusionError::Execution(e.to_string())), None)),
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            stream,
        )))
    }
}

#[derive(Debug)]
enum Push {
    Time(Operator, i64),
    Label(String, String),
    Word(String),
    Substring(String),
}
fn pushed(source: &Source, expr: &Expr) -> Option<Push> {
    if let (Source::Logs(_), Expr::ScalarFunction(f)) = (source, expr) {
        return text_filter::pushed(f);
    }
    let Expr::BinaryExpr(b) = expr else {
        return None;
    };
    let (col, op, val) = match (&*b.left, &*b.right) {
        (Expr::Column(c), Expr::Literal(v, _)) => (&c.name, b.op, v),
        (Expr::Literal(v, _), Expr::Column(c)) => (&c.name, b.op.swap()?, v),
        _ => return None,
    };
    let time = match source {
        Source::Spans(_) => col == "start_ns",
        _ => matches!(col.as_str(), "t" | "timestamp"),
    };
    if time
        && matches!(
            op,
            Operator::Eq | Operator::Gt | Operator::GtEq | Operator::Lt | Operator::LtEq
        )
    {
        if let ScalarValue::Int64(Some(v)) = val {
            return Some(Push::Time(op, *v));
        }
    }
    if matches!(source, Source::Metrics(_))
        && op == Operator::Eq
        && !matches!(col.as_str(), "t" | "timestamp" | "value" | "v")
    {
        if let ScalarValue::Utf8(Some(v)) | ScalarValue::Utf8View(Some(v)) = val {
            return Some(Push::Label(
                if col == "name" {
                    "__name__".into()
                } else {
                    col.clone()
                },
                v.clone(),
            ));
        }
    }
    None
}
fn native_query(source: &Source, filters: &[Expr]) -> LogQuery {
    let mut q = LogQuery { limit: 0, ..Default::default() };
    for f in filters {
        match pushed(source, f) {
            Some(Push::Time(op, t)) => match op {
                Operator::Eq => {
                    q.min_t = q.min_t.max(t);
                    q.max_t = q.max_t.min(t);
                }
                Operator::Gt => q.min_t = q.min_t.max(t.saturating_add(1)),
                Operator::GtEq => q.min_t = q.min_t.max(t),
                Operator::Lt => q.max_t = q.max_t.min(t.saturating_sub(1)),
                Operator::LtEq => q.max_t = q.max_t.min(t),
                _ => {}
            },
            Some(Push::Label(name, value)) => q.matchers.push(LabelMatcher {
                name,
                op: MatchOp::Eq,
                value,
            }),
            Some(Push::Word(needle)) => q.line_words.push(needle),
            Some(Push::Substring(needle)) => q.line_contains.push(needle),
            None => {}
        }
    }
    q
}

enum Row {
    Log(Arc<crate::metrics::Labels>, LogEntry),
    Span(Box<crate::traces::Span>),
}
fn log_row(source: &Source, labels: Arc<crate::metrics::Labels>, e: LogEntry) -> Row {
    if matches!(source, Source::Spans(_)) {
        Row::Span(Box::new(entry_to_span(&labels, &e)))
    } else {
        Row::Log(labels, e)
    }
}
impl Source {
    fn logs(&self) -> Option<&LogsStore> {
        match self {
            Self::Logs(s) => Some(s),
            Self::Spans(s) => Some(s.logs_store()),
            _ => None,
        }
    }
}
struct ScanState {
    source: Source,
    tenant: String,
    schema: SchemaRef,
    query: LogQuery,
    remaining: usize,
    plan: Option<BlockPlan>,
    block: usize,
    pending: VecDeque<Row>,
    series: VecDeque<(
        Arc<crate::metrics::Labels>,
        std::vec::IntoIter<crate::metrics::Sample>,
    )>,
    initialized: bool,
    head: bool,
    memory: QueryMemory,
}
impl ScanState {
    fn metric_batch(&mut self) -> DfResult<Option<RecordBatch>> {
        let mut samples = Vec::with_capacity(BATCH_ROWS.min(self.remaining));
        let mut labels = Vec::new();
        while samples.len() < BATCH_ROWS.min(self.remaining) {
            let Some((series_labels, iter)) = self.series.front_mut() else {
                break;
            };
            let start = samples.len();
            samples.extend(iter.by_ref().take(BATCH_ROWS.min(self.remaining) - start));
            labels.push((start..samples.len(), series_labels.clone()));
            if iter.len() == 0 {
                self.series.pop_front();
            }
        }
        let n = samples.len();
        if n == 0 {
            return Ok(None);
        }
        self.remaining -= n;
        let arrays: Vec<ArrayRef> = self
            .schema
            .fields()
            .iter()
            .map(|field| match field.data_type() {
                DataType::Int64 => {
                    Arc::new(Int64Array::from_iter_values(samples.iter().map(|s| s.t))) as ArrayRef
                }
                DataType::Float64 => {
                    Arc::new(Float64Array::from_iter_values(samples.iter().map(|s| s.v)))
                        as ArrayRef
                }
                _ => {
                    let mut array = StringBuilder::with_capacity(n, n * 16);
                    let key = if field.name() == "name" {
                        "__name__"
                    } else {
                        field.name()
                    };
                    for (range, labels) in &labels {
                        let value = labels
                            .iter()
                            .find(|(k, _)| k == key)
                            .map(|(_, v)| v.as_str());
                        for _ in range.clone() {
                            array.append_option(value);
                        }
                    }
                    Arc::new(array.finish()) as ArrayRef
                }
            })
            .collect();
        RecordBatch::try_new_with_options(
            self.schema.clone(),
            arrays,
            &RecordBatchOptions::new().with_row_count(Some(n)),
        )
        .map(Some)
        .map_err(Into::into)
    }

    fn next_batch(&mut self) -> DfResult<Option<RecordBatch>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        let fail = |e: String| DataFusionError::Execution(e);
        let q = &self.query;
        if q.min_t > q.max_t {
            return Ok(None);
        }
        let fields: Vec<_> = self
            .schema
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();
        let projection = if matches!(self.source, Source::Spans(_))
            || fields.iter().any(|f| matches!(*f, "_msg" | "line"))
        {
            None
        } else {
            Some(fields.as_slice())
        };
        if !self.initialized {
            self.initialized = true;
            match &self.source {
                Source::Metrics(store) => {
                    let series = store
                        .select_accounted(&self.tenant, q.min_t, q.max_t, &q.matchers, &self.memory)
                        .map_err(|e| fail(e.to_string()))?;
                    self.series
                        .extend(series.into_iter().map(|SeriesData { labels, samples }| {
                            (Arc::new(labels), samples.into_iter())
                        }));
                }
                _ => {
                    self.plan = Some(
                        self.source
                            .logs()
                            .unwrap()
                            .plan_blocks(&self.tenant, q)
                            .map_err(|e| fail(e.to_string()))?,
                    )
                }
            }
        }
        if matches!(self.source, Source::Metrics(_)) {
            return self.metric_batch();
        }
        while self.pending.is_empty() {
            let Some(store) = self.source.logs() else {
                return Ok(None);
            };
            let plan = self.plan.as_mut().unwrap();
            if self.block < plan.blocks.len() {
                let labels = Arc::new(plan.blocks[self.block].labels.clone());
                let needed: Vec<_> = projection
                    .into_iter()
                    .flatten()
                    .copied()
                    .filter(|c| {
                        !matches!(*c, "timestamp" | "t" | "_time")
                            && !labels.iter().any(|(k, _)| k == c)
                    })
                    .collect();
                let rows = store
                    .read_block_fields(plan, self.block, projection.map(|_| needed.as_slice()))
                    .map_err(fail)?;
                self.block += 1;
                self.pending.extend(
                    rows.into_iter()
                        .map(|r| log_row(&self.source, labels.clone(), r)),
                );
            } else if !self.head {
                self.head = true;
                let mut failure = None;
                let mut last_labels: Option<Arc<crate::metrics::Labels>> = None;
                store.visit_head(&self.tenant, q, |labels, e| {
                    if failure.is_some() || self.pending.len() >= self.remaining {
                        return;
                    }
                    if let Err(e) = self
                        .memory
                        .charge(e.line.len() + e.fields.heap_bytes() + 256)
                    {
                        failure = Some(e);
                        return;
                    }
                    let arc = last_labels.get_or_insert_with(|| Arc::new(labels.clone()));
                    if arc.as_ref() != labels {
                        *arc = Arc::new(labels.clone());
                    }
                    self.pending
                        .push_back(log_row(&self.source, arc.clone(), e.clone()));
                });
                if let Some(e) = failure {
                    return Err(fail(e));
                }
            } else {
                return Ok(None);
            }
        }
        let n = self.pending.len().min(BATCH_ROWS).min(self.remaining);
        let rows: Vec<_> = self.pending.drain(..n).collect();
        self.remaining -= n;
        let arrays: Vec<ArrayRef> = self
            .schema
            .fields()
            .iter()
            .map(|field| match field.data_type() {
                DataType::Int64 => Arc::new(Int64Array::from(
                    rows.iter()
                        .map(|r| match r {
                            Row::Log(_, e) => Some(e.t),
                            Row::Span(s) => Some(match field.name().as_str() {
                                "end_ns" => s.end_ns,
                                "duration_ns" => s.duration_ns(),
                                _ => s.start_ns,
                            }),
                        })
                        .collect::<Vec<_>>(),
                )) as ArrayRef,
                _ => Arc::new(StringArray::from_iter(
                    rows.iter().map(|r| cell(r, field.name())),
                )) as ArrayRef,
            })
            .collect();
        RecordBatch::try_new_with_options(
            self.schema.clone(),
            arrays,
            &RecordBatchOptions::new().with_row_count(Some(n)),
        )
        .map(Some)
        .map_err(Into::into)
    }
}
fn cell<'a>(row: &'a Row, col: &str) -> Option<Cow<'a, str>> {
    match row {
        Row::Span(s) => match col {
            "trace_id" => Some(Cow::Borrowed(&s.trace_id)),
            "span_id" => Some(Cow::Borrowed(&s.span_id)),
            "parent_span_id" | "parent_id" => Some(Cow::Borrowed(&s.parent_span_id)),
            "name" => Some(Cow::Borrowed(&s.name)),
            "duration" => Some(Cow::Owned(s.duration_ns().to_string())),
            "status_message" => Some(Cow::Borrowed(&s.status_message)),
            "scope" => Some(Cow::Borrowed(&s.scope)),
            "events" => Some(Cow::Owned(crate::otlp::events_json(&s.events))),
            "links" => Some(Cow::Owned(crate::otlp::links_json(&s.links))),
            "status" => Some(Cow::Borrowed(s.status.as_str())),
            "kind" => Some(Cow::Borrowed(s.kind.as_str())),
            _ => s
                .resource
                .iter()
                .chain(&s.attributes)
                .find(|(k, _)| {
                    k == if col == "service" {
                        "service.name"
                    } else {
                        col
                    }
                })
                .map(|(_, v)| Cow::Borrowed(v.as_str())),
        },
        Row::Log(labels, e) => match col {
            "_time" => Some(Cow::Owned(crate::logs::format_rfc3339_ns(e.t))),
            "_msg" | "line" => Some(Cow::Borrowed(&e.line)),
            _ => labels
                .iter()
                .find(|(k, _)| k == col)
                .map(|(_, v)| Cow::Borrowed(v.as_str()))
                .or_else(|| e.fields.get(col).map(Cow::Borrowed)),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        logs::{FieldsBuilder, StreamData},
        metrics::{Sample, SeriesData},
        storage::{EngineConfig, MemBucket},
    };
    pub(super) fn db(name: &str) -> (UnifiedDb, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("df-sql-{name}-{}", std::process::id()));
        (
            UnifiedDb::new_with_base_config(
                MemBucket::new(),
                &dir,
                EngineConfig {
                    head_flush_bytes: 0,
                    ..Default::default()
                },
                1 << 20,
            )
            .unwrap(),
            dir,
        )
    }
    pub(super) fn rows(db: &UnifiedDb, sql: &str) -> Vec<Vec<Option<String>>> {
        db.query_sql("t", sql)
            .unwrap_or_else(|e| panic!("{sql}: {}", e.message))
            .rows
    }
    #[test]
    fn metrics_filters_and_aggregates_match_before_and_after_flush() {
        let (db, dir) = db("metrics");
        db.append_metrics(
            "t",
            &[SeriesData {
                labels: vec![
                    ("__name__".into(), "queue".into()),
                    ("host".into(), "a".into()),
                ],
                samples: [1., 3., 2.]
                    .iter()
                    .enumerate()
                    .map(|(i, v)| Sample { t: i as i64, v: *v })
                    .collect(),
            }],
        )
        .unwrap();
        for flushed in [false, true] {
            if flushed {
                db.flush_all("t").unwrap();
            }
            assert_eq!(
                rows(&db, "SELECT value FROM metrics ORDER BY value DESC LIMIT 1"),
                vec![vec![Some("3.0".into())]]
            );
            assert_eq!(
                rows(
                    &db,
                    "SELECT SUM(value), COUNT(*) FROM metrics WHERE timestamp >= 1"
                ),
                vec![vec![Some("5.0".into()), Some("2".into())]]
            );
            assert_eq!(
                rows(
                    &db,
                    "SELECT host, AVG(value) FROM metrics WHERE name = 'queue' GROUP BY host"
                ),
                vec![vec![Some("a".into()), Some("2.0".into())]]
            );
            assert_eq!(
                rows(&db, "SELECT COUNT(*) FROM metrics WHERE name = 'absent'"),
                vec![vec![Some("0".into())]]
            );
            assert!(rows(&db, "SELECT * FROM metrics LIMIT 0").is_empty());
        }
        assert_eq!(
            rows(&db, "SELECT value + 1 AS shifted FROM metrics GROUP BY shifted ORDER BY shifted"),
            vec![vec![Some("2.0".into())], vec![Some("3.0".into())], vec![Some("4.0".into())]]
        );
        assert!(
            db.query_sql("other", "SELECT * FROM metrics")
                .unwrap()
                .rows
                .is_empty()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn logs_ctes_joins_projection_and_limit_preserve_rows() {
        let (db, dir) = db("logs");
        for (t, value) in [(0, ""), (1, "wanted"), (2, "later")] {
            let mut fields = FieldsBuilder::default();
            fields.push("actor.name", value);
            db.append_logs_owned(
                "t",
                vec![StreamData {
                    labels: vec![("service".into(), "api".into())],
                    entries: vec![LogEntry {
                        t,
                        line: format!(r#"{{"actor":{{"name":"{value}"}}}}"#),
                        fields: fields.finish().0,
                    }],
                }],
            )
            .unwrap();
            db.flush_all("t").unwrap();
        }
        assert_eq!(
            rows(
                &db,
                "SELECT timestamp, \"actor.name\" FROM logs WHERE timestamp >= 1 AND \"actor.name\" = 'wanted' LIMIT 1"
            ),
            vec![vec![Some("1".into()), Some("wanted".into())]]
        );
        assert_eq!(
            rows(
                &db,
                "SELECT \"actor.name\", NULL FROM logs WHERE timestamp = 0"
            ),
            vec![vec![Some("".into()), None]]
        );
        assert_eq!(
            rows(
                &db,
                "WITH x AS (SELECT timestamp FROM logs) SELECT COUNT(*) FROM x a JOIN x b ON a.timestamp = b.timestamp"
            ),
            vec![vec![Some("3".into())]]
        );
        assert_eq!(
            rows(
                &db,
                "SELECT service, COUNT(*) FROM logs GROUP BY service HAVING COUNT(*) > 1"
            ),
            vec![vec![Some("api".into()), Some("3".into())]]
        );
        assert!(!rows(&db, "EXPLAIN SELECT _msg FROM logs LIMIT 1").is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn traces_are_spans_and_aggregates_are_not_search_summaries() {
        let (db, dir) = db("traces");
        let spans: Vec<_> = (1..=3)
            .map(|i| crate::traces::Span {
                trace_id: "0123456789abcdef0123456789abcdef".into(),
                span_id: format!("{i:016x}"),
                parent_span_id: String::new(),
                name: format!("span{i}"),
                kind: crate::traces::SpanKind::Server,
                start_ns: 1000,
                end_ns: 1000 + i * 1000,
                status: crate::traces::StatusCode::Ok,
                status_message: String::new(),
                scope: String::new(),
                resource: vec![("service.name".into(), "api".into())],
                attributes: vec![],
                events: vec![],
                links: vec![],
            })
            .collect();
        db.append_traces("t", &spans).unwrap();
        for flushed in [false, true] {
            if flushed {
                db.flush_all("t").unwrap();
            }
            assert_eq!(
                rows(&db, "SELECT COUNT(*), SUM(duration_ns) FROM traces"),
                vec![vec![Some("3".into()), Some("6000".into())]]
            );
            assert_eq!(rows(&db, "SELECT span_id FROM traces LIMIT 1").len(), 1);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn source_pruning_and_limits_reduce_object_bytes() {
        use crate::storage::{MeteredStore, ObjectStore};
        let dir = std::env::temp_dir().join(format!("df-pruning-{}", std::process::id()));
        let bucket = MeteredStore::new(MemBucket::new());
        let db = UnifiedDb::new_with_base_config(
            bucket.clone(),
            &dir,
            EngineConfig {
                head_flush_bytes: 0,
                ..Default::default()
            },
            0,
        )
        .unwrap();
        for i in 0..3 {
            db.append_metrics(
                "t",
                &[SeriesData {
                    labels: vec![("__name__".into(), "queue".into())],
                    samples: vec![Sample {
                        t: i * 1000,
                        v: i as f64,
                    }],
                }],
            )
            .unwrap();
            db.append_logs_owned(
                "t",
                vec![StreamData {
                    labels: vec![],
                    entries: vec![LogEntry {
                        t: i,
                        line: "abcdefgh".repeat(100),
                        fields: Default::default(),
                    }],
                }],
            )
            .unwrap();
            db.flush_all("t").unwrap();
        }
        db.query_sql("t", "SELECT * FROM metrics LIMIT 0").unwrap();
        db.query_sql("t", "SELECT * FROM logs LIMIT 0").unwrap();
        let before = bucket.stats().get_bytes;
        assert_eq!(
            rows(
                &db,
                "SELECT SUM(value) FROM metrics WHERE timestamp >= 2000"
            ),
            vec![vec![Some("2.0".into())]]
        );
        let narrow = bucket.stats().get_bytes - before;
        let before = bucket.stats().get_bytes;
        assert_eq!(
            rows(&db, "SELECT SUM(value) FROM metrics"),
            vec![vec![Some("3.0".into())]]
        );
        let full = bucket.stats().get_bytes - before;
        assert!(
            narrow < full,
            "metric window read {narrow} bytes; full scan read {full}"
        );
        let before = bucket.stats().get_bytes;
        assert_eq!(rows(&db, "SELECT _msg FROM logs LIMIT 1").len(), 1);
        let limited = bucket.stats().get_bytes - before;
        let before = bucket.stats().get_bytes;
        assert_eq!(rows(&db, "SELECT _msg FROM logs").len(), 3);
        let full = bucket.stats().get_bytes - before;
        assert!(
            limited < full,
            "log LIMIT read {limited} bytes; full scan read {full}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn catalog_binds_columns_to_their_actual_tables_and_preserves_wildcards() {
        let (db, dir) = db("catalog");
        db.ingest_ndjson(
            "t",
            b"{\"service\":\"api\",\"total\":\"log-value\",\"actor\":{\"name\":\"alice\"}}\n",
        )
        .unwrap();
        db.append_metrics(
            "t",
            &[SeriesData {
                labels: vec![
                    ("__name__".into(), "queue".into()),
                    ("host".into(), "a".into()),
                ],
                samples: vec![Sample { t: 1, v: 3. }],
            }],
        )
        .unwrap();
        for flushed in [false, true] {
            if flushed {
                db.flush_all("t").unwrap();
            }
            assert_eq!(
                rows(&db, "SELECT host FROM metrics CROSS JOIN logs"),
                vec![vec![Some("a".into())]]
            );
            assert_eq!(
                rows(
                    &db,
                    "SELECT SUM(m.value) AS total, l.total AS source_total FROM metrics m CROSS JOIN logs l GROUP BY l.total"
                ),
                vec![vec![Some("3.0".into()), Some("log-value".into())]]
            );
            let before = db.query_sql("t", "SELECT * FROM logs").unwrap().columns;
            let filtered = db
                .query_sql("t", "SELECT * FROM logs WHERE total = 'log-value'")
                .unwrap()
                .columns;
            assert_eq!(before, filtered);
            assert!(before.contains(&"actor.name".into()));
            assert_eq!(
                db.query_sql("t", "SELECT absent FROM logs")
                    .err()
                    .unwrap()
                    .status,
                400
            );
            assert!(!rows(&db, "SHOW TABLES").is_empty());
            assert_eq!(
                rows(&db, "WITH logs AS (SELECT 42 AS n) SELECT n FROM logs"),
                vec![vec![Some("42".into())]]
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn old_objects_discover_message_fields_and_new_head_fields_refresh() {
        let (db, dir) = db("legacy-catalog");
        let mut raw = log_object::store_view::RawBuilder::default();
        raw.push(&[], 1, br#"{"legacy":{"field":"value"}}"#, &[])
            .unwrap();
        let object = raw.finish(3).unwrap().unwrap();
        db.logs
            .engine()
            .write_object_raw("t", crate::storage::LEVEL_RAW, &object.data, 1, 1, 0)
            .unwrap();
        assert_eq!(
            rows(&db, "SELECT \"legacy.field\" FROM logs"),
            vec![vec![Some("value".into())]]
        );
        db.ingest_ndjson("t", b"{\"new_field\":\"fresh\"}\n")
            .unwrap();
        assert!(
            db.query_sql("t", "SELECT * FROM logs LIMIT 0")
                .unwrap()
                .columns
                .contains(&"new_field".into())
        );
        db.flush_all("t").unwrap();
        assert!(
            db.query_sql("t", "SHOW COLUMNS FROM logs")
                .unwrap()
                .rows
                .iter()
                .any(|r| r.iter().any(|v| v.as_deref() == Some("new_field")))
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn expressions_windows_subqueries_and_set_operations() {
        let (db, dir) = db("expressions");
        assert_eq!(
            rows(
                &db,
                "SELECT lower('API'), regexp_replace('host-12', '[0-9]+', 'X'), char_length('日本'), abs(-3)"
            ),
            vec![vec![
                Some("api".into()),
                Some("host-X".into()),
                Some("2".into()),
                Some("3".into())
            ]]
        );
        assert_eq!(
            rows(
                &db,
                "SELECT date_bin(INTERVAL '1 minute', TIMESTAMP '2026-11-13 12:34:56', TIMESTAMP '1970-01-01 00:00:00')"
            ),
            vec![vec![Some("2026-11-13T12:34:00".into())]]
        );
        db.append_metrics(
            "t",
            &[SeriesData {
                labels: vec![("__name__".into(), "queue".into())],
                samples: vec![Sample { t: 1, v: 2. }, Sample { t: 2, v: 4. }],
            }],
        )
        .unwrap();
        assert_eq!(
            rows(
                &db,
                "SELECT timestamp, SUM(value) OVER (ORDER BY timestamp ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), ROW_NUMBER() OVER (ORDER BY timestamp) FROM metrics ORDER BY timestamp"
            ),
            vec![
                vec![Some("1".into()), Some("2.0".into()), Some("1".into())],
                vec![Some("2".into()), Some("6.0".into()), Some("2".into())]
            ]
        );
        assert_eq!(
            rows(
                &db,
                "SELECT value FROM metrics WHERE value > (SELECT AVG(value) FROM metrics) UNION ALL SELECT 9 ORDER BY value"
            ),
            vec![vec![Some("4.0".into())], vec![Some("9.0".into())]]
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ranked_logs_apply_native_bounds_before_k_and_sql_filters_after_k() {
        let (db, dir) = db("ranked-logs");
        for (tenant, service, t, line) in [
            ("t", "api", 1, "timeout"),
            ("t", "worker", 2, "timeout timeout"),
            ("t", "api", 3, "timeout in database"),
            ("other", "api", 3, "timeout on private host"),
        ] {
            db.append_logs_owned(tenant, vec![StreamData {
                labels: vec![("service".into(), service.into()), ("zone".into(), "east".into())],
                entries: vec![LogEntry { t, line: line.into(), fields: Default::default() }],
            }]).unwrap();
        }
        for (labels, field_service) in [(vec![], "field-only"), (vec![("service".into(), "api".into())], "shadowed")] {
            db.append_logs_owned("t", vec![StreamData {
                labels, entries: vec![LogEntry { t: 4, line: "timeout".into(), fields: [("service", field_service)].into() }],
            }]).unwrap();
        }
        for flush in [false, true] {
            if flush { db.flush_all("t").unwrap(); }
            let q = "SELECT line, attributes['zone'], score > 0 FROM search_logs('timeout', 1, 'bm25', 2, 3, 'api')";
            assert_eq!(rows(&db, q), vec![vec![Some("timeout in database".into()), Some("east".into()), Some("true".into())]]);
            assert_eq!(rows(&db, "SELECT COUNT(*) FROM search_logs('timeout', 100)"), vec![vec![Some("5".into())]]);
            for mode in ["bm25", "hybrid"] {
                let lookup = |service| rows(&db, &format!("SELECT service FROM search_logs('timeout', 1, '{mode}', 4, 4, '{service}')"));
                assert_eq!(lookup("field-only"), vec![vec![Some("field-only".into())]]);
                assert_eq!(lookup("api"), vec![vec![Some("api".into())]]);
                assert!(lookup("shadowed").is_empty());
            }
            assert!(rows(&db, "SELECT line FROM search_logs('timeout', 1, 'hybrid', 1, 1) WHERE service = 'worker'").is_empty());
        }
        assert_eq!(signal_mask("WITH hits AS (SELECT * FROM search_logs('timeout', 1)) SELECT * FROM hits JOIN metrics ON true"), Some(3));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn vector_search_supports_numeric_arrays_words_and_scoped_top_k() {
        use crate::vectors::ByovRecordInput;
        let (db, dir) = db("ranked-vectors");
        for (tenant, id, vec, env) in [
            ("t", "aligned", [1., 0.], "prod"),
            ("t", "perpendicular", [0., 1.], "dev"),
            ("other", "private", [1., 0.], "prod"),
        ] {
            db.vectors.upsert_for_tenant(tenant, "docs", vec![ByovRecordInput {
                id: id.into(), vector: Some(vec.to_vec()), text: "database timeout".into(),
                attributes: HashMap::from([("env".into(), env.into())]),
            }]).unwrap();
        }
        assert_eq!(rows(&db, "SELECT id, attributes['env'] FROM search_vectors('docs', ARRAY[1, 0], 1) ORDER BY score DESC"),
                   vec![vec![Some("aligned".into()), Some("prod".into())]]);
        assert_eq!(rows(&db, "SELECT id FROM search_vectors('docs', [1.0, 0.0], 1, 'env', 'dev')"),
                   vec![vec![Some("perpendicular".into())]]);
        assert_eq!(rows(&db, "SELECT COUNT(*) FROM search_vectors('docs', 'database', 9223372036854775807)"),
                   vec![vec![Some("2".into())]]);
        assert!(rows(&db, "SELECT id FROM search_vectors('docs', 'missingterm', 1)").is_empty());
        let budget = db.memory_budget();
        let held = budget.reserve(budget.limit() - budget.used() - 128).unwrap();
        let count = "SELECT COUNT(*) FROM search_vectors('docs', 'database', 2)";
        assert_eq!(db.query_sql("t", count).err().expect("ranked hits exceed budget").status, 503);
        drop(held);
        assert_eq!(rows(&db, count), vec![vec![Some("2".into())]]);
        for q in [
            "SELECT * FROM search_vectors('other.docs', 'database', 1)",
            "SELECT * FROM search_vectors('unknown', [1, 0], 1)",
            "SELECT * FROM search_vectors('docs', [1], 1)",
            "SELECT * FROM search_vectors('docs', [1, NULL], 1)",
            "SELECT * FROM search_vectors('docs', [CAST('NaN' AS REAL), 0], 1)",
            "SELECT * FROM search_vectors('docs', [1, 0], -1)",
        ] {
            let err = db.query_sql("t", q).err().expect(q);
            assert_eq!(err.status, 400, "{q}: {}", err.message);
        }
        assert_eq!(signal_mask("SELECT * FROM search_vectors('docs', [1, 0], 1)"), None);
        assert_eq!(signal_mask("SELECT * FROM metrics, LATERAL search_vectors('docs', [1, 0], 1)"), None);
        assert_eq!(signal_mask("WITH search_vectors AS (SELECT * FROM metrics) SELECT * FROM search_vectors"), Some(1));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_mutations_multiple_statements_and_invalid_sql() {
        let (db, dir) = db("reject");
        for sql in [
            "DROP TABLE logs",
            "CREATE EXTERNAL TABLE stolen STORED AS CSV LOCATION '/tmp'",
            "SELECT 1; SELECT 2",
            "SELECT value FROM metrics LIMIT banana",
        ] {
            assert_eq!(db.query_sql("t", sql).err().unwrap().status, 400, "{sql}");
        }
        assert_eq!(
            signal_mask(
                "WITH x AS (SELECT * FROM metrics) SELECT * FROM x JOIN logs ON true JOIN traces ON true"
            ),
            Some(7)
        );
        assert_eq!(signal_mask("SELECT * FROM logs"), Some(2));
        assert_eq!(
            signal_mask("SELECT * FROM metrics JOIN datafusion.public.logs ON true"),
            Some(3)
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
