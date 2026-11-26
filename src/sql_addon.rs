//! Optional SQL interface. Storage and native query APIs do not depend on this addon.
use crate::sql::UnifiedDb;

pub const AVAILABLE: bool = cfg!(feature = "sql-datafusion");
pub const DISABLED: &str = "SQL is not compiled in; rebuild with --features sql-datafusion";

#[derive(Debug)]
pub struct SqlError {
    pub status: u16,
    pub message: String,
}

#[derive(Debug)]
pub struct SqlResponse {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Option<String>>>,
    pub wall_ms: f64,
    pub(crate) memory: Option<crate::resources::QueryMemory>,
}

impl SqlResponse {
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"columns\":[");
        for (i, c) in self.columns.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            crate::api_loki::json_str(&mut out, c);
        }
        out.push_str("],\"rows\":[");
        for (i, row) in self.rows.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('[');
            for (j, cell) in row.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                match cell {
                    Some(s) => crate::api_loki::json_str(&mut out, s),
                    None => out.push_str("null"),
                }
            }
            out.push(']');
        }
        out.push_str(&format!(
            "],\"returned_rows\":{},\"wall_ms\":{:.4}}}",
            self.rows.len(),
            self.wall_ms
        ));
        out
    }

    pub fn format_ascii_table(&self) -> String {
        crate::sql::SqlResultTable {
            columns: self.columns.clone(),
            rows: self
                .rows
                .iter()
                .map(|r| {
                    r.iter()
                        .map(|v| v.clone().unwrap_or_else(|| "NULL".into()))
                        .collect()
                })
                .collect(),
            matched_rows: self.rows.len(),
            wall_ms: self.wall_ms,
            telemetry: Default::default(),
        }
        .format_ascii_table()
    }
}

impl UnifiedDb {
    /// Synchronous addon entry; async callers should use a blocking worker.
    pub fn query_sql(&self, tenant: &str, sql: &str) -> Result<SqlResponse, SqlError> {
        #[cfg(feature = "sql-datafusion")]
        {
            crate::datafusion_sql::query(self, tenant, sql)
        }
        #[cfg(not(feature = "sql-datafusion"))]
        {
            let _ = (tenant, sql);
            Err(SqlError {
                status: 501,
                message: DISABLED.into(),
            })
        }
    }
}
