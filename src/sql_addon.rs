//! Optional SQL interface. Storage and native query APIs do not depend on this addon.
use crate::db::UnifiedDb;
use std::fmt::Write;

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
        let mut widths: Vec<_> = self.columns.iter().map(|col| col.len().max(4)).collect();
        for row in &self.rows {
            for (cell, width) in row.iter().zip(&mut widths) {
                *width = (*width).max(cell.as_deref().unwrap_or("NULL").len().min(60));
            }
        }
        let border = format!(
            "+{}+\n",
            widths
                .iter()
                .map(|w| "-".repeat(w + 2))
                .collect::<Vec<_>>()
                .join("+")
        );
        let mut out = border.clone();
        out.push('|');
        for (col, width) in self.columns.iter().zip(&widths) {
            write!(out, " {col:width$} |").unwrap();
        }
        out.push('\n');
        out.push_str(&border);
        for row in &self.rows {
            out.push('|');
            for (cell, width) in row.iter().zip(&widths) {
                let value = cell.as_deref().unwrap_or("NULL");
                if value.len() > 60 {
                    let prefix = &value[..value.floor_char_boundary(57)];
                    write!(out, " {:width$} |", format!("{prefix}...")).unwrap();
                } else {
                    write!(out, " {value:width$} |").unwrap();
                }
            }
            out.push('\n');
        }
        out.push_str(&border);
        writeln!(
            out,
            "{} rows returned in {:.2} ms",
            self.rows.len(),
            self.wall_ms
        )
        .unwrap();
        out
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_preserves_nulls_and_truncates_at_utf8_boundaries() {
        let prefix = "x".repeat(56);
        let long = format!("{prefix}雪\\\"tail");
        let result = SqlResponse {
            columns: vec!["line".into()],
            rows: vec![vec![Some(long.clone())], vec![None]],
            wall_ms: 1.25,
            memory: None,
        };
        let json: serde_json::Value = serde_json::from_str(&result.to_json()).unwrap();
        assert_eq!(json["rows"], serde_json::json!([[long], [null]]));
        let table = result.format_ascii_table();
        assert!(table.contains(&format!("| {prefix}... ")));
        assert!(table.contains("| NULL "));
        assert!(table.ends_with("2 rows returned in 1.25 ms\n"));
    }
}
