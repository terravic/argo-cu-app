use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use chrono::{DateTime, Duration as ChronoDuration, NaiveDate};
use duckdb::types::{TimeUnit, ValueRef};
use duckdb::{Connection, InterruptHandle};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::oneshot;

use crate::error::{Error, Result};
use crate::ollama::ToolSpec;
use crate::tools::fs::obj;

const MAX_RESULT_ROWS: usize = 500;
const MAX_SOURCE_FILE_BYTES: u64 = 100 * 1024 * 1024;
const MAX_LOADED_ROWS: usize = 1_000_000;
const DUCKDB_MEMORY_LIMIT: &str = "512MB";

pub fn tool_spec() -> ToolSpec {
    ToolSpec {
        name: "query_data",
        description: "Run a read-only DuckDB SQL query over explicitly declared local CSV, Parquet, or JSON files. Files are loaded as temporary tables by alias before external filesystem access is locked.",
        parameters: json!({
            "type": "object",
            "properties": {
                "files": {
                    "type": "array",
                    "description": "Local files to expose as temporary tables in the query.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "alias": { "type": "string", "description": "SQL identifier matching [A-Za-z_][A-Za-z0-9_]*." },
                            "path": { "type": "string", "description": "Path to a .csv, .tsv, .parquet, .json, or .ndjson file (no glob metacharacters)." }
                        },
                        "required": ["alias", "path"]
                    }
                },
                "sql": { "type": "string", "description": "SQL SELECT query referencing only the declared aliases." },
                "limit": { "type": "integer", "minimum": 1, "maximum": 500, "description": "Maximum rows returned (default 100, max 500)." }
            },
            "required": ["files", "sql"]
        }),
    }
}

#[derive(Deserialize)]
pub struct FileBinding {
    pub alias: String,
    pub path: String,
}

#[derive(Deserialize)]
pub struct QueryDataArgs {
    pub files: Vec<FileBinding>,
    pub sql: String,
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Validates aliases and executes `sql` inside a fresh, memory-bounded in-memory DuckDB instance.
/// Extension autoload/autoinstall are disabled up front, glob metacharacters in paths are rejected,
/// inputs exceeding `MAX_LOADED_ROWS` fail closed (preventing silently wrong aggregates), and
/// external access + configuration are locked before running `sql`.
pub fn query_data(
    bindings: &[(String, PathBuf)],
    sql: &str,
    limit: Option<usize>,
    max_output_bytes: usize,
    interrupt_tx: Option<oneshot::Sender<Arc<InterruptHandle>>>,
) -> Result<Map<String, Value>> {
    if sql.trim().is_empty() {
        return Err(Error::InvalidArgs {
            tool: "query_data".into(),
            message: "sql cannot be empty".into(),
        });
    }
    let row_limit = limit.unwrap_or(100).clamp(1, MAX_RESULT_ROWS);

    let conn = Connection::open_in_memory().map_err(duck_err)?;
    if let Some(tx) = interrupt_tx {
        let _ = tx.send(conn.interrupt_handle());
    }
    conn.execute_batch(&format!(
        "SET allow_community_extensions = false; \
         SET autoinstall_known_extensions = false; \
         SET autoload_known_extensions = false; \
         SET memory_limit = '{DUCKDB_MEMORY_LIMIT}';"
    ))
    .map_err(duck_err)?;

    for (alias, path) in bindings {
        validate_alias(alias)?;
        let meta = std::fs::metadata(path).map_err(|source| Error::IoPath {
            path: path.clone(),
            source,
        })?;
        if !meta.is_file() || meta.len() > MAX_SOURCE_FILE_BYTES {
            return Err(Error::InvalidArgs {
                tool: "query_data".into(),
                message: format!(
                    "'{}' must be a regular file under {MAX_SOURCE_FILE_BYTES} bytes",
                    path.display()
                ),
            });
        }
        let reader_fn = reader_for_path(path)?;
        let path_str = path.to_str().ok_or_else(|| Error::InvalidArgs {
            tool: "query_data".into(),
            message: format!("path '{}' is not valid UTF-8", path.display()),
        })?;
        if path_str.contains(['*', '?', '[']) {
            return Err(Error::InvalidArgs {
                tool: "query_data".into(),
                message: format!(
                    "refusing path '{}' containing DuckDB glob metacharacters (*, ?, [)",
                    path.display()
                ),
            });
        }
        let escaped = path_str.replace('\'', "''");
        let probe_limit = MAX_LOADED_ROWS + 1;
        let load_sql = format!(
            "CREATE TEMP TABLE \"{alias}\" AS SELECT * FROM {reader_fn}('{escaped}') LIMIT {probe_limit};"
        );
        conn.execute(&load_sql, []).map_err(duck_err)?;

        let count_sql = format!("SELECT COUNT(*) FROM \"{alias}\";");
        let loaded_rows: i64 = conn
            .query_row(&count_sql, [], |r| r.get(0))
            .map_err(duck_err)?;
        if loaded_rows > MAX_LOADED_ROWS as i64 {
            return Err(Error::InvalidArgs {
                tool: "query_data".into(),
                message: format!(
                    "file '{}' exceeds maximum {MAX_LOADED_ROWS} rows; filter or split it first",
                    path.display()
                ),
            });
        }
    }

    conn.execute_batch("SET enable_external_access = false; SET lock_configuration = true;")
        .map_err(duck_err)?;

    let mut stmt = conn.prepare(sql).map_err(duck_err)?;
    let mut rows = stmt.query([]).map_err(duck_err)?;

    let raw_col_names: Vec<String> = {
        let stmt_ref = rows
            .as_ref()
            .ok_or_else(|| Error::Platform("DuckDB returned no statement metadata".into()))?;
        let count = stmt_ref.column_count();
        (0..count)
            .map(|i| {
                stmt_ref
                    .column_name(i)
                    .cloned()
                    .unwrap_or_else(|_| format!("col_{i}"))
            })
            .collect()
    };
    let col_names = deduplicate_column_names(raw_col_names);

    let mut out_rows = Vec::new();
    let mut total_bytes = 0usize;
    let mut truncated = false;
    'rows: while let Some(row) = rows.next().map_err(duck_err)? {
        if out_rows.len() >= row_limit {
            truncated = true;
            break;
        }
        let remaining = max_output_bytes.saturating_sub(total_bytes);
        let mut row_min_bytes = 2usize; // `{}`
        let mut obj_row = Map::with_capacity(col_names.len());
        for (i, name) in col_names.iter().enumerate() {
            let val_ref = row.get_ref(i).map_err(duck_err)?;
            // Reject oversized text cells before copying into an owned String or JSON buffer.
            if let ValueRef::Text(bytes) = &val_ref
                && bytes.len().saturating_add(name.len()).saturating_add(5)
                    > remaining.saturating_sub(row_min_bytes)
            {
                truncated = true;
                break 'rows;
            }
            let val = format_value(val_ref);
            let min_val_bytes = match &val {
                Value::String(s) => s.len().saturating_add(2),
                _ => 1,
            };
            row_min_bytes = row_min_bytes
                .saturating_add(name.len())
                .saturating_add(min_val_bytes)
                .saturating_add(3);
            if row_min_bytes > remaining {
                truncated = true;
                break 'rows;
            }
            obj_row.insert(name.clone(), val);
        }
        let row_val = Value::Object(obj_row);
        let row_bytes = serde_json::to_vec(&row_val).map_or(max_output_bytes + 1, |v| v.len());
        if total_bytes.saturating_add(row_bytes) > max_output_bytes {
            truncated = true;
            break;
        }
        total_bytes += row_bytes;
        out_rows.push(row_val);
    }

    Ok(obj(json!({
        "columns": col_names,
        "rows": out_rows,
        "truncated": truncated,
    })))
}

fn format_value(val: ValueRef<'_>) -> Value {
    match val {
        ValueRef::Null => Value::Null,
        ValueRef::Boolean(b) => Value::Bool(b),
        ValueRef::TinyInt(n) => json!(n),
        ValueRef::SmallInt(n) => json!(n),
        ValueRef::Int(n) => json!(n),
        ValueRef::BigInt(n) => json!(n),
        ValueRef::HugeInt(n) => i64::try_from(n)
            .map(|v| json!(v))
            .unwrap_or_else(|_| json!(n.to_string())),
        ValueRef::UHugeInt(n) => u64::try_from(n)
            .map(|v| json!(v))
            .unwrap_or_else(|_| json!(n.to_string())),
        ValueRef::UTinyInt(n) => json!(n),
        ValueRef::USmallInt(n) => json!(n),
        ValueRef::UInt(n) => json!(n),
        ValueRef::UBigInt(n) => json!(n),
        ValueRef::Float(f) => json!(f),
        ValueRef::Double(f) => json!(f),
        ValueRef::Decimal(d) => Value::String(d.to_string()),
        ValueRef::Text(bytes) => Value::String(String::from_utf8_lossy(bytes).into_owned()),
        ValueRef::Blob(bytes) => Value::String(format!("<blob:{} bytes>", bytes.len())),
        ValueRef::Date32(days) => {
            let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).expect("valid epoch");
            let formatted = epoch
                .checked_add_signed(ChronoDuration::days(i64::from(days)))
                .map(|d| d.format("%Y-%m-%d").to_string())
                .unwrap_or_else(|| format!("Date32({days})"));
            Value::String(formatted)
        }
        ValueRef::Timestamp(unit, raw) => {
            let formatted = timestamp_to_rfc3339(unit, raw)
                .unwrap_or_else(|| format!("Timestamp({unit:?}, {raw})"));
            Value::String(formatted)
        }
        ValueRef::Time64(unit, raw) => Value::String(format_time64(unit, raw)),
        other => Value::String(format!("{other:?}")),
    }
}

fn timestamp_to_rfc3339(unit: TimeUnit, raw: i64) -> Option<String> {
    let dt = match unit {
        TimeUnit::Second => DateTime::from_timestamp(raw, 0)?,
        TimeUnit::Millisecond => DateTime::from_timestamp_millis(raw)?,
        TimeUnit::Microsecond => DateTime::from_timestamp_micros(raw)?,
        TimeUnit::Nanosecond => DateTime::from_timestamp_nanos(raw),
    };
    Some(dt.to_rfc3339())
}

fn format_time64(unit: TimeUnit, raw: i64) -> String {
    let total_us = unit.to_micros(raw).max(0);
    let secs = total_us / 1_000_000;
    let us = total_us % 1_000_000;
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if us == 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        format!("{h:02}:{m:02}:{s:02}.{us:06}")
    }
}

fn validate_alias(alias: &str) -> Result<()> {
    let mut chars = alias.chars();
    let valid = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !valid || alias.len() > 64 {
        return Err(Error::InvalidArgs {
            tool: "query_data".into(),
            message: format!(
                "invalid alias '{alias}'; expected [A-Za-z_][A-Za-z0-9_]* (max 64 chars)"
            ),
        });
    }
    Ok(())
}

fn reader_for_path(path: &Path) -> Result<&'static str> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("csv" | "tsv") => Ok("read_csv_auto"),
        Some("parquet") => Ok("read_parquet"),
        Some("json" | "jsonl" | "ndjson") => Ok("read_json_auto"),
        other => Err(Error::InvalidArgs {
            tool: "query_data".into(),
            message: format!(
                "unsupported file extension {:?}; expected csv, tsv, parquet, json, jsonl, or ndjson",
                other
            ),
        }),
    }
}

fn deduplicate_column_names(raw: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::with_capacity(raw.len());
    let mut out = Vec::with_capacity(raw.len());
    for name in raw {
        if seen.insert(name.clone()) {
            out.push(name);
            continue;
        }
        let mut suffix = 2usize;
        loop {
            let candidate = format!("{name}_{suffix}");
            if seen.insert(candidate.clone()) {
                out.push(candidate);
                break;
            }
            suffix += 1;
        }
    }
    out
}

fn duck_err(err: duckdb::Error) -> Error {
    Error::InvalidArgs {
        tool: "query_data".into(),
        message: format!("DuckDB error: {err}"),
    }
}
