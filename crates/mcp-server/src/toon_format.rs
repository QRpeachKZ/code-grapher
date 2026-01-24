//! Token-Optimized Object Notation (TOON) helpers.
//!
//! This module provides a lightweight, token-efficient text format for MCP
//! responses. It is intentionally compact to reduce LLM context usage while
//! remaining human-readable.

use std::fmt::Write;

use serde::Serialize;

use crate::search_response::SearchResponse;

/// Output format selection for responses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OutputFormat {
    #[default]
    Text,
    Json,
    Toon,
}

impl OutputFormat {
    /// Parse an output format string (case-insensitive).
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "toon" | "compact" => Self::Toon,
            "json" => Self::Json,
            _ => Self::Text,
        }
    }
}

/// Table representation in TOON.
pub struct ToonTable {
    pub name: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

impl ToonTable {
    /// Create a new table.
    pub fn new(name: &str, columns: &[&str]) -> Self {
        Self {
            name: name.to_string(),
            columns: columns.iter().map(|s| s.to_string()).collect(),
            rows: Vec::new(),
        }
    }

    /// Add a row to the table.
    pub fn add_row(&mut self, values: Vec<String>) {
        self.rows.push(values);
    }

    fn to_toon_with_indent(&self, indent: usize) -> String {
        let mut out = String::new();
        let prefix = "  ".repeat(indent);
        writeln!(
            out,
            "{}{}[{}]{{{}}}:",
            prefix,
            self.name,
            self.rows.len(),
            self.columns.join(",")
        )
        .unwrap();

        for row in &self.rows {
            let escaped: Vec<String> = row.iter().map(|v| escape_toon_value(v)).collect();
            writeln!(out, "{}  {}", prefix, escaped.join(",")).unwrap();
        }
        out
    }

    /// Render the table without indentation.
    pub fn to_toon(&self) -> String {
        self.to_toon_with_indent(0)
    }
}

/// Object representation in TOON.
pub struct ToonObject {
    fields: Vec<(String, ToonValue)>,
}

pub enum ToonValue {
    Scalar(String),
    Object(ToonObject),
    Table(ToonTable),
}

impl Default for ToonObject {
    fn default() -> Self {
        Self::new()
    }
}

impl ToonObject {
    /// Create an empty object.
    pub fn new() -> Self {
        Self { fields: Vec::new() }
    }

    /// Add a scalar field.
    pub fn field(mut self, key: &str, value: impl Into<String>) -> Self {
        self.fields
            .push((key.to_string(), ToonValue::Scalar(value.into())));
        self
    }

    /// Add a nested object.
    pub fn nested(mut self, key: &str, value: ToonObject) -> Self {
        self.fields
            .push((key.to_string(), ToonValue::Object(value)));
        self
    }

    /// Add a table (table name is used as the key).
    pub fn table(mut self, table: ToonTable) -> Self {
        self.fields
            .push((table.name.clone(), ToonValue::Table(table)));
        self
    }

    /// Render the object.
    pub fn to_toon(&self) -> String {
        self.to_toon_indent(0)
    }

    fn to_toon_indent(&self, indent: usize) -> String {
        let mut out = String::new();
        let prefix = "  ".repeat(indent);

        for (key, value) in &self.fields {
            match value {
                ToonValue::Scalar(v) => {
                    writeln!(out, "{}{}:{}", prefix, key, escape_toon_value(v)).unwrap();
                }
                ToonValue::Table(t) => {
                    out.push_str(&t.to_toon_with_indent(indent));
                }
                ToonValue::Object(o) => {
                    writeln!(out, "{}{}:", prefix, key).unwrap();
                    out.push_str(&o.to_toon_indent(indent + 1));
                }
            }
        }
        out
    }
}

/// Escape values for TOON rows.
fn escape_toon_value(v: &str) -> String {
    if v.contains(',') || v.contains('\n') || v.contains('"') {
        format!("\"{}\"", v.replace('"', "\\\"").replace('\n', "\\n"))
    } else if v.is_empty() {
        "-".to_string()
    } else {
        v.to_string()
    }
}

/// Render a search response as TOON.
#[must_use]
pub fn search_response_to_toon(
    response: &SearchResponse,
    query: &str,
    project_name: &str,
) -> String {
    let mut obj = ToonObject::new()
        .field("project", project_name)
        .field("query", query)
        .field("returned", response.returned.to_string())
        .field("total", response.total_found.to_string())
        .field("detail", response.detail_level.clone())
        .field("approx_tokens", response.approx_tokens.to_string());

    if response.truncated_by_budget {
        obj = obj.field("truncated_by_budget", "true");
    }

    if let Some(feedback) = &response.feedback {
        obj = obj.nested(
            "feedback",
            ToonObject::new()
                .field("reranked", format_bool(feedback.reranked))
                .field("strategy", feedback.strategy.clone())
                .field("latency_ms", feedback.latency_ms.to_string())
                .field("candidates", feedback.candidates_count.to_string())
                .field("results", feedback.results_count.to_string()),
        );
    }

    let mut table = ToonTable::new("results", &["name", "kind", "file", "line", "score"]);
    for r in &response.results {
        let (file, line) = split_location(&r.location);
        table.add_row(vec![
            r.qualified_name.clone(),
            shorten_kind(&r.kind),
            shorten_path(&file),
            line.unwrap_or_default(),
            format!("{:.2}", r.score),
        ]);
    }

    obj.table(table)
        .field("hint", response.hint.clone())
        .to_toon()
}

/// Format caller/callee relations as TOON.
#[must_use]
pub fn relations_to_toon(symbol: &str, label: &str, rows: &[RelationRow]) -> String {
    let obj = ToonObject::new().field("symbol", symbol);
    let mut table = ToonTable::new(label, &["name", "file", "line", "edge"]);
    for row in rows {
        table.add_row(vec![
            row.name.clone(),
            shorten_path(&row.file),
            row.line.to_string(),
            row.edge.clone(),
        ]);
    }
    obj.table(table).to_toon()
}

/// Format related graph data as TOON.
#[must_use]
pub fn related_to_toon(
    symbol: &str,
    depth: usize,
    callers: &[RelationRow],
    callees: &[RelationRow],
    parent: Option<&RelationRow>,
) -> String {
    let mut related = ToonObject::new();

    if !callers.is_empty() {
        let mut callers_table = ToonTable::new("callers", &["name", "file", "line", "edge"]);
        for row in callers {
            callers_table.add_row(vec![
                row.name.clone(),
                shorten_path(&row.file),
                row.line.to_string(),
                row.edge.clone(),
            ]);
        }
        related = related.table(callers_table);
    }

    if !callees.is_empty() {
        let mut callees_table = ToonTable::new("callees", &["name", "file", "line", "edge"]);
        for row in callees {
            callees_table.add_row(vec![
                row.name.clone(),
                shorten_path(&row.file),
                row.line.to_string(),
                row.edge.clone(),
            ]);
        }
        related = related.table(callees_table);
    }

    if let Some(parent) = parent {
        related = related.nested(
            "parent",
            ToonObject::new()
                .field("name", &parent.name)
                .field("file", shorten_path(&parent.file))
                .field("line", parent.line.to_string()),
        );
    }

    ToonObject::new()
        .field("symbol", symbol)
        .field("depth", depth.to_string())
        .nested("related", related)
        .to_toon()
}

/// Row representation for relation outputs.
#[derive(Debug, Clone, Serialize)]
pub struct RelationRow {
    pub name: String,
    pub file: String,
    pub line: usize,
    pub edge: String,
}

fn split_location(location: &str) -> (String, Option<String>) {
    if let Some((file, line)) = location.rsplit_once(':') {
        (file.to_string(), Some(line.to_string()))
    } else {
        (location.to_string(), None)
    }
}

fn shorten_path(path: &str) -> String {
    path.strip_prefix("./crates/")
        .or_else(|| path.strip_prefix("crates/"))
        .or_else(|| path.strip_prefix("./"))
        .unwrap_or(path)
        .to_string()
}

fn format_bool(v: bool) -> &'static str {
    if v {
        "✓"
    } else {
        "✗"
    }
}

fn shorten_kind(kind: &str) -> String {
    match kind {
        "function" => "fn".to_string(),
        "module" => "mod".to_string(),
        "documentation" => "doc".to_string(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_toon_table() {
        let mut table = ToonTable::new("items", &["a", "b", "c"]);
        table.add_row(vec!["1".into(), "2".into(), "3".into()]);
        table.add_row(vec!["x".into(), "y".into(), "z".into()]);

        let expected = "items[2]{a,b,c}:\n  1,2,3\n  x,y,z\n";
        assert_eq!(table.to_toon(), expected);
    }

    #[test]
    fn test_escape_comma() {
        let mut table = ToonTable::new("t", &["val"]);
        table.add_row(vec!["hello,world".into()]);

        assert!(table.to_toon().contains("\"hello,world\""));
    }

    #[test]
    fn test_empty_value() {
        let mut table = ToonTable::new("t", &["val"]);
        table.add_row(vec!["".into()]);

        assert!(table.to_toon().contains("-"));
    }

    #[test]
    fn test_nested_object_rendering() {
        let inner = ToonObject::new().field("a", "1");
        let outer = ToonObject::new().nested("nested", inner);
        let rendered = outer.to_toon();
        assert!(rendered.contains("nested:"));
        assert!(rendered.contains("  a:1"));
    }
}
