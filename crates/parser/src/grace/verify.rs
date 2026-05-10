//! Drift detection between a declared `ProjectGraph` and the actual indexed graph.
//!
//! Module-to-module identity is keyed on **relative file path**, not qname,
//! because tree-sitter parsers do not produce package-qualified module qnames
//! today. Tree-sitter `Imports` edges are function-to-target; this module
//! lifts them to file-Module-to-file-Module pairs before diffing.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use code_grapher_core::{CodeEdge, CodeNode, EdgeKind, NodeId, NodeKind, ProjectGraph};
use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct EdgeDescriptor {
    pub from: String,
    pub to: String,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ExportMismatch {
    pub module: String,
    pub missing_exports: Vec<String>,
    pub undeclared_exports: Vec<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct RenameSuggestion {
    pub declared: String,
    pub actual: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct GraphDiff {
    pub missing_modules: Vec<String>,
    pub undeclared_modules: Vec<String>,
    pub renamed_modules: Vec<RenameSuggestion>,
    pub missing_edges: Vec<EdgeDescriptor>,
    pub undeclared_edges: Vec<EdgeDescriptor>,
    pub export_mismatches: Vec<ExportMismatch>,
}

impl GraphDiff {
    pub fn is_empty(&self) -> bool {
        self.missing_modules.is_empty()
            && self.undeclared_modules.is_empty()
            && self.renamed_modules.is_empty()
            && self.missing_edges.is_empty()
            && self.undeclared_edges.is_empty()
            && self.export_mismatches.is_empty()
    }
}

/// Diff `declared` against the actual indexed graph (`actual_nodes`/`actual_edges`).
/// `project_root` is used to relativise actual node paths so they line up with
/// the relative paths recorded in the declared manifest.
pub fn diff_graphs(
    project_root: &Path,
    declared: &ProjectGraph,
    actual_nodes: &[CodeNode],
    actual_edges: &[CodeEdge],
) -> GraphDiff {
    let actual_files: HashSet<PathBuf> = actual_nodes
        .iter()
        .map(|n| relativise(project_root, &n.file_path))
        .collect();

    let declared_files: HashSet<PathBuf> = declared
        .declared_modules
        .iter()
        .map(|m| m.path.clone())
        .collect();

    let mut missing_modules: Vec<String> = declared
        .declared_modules
        .iter()
        .filter(|m| !actual_files.contains(&m.path))
        .map(|m| m.qname.clone())
        .collect();
    missing_modules.sort();

    let mut undeclared_modules: Vec<String> = actual_files
        .iter()
        .filter(|p| !declared_files.contains(*p))
        .map(|p| p.display().to_string())
        .collect();
    undeclared_modules.sort();

    let renamed_modules = detect_renames(&mut missing_modules, &mut undeclared_modules, declared);

    let actual_module_pairs = lift_imports_to_modules(project_root, actual_nodes, actual_edges);
    let declared_pairs: HashSet<(PathBuf, PathBuf)> = declared
        .declared_edges
        .iter()
        .filter(|e| e.kind == EdgeKind::Imports)
        .filter_map(|e| {
            let from = qname_to_path(declared, &e.from)?;
            let to = qname_to_path(declared, &e.to)?;
            Some((from, to))
        })
        .collect();

    let mut missing_edges: Vec<EdgeDescriptor> = declared_pairs
        .difference(&actual_module_pairs)
        .map(|(f, t)| EdgeDescriptor {
            from: f.display().to_string(),
            to: t.display().to_string(),
            kind: "Imports".to_string(),
        })
        .collect();
    missing_edges.sort_by(|a, b| (&a.from, &a.to).cmp(&(&b.from, &b.to)));

    let mut undeclared_edges: Vec<EdgeDescriptor> = actual_module_pairs
        .difference(&declared_pairs)
        .map(|(f, t)| EdgeDescriptor {
            from: f.display().to_string(),
            to: t.display().to_string(),
            kind: "Imports".to_string(),
        })
        .collect();
    undeclared_edges.sort_by(|a, b| (&a.from, &a.to).cmp(&(&b.from, &b.to)));

    let export_mismatches = compare_exports(project_root, declared, actual_nodes);

    GraphDiff {
        missing_modules,
        undeclared_modules,
        renamed_modules,
        missing_edges,
        undeclared_edges,
        export_mismatches,
    }
}

fn relativise(root: &Path, p: &Path) -> PathBuf {
    p.strip_prefix(root).unwrap_or(p).to_path_buf()
}

fn qname_to_path(declared: &ProjectGraph, qname: &str) -> Option<PathBuf> {
    declared
        .declared_modules
        .iter()
        .find(|m| m.qname == qname)
        .map(|m| m.path.clone())
}

fn lift_imports_to_modules(
    project_root: &Path,
    nodes: &[CodeNode],
    edges: &[CodeEdge],
) -> HashSet<(PathBuf, PathBuf)> {
    let by_id: HashMap<NodeId, &CodeNode> = nodes.iter().map(|n| (n.id, n)).collect();

    edges
        .iter()
        .filter(|e| e.kind == EdgeKind::Imports)
        .filter_map(|e| {
            let from = by_id.get(&e.from_id)?;
            let to = by_id.get(&e.to_id)?;
            if from.file_path == to.file_path {
                return None;
            }
            Some((
                relativise(project_root, &from.file_path),
                relativise(project_root, &to.file_path),
            ))
        })
        .collect()
}

fn compare_exports(
    project_root: &Path,
    declared: &ProjectGraph,
    actual_nodes: &[CodeNode],
) -> Vec<ExportMismatch> {
    let mut out = Vec::new();
    for module in &declared.declared_modules {
        if module.exports.is_empty() {
            continue;
        }

        let abs_path = project_root.join(&module.path);
        let actual_names: HashSet<String> = actual_nodes
            .iter()
            .filter(|n| {
                n.file_path == abs_path
                    && matches!(
                        n.kind,
                        NodeKind::Class { .. }
                            | NodeKind::Function { .. }
                            | NodeKind::Method { .. }
                    )
            })
            .map(|n| n.name.clone())
            .collect();

        let declared_names: HashSet<String> =
            module.exports.iter().map(|s| s.name.clone()).collect();

        let mut missing: Vec<String> =
            declared_names.difference(&actual_names).cloned().collect();
        let mut undeclared: Vec<String> = actual_names
            .difference(&declared_names)
            .cloned()
            .collect();

        if missing.is_empty() && undeclared.is_empty() {
            continue;
        }

        missing.sort();
        undeclared.sort();
        out.push(ExportMismatch {
            module: module.qname.clone(),
            missing_exports: missing,
            undeclared_exports: undeclared,
        });
    }
    out
}

/// Cheap rename heuristic: pair declared-but-missing modules with
/// undeclared-but-present file paths whose final component is similar.
fn detect_renames(
    missing_modules: &mut Vec<String>,
    undeclared_modules: &mut Vec<String>,
    declared: &ProjectGraph,
) -> Vec<RenameSuggestion> {
    let mut suggestions = Vec::new();
    let mut consumed_declared: HashSet<usize> = HashSet::new();
    let mut consumed_actual: HashSet<usize> = HashSet::new();

    for (di, declared_qname) in missing_modules.iter().enumerate() {
        let declared_module = match declared
            .declared_modules
            .iter()
            .find(|m| &m.qname == declared_qname)
        {
            Some(m) => m,
            None => continue,
        };
        let declared_stem = declared_module
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if declared_stem.is_empty() {
            continue;
        }

        let mut best: Option<(usize, f32)> = None;
        for (ai, actual_path) in undeclared_modules.iter().enumerate() {
            if consumed_actual.contains(&ai) {
                continue;
            }
            let actual_stem = Path::new(actual_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            let score = name_similarity(declared_stem, actual_stem);
            if score >= 0.7 {
                if best.map(|(_, s)| score > s).unwrap_or(true) {
                    best = Some((ai, score));
                }
            }
        }

        if let Some((ai, _)) = best {
            suggestions.push(RenameSuggestion {
                declared: declared_qname.clone(),
                actual: undeclared_modules[ai].clone(),
            });
            consumed_declared.insert(di);
            consumed_actual.insert(ai);
        }
    }

    let mut new_missing = Vec::new();
    for (i, q) in missing_modules.drain(..).enumerate() {
        if !consumed_declared.contains(&i) {
            new_missing.push(q);
        }
    }
    *missing_modules = new_missing;

    let mut new_undeclared = Vec::new();
    for (i, q) in undeclared_modules.drain(..).enumerate() {
        if !consumed_actual.contains(&i) {
            new_undeclared.push(q);
        }
    }
    *undeclared_modules = new_undeclared;

    suggestions
}

fn name_similarity(a: &str, b: &str) -> f32 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let max = a.chars().count().max(b.chars().count()) as f32;
    let dist = levenshtein(a, b) as f32;
    1.0 - (dist / max).min(1.0)
}

fn levenshtein(a: &str, b: &str) -> usize {
    let m = a.chars().count();
    let n = b.chars().count();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr: Vec<usize> = vec![0; n + 1];
    let b_chars: Vec<char> = b.chars().collect();
    for (i, ca) in a.chars().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b_chars.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            curr[j + 1] = (curr[j] + 1)
                .min(prev[j + 1] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{
        BranchTag, DeclaredEdge, DeclaredModule, DeclaredSymbol, NodeKind, Span,
    };
    use std::path::PathBuf;
    use uuid::Uuid;

    fn module_node(file: &str, qname: &str) -> CodeNode {
        CodeNode {
            id: Uuid::new_v4(),
            kind: NodeKind::Module,
            name: qname.split('.').next_back().unwrap_or("").to_string(),
            qualified_name: qname.to_string(),
            file_path: PathBuf::from(file),
            span: Span {
                start_byte: 0,
                end_byte: 0,
                start_line: 0,
                end_line: 0,
            },
            source_code: String::new(),
            docstring: None,
            parsed_docstring: None,
            file_hash: String::new(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        }
    }

    #[test]
    fn empty_diff_when_everything_matches() {
        let root = Path::new("/p");
        let mut declared = ProjectGraph::default();
        declared.declared_modules.push(DeclaredModule {
            qname: "a".into(),
            path: PathBuf::from("a.py"),
            language: "python".into(),
            exports: vec![],
            contract: None,
        });
        let nodes = vec![module_node("/p/a.py", "a")];
        let diff = diff_graphs(root, &declared, &nodes, &[]);
        assert!(diff.is_empty(), "diff: {:?}", diff);
    }

    #[test]
    fn detects_missing_module() {
        let root = Path::new("/p");
        let mut declared = ProjectGraph::default();
        declared.declared_modules.push(DeclaredModule {
            qname: "missing".into(),
            path: PathBuf::from("missing.py"),
            language: "python".into(),
            exports: vec![],
            contract: None,
        });
        let diff = diff_graphs(root, &declared, &[], &[]);
        assert_eq!(diff.missing_modules, vec!["missing".to_string()]);
    }

    #[test]
    fn detects_undeclared_import() {
        let root = Path::new("/p");
        let n_a = module_node("/p/a.py", "a");
        let n_b = module_node("/p/b.py", "b");

        let mut declared = ProjectGraph::default();
        for q in ["a", "b"] {
            declared.declared_modules.push(DeclaredModule {
                qname: q.into(),
                path: PathBuf::from(format!("{}.py", q)),
                language: "python".into(),
                exports: vec![],
                contract: None,
            });
        }

        let edge = CodeEdge {
            from_id: n_a.id,
            to_id: n_b.id,
            kind: EdgeKind::Imports,
        };
        let diff = diff_graphs(root, &declared, &[n_a, n_b], &[edge]);
        assert_eq!(diff.undeclared_edges.len(), 1);
        assert_eq!(diff.missing_edges.len(), 0);
    }

    #[test]
    fn detects_export_drift() {
        let root = Path::new("/p");
        let mut declared = ProjectGraph::default();
        declared.declared_modules.push(DeclaredModule {
            qname: "a".into(),
            path: PathBuf::from("a.py"),
            language: "python".into(),
            exports: vec![DeclaredSymbol {
                name: "expected".into(),
                kind: "function".into(),
            }],
            contract: None,
        });
        let mut other = module_node("/p/a.py", "a");
        other.kind = NodeKind::Function {
            signature: "def actual()".into(),
            is_async: false,
            decorators: vec![],
        };
        other.name = "actual".into();
        let nodes = vec![module_node("/p/a.py", "a"), other];

        let diff = diff_graphs(root, &declared, &nodes, &[]);
        assert_eq!(diff.export_mismatches.len(), 1);
        assert_eq!(diff.export_mismatches[0].missing_exports, vec!["expected"]);
        assert_eq!(diff.export_mismatches[0].undeclared_exports, vec!["actual"]);
    }

    #[test]
    fn declared_imports_match_actual() {
        let root = Path::new("/p");
        let n_a = module_node("/p/a.py", "a");
        let n_b = module_node("/p/b.py", "b");

        let mut declared = ProjectGraph::default();
        for q in ["a", "b"] {
            declared.declared_modules.push(DeclaredModule {
                qname: q.into(),
                path: PathBuf::from(format!("{}.py", q)),
                language: "python".into(),
                exports: vec![],
                contract: None,
            });
        }
        declared.declared_edges.push(DeclaredEdge {
            from: "a".into(),
            to: "b".into(),
            kind: EdgeKind::Imports,
        });
        let edge = CodeEdge {
            from_id: n_a.id,
            to_id: n_b.id,
            kind: EdgeKind::Imports,
        };
        let diff = diff_graphs(root, &declared, &[n_a, n_b], &[edge]);
        assert!(diff.missing_edges.is_empty());
        assert!(diff.undeclared_edges.is_empty());
    }
}
