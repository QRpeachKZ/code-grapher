//! Dead code detection module.
//!
//! Finds potentially unused functions and methods by analyzing the call graph.
//! A function is considered "dead" if it has no incoming call edges.

use code_grapher_core::{CodeNode, Direction, EdgeKind, GraphStore, NodeKind};
use serde::{Deserialize, Serialize};

/// Patterns that indicate entry points (should not be flagged as dead code).
const ENTRY_POINT_PATTERNS: &[&str] = &[
    "main", "__main__", "run", "start", "execute", "cli", "app", "serve",
];

/// Test function patterns (should be excluded from dead code analysis).
const TEST_PATTERNS: &[&str] = &[
    "test_",
    "_test",
    "Test",
    "setUp",
    "tearDown",
    "setUpClass",
    "tearDownClass",
    "setup",
    "teardown",
    "fixture",
];

/// Framework hook patterns (should not be flagged as dead code).
const HOOK_PATTERNS: &[&str] = &[
    "__init__",
    "__new__",
    "__del__",
    "__enter__",
    "__exit__",
    "__call__",
    "__iter__",
    "__next__",
    "__getattr__",
    "__setattr__",
    "__getitem__",
    "__setitem__",
    "__len__",
    "__str__",
    "__repr__",
    "__eq__",
    "__hash__",
    "on_",
    "handle_",
    "process_",
    "do_",
    "before_",
    "after_",
];

/// Result of dead code analysis for a single symbol.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeadCodeResult {
    /// Symbol name
    pub name: String,
    /// Qualified name (module.Class.method)
    pub qualified_name: String,
    /// Node UUID for further lookup
    pub node_id: String,
    /// Symbol kind (function, method)
    pub kind: String,
    /// File location
    pub file: String,
    /// Line number
    pub line: usize,
    /// Confidence level (high, medium, low)
    pub confidence: String,
    /// Reasons why this is considered dead code
    pub reasons: Vec<String>,
    /// Potential false positive indicators
    pub caveats: Vec<String>,
}

/// Summary statistics for dead code analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeadCodeStats {
    pub high_confidence: usize,
    pub medium_confidence: usize,
    pub low_confidence: usize,
    pub excluded_entry_points: usize,
    pub excluded_tests: usize,
    pub excluded_hooks: usize,
}

/// Full response from dead code detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeadCodeResponse {
    /// Found dead code symbols
    pub results: Vec<DeadCodeResult>,
    /// Total functions/methods analyzed
    pub total_analyzed: usize,
    /// Summary statistics
    pub stats: DeadCodeStats,
}

/// Dead code detector.
pub struct DeadCodeDetector;

impl DeadCodeDetector {
    /// Find potentially dead code in the project.
    ///
    /// # Arguments
    /// * `graph_store` - Graph store containing nodes and edges
    /// * `kind_filter` - Filter by kind: "function", "method", or "all"
    /// * `confidence_threshold` - Minimum confidence: "high", "medium", or "low"
    /// * `include_tests` - Whether to include test files
    /// * `limit` - Maximum results to return
    ///
    /// # Returns
    /// Dead code analysis response with results and statistics.
    pub fn find_dead_code(
        graph_store: &dyn GraphStore,
        kind_filter: &str,
        confidence_threshold: &str,
        include_tests: bool,
        limit: usize,
    ) -> DeadCodeResponse {
        let all_nodes = graph_store.all_nodes();

        let mut results = Vec::new();
        let mut stats = DeadCodeStats {
            high_confidence: 0,
            medium_confidence: 0,
            low_confidence: 0,
            excluded_entry_points: 0,
            excluded_tests: 0,
            excluded_hooks: 0,
        };

        let mut analyzed = 0;

        for node in &all_nodes {
            // Filter by kind
            let is_function = matches!(node.kind, NodeKind::Function { .. });
            let is_method = matches!(node.kind, NodeKind::Method { .. });

            let should_analyze = match kind_filter {
                "function" => is_function,
                "method" => is_method,
                "all" => is_function || is_method,
                _ => is_function || is_method,
            };

            if !should_analyze {
                continue;
            }

            analyzed += 1;

            // Skip test files if not included
            if !include_tests && Self::is_test_file(&node.file_path) {
                stats.excluded_tests += 1;
                continue;
            }

            // Skip entry points
            if Self::is_entry_point(node) {
                stats.excluded_entry_points += 1;
                continue;
            }

            // Skip framework hooks
            if Self::is_framework_hook(node) {
                stats.excluded_hooks += 1;
                continue;
            }

            // Get incoming call edges
            let callers =
                graph_store.neighbors(node.id, Direction::Incoming, Some(EdgeKind::Calls));
            let caller_count = callers.len();

            // Skip if it has callers
            if caller_count > 0 {
                continue;
            }

            // Analyze and determine confidence
            let (confidence, reasons, caveats) = Self::analyze_usage(node, graph_store);

            // Filter by confidence threshold
            let passes_threshold = match confidence_threshold {
                "high" => confidence == "high",
                "medium" => confidence == "high" || confidence == "medium",
                "low" => true,
                _ => true,
            };

            if !passes_threshold {
                continue;
            }

            // Update stats
            match confidence.as_str() {
                "high" => stats.high_confidence += 1,
                "medium" => stats.medium_confidence += 1,
                "low" => stats.low_confidence += 1,
                _ => {}
            }

            results.push(DeadCodeResult {
                name: node.name.clone(),
                qualified_name: node.qualified_name.clone(),
                node_id: node.id.to_string(),
                kind: Self::kind_string(&node.kind),
                file: node.file_path.to_string_lossy().into_owned(),
                line: node.span.start_line,
                confidence,
                reasons,
                caveats,
            });

            if results.len() >= limit {
                break;
            }
        }

        // Sort by confidence (high first), then by name
        results.sort_by(|a, b| {
            let conf_order = |c: &str| match c {
                "high" => 0,
                "medium" => 1,
                "low" => 2,
                _ => 3,
            };
            conf_order(&a.confidence)
                .cmp(&conf_order(&b.confidence))
                .then_with(|| a.name.cmp(&b.name))
        });

        DeadCodeResponse {
            results,
            total_analyzed: analyzed,
            stats,
        }
    }

    /// Check if a file is a test file.
    fn is_test_file(path: &std::path::Path) -> bool {
        let path_str = path.to_string_lossy().to_lowercase();
        path_str.contains("test") || path_str.contains("spec") || path_str.contains("_test.")
    }

    /// Check if a node is an entry point.
    fn is_entry_point(node: &CodeNode) -> bool {
        let name_lower = node.name.to_lowercase();

        // Check entry point patterns
        for pattern in ENTRY_POINT_PATTERNS {
            if name_lower == *pattern || name_lower.ends_with(pattern) {
                return true;
            }
        }

        // Check test patterns
        for pattern in TEST_PATTERNS {
            if name_lower.starts_with(&pattern.to_lowercase())
                || name_lower.ends_with(&pattern.to_lowercase())
            {
                return true;
            }
        }

        // Check decorators for API exposure
        if let NodeKind::Function { decorators, .. } | NodeKind::Method { decorators, .. } =
            &node.kind
        {
            for decorator in decorators {
                let dec_lower = decorator.to_lowercase();
                if dec_lower.contains("route")
                    || dec_lower.contains("endpoint")
                    || dec_lower.contains("api")
                    || dec_lower.contains("export")
                    || dec_lower.contains("public")
                    || dec_lower.contains("command")
                    || dec_lower.contains("click")
                    || dec_lower.contains("typer")
                {
                    return true;
                }
            }
        }

        false
    }

    /// Check if a node is a framework hook.
    fn is_framework_hook(node: &CodeNode) -> bool {
        let name_lower = node.name.to_lowercase();

        for pattern in HOOK_PATTERNS {
            if name_lower.starts_with(&pattern.to_lowercase()) {
                return true;
            }
        }

        // Check method decorators for property, staticmethod, classmethod
        if let NodeKind::Method { decorators, .. } = &node.kind {
            for decorator in decorators {
                let dec_lower = decorator.to_lowercase();
                if dec_lower.contains("property")
                    || dec_lower.contains("staticmethod")
                    || dec_lower.contains("classmethod")
                    || dec_lower.contains("abstractmethod")
                    || dec_lower.contains("cached_property")
                {
                    return true;
                }
            }
        }

        false
    }

    /// Analyze usage patterns to determine confidence level.
    fn analyze_usage(
        node: &CodeNode,
        graph_store: &dyn GraphStore,
    ) -> (String, Vec<String>, Vec<String>) {
        let mut reasons = Vec::new();
        let mut caveats = Vec::new();

        // Primary indicator: no callers
        reasons.push("No incoming call edges found".to_string());

        // Check if it's a private function (starts with _)
        let is_private = node.name.starts_with('_') && !node.name.starts_with("__");
        if is_private {
            reasons.push("Private function (starts with _)".to_string());
        } else {
            caveats.push("Public function may be called externally".to_string());
        }

        // Check if it's a method - might be called via inheritance
        if matches!(node.kind, NodeKind::Method { .. }) {
            caveats.push("Method may be called via subclass or dynamic dispatch".to_string());

            // Check if parent class has inheritors
            let parent_ids =
                graph_store.neighbors(node.id, Direction::Incoming, Some(EdgeKind::Contains));
            for parent_id in parent_ids {
                let inheritors =
                    graph_store.neighbors(parent_id, Direction::Incoming, Some(EdgeKind::Inherits));
                if !inheritors.is_empty() {
                    caveats.push(format!(
                        "Parent class has {} subclass(es)",
                        inheritors.len()
                    ));
                }
            }
        }

        // Check docstring - well-documented code is less likely to be dead
        if node.docstring.is_some() {
            caveats.push("Has docstring (may be intentional API)".to_string());
        }

        // Check source code size - very small functions might be utilities
        let line_count = node.source_code.lines().count();
        if line_count <= 3 {
            caveats.push("Small function (may be intentionally simple utility)".to_string());
        }

        // Determine confidence
        let confidence = if is_private && caveats.len() <= 2 {
            "high"
        } else if is_private || caveats.len() <= 3 {
            "medium"
        } else {
            "low"
        };

        (confidence.to_string(), reasons, caveats)
    }

    /// Get string representation of node kind.
    fn kind_string(kind: &NodeKind) -> String {
        match kind {
            NodeKind::Function { .. } => "function".to_string(),
            NodeKind::Method { .. } => "method".to_string(),
            _ => "unknown".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::Span;
    use code_grapher_storage::PetGraphStore;
    use std::path::PathBuf;
    use uuid::Uuid;

    fn create_test_node(name: &str, kind: NodeKind) -> CodeNode {
        CodeNode {
            id: Uuid::new_v4(),
            kind,
            name: name.to_string(),
            qualified_name: format!("module.{}", name),
            file_path: PathBuf::from("module.py"),
            span: Span {
                start_byte: 0,
                end_byte: 100,
                start_line: 1,
                end_line: 5,
            },
            source_code: format!("def {}(): pass", name),
            docstring: None,
            parsed_docstring: None,
            file_hash: String::new(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        }
    }

    fn create_function_node(name: &str) -> CodeNode {
        create_test_node(
            name,
            NodeKind::Function {
                signature: format!("def {}()", name),
                is_async: false,
                decorators: vec![],
            },
        )
    }

    #[test]
    fn test_finds_dead_code() {
        let mut store = PetGraphStore::new();

        // Create a dead function (no callers)
        let dead_fn = create_function_node("_unused_helper");
        store.add_node(dead_fn.clone()).unwrap();

        // Create a used function with a caller
        let used_fn = create_function_node("used_function");
        let caller_fn = create_function_node("caller");
        store.add_node(used_fn.clone()).unwrap();
        store.add_node(caller_fn.clone()).unwrap();
        store
            .add_edge(caller_fn.id, used_fn.id, EdgeKind::Calls)
            .unwrap();

        let result = DeadCodeDetector::find_dead_code(&store, "all", "low", false, 50);

        // Should find the dead function but not the used one
        assert!(result.results.iter().any(|r| r.name == "_unused_helper"));
        assert!(!result.results.iter().any(|r| r.name == "used_function"));
    }

    #[test]
    fn test_excludes_entry_points() {
        let mut store = PetGraphStore::new();

        let main_fn = create_function_node("main");
        store.add_node(main_fn).unwrap();

        let result = DeadCodeDetector::find_dead_code(&store, "all", "low", false, 50);

        // main should be excluded as entry point
        assert!(result.results.iter().all(|r| r.name != "main"));
        assert!(result.stats.excluded_entry_points > 0);
    }

    #[test]
    fn test_excludes_hooks() {
        let mut store = PetGraphStore::new();

        let init_fn = create_test_node(
            "__init__",
            NodeKind::Method {
                signature: "def __init__(self)".to_string(),
                kind: code_grapher_core::MethodKind::Dunder,
                decorators: vec![],
            },
        );
        store.add_node(init_fn).unwrap();

        let result = DeadCodeDetector::find_dead_code(&store, "all", "low", false, 50);

        // __init__ should be excluded as hook
        assert!(result.results.iter().all(|r| r.name != "__init__"));
        assert!(result.stats.excluded_hooks > 0);
    }

    #[test]
    fn test_confidence_levels() {
        let mut store = PetGraphStore::new();

        // Private function - should be high confidence
        let private_fn = create_function_node("_private_helper");
        store.add_node(private_fn).unwrap();

        // Public function - should be lower confidence
        let public_fn = create_function_node("public_api");
        store.add_node(public_fn).unwrap();

        let result = DeadCodeDetector::find_dead_code(&store, "all", "low", false, 50);

        let private_result = result.results.iter().find(|r| r.name == "_private_helper");
        let public_result = result.results.iter().find(|r| r.name == "public_api");

        // Private should have higher confidence
        assert!(private_result.is_some());
        assert!(public_result.is_some());

        // Confidence order: high < medium < low
        let conf_order = |c: &str| match c {
            "high" => 0,
            "medium" => 1,
            "low" => 2,
            _ => 3,
        };

        assert!(
            conf_order(&private_result.unwrap().confidence)
                <= conf_order(&public_result.unwrap().confidence)
        );
    }
}
