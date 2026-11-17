//! Call Graph Visualization Module
//!
//! Provides ASCII-art and structured representations of function call graphs
//! for MCP tool output.

use code_grapher_core::{CodeEdge, CodeNode, Direction, EdgeKind, GraphStore, NodeId};
use std::collections::{HashMap, HashSet, VecDeque};

/// Style of call graph visualization
#[derive(Debug, Clone, Copy, Default)]
pub enum GraphStyle {
    /// Compact ASCII tree (default)
    #[default]
    Tree,
    /// Indented list format
    Indented,
    /// Mermaid diagram syntax
    Mermaid,
    /// DOT format for Graphviz
    Dot,
}

impl GraphStyle {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "tree" => Self::Tree,
            "indented" | "indent" => Self::Indented,
            "mermaid" => Self::Mermaid,
            "dot" | "graphviz" => Self::Dot,
            _ => Self::default(),
        }
    }
}

/// Direction of call graph traversal
#[derive(Debug, Clone, Copy, Default)]
pub enum CallDirection {
    /// Show what calls this function (callers/incoming)
    Incoming,
    /// Show what this function calls (callees/outgoing)
    #[default]
    Outgoing,
    /// Show both directions
    Both,
}

impl CallDirection {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "incoming" | "callers" | "in" | "up" => Self::Incoming,
            "outgoing" | "callees" | "out" | "down" => Self::Outgoing,
            "both" | "all" => Self::Both,
            _ => Self::default(),
        }
    }
}

/// A node in the call graph with its depth level
#[derive(Debug, Clone)]
pub struct CallGraphNode {
    pub node: CodeNode,
    pub depth: usize,
    pub direction: Direction,
}

/// Result of call graph traversal
#[derive(Debug)]
pub struct CallGraph {
    /// The root node
    pub root: CodeNode,
    /// All nodes in the graph (including root)
    pub nodes: Vec<CallGraphNode>,
    /// Edges in the subgraph
    pub edges: Vec<CodeEdge>,
    /// Maximum depth reached
    pub max_depth: usize,
}

/// Call graph visualizer
pub struct CallGraphVisualizer;

impl CallGraphVisualizer {
    /// Build a call graph from a starting node
    pub fn build_call_graph<G: GraphStore + ?Sized>(
        graph_store: &G,
        root_id: NodeId,
        direction: CallDirection,
        max_depth: usize,
    ) -> Option<CallGraph> {
        let root = graph_store.get_node(root_id).ok()??;

        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();

        // Add root
        nodes.push(CallGraphNode {
            node: root.clone(),
            depth: 0,
            direction: Direction::Both,
        });
        visited.insert(root_id);

        // Initialize traversal based on direction
        match direction {
            CallDirection::Outgoing | CallDirection::Both => {
                queue.push_back((root_id, 1, Direction::Outgoing));
            }
            _ => {}
        }
        match direction {
            CallDirection::Incoming | CallDirection::Both => {
                queue.push_back((root_id, 1, Direction::Incoming));
            }
            _ => {}
        }

        while let Some((current_id, depth, dir)) = queue.pop_front() {
            if depth > max_depth {
                continue;
            }

            let neighbor_ids = graph_store.neighbors(current_id, dir, Some(EdgeKind::Calls));

            for neighbor_id in neighbor_ids {
                // Add edge
                match dir {
                    Direction::Outgoing => {
                        edges.push(CodeEdge {
                            from_id: current_id,
                            to_id: neighbor_id,
                            kind: EdgeKind::Calls,
                        });
                    }
                    Direction::Incoming => {
                        edges.push(CodeEdge {
                            from_id: neighbor_id,
                            to_id: current_id,
                            kind: EdgeKind::Calls,
                        });
                    }
                    _ => {}
                }

                // Add node if not visited
                if !visited.contains(&neighbor_id) {
                    visited.insert(neighbor_id);

                    if let Ok(Some(neighbor)) = graph_store.get_node(neighbor_id) {
                        nodes.push(CallGraphNode {
                            node: neighbor,
                            depth,
                            direction: dir,
                        });

                        // Continue traversal
                        if depth < max_depth {
                            queue.push_back((neighbor_id, depth + 1, dir));
                        }
                    }
                }
            }
        }

        Some(CallGraph {
            root,
            nodes,
            edges,
            max_depth,
        })
    }

    /// Render the call graph to a string
    pub fn render(graph: &CallGraph, style: GraphStyle, show_location: bool) -> String {
        match style {
            GraphStyle::Tree => Self::render_tree(graph, show_location),
            GraphStyle::Indented => Self::render_indented(graph, show_location),
            GraphStyle::Mermaid => Self::render_mermaid(graph),
            GraphStyle::Dot => Self::render_dot(graph),
        }
    }

    /// Render as ASCII tree
    fn render_tree(graph: &CallGraph, show_location: bool) -> String {
        let mut output = String::new();

        // Group nodes by direction and depth
        let mut outgoing: HashMap<usize, Vec<&CallGraphNode>> = HashMap::new();
        let mut incoming: HashMap<usize, Vec<&CallGraphNode>> = HashMap::new();

        for node in &graph.nodes {
            if node.depth == 0 {
                continue; // Skip root
            }
            match node.direction {
                Direction::Outgoing => {
                    outgoing.entry(node.depth).or_default().push(node);
                }
                Direction::Incoming => {
                    incoming.entry(node.depth).or_default().push(node);
                }
                _ => {}
            }
        }

        // Render incoming (callers) - shown above root
        if !incoming.is_empty() {
            output.push_str("Callers (who calls this):\n");
            let max_incoming_depth = incoming.keys().max().copied().unwrap_or(0);
            for depth in (1..=max_incoming_depth).rev() {
                if let Some(nodes) = incoming.get(&depth) {
                    for node in nodes {
                        let indent = "    ".repeat(max_incoming_depth - depth);
                        let branch = if depth == 1 {
                            "└── "
                        } else {
                            "├── "
                        };
                        if show_location {
                            output.push_str(&format!(
                                "{}{}{}  ({}:{})\n",
                                indent,
                                branch,
                                node.node.name,
                                node.node
                                    .file_path
                                    .file_name()
                                    .unwrap_or_default()
                                    .to_string_lossy(),
                                node.node.span.start_line
                            ));
                        } else {
                            output.push_str(&format!("{}{}{}\n", indent, branch, node.node.name));
                        }
                    }
                }
            }
            output.push_str("    │\n");
            output.push_str("    ▼\n");
        }

        // Render root
        let root_icon = match graph.root.kind {
            code_grapher_core::NodeKind::Function { .. } => "fn",
            code_grapher_core::NodeKind::Method { .. } => "fn",
            code_grapher_core::NodeKind::Class { .. } => "cls",
            _ => "•",
        };

        if show_location {
            output.push_str(&format!(
                "[{}] {}  ({}:{})\n",
                root_icon,
                graph.root.qualified_name,
                graph
                    .root
                    .file_path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy(),
                graph.root.span.start_line
            ));
        } else {
            output.push_str(&format!("[{}] {}\n", root_icon, graph.root.qualified_name));
        }

        // Render outgoing (callees) - shown below root
        if !outgoing.is_empty() {
            output.push_str("    │\n");
            output.push_str("    ▼\n");
            output.push_str("Callees (what this calls):\n");

            for depth in 1..=graph.max_depth {
                if let Some(nodes) = outgoing.get(&depth) {
                    for (i, node) in nodes.iter().enumerate() {
                        let indent = "    ".repeat(depth);
                        let is_last = i == nodes.len() - 1;
                        let branch = if is_last { "└── " } else { "├── " };

                        if show_location {
                            output.push_str(&format!(
                                "{}{}{}  ({}:{})\n",
                                indent,
                                branch,
                                node.node.name,
                                node.node
                                    .file_path
                                    .file_name()
                                    .unwrap_or_default()
                                    .to_string_lossy(),
                                node.node.span.start_line
                            ));
                        } else {
                            output.push_str(&format!("{}{}{}\n", indent, branch, node.node.name));
                        }
                    }
                }
            }
        }

        output
    }

    /// Render as indented list
    fn render_indented(graph: &CallGraph, show_location: bool) -> String {
        let mut output = String::new();

        // Group by direction
        let mut outgoing: Vec<&CallGraphNode> = Vec::new();
        let mut incoming: Vec<&CallGraphNode> = Vec::new();

        for node in &graph.nodes {
            if node.depth == 0 {
                continue;
            }
            match node.direction {
                Direction::Outgoing => outgoing.push(node),
                Direction::Incoming => incoming.push(node),
                _ => {}
            }
        }

        // Sort by depth
        outgoing.sort_by_key(|n| n.depth);
        incoming.sort_by_key(|n| n.depth);

        // Root
        output.push_str(&format!("Root: {}\n", graph.root.qualified_name));
        if show_location {
            output.push_str(&format!(
                "      {}:{}\n",
                graph.root.file_path.display(),
                graph.root.span.start_line
            ));
        }
        output.push('\n');

        // Incoming
        if !incoming.is_empty() {
            output.push_str("Called by:\n");
            for node in &incoming {
                let indent = "  ".repeat(node.depth);
                if show_location {
                    output.push_str(&format!(
                        "{}{} ({}:{})\n",
                        indent,
                        node.node.qualified_name,
                        node.node
                            .file_path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy(),
                        node.node.span.start_line
                    ));
                } else {
                    output.push_str(&format!("{}{}\n", indent, node.node.qualified_name));
                }
            }
            output.push('\n');
        }

        // Outgoing
        if !outgoing.is_empty() {
            output.push_str("Calls:\n");
            for node in &outgoing {
                let indent = "  ".repeat(node.depth);
                if show_location {
                    output.push_str(&format!(
                        "{}{} ({}:{})\n",
                        indent,
                        node.node.qualified_name,
                        node.node
                            .file_path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy(),
                        node.node.span.start_line
                    ));
                } else {
                    output.push_str(&format!("{}{}\n", indent, node.node.qualified_name));
                }
            }
        }

        output
    }

    /// Render as Mermaid flowchart
    fn render_mermaid(graph: &CallGraph) -> String {
        let mut output = String::from("```mermaid\nflowchart TD\n");

        // Create node IDs (sanitized for Mermaid)
        let mut node_ids: HashMap<NodeId, String> = HashMap::new();
        for (i, cgn) in graph.nodes.iter().enumerate() {
            let id = format!("N{}", i);
            node_ids.insert(cgn.node.id, id);
        }

        // Render nodes
        for cgn in &graph.nodes {
            if let Some(id) = node_ids.get(&cgn.node.id) {
                let shape = match cgn.node.kind {
                    code_grapher_core::NodeKind::Class { .. } => {
                        format!("{}[[\"{}\"]]\n", id, cgn.node.name)
                    }
                    code_grapher_core::NodeKind::Function { .. }
                    | code_grapher_core::NodeKind::Method { .. } => {
                        format!("{}(\"{}\")\n", id, cgn.node.name)
                    }
                    _ => {
                        format!("{}[\"{}\"]\n", id, cgn.node.name)
                    }
                };
                output.push_str(&format!("    {}", shape));
            }
        }

        output.push('\n');

        // Render edges
        for edge in &graph.edges {
            if let (Some(from_id), Some(to_id)) =
                (node_ids.get(&edge.from_id), node_ids.get(&edge.to_id))
            {
                output.push_str(&format!("    {} --> {}\n", from_id, to_id));
            }
        }

        // Style root node differently
        if let Some(root_id) = node_ids.get(&graph.root.id) {
            output.push_str(&format!(
                "    style {} fill:#f9f,stroke:#333,stroke-width:2px\n",
                root_id
            ));
        }

        output.push_str("```\n");
        output
    }

    /// Render as DOT format (Graphviz)
    fn render_dot(graph: &CallGraph) -> String {
        let mut output = String::from("```dot\ndigraph call_graph {\n");
        output.push_str("    rankdir=TB;\n");
        output.push_str("    node [fontname=\"Helvetica\", fontsize=10];\n");
        output.push('\n');

        // Create sanitized node IDs
        let mut node_ids: HashMap<NodeId, String> = HashMap::new();
        for (i, cgn) in graph.nodes.iter().enumerate() {
            let id = format!("n{}", i);
            node_ids.insert(cgn.node.id, id);
        }

        // Render nodes with attributes
        for cgn in &graph.nodes {
            if let Some(id) = node_ids.get(&cgn.node.id) {
                let shape = match cgn.node.kind {
                    code_grapher_core::NodeKind::Class { .. } => "box",
                    code_grapher_core::NodeKind::Function { .. }
                    | code_grapher_core::NodeKind::Method { .. } => "ellipse",
                    _ => "plaintext",
                };

                let style = if cgn.node.id == graph.root.id {
                    ", style=filled, fillcolor=\"#ffcccc\""
                } else {
                    ""
                };

                output.push_str(&format!(
                    "    {} [label=\"{}\", shape={}{}];\n",
                    id, cgn.node.name, shape, style
                ));
            }
        }

        output.push('\n');

        // Render edges
        for edge in &graph.edges {
            if let (Some(from_id), Some(to_id)) =
                (node_ids.get(&edge.from_id), node_ids.get(&edge.to_id))
            {
                output.push_str(&format!("    {} -> {};\n", from_id, to_id));
            }
        }

        output.push_str("}\n```\n");
        output
    }
}

/// Statistics about the call graph
pub struct CallGraphStats {
    pub total_nodes: usize,
    pub total_edges: usize,
    pub callers_count: usize,
    pub callees_count: usize,
    pub max_incoming_depth: usize,
    pub max_outgoing_depth: usize,
}

impl CallGraph {
    /// Get statistics about this call graph
    pub fn stats(&self) -> CallGraphStats {
        let mut callers_count = 0;
        let mut callees_count = 0;
        let mut max_incoming = 0;
        let mut max_outgoing = 0;

        for node in &self.nodes {
            if node.depth == 0 {
                continue;
            }
            match node.direction {
                Direction::Incoming => {
                    callers_count += 1;
                    max_incoming = max_incoming.max(node.depth);
                }
                Direction::Outgoing => {
                    callees_count += 1;
                    max_outgoing = max_outgoing.max(node.depth);
                }
                _ => {}
            }
        }

        CallGraphStats {
            total_nodes: self.nodes.len(),
            total_edges: self.edges.len(),
            callers_count,
            callees_count,
            max_incoming_depth: max_incoming,
            max_outgoing_depth: max_outgoing,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{NodeKind, Span};
    use std::path::PathBuf;
    use uuid::Uuid;

    fn create_test_node(name: &str) -> CodeNode {
        CodeNode {
            id: Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: format!("def {}()", name),
                is_async: false,
                decorators: vec![],
            },
            name: name.to_string(),
            qualified_name: name.to_string(),
            file_path: PathBuf::from("test.py"),
            span: Span {
                start_byte: 0,
                end_byte: 0,
                start_line: 1,
                end_line: 1,
            },
            source_code: String::new(),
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

    #[test]
    fn test_graph_style_from_str() {
        assert!(matches!(GraphStyle::from_str("tree"), GraphStyle::Tree));
        assert!(matches!(
            GraphStyle::from_str("mermaid"),
            GraphStyle::Mermaid
        ));
        assert!(matches!(GraphStyle::from_str("dot"), GraphStyle::Dot));
        assert!(matches!(GraphStyle::from_str("graphviz"), GraphStyle::Dot));
        assert!(matches!(GraphStyle::from_str("unknown"), GraphStyle::Tree));
    }

    #[test]
    fn test_call_direction_from_str() {
        assert!(matches!(
            CallDirection::from_str("incoming"),
            CallDirection::Incoming
        ));
        assert!(matches!(
            CallDirection::from_str("callers"),
            CallDirection::Incoming
        ));
        assert!(matches!(
            CallDirection::from_str("outgoing"),
            CallDirection::Outgoing
        ));
        assert!(matches!(
            CallDirection::from_str("callees"),
            CallDirection::Outgoing
        ));
        assert!(matches!(
            CallDirection::from_str("both"),
            CallDirection::Both
        ));
    }

    #[test]
    fn test_call_graph_stats() {
        let root = create_test_node("root");
        let call_graph = CallGraph {
            root: root.clone(),
            nodes: vec![
                CallGraphNode {
                    node: root.clone(),
                    depth: 0,
                    direction: Direction::Both,
                },
                CallGraphNode {
                    node: create_test_node("caller1"),
                    depth: 1,
                    direction: Direction::Incoming,
                },
                CallGraphNode {
                    node: create_test_node("caller2"),
                    depth: 1,
                    direction: Direction::Incoming,
                },
                CallGraphNode {
                    node: create_test_node("callee1"),
                    depth: 1,
                    direction: Direction::Outgoing,
                },
            ],
            edges: vec![],
            max_depth: 1,
        };

        let stats = call_graph.stats();
        assert_eq!(stats.total_nodes, 4);
        assert_eq!(stats.callers_count, 2);
        assert_eq!(stats.callees_count, 1);
    }

    #[test]
    fn test_render_mermaid() {
        let root = create_test_node("main");
        let call_graph = CallGraph {
            root: root.clone(),
            nodes: vec![CallGraphNode {
                node: root.clone(),
                depth: 0,
                direction: Direction::Both,
            }],
            edges: vec![],
            max_depth: 0,
        };

        let output = CallGraphVisualizer::render(&call_graph, GraphStyle::Mermaid, false);
        assert!(output.contains("```mermaid"));
        assert!(output.contains("flowchart TD"));
        assert!(output.contains("main"));
    }

    #[test]
    fn test_render_dot() {
        let root = create_test_node("main");
        let call_graph = CallGraph {
            root: root.clone(),
            nodes: vec![CallGraphNode {
                node: root.clone(),
                depth: 0,
                direction: Direction::Both,
            }],
            edges: vec![],
            max_depth: 0,
        };

        let output = CallGraphVisualizer::render(&call_graph, GraphStyle::Dot, false);
        assert!(output.contains("```dot"));
        assert!(output.contains("digraph call_graph"));
        assert!(output.contains("main"));
    }
}
