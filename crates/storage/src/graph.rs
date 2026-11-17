use code_grapher_core::{
    CodeEdge, CodeGrapherError, CodeNode, Direction, EdgeKind, GraphStore, NodeId, Result, SubGraph,
};
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::Direction as PetDirection;
use std::collections::HashMap;
use std::path::Path;

pub struct PetGraphStore {
    graph: DiGraph<CodeNode, EdgeKind>,
    node_map: HashMap<NodeId, NodeIndex>,
}

impl PetGraphStore {
    pub fn new() -> Self {
        Self {
            graph: DiGraph::new(),
            node_map: HashMap::new(),
        }
    }

    fn convert_direction(direction: Direction) -> Option<PetDirection> {
        match direction {
            Direction::Incoming => Some(PetDirection::Incoming),
            Direction::Outgoing => Some(PetDirection::Outgoing),
            Direction::Both => None,
        }
    }
}

impl Default for PetGraphStore {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphStore for PetGraphStore {
    fn add_node(&mut self, node: CodeNode) -> Result<()> {
        let node_id = node.id;
        let index = self.graph.add_node(node);
        self.node_map.insert(node_id, index);
        Ok(())
    }

    fn add_edge(&mut self, from: NodeId, to: NodeId, kind: EdgeKind) -> Result<()> {
        let from_idx = self
            .node_map
            .get(&from)
            .ok_or_else(|| CodeGrapherError::NodeNotFound {
                id: from.to_string(),
            })?;

        let to_idx = self
            .node_map
            .get(&to)
            .ok_or_else(|| CodeGrapherError::NodeNotFound { id: to.to_string() })?;

        // Check if this exact edge already exists (deduplicate)
        let edge_exists = self
            .graph
            .edges_connecting(*from_idx, *to_idx)
            .any(|e| *e.weight() == kind);

        if !edge_exists {
            self.graph.add_edge(*from_idx, *to_idx, kind);
        }
        Ok(())
    }

    fn remove_node(&mut self, id: NodeId) -> Result<()> {
        let index = self
            .node_map
            .remove(&id)
            .ok_or_else(|| CodeGrapherError::NodeNotFound { id: id.to_string() })?;

        self.graph.remove_node(index);
        Ok(())
    }

    fn get_node(&self, id: NodeId) -> Result<Option<CodeNode>> {
        if let Some(&index) = self.node_map.get(&id) {
            if let Some(node) = self.graph.node_weight(index) {
                return Ok(Some(node.clone()));
            }
        }
        Ok(None)
    }

    fn nodes_by_file(&self, path: &Path) -> Vec<NodeId> {
        // Normalize input path: strip "./" prefix if present
        let normalized_input = path
            .to_str()
            .map(|s| s.strip_prefix("./").unwrap_or(s))
            .unwrap_or("");

        self.graph
            .node_weights()
            .filter(|node| {
                // Normalize stored path: strip "./" prefix if present
                let stored_path = node
                    .file_path
                    .to_str()
                    .map(|s| s.strip_prefix("./").unwrap_or(s))
                    .unwrap_or("");

                // Compare normalized paths or check if one ends with the other
                stored_path == normalized_input
                    || stored_path.ends_with(normalized_input)
                    || normalized_input.ends_with(stored_path)
            })
            .map(|node| node.id)
            .collect()
    }

    fn neighbors(
        &self,
        id: NodeId,
        direction: Direction,
        edge_kind: Option<EdgeKind>,
    ) -> Vec<NodeId> {
        let index = match self.node_map.get(&id) {
            Some(&idx) => idx,
            None => return Vec::new(),
        };

        let mut neighbors = Vec::new();

        match Self::convert_direction(direction) {
            Some(dir) => {
                let walker = self.graph.neighbors_directed(index, dir);
                for neighbor_idx in walker {
                    if let Some(node) = self.graph.node_weight(neighbor_idx) {
                        // Filter by edge kind if specified
                        if let Some(ref kind) = edge_kind {
                            // For incoming edges, check edges from neighbor to us
                            // For outgoing edges, check edges from us to neighbor
                            let (source, target) = match dir {
                                PetDirection::Incoming => (neighbor_idx, index),
                                PetDirection::Outgoing => (index, neighbor_idx),
                            };
                            let edges = self.graph.edges_connecting(source, target);
                            if edges.clone().any(|e| e.weight() == kind) {
                                neighbors.push(node.id);
                            }
                        } else {
                            neighbors.push(node.id);
                        }
                    }
                }
            }
            None => {
                // Both directions
                for neighbor_idx in self.graph.neighbors_undirected(index) {
                    if let Some(node) = self.graph.node_weight(neighbor_idx) {
                        neighbors.push(node.id);
                    }
                }
            }
        }

        neighbors
    }

    fn parent(&self, id: NodeId) -> Option<NodeId> {
        let index = self.node_map.get(&id)?;

        // Parent is defined by incoming "Contains" edge
        for edge in self.graph.edges_directed(*index, PetDirection::Incoming) {
            if *edge.weight() == EdgeKind::Contains {
                let parent_idx = petgraph::visit::EdgeRef::source(&edge);
                if let Some(parent_node) = self.graph.node_weight(parent_idx) {
                    return Some(parent_node.id);
                }
            }
        }

        None
    }

    fn children(&self, id: NodeId) -> Vec<NodeId> {
        self.neighbors(id, Direction::Outgoing, Some(EdgeKind::Contains))
    }

    fn traverse(&self, start: NodeId, depth: usize, direction: Direction) -> SubGraph {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut visited = std::collections::HashSet::new();
        let mut seen_edges: std::collections::HashSet<(NodeId, NodeId, String)> =
            std::collections::HashSet::new();

        let start_idx = match self.node_map.get(&start) {
            Some(&idx) => idx,
            None => return SubGraph { nodes, edges },
        };

        // BFS traversal
        let mut queue = std::collections::VecDeque::new();
        queue.push_back((start_idx, 0));
        visited.insert(start_idx);

        while let Some((current_idx, current_depth)) = queue.pop_front() {
            if current_depth > depth {
                continue;
            }

            // Add current node
            if let Some(node) = self.graph.node_weight(current_idx) {
                nodes.push(node.clone());
            }

            // Add edges and neighbors
            let dir = Self::convert_direction(direction);
            let neighbors: Vec<NodeIndex> = match dir {
                Some(d) => self.graph.neighbors_directed(current_idx, d).collect(),
                None => self.graph.neighbors_undirected(current_idx).collect(),
            };

            for neighbor_idx in neighbors {
                // Add edges (with deduplication)
                for edge_ref in self.graph.edges_connecting(current_idx, neighbor_idx) {
                    if let (Some(from_node), Some(to_node)) = (
                        self.graph
                            .node_weight(petgraph::visit::EdgeRef::source(&edge_ref)),
                        self.graph
                            .node_weight(petgraph::visit::EdgeRef::target(&edge_ref)),
                    ) {
                        let edge_key = (
                            from_node.id,
                            to_node.id,
                            edge_ref.weight().as_str().to_string(),
                        );
                        if seen_edges.insert(edge_key) {
                            edges.push(CodeEdge {
                                from_id: from_node.id,
                                to_id: to_node.id,
                                kind: edge_ref.weight().clone(),
                            });
                        }
                    }
                }

                // Add to queue if not visited and within depth
                if !visited.contains(&neighbor_idx) && current_depth < depth {
                    visited.insert(neighbor_idx);
                    queue.push_back((neighbor_idx, current_depth + 1));
                }
            }
        }

        SubGraph { nodes, edges }
    }

    fn serialize(&self) -> Result<Vec<u8>> {
        #[derive(serde::Serialize)]
        struct SerializedGraph {
            nodes: Vec<CodeNode>,
            edges: Vec<CodeEdge>,
        }

        let nodes: Vec<CodeNode> = self.graph.node_weights().cloned().collect();

        let edges: Vec<CodeEdge> = self
            .graph
            .edge_references()
            .filter_map(|edge| {
                let from = self
                    .graph
                    .node_weight(petgraph::visit::EdgeRef::source(&edge))?;
                let to = self
                    .graph
                    .node_weight(petgraph::visit::EdgeRef::target(&edge))?;
                Some(CodeEdge {
                    from_id: from.id,
                    to_id: to.id,
                    kind: edge.weight().clone(),
                })
            })
            .collect();

        let serialized = SerializedGraph { nodes, edges };

        rmp_serde::to_vec_named(&serialized).map_err(|e| {
            CodeGrapherError::StorageError(format!("Failed to serialize graph: {}", e))
        })
    }

    fn all_nodes(&self) -> Vec<CodeNode> {
        self.graph.node_weights().cloned().collect()
    }

    fn all_edges(&self) -> Vec<CodeEdge> {
        self.graph
            .edge_references()
            .filter_map(|edge| {
                let from = self
                    .graph
                    .node_weight(petgraph::visit::EdgeRef::source(&edge))?;
                let to = self
                    .graph
                    .node_weight(petgraph::visit::EdgeRef::target(&edge))?;
                Some(CodeEdge {
                    from_id: from.id,
                    to_id: to.id,
                    kind: edge.weight().clone(),
                })
            })
            .collect()
    }
}

pub fn deserialize_graph(data: &[u8]) -> Result<PetGraphStore> {
    #[derive(serde::Deserialize)]
    struct SerializedGraph {
        nodes: Vec<CodeNode>,
        edges: Vec<CodeEdge>,
    }

    let serialized: SerializedGraph = rmp_serde::from_slice(data).map_err(|e| {
        CodeGrapherError::StorageError(format!("Failed to deserialize graph: {}", e))
    })?;

    let mut store = PetGraphStore::new();

    // Add all nodes
    for node in serialized.nodes {
        store.add_node(node)?;
    }

    // Add all edges
    for edge in serialized.edges {
        store.add_edge(edge.from_id, edge.to_id, edge.kind)?;
    }

    Ok(store)
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::NodeKind;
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
            span: code_grapher_core::Span {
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
    fn test_add_and_get_node() {
        let mut store = PetGraphStore::new();
        let node = create_test_node("test_func");
        let node_id = node.id;

        store.add_node(node).unwrap();

        let retrieved = store.get_node(node_id).unwrap();
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().name, "test_func");
    }

    #[test]
    fn test_add_edge() {
        let mut store = PetGraphStore::new();
        let node1 = create_test_node("func1");
        let node2 = create_test_node("func2");
        let id1 = node1.id;
        let id2 = node2.id;

        store.add_node(node1).unwrap();
        store.add_node(node2).unwrap();

        store.add_edge(id1, id2, EdgeKind::Calls).unwrap();

        let neighbors = store.neighbors(id1, Direction::Outgoing, Some(EdgeKind::Calls));
        assert_eq!(neighbors.len(), 1);
        assert_eq!(neighbors[0], id2);
    }

    #[test]
    fn test_serialize_deserialize() {
        let mut store = PetGraphStore::new();
        let node = create_test_node("test");
        store.add_node(node).unwrap();

        let data = store.serialize().unwrap();
        let restored = deserialize_graph(&data).unwrap();

        assert_eq!(restored.all_nodes().len(), 1);
        assert_eq!(restored.all_nodes()[0].name, "test");
    }

    fn create_test_node_with_path(name: &str, file_path: &str) -> CodeNode {
        CodeNode {
            id: Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: format!("def {}()", name),
                is_async: false,
                decorators: vec![],
            },
            name: name.to_string(),
            qualified_name: name.to_string(),
            file_path: PathBuf::from(file_path),
            span: code_grapher_core::Span {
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
    fn test_nodes_by_file_exact_match() {
        let mut store = PetGraphStore::new();
        let node = create_test_node_with_path("func1", "src/lib.rs");
        let node_id = node.id;
        store.add_node(node).unwrap();

        let path = Path::new("src/lib.rs");
        let result = store.nodes_by_file(path);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0], node_id);
    }

    #[test]
    fn test_nodes_by_file_with_dot_slash_prefix() {
        let mut store = PetGraphStore::new();
        // Node stored with "./" prefix
        let node = create_test_node_with_path("func1", "./src/lib.rs");
        let node_id = node.id;
        store.add_node(node).unwrap();

        // Search without "./" prefix
        let path = Path::new("src/lib.rs");
        let result = store.nodes_by_file(path);
        assert_eq!(
            result.len(),
            1,
            "Should find node with ./src/lib.rs when searching for src/lib.rs"
        );
        assert_eq!(result[0], node_id);
    }

    #[test]
    fn test_nodes_by_file_search_with_dot_slash() {
        let mut store = PetGraphStore::new();
        // Node stored without "./" prefix
        let node = create_test_node_with_path("func1", "src/lib.rs");
        let node_id = node.id;
        store.add_node(node).unwrap();

        // Search with "./" prefix
        let path = Path::new("./src/lib.rs");
        let result = store.nodes_by_file(path);
        assert_eq!(
            result.len(),
            1,
            "Should find node with src/lib.rs when searching for ./src/lib.rs"
        );
        assert_eq!(result[0], node_id);
    }

    #[test]
    fn test_nodes_by_file_suffix_match() {
        let mut store = PetGraphStore::new();
        // Node stored with full path
        let node = create_test_node_with_path("func1", "/Users/test/project/src/lib.rs");
        let node_id = node.id;
        store.add_node(node).unwrap();

        // Search with relative path (should match as suffix)
        let path = Path::new("src/lib.rs");
        let result = store.nodes_by_file(path);
        assert_eq!(
            result.len(),
            1,
            "Should find node with absolute path when searching with relative suffix"
        );
        assert_eq!(result[0], node_id);
    }

    #[test]
    fn test_nodes_by_file_no_false_positives() {
        let mut store = PetGraphStore::new();
        let node1 = create_test_node_with_path("func1", "./src/lib.rs");
        let node2 = create_test_node_with_path("func2", "./src/main.rs");
        store.add_node(node1).unwrap();
        store.add_node(node2).unwrap();

        let path = Path::new("src/lib.rs");
        let result = store.nodes_by_file(path);
        assert_eq!(result.len(), 1, "Should only match lib.rs, not main.rs");
    }
}
