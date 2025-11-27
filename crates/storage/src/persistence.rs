use code_grapher_core::{GraphStore, Result};
use std::fs;
use std::path::Path;

use crate::graph::{deserialize_graph, PetGraphStore};

/// Save graph to disk
pub fn save_graph(graph: &PetGraphStore, path: &Path) -> Result<()> {
    let data = graph.serialize()?;
    fs::write(path, data).map_err(|e| {
        code_grapher_core::CodeGrapherError::StorageError(format!(
            "Failed to write graph file: {}",
            e
        ))
    })?;
    Ok(())
}

/// Load graph from disk
pub fn load_graph(path: &Path) -> Result<PetGraphStore> {
    let data = fs::read(path).map_err(|e| {
        code_grapher_core::CodeGrapherError::StorageError(format!(
            "Failed to read graph file: {}",
            e
        ))
    })?;

    deserialize_graph(&data)
}
