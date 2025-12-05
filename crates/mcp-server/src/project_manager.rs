use code_grapher_core::{
    CodeGrapherError, GraphStore, ProjectInfo, ProjectRegistry, Result, TextStore, VectorStore,
};
use code_grapher_storage::{load_graph, LanceDbVectorStore, TantivyTextStore};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::SystemTime;
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

/// Represents a project that has been loaded into memory
#[derive(Clone)]
pub struct LoadedProject {
    pub info: ProjectInfo,
    pub vector_store: Arc<RwLock<dyn VectorStore>>,
    pub graph_store: Arc<RwLock<dyn GraphStore>>,
    /// Optional text store for BM25 search (hybrid search)
    pub text_store: Option<Arc<RwLock<dyn TextStore>>>,
    pub loaded_at: SystemTime,
}

/// Manages multiple projects with LRU caching
pub struct ProjectManager {
    registry: Arc<RwLock<ProjectRegistry>>,
    #[allow(dead_code)]
    embedder: Arc<dyn code_grapher_core::Embedder>,
    loaded_projects: Arc<RwLock<HashMap<String, LoadedProject>>>,
    current_project: Arc<RwLock<Option<String>>>,
    max_loaded_projects: usize,
}

impl ProjectManager {
    /// Create a new ProjectManager
    pub fn new(
        registry: Arc<RwLock<ProjectRegistry>>,
        embedder: Arc<dyn code_grapher_core::Embedder>,
        max_loaded_projects: usize,
    ) -> Self {
        Self {
            registry,
            embedder,
            loaded_projects: Arc::new(RwLock::new(HashMap::new())),
            current_project: Arc::new(RwLock::new(None)),
            max_loaded_projects,
        }
    }

    /// Select a project by name, alias, or partial match
    pub async fn select_project(&self, identifier: &str) -> Result<ProjectInfo> {
        let registry = self.registry.read().await;

        // Try exact match by name or alias first
        if let Some(project) = registry.find_by_name(identifier) {
            let mut current = self.current_project.write().await;
            *current = Some(project.id.clone());
            info!("Selected project: {} ({})", project.name, project.id);
            return Ok(project.clone());
        }

        // Try fuzzy search
        let matches = registry.search(identifier);
        match matches.len() {
            0 => Err(CodeGrapherError::SymbolNotFound {
                symbol: format!("Project '{}' not found", identifier),
            }),
            1 => {
                let project = matches[0].clone();
                let mut current = self.current_project.write().await;
                *current = Some(project.id.clone());
                info!(
                    "Selected project: {} ({}) via fuzzy match",
                    project.name, project.id
                );
                Ok(project)
            }
            _ => {
                let names: Vec<_> = matches.iter().map(|p| p.name.as_str()).collect();
                Err(CodeGrapherError::McpError(format!(
                    "Multiple projects match '{}': {}",
                    identifier,
                    names.join(", ")
                )))
            }
        }
    }

    /// Get the currently selected project
    pub async fn get_current_project(&self) -> Result<ProjectInfo> {
        let project_id = self
            .current_project
            .read()
            .await
            .clone()
            .ok_or_else(|| CodeGrapherError::McpError("No project selected".to_string()))?;

        let registry = self.registry.read().await;
        registry
            .find_by_id(&project_id)
            .cloned()
            .ok_or_else(|| CodeGrapherError::SymbolNotFound {
                symbol: format!("Project {} not found in registry", project_id),
            })
    }

    /// Get a loaded project, loading it if necessary
    pub async fn get_or_load_project(&self, project_id: &str) -> Result<LoadedProject> {
        // Check if already loaded
        {
            let loaded = self.loaded_projects.read().await;
            if let Some(project) = loaded.get(project_id) {
                debug!("Project {} already loaded", project_id);
                return Ok(project.clone());
            }
        }

        // Load the project
        self.load_project(project_id).await
    }

    /// Load a project from disk
    async fn load_project(&self, project_id: &str) -> Result<LoadedProject> {
        info!("Loading project: {}", project_id);

        // Get project info from registry
        let registry = self.registry.read().await;
        let project_info = registry.find_by_id(project_id).cloned().ok_or_else(|| {
            CodeGrapherError::SymbolNotFound {
                symbol: format!("Project {} not found", project_id),
            }
        })?;

        drop(registry); // Release read lock

        // Load vector store
        let vector_store = LanceDbVectorStore::new(
            &project_info.storage_dir.join("vectors.lance"),
            "code_nodes",
        )
        .await?;

        // Load graph store
        let graph_file = project_info.storage_dir.join("graph.msgpack");
        let graph_store = if graph_file.exists() {
            load_graph(&graph_file)?
        } else {
            code_grapher_storage::PetGraphStore::new()
        };

        // Load text store (Tantivy) for hybrid search if available
        // Use read-only mode to allow concurrent indexing operations
        let tantivy_dir = project_info.storage_dir.join("tantivy_index");
        let text_store: Option<Arc<RwLock<dyn TextStore>>> = if tantivy_dir.exists() {
            match TantivyTextStore::open_read_only(&tantivy_dir) {
                Ok(store) => {
                    debug!("Loaded Tantivy text store in read-only mode for hybrid search");
                    Some(Arc::new(RwLock::new(store)))
                }
                Err(e) => {
                    warn!(
                        "Failed to load Tantivy text store (hybrid search disabled): {}",
                        e
                    );
                    None
                }
            }
        } else {
            debug!("Tantivy index not found (hybrid search disabled)");
            None
        };

        let loaded_project = LoadedProject {
            info: project_info.clone(),
            vector_store: Arc::new(RwLock::new(vector_store)),
            graph_store: Arc::new(RwLock::new(graph_store)),
            text_store,
            loaded_at: SystemTime::now(),
        };

        // Add to cache with LRU eviction
        {
            let mut loaded = self.loaded_projects.write().await;

            // Check if we need to evict
            if loaded.len() >= self.max_loaded_projects && !loaded.contains_key(project_id) {
                // Find oldest project and evict it
                if let Some((oldest_id, _)) = loaded
                    .iter()
                    .min_by_key(|(_, p)| p.loaded_at)
                    .map(|(id, p)| (id.clone(), p.clone()))
                {
                    loaded.remove(&oldest_id);
                    info!("Evicted project {} from cache due to LRU", oldest_id);
                }
            }

            loaded.insert(project_id.to_string(), loaded_project.clone());
        }

        info!(
            "Loaded project: {} ({} nodes, {} edges)",
            project_info.name, project_info.node_count, project_info.edge_count
        );

        Ok(loaded_project)
    }

    /// Get the current loaded project, or load it if needed
    pub async fn get_current_loaded(&self) -> Result<LoadedProject> {
        let project_id = self
            .current_project
            .read()
            .await
            .clone()
            .ok_or_else(|| CodeGrapherError::McpError("No project selected".to_string()))?;

        self.get_or_load_project(&project_id).await
    }

    /// List all available projects
    pub async fn list_projects(&self) -> Result<Vec<ProjectInfo>> {
        let registry = self.registry.read().await;
        let projects = registry.list_all();
        Ok(projects.into_iter().cloned().collect())
    }

    /// Get count of loaded projects
    pub async fn loaded_count(&self) -> usize {
        self.loaded_projects.read().await.len()
    }

    /// Get the currently selected project ID
    pub async fn current_project_id(&self) -> Option<String> {
        self.current_project.read().await.clone()
    }
}

// Tests need a real ONNX model to run, so they're commented out for now
// In integration tests, we can test ProjectManager with real models
