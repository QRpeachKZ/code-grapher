use anyhow::Result;
use clap::Args;
use code_grapher_core::{GraphStore, VectorStore, TextStore, ProjectInfo, ProjectRegistry};
use code_grapher_embedder::{EmbeddingModel, create_embedder};
use code_grapher_storage::{LanceDbVectorStore, PetGraphStore, TantivyTextStore, save_graph};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tracing::{info, warn};
use walkdir::WalkDir;
use chrono::Utc;

use crate::parser_factory::ParserFactory;

#[derive(Args)]
pub struct IndexCommand {
    /// Project path (default: current directory)
    #[arg(long, default_value = ".")]
    pub project: PathBuf,

    /// Force full re-index (ignore cache)
    #[arg(long)]
    pub force: bool,

    /// Index dependencies from site-packages
    #[arg(long)]
    pub include_deps: bool,

    /// Embedding model to use (nomic-coderank, bge-small)
    #[arg(long, default_value = "nomic-coderank")]
    pub model: String,

    /// Verbose output
    #[arg(short, long)]
    pub verbose: bool,
}

impl IndexCommand {
    pub async fn execute(&self) -> Result<()> {
        let start = Instant::now();

        info!("Starting indexing of project: {}", self.project.display());

        // Parse embedding model
        let embedding_model = EmbeddingModel::from_str(&self.model)
            .map_err(|e| anyhow::anyhow!("Invalid embedding model: {}", e))?;

        info!("Using embedding model: {} ({} dimensions)",
              embedding_model.as_str(), embedding_model.dimension());

        // Get project storage directory
        let storage_dir = self.get_storage_dir()?;

        if self.force && storage_dir.exists() {
            info!("Force mode: cleaning existing index data at {}", storage_dir.display());
            fs::remove_dir_all(&storage_dir)?;
        }

        fs::create_dir_all(&storage_dir)?;

        // Initialize embedder
        let embedder = create_embedder(embedding_model).await?;

        // Initialize vector store with model info
        let vector_store = LanceDbVectorStore::with_model_info(
            &storage_dir.join("vectors.lance"),
            "code_nodes",
            Some(embedding_model.as_str().to_string()),
            Some(embedding_model.dimension()),
        )
        .await?;

        // Check if migration is needed
        if !self.force && vector_store.needs_migration(embedding_model.as_str(), embedding_model.dimension()) {
            let stored_model = vector_store.get_model_name().unwrap_or("unknown".to_string());
            let stored_dim = vector_store.get_dimension().unwrap_or(0);

            warn!("Embedding model mismatch detected:");
            warn!("  Stored: {} ({} dimensions)", stored_model, stored_dim);
            warn!("  Current: {} ({} dimensions)", embedding_model.as_str(), embedding_model.dimension());
            warn!("  Use --force to re-index with the new model");

            anyhow::bail!("Embedding model mismatch. Re-run with --force to migrate.");
        }

        let text_store = TantivyTextStore::new(&storage_dir.join("tantivy_index"))?;
        let mut graph_store = PetGraphStore::new();

        // Discover all supported files (Python + Rust)
        let files = self.discover_supported_files()?;
        info!("Found {} supported files", files.len());

        if files.is_empty() {
            warn!("No supported files found in project");
            return Ok(());
        }

        // Load file hashes for incremental indexing
        let hash_file = storage_dir.join("file_hashes.json");
        let stored_hashes = self.load_file_hashes(&hash_file)?;

        // Compute current hashes
        let current_hashes = self.compute_file_hashes(&files)?;

        // Determine which files to process
        let files_to_index = if self.force {
            info!("Force mode: indexing all files");
            files.clone()
        } else {
            self.find_changed_files(&files, &stored_hashes, &current_hashes)?
        };

        if files_to_index.is_empty() {
            info!("No changes detected, index is up to date");
            return Ok(());
        }

        info!("Indexing {} files", files_to_index.len());

        // Parse files
        let mut all_nodes = Vec::new();
        let mut file_contents = Vec::new();
        let mut all_edges = Vec::new();

        // Group files by extension for batch processing per parser
        let mut files_by_ext: HashMap<String, Vec<&PathBuf>> = HashMap::new();
        for file_path in &files_to_index {
            if let Some(ext) = ParserFactory::get_extension(file_path) {
                files_by_ext.entry(ext).or_default().push(file_path);
            }
        }

        // Parse all files first (without extracting edges)
        for file_path in &files_to_index {
            info!("Parsing: {}", file_path.display());

            let content = fs::read_to_string(file_path)?;

            // Get appropriate parser for file type
            if let Some(ext) = ParserFactory::get_extension(file_path) {
                match ParserFactory::create_parser(&ext) {
                    Ok(parser) => {
                        match parser.parse_file(file_path, &content) {
                            Ok(nodes) => {
                                info!("  Found {} nodes", nodes.len());
                                file_contents.push((file_path.clone(), content.clone()));
                                all_nodes.extend(nodes);
                            }
                            Err(e) => {
                                warn!("Failed to parse {}: {}", file_path.display(), e);
                            }
                        }
                    }
                    Err(e) => {
                        warn!("No parser for {}: {}", file_path.display(), e);
                    }
                }
            }
        }

        // Extract edges ONCE after all nodes are collected (per parser type)
        info!("Extracting edges...");
        for (ext, _) in &files_by_ext {
            if let Ok(parser) = ParserFactory::create_parser(ext) {
                if let Ok(edges) = parser.extract_edges(&all_nodes, &file_contents) {
                    all_edges.extend(edges);
                }
            }
        }

        info!("Total nodes parsed: {}", all_nodes.len());

        // Generate embeddings
        info!("Generating embeddings...");
        let texts: Vec<String> = all_nodes
            .iter()
            .map(|n| n.to_embedding_text())
            .collect();

        let embeddings = embedder.embed_batch(&texts).await?;
        info!("Generated {} embeddings", embeddings.len());

        // Store in vector database
        info!("Storing in vector database...");
        vector_store.upsert(&all_nodes, &embeddings).await?;

        // Index in BM25 text store
        info!("Building BM25 text index...");
        text_store.index(&all_nodes).await?;
        text_store.commit().await?;

        // Build graph
        info!("Building dependency graph...");
        for node in &all_nodes {
            graph_store.add_node(node.clone())?;
        }

        info!("Found {} edges", all_edges.len());

        for edge in all_edges {
            graph_store.add_edge(edge.from_id, edge.to_id, edge.kind)?;
        }

        // Save graph
        let graph_file = storage_dir.join("graph.msgpack");
        save_graph(&graph_store, &graph_file)?;

        // Save metadata
        self.save_metadata(&storage_dir, all_nodes.len(), graph_store.all_edges().len(), files.len())?;

        // Save file hashes
        self.save_file_hashes(&hash_file, &current_hashes)?;

        // Update project registry
        let edge_count = graph_store.all_edges().len();
        self.update_project_registry(&storage_dir, all_nodes.len(), edge_count)?;

        let duration = start.elapsed();
        info!(
            "Indexing completed in {:.2}s: {} nodes, {} edges from {} files",
            duration.as_secs_f64(),
            all_nodes.len(),
            graph_store.all_edges().len(),
            files.len()
        );

        Ok(())
    }

    fn get_storage_dir(&self) -> Result<PathBuf> {
        let dirs = directories::ProjectDirs::from("", "", "code-grapher")
            .ok_or_else(|| anyhow::anyhow!("Failed to get project directories"))?;

        let data_dir = dirs.data_dir();

        // Create hash of project path
        let project_abs = self.project.canonicalize()?;
        let mut hasher = Sha256::new();
        hasher.update(project_abs.to_string_lossy().as_bytes());
        let hash = format!("{:x}", hasher.finalize());
        let project_hash = &hash[..16];

        Ok(data_dir.join("projects").join(project_hash))
    }


    fn discover_supported_files(&self) -> Result<Vec<PathBuf>> {
        let mut files = Vec::new();

        let exclude_patterns = vec![
            "__pycache__",
            ".git",
            ".venv",
            "venv",
            ".mypy_cache",
            ".pytest_cache",
            "node_modules",
            "dist",
            "build",
            "target",
        ];

        for entry in WalkDir::new(&self.project)
            .follow_links(false)
            .into_iter()
            .filter_entry(|e| {
                !exclude_patterns
                    .iter()
                    .any(|pat| e.path().to_string_lossy().contains(pat))
            })
        {
            let entry = entry?;
            let path = entry.path();

            if path.is_file() && ParserFactory::is_supported(path) {
                files.push(path.to_path_buf());
            }
        }

        Ok(files)
    }

    fn load_file_hashes(&self, path: &Path) -> Result<HashMap<PathBuf, String>> {
        if !path.exists() {
            return Ok(HashMap::new());
        }

        let content = fs::read_to_string(path)?;
        let hashes: HashMap<PathBuf, String> = serde_json::from_str(&content)?;
        Ok(hashes)
    }

    fn save_file_hashes(&self, path: &Path, hashes: &HashMap<PathBuf, String>) -> Result<()> {
        let content = serde_json::to_string_pretty(hashes)?;
        fs::write(path, content)?;
        Ok(())
    }

    fn compute_file_hashes(&self, files: &[PathBuf]) -> Result<HashMap<PathBuf, String>> {
        let mut hashes = HashMap::new();

        for file in files {
            let content = fs::read(file)?;
            let mut hasher = Sha256::new();
            hasher.update(&content);
            let hash = format!("{:x}", hasher.finalize());
            hashes.insert(file.clone(), hash);
        }

        Ok(hashes)
    }

    fn find_changed_files(
        &self,
        files: &[PathBuf],
        stored_hashes: &HashMap<PathBuf, String>,
        current_hashes: &HashMap<PathBuf, String>,
    ) -> Result<Vec<PathBuf>> {
        let mut changed = Vec::new();

        for file in files {
            let current_hash = current_hashes.get(file);
            let stored_hash = stored_hashes.get(file);

            if current_hash != stored_hash {
                changed.push(file.clone());
            }
        }

        Ok(changed)
    }

    fn save_metadata(&self, storage_dir: &Path, node_count: usize, edge_count: usize, file_count: usize) -> Result<()> {
        let canonical_path = self.project.canonicalize()?;
        let metadata = serde_json::json!({
            "name": canonical_path.file_name().and_then(|s| s.to_str()).unwrap_or("unknown"),
            "root_path": canonical_path,
            "created_at": chrono::Utc::now().to_rfc3339(),
            "last_indexed_at": chrono::Utc::now().to_rfc3339(),
            "node_count": node_count,
            "edge_count": edge_count,
            "indexed_files": file_count,
            "config": {
                "include_dependencies": self.include_deps,
                "exclude_patterns": ["__pycache__", ".git", "venv"]
            }
        });

        let metadata_file = storage_dir.join("metadata.json");
        fs::write(metadata_file, serde_json::to_string_pretty(&metadata)?)?;

        Ok(())
    }

    fn update_project_registry(&self, storage_dir: &Path, node_count: usize, edge_count: usize) -> Result<()> {
        // Load or create registry
        let mut registry = ProjectRegistry::load()
            .unwrap_or_else(|_| ProjectRegistry::new());

        // Create project ID from storage path
        let project_id = storage_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();

        // Create project info
        let canonical_path = self.project.canonicalize()?;
        let project_info = ProjectInfo {
            id: project_id.clone(),
            name: canonical_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string(),
            aliases: vec![],
            root_path: canonical_path.clone(),
            description: None,
            languages: self.detect_languages()?,
            keywords: vec![],
            indexed_at: Utc::now(),
            node_count,
            edge_count,
            last_accessed: None,
            tags: vec![],
            storage_dir: storage_dir.to_path_buf(),
        };

        // Register or update project
        registry.register(project_info);

        // Save registry
        registry.save().map_err(|e| anyhow::anyhow!("Failed to save project registry: {}", e))?;

        info!("Project registered in global registry");

        Ok(())
    }

    fn detect_languages(&self) -> Result<Vec<String>> {
        let mut languages = std::collections::HashSet::new();

        for entry in WalkDir::new(&self.project)
            .into_iter()
            .filter_map(|e| e.ok())
        {
            if entry.path().is_file() {
                if let Some(ext) = entry.path().extension() {
                    match ext.to_str() {
                        Some("py") => { languages.insert("python".to_string()); }
                        Some("rs") => { languages.insert("rust".to_string()); }
                        Some("ts") | Some("tsx") => { languages.insert("typescript".to_string()); }
                        Some("js") | Some("jsx") => { languages.insert("javascript".to_string()); }
                        _ => {}
                    }
                }
            }
        }

        Ok(languages.into_iter().collect())
    }
}
