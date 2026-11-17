use anyhow::Result;
use chrono::Utc;
use clap::Args;
use code_grapher_core::{
    CodeGrapherError, CodeNode, GraphStore, IntegrationLink, IntegrationRole, ProjectInfo,
    ProjectRegistry, TextStore, VectorBackend, VectorStore,
};
use code_grapher_core::{NodeKind, Parser as ParserTrait};
#[cfg(feature = "local")]
use code_grapher_embedder::create_embedder;
use code_grapher_embedder::EmbeddingModel;
use code_grapher_llm::create_generator;
use code_grapher_parser::{
    grace::merge::{synthesize_file_module, wire_contains_edges},
    FastApiDetector, HttpxDetector, IntegrationMatcher, PydanticExtractor,
};
use code_grapher_storage::{
    save_graph, IntegrationStore, LanceDbVectorStore, PetGraphStore, QdrantVectorStore,
    TantivyTextStore,
};
use indicatif::{ProgressBar, ProgressStyle};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;
use tracing::{debug, warn};
use walkdir::WalkDir;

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

    /// Embedding model to use (bge-small, bge-base, bge-m3, nomic-coderank)
    #[arg(long, default_value = "bge-m3")]
    pub model: String,

    /// Vector database backend (lance, qdrant)
    #[arg(long, default_value = "qdrant")]
    pub db: String,

    /// Qdrant server URL (only used with --db qdrant)
    #[arg(long, default_value = "http://localhost:6334")]
    pub qdrant_url: String,

    /// Enable debug output (warning: generates many tokens)
    #[arg(long)]
    pub debug: bool,

    /// Verbose output (deprecated, use --debug)
    #[arg(short, long)]
    pub verbose: bool,

    /// Enable LLM-generated semantic descriptions for code chunks.
    /// Requires ANTHROPIC_API_KEY environment variable.
    /// This improves search quality for natural language queries.
    #[arg(long)]
    pub llm: bool,
}

impl IndexCommand {
    pub async fn execute(&self) -> Result<()> {
        // Check for local feature at the start
        #[cfg(not(feature = "local"))]
        return Err(anyhow::anyhow!(
            "Indexing requires local ML features. Build with 'cargo build --features local' or use pre-indexed data."
        ));

        #[cfg(feature = "local")]
        {
            let start = Instant::now();

            // Show debug warning if enabled
            if self.debug || self.verbose {
                eprintln!("⚠️  Debug mode enabled - this will generate a lot of output tokens!");
                eprintln!("   Consider disabling --debug for LLM context efficiency.\n");
            }

            // Get project name for display
            let project_name = self
                .project
                .canonicalize()
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
                .unwrap_or_else(|| ".".to_string());

            eprintln!("📦 Indexing: {}", project_name);

            // Parse embedding model
            let embedding_model = EmbeddingModel::from_str(&self.model)
                .map_err(|e| anyhow::anyhow!("Invalid embedding model: {}", e))?;

            self.debug_log(&format!(
                "Model: {} ({} dims)",
                embedding_model.as_str(),
                embedding_model.dimension()
            ));

            // Get project storage directory
            let storage_dir = self.get_storage_dir()?;

            if self.force && storage_dir.exists() {
                self.debug_log(&format!("Force mode: cleaning {}", storage_dir.display()));
                fs::remove_dir_all(&storage_dir)?;
            }

            fs::create_dir_all(&storage_dir)?;

            // Parse vector backend
            let vector_backend =
                VectorBackend::from_str(&self.db).map_err(|e| anyhow::anyhow!("{}", e))?;

            self.debug_log(&format!("Vector backend: {}", vector_backend));

            // Initialize embedder with progress
            let pb = self.create_spinner("Initializing embedder...");
            let embedder = create_embedder(embedding_model).await?;
            pb.finish_and_clear();

            // Initialize vector store based on backend
            let vector_store: Arc<dyn VectorStore> = match vector_backend {
                VectorBackend::Lance => {
                    let lance_store = LanceDbVectorStore::with_model_info(
                        &storage_dir.join("vectors.lance"),
                        "code_nodes",
                        Some(embedding_model.as_str().to_string()),
                        Some(embedding_model.dimension()),
                    )
                    .await?;

                    // Check if migration is needed (only for Lance)
                    if !self.force
                        && lance_store
                            .needs_migration(embedding_model.as_str(), embedding_model.dimension())
                    {
                        let stored_model = lance_store
                            .get_model_name()
                            .unwrap_or("unknown".to_string());
                        let stored_dim = lance_store.get_dimension().unwrap_or(0);

                        eprintln!(
                            "⚠️  Model mismatch: {} ({} dims) → {} ({} dims)",
                            stored_model,
                            stored_dim,
                            embedding_model.as_str(),
                            embedding_model.dimension()
                        );
                        eprintln!("   Run with --force to re-index.");
                        anyhow::bail!("Embedding model mismatch. Re-run with --force to migrate.");
                    }

                    Arc::new(lance_store)
                }
                VectorBackend::Qdrant => {
                    let pb = self
                        .create_spinner(&format!("Connecting to Qdrant ({})...", self.qdrant_url));

                    let qdrant_store = QdrantVectorStore::new(
                        &self.qdrant_url,
                        Some("code_nodes"),
                        embedding_model.dimension(),
                    )
                    .await
                    .map_err(|e| anyhow::anyhow!("Failed to connect to Qdrant: {}", e))?;

                    // Verify connection
                    if !qdrant_store.health_check().await.unwrap_or(false) {
                        pb.finish_and_clear();
                        anyhow::bail!(
                            "Cannot connect to Qdrant at {}. \
                        Start Qdrant with: docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant",
                            self.qdrant_url
                        );
                    }

                    pb.finish_and_clear();
                    eprintln!("   Connected to Qdrant at {}", self.qdrant_url);

                    // Set project_id for Qdrant operations
                    qdrant_store.set_project_id(&project_name);

                    // Note: clear() is called later, right before upsert,
                    // to avoid data loss if indexing fails mid-process

                    Arc::new(qdrant_store)
                }
            };

            let text_store = TantivyTextStore::new(&storage_dir.join("tantivy_index"))?;
            let mut graph_store = PetGraphStore::new();

            // Discover files
            let pb = self.create_spinner("Discovering files...");
            let files = self.discover_supported_files()?;
            pb.finish_and_clear();

            if files.is_empty() {
                eprintln!("⚠️  No supported files found");
                return Ok(());
            }

            // Load file hashes for incremental indexing
            let hash_file = storage_dir.join("file_hashes.json");
            let stored_hashes = self.load_file_hashes(&hash_file)?;
            let current_hashes = self.compute_file_hashes(&files)?;

            // Determine which files to process
            let files_to_index = if self.force {
                files.clone()
            } else {
                self.find_changed_files(&files, &stored_hashes, &current_hashes)?
            };

            // Find deleted files (previously indexed but no longer on disk)
            let deleted_files = if self.force {
                Vec::new() // Force mode clears everything anyway
            } else {
                self.find_deleted_files(&files, &stored_hashes)
            };

            // Combine changed and deleted files for cleanup
            let files_to_cleanup: Vec<PathBuf> = files_to_index
                .iter()
                .chain(deleted_files.iter())
                .cloned()
                .collect();

            // Clean up old chunks for modified/deleted files BEFORE indexing
            if !files_to_cleanup.is_empty() && !self.force {
                let pb = self.create_spinner("Cleaning up old chunks...");
                let deleted_count = vector_store.delete_by_file_paths(&files_to_cleanup).await?;
                pb.finish_and_clear();

                if deleted_count > 0 || !deleted_files.is_empty() {
                    self.debug_log(&format!(
                        "Cleaned up: {} chunks from {} modified files, {} deleted files detected",
                        deleted_count,
                        files_to_index.len(),
                        deleted_files.len()
                    ));
                }
            }

            if files_to_index.is_empty() && deleted_files.is_empty() {
                eprintln!("✓ Index is up to date ({} files)", files.len());
                return Ok(());
            }

            if files_to_index.is_empty() && !deleted_files.is_empty() {
                // Only deletions, no new files to index
                eprintln!(
                    "✓ Cleaned up {} deleted files ({} total files)",
                    deleted_files.len(),
                    files.len()
                );
                // Still need to save updated hashes (without deleted files)
                self.save_file_hashes(&hash_file, &current_hashes)?;
                return Ok(());
            }

            eprintln!(
                "   {} files to index (of {} total){}",
                files_to_index.len(),
                files.len(),
                if !deleted_files.is_empty() {
                    format!(", {} deleted", deleted_files.len())
                } else {
                    String::new()
                }
            );

            // Parse files with progress bar
            let mut all_nodes = Vec::new();
            let mut file_contents = Vec::new();
            let mut all_edges = Vec::new();
            let mut parse_errors = 0;

            // Detect GRACE mode (auto-active when docs/knowledge-graph.xml exists).
            let project_ctx = ParserFactory::create_for_project(&self.project)?;
            if project_ctx.grace.is_some() {
                self.debug_log(&format!(
                    "GRACE mode active (manifest at {}/docs/knowledge-graph.xml)",
                    project_ctx.project_root.display()
                ));
            }

            let pb = self.create_progress_bar(files_to_index.len() as u64, "Parsing");

            // Group files by extension
            let mut files_by_ext: HashMap<String, Vec<&PathBuf>> = HashMap::new();
            for file_path in &files_to_index {
                if let Some(ext) = ParserFactory::get_extension(file_path) {
                    files_by_ext.entry(ext).or_default().push(file_path);
                }
            }

            for file_path in &files_to_index {
                pb.set_message(
                    file_path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default(),
                );

                let content = match fs::read_to_string(file_path) {
                    Ok(c) => c,
                    Err(e) => {
                        self.debug_log(&format!("Read error {}: {}", file_path.display(), e));
                        parse_errors += 1;
                        pb.inc(1);
                        continue;
                    }
                };

                if let Some(ext) = ParserFactory::get_extension(file_path) {
                    match ParserFactory::create_parser(&ext) {
                        Ok(parser) => match parser.parse_file(file_path, &content) {
                            Ok(mut nodes) => {
                                self.debug_log(&format!(
                                    "Parsed {}: {} nodes",
                                    file_path.display(),
                                    nodes.len()
                                ));

                                // GRACE per-file enrichment: synthesize file-Module
                                // (with contract + named-block chunks) and wire
                                // Contains edges to the tree-sitter nodes.
                                if let Some(ref grace) = project_ctx.grace {
                                    let grace_nodes =
                                        grace.parse_file(file_path, &content).unwrap_or_default();
                                    let mut module_node = grace_nodes
                                        .into_iter()
                                        .find(|n| matches!(n.kind, NodeKind::Module));

                                    // Fallback: declared XML contract for files
                                    // without an in-source MODULE_CONTRACT.
                                    if module_node.is_none() {
                                        if let Some(ref pg) = project_ctx.project_graph {
                                            if let Some(declared_contract) =
                                                pg.contracts_by_file_path.get(file_path)
                                            {
                                                module_node = Some(synthesize_file_module(
                                                    &project_ctx.project_root,
                                                    file_path,
                                                    &content,
                                                    Some(declared_contract.clone()),
                                                    &[],
                                                ));
                                            }
                                        }
                                    } else if module_node
                                        .as_ref()
                                        .and_then(|m| m.contract.as_ref())
                                        .is_none()
                                    {
                                        // In-source blocks but no MODULE_CONTRACT: try
                                        // declared XML contract before falling back.
                                        if let Some(ref pg) = project_ctx.project_graph {
                                            if let Some(declared_contract) =
                                                pg.contracts_by_file_path.get(file_path)
                                            {
                                                if let Some(ref mut m) = module_node {
                                                    m.contract = Some(declared_contract.clone());
                                                }
                                            }
                                        }
                                    }

                                    if let Some(module) = module_node {
                                        let contains_edges =
                                            wire_contains_edges(module.id, file_path, &nodes);
                                        all_edges.extend(contains_edges);
                                        nodes.push(module);
                                    }
                                }

                                file_contents.push((file_path.clone(), content));
                                all_nodes.extend(nodes);
                            }
                            Err(e) => {
                                self.debug_log(&format!(
                                    "Parse error {}: {}",
                                    file_path.display(),
                                    e
                                ));
                                parse_errors += 1;
                            }
                        },
                        Err(e) => {
                            self.debug_log(&format!(
                                "No parser for {}: {}",
                                file_path.display(),
                                e
                            ));
                            parse_errors += 1;
                        }
                    }
                }

                pb.inc(1);
            }
            pb.finish_and_clear();

            if parse_errors > 0 {
                self.debug_log(&format!("{} files had parse errors", parse_errors));
            }

            // Extract edges
            let pb = self.create_spinner("Extracting dependencies...");
            for ext in files_by_ext.keys() {
                if let Ok(parser) = ParserFactory::create_parser(ext) {
                    if let Ok(edges) = parser.extract_edges(&all_nodes, &file_contents) {
                        all_edges.extend(edges);
                    }
                }
            }
            pb.finish_and_clear();

            self.debug_log(&format!(
                "Found {} nodes, {} edges",
                all_nodes.len(),
                all_edges.len()
            ));

            // Generate LLM descriptions for chunks (if enabled)
            if self.llm {
                all_nodes = self.generate_llm_descriptions(all_nodes).await?;
            }

            // Generate embeddings
            let pb = self.create_progress_bar(all_nodes.len() as u64, "Embedding");
            let texts: Vec<String> = all_nodes.iter().map(|n| n.to_embedding_text()).collect();

            // Batch embedding with progress updates
            let batch_size = 32;
            let mut embeddings = Vec::with_capacity(texts.len());

            for chunk in texts.chunks(batch_size) {
                let batch_embeddings = embedder.embed_batch(chunk).await?;
                embeddings.extend(batch_embeddings);
                pb.inc(chunk.len() as u64);
            }
            pb.finish_and_clear();

            // Validate embeddings before storage - detect zero vectors early
            self.debug_log("Validating embeddings...");
            for (node, embedding) in all_nodes.iter().zip(embeddings.iter()) {
                // Check for zero vector (L2 norm == 0)
                let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm == 0.0 {
                    let embedding_text = node.to_embedding_text();
                    return Err(CodeGrapherError::EmbeddingError(format!(
                        "Zero-length embedding vector for node '{}' ({}). Embedding text length: '{}'",
                        node.qualified_name,
                        node.file_path.display(),
                        embedding_text.len()
                    )).into());
                }
            }

            self.debug_log(&format!(
                "All {} embeddings validated (non-zero vectors)",
                embeddings.len()
            ));

            // Clear old data before storing new (only in force mode)
            // This is done here (after parsing/embedding) to avoid data loss if indexing fails
            if self.force {
                let pb =
                    self.create_spinner(&format!("Clearing old data for '{}'...", project_name));
                vector_store.clear(&project_name).await?;
                pb.finish_and_clear();
                self.debug_log(&format!(
                    "Force mode: cleared old vectors for project '{}'",
                    project_name
                ));
            }

            // Store data
            let pb = self.create_spinner("Storing vectors...");
            vector_store.upsert(&all_nodes, &embeddings).await?;
            pb.finish_and_clear();

            let pb = self.create_spinner("Building text index...");
            text_store.index(&all_nodes).await?;
            text_store.commit().await?;
            pb.finish_and_clear();

            let pb = self.create_spinner("Building graph...");
            for node in &all_nodes {
                graph_store.add_node(node.clone())?;
            }
            for edge in all_edges {
                graph_store.add_edge(edge.from_id, edge.to_id, edge.kind)?;
            }

            let graph_file = storage_dir.join("graph.msgpack");
            save_graph(&graph_store, &graph_file)?;
            pb.finish_and_clear();

            // Get project ID for integration store
            let project_id = storage_dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string();

            // HTTP Integration Detection (optional - errors don't block main indexing)
            let (endpoint_count, call_count) = self
                .detect_http_integrations(&storage_dir, &project_id, &file_contents)
                .await;

            // Save metadata
            self.save_metadata(
                &storage_dir,
                all_nodes.len(),
                graph_store.all_edges().len(),
                files.len(),
            )?;
            self.save_file_hashes(&hash_file, &current_hashes)?;

            let edge_count = graph_store.all_edges().len();
            self.update_project_registry(&storage_dir, all_nodes.len(), edge_count)?;

            let duration = start.elapsed();

            // Compact summary
            if endpoint_count > 0 || call_count > 0 {
                eprintln!(
                    "✓ Done in {:.1}s: {} nodes, {} edges, {} files, {} endpoints, {} HTTP calls",
                    duration.as_secs_f64(),
                    all_nodes.len(),
                    edge_count,
                    files.len(),
                    endpoint_count,
                    call_count
                );
            } else {
                eprintln!(
                    "✓ Done in {:.1}s: {} nodes, {} edges, {} files",
                    duration.as_secs_f64(),
                    all_nodes.len(),
                    edge_count,
                    files.len()
                );
            }

            Ok(())
        } // end #[cfg(feature = "local")]
    }

    /// Log message only in debug mode
    fn debug_log(&self, msg: &str) {
        if self.debug || self.verbose {
            debug!("{}", msg);
            // Also print to stderr for visibility when RUST_LOG not set
            eprintln!("  [debug] {}", msg);
        }
    }

    /// Generate LLM descriptions for code chunks.
    ///
    /// This enriches the embedding text with semantic descriptions
    /// that bridge the gap between code syntax and natural language queries.
    async fn generate_llm_descriptions(&self, mut nodes: Vec<CodeNode>) -> Result<Vec<CodeNode>> {
        use code_grapher_core::{CodeGrapherConfig, LLMProvider};

        // Load LLM config from global config file
        let global_config = CodeGrapherConfig::load(Some(&self.project));
        let mut config = global_config.llm;
        config.enabled = true;

        // Check if configuration is valid for the selected provider
        let is_valid = match config.provider {
            LLMProvider::Ollama => {
                // Ollama doesn't need API key, just endpoint
                config.effective_endpoint().is_some()
            }
            LLMProvider::Local => {
                // Local needs endpoint
                config.endpoint.is_some()
            }
            _ => {
                // Remote providers need API key
                config.get_api_key().is_some()
            }
        };

        if !is_valid {
            let hint = match config.provider {
                LLMProvider::Anthropic => "Set ANTHROPIC_API_KEY environment variable.",
                LLMProvider::OpenAI => "Set OPENAI_API_KEY environment variable.",
                LLMProvider::Ollama => "Ensure Ollama is running at the configured endpoint.",
                LLMProvider::Local => "Set endpoint in config.",
            };
            eprintln!(
                "⚠️  LLM provider '{}' not configured. Skipping LLM description generation.",
                config.provider
            );
            eprintln!("   {}", hint);
            return Ok(nodes);
        }

        eprintln!(
            "   Using LLM provider: {} (model: {})",
            config.provider, config.model
        );

        // Create generator
        let generator = match create_generator(&config).await {
            Ok(g) => g,
            Err(e) => {
                warn!("Failed to create LLM generator: {}", e);
                eprintln!("⚠️  Failed to create LLM generator: {}", e);
                return Ok(nodes);
            }
        };

        // Count total chunks that need descriptions
        let total_chunks: usize = nodes
            .iter()
            .map(|n| {
                n.chunks
                    .iter()
                    .filter(|c| {
                        c.llm_description.is_none() && c.content.len() >= config.min_chunk_size
                    })
                    .count()
            })
            .sum();

        if total_chunks == 0 {
            self.debug_log("No chunks need LLM descriptions");
            return Ok(nodes);
        }

        eprintln!(
            "   Generating LLM descriptions for {} chunks...",
            total_chunks
        );
        let pb = self.create_progress_bar(total_chunks as u64, "LLM");

        let mut generated_count = 0;
        let mut error_count = 0;

        for node in &mut nodes {
            for chunk in &mut node.chunks {
                // Skip if already has description or too small
                if chunk.llm_description.is_some() || chunk.content.len() < config.min_chunk_size {
                    continue;
                }

                // Generate context from node info
                let context = format!(
                    "{} {} in {}",
                    node.kind.as_str(),
                    node.name,
                    node.file_path.display()
                );

                match generator.generate(chunk, Some(&context)).await {
                    Ok(desc) => {
                        if !desc.is_empty() {
                            chunk.llm_description = Some(desc);
                            generated_count += 1;
                        }
                    }
                    Err(e) => {
                        self.debug_log(&format!("LLM error for {}: {}", node.name, e));
                        error_count += 1;
                    }
                }

                pb.inc(1);
            }
        }

        pb.finish_and_clear();

        if error_count > 0 {
            eprintln!(
                "   Generated {} descriptions ({} errors)",
                generated_count, error_count
            );
        } else {
            eprintln!("   Generated {} semantic descriptions", generated_count);
        }

        Ok(nodes)
    }

    /// Create a spinner for indeterminate progress
    fn create_spinner(&self, msg: &str) -> ProgressBar {
        let pb = ProgressBar::new_spinner();
        pb.set_style(
            ProgressStyle::default_spinner()
                .template("{spinner:.cyan} {msg}")
                .unwrap(),
        );
        pb.set_message(msg.to_string());
        pb.enable_steady_tick(std::time::Duration::from_millis(100));
        pb
    }

    /// Create a progress bar for determinate progress
    fn create_progress_bar(&self, len: u64, prefix: &str) -> ProgressBar {
        let pb = ProgressBar::new(len);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{prefix:.cyan} [{bar:30.cyan/dim}] {pos}/{len} {msg}")
                .unwrap()
                .progress_chars("█▓░"),
        );
        pb.set_prefix(prefix.to_string());
        pb
    }

    fn get_storage_dir(&self) -> Result<PathBuf> {
        let dirs = directories::ProjectDirs::from("", "", "code-grapher")
            .ok_or_else(|| anyhow::anyhow!("Failed to get project directories"))?;

        let data_dir = dirs.data_dir();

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

    /// Find files that were previously indexed but no longer exist on disk.
    ///
    /// Compares stored file hashes with current files to detect deletions.
    fn find_deleted_files(
        &self,
        current_files: &[PathBuf],
        stored_hashes: &HashMap<PathBuf, String>,
    ) -> Vec<PathBuf> {
        let current_set: std::collections::HashSet<&PathBuf> = current_files.iter().collect();

        stored_hashes
            .keys()
            .filter(|path| !current_set.contains(path))
            .cloned()
            .collect()
    }

    fn save_metadata(
        &self,
        storage_dir: &Path,
        node_count: usize,
        edge_count: usize,
        file_count: usize,
    ) -> Result<()> {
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

    fn update_project_registry(
        &self,
        storage_dir: &Path,
        node_count: usize,
        edge_count: usize,
    ) -> Result<()> {
        let mut registry = ProjectRegistry::load().unwrap_or_else(|_| ProjectRegistry::new());

        let project_id = storage_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();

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

        registry.register(project_info);
        registry
            .save()
            .map_err(|e| anyhow::anyhow!("Failed to save project registry: {}", e))?;

        self.debug_log("Project registered in global registry");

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
                        Some("py") => {
                            languages.insert("python".to_string());
                        }
                        Some("rs") => {
                            languages.insert("rust".to_string());
                        }
                        Some("ts") | Some("tsx") => {
                            languages.insert("typescript".to_string());
                        }
                        Some("js") | Some("jsx") => {
                            languages.insert("javascript".to_string());
                        }
                        _ => {}
                    }
                }
            }
        }

        Ok(languages.into_iter().collect())
    }

    /// Detect HTTP integrations (FastAPI endpoints and httpx calls).
    ///
    /// This is an optional feature - errors are logged but do not block
    /// the main indexing pipeline.
    ///
    /// Returns (endpoint_count, call_count).
    async fn detect_http_integrations(
        &self,
        storage_dir: &Path,
        project_id: &str,
        file_contents: &[(PathBuf, String)],
    ) -> (usize, usize) {
        let pb = self.create_spinner("Detecting HTTP integrations...");

        // Filter Python files only (HTTP detection currently only supports Python)
        let python_files: Vec<_> = file_contents
            .iter()
            .filter(|(path, _)| {
                path.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e == "py")
                    .unwrap_or(false)
            })
            .collect();

        if python_files.is_empty() {
            pb.finish_and_clear();
            return (0, 0);
        }

        // Initialize detectors
        let fastapi_detector = match FastApiDetector::new() {
            Ok(d) => d,
            Err(e) => {
                warn!("Failed to initialize FastAPI detector: {}", e);
                pb.finish_and_clear();
                return (0, 0);
            }
        };

        let httpx_detector = match HttpxDetector::new() {
            Ok(d) => d,
            Err(e) => {
                warn!("Failed to initialize httpx detector: {}", e);
                pb.finish_and_clear();
                return (0, 0);
            }
        };

        let pydantic_extractor = match PydanticExtractor::new() {
            Ok(e) => e,
            Err(e) => {
                warn!("Failed to initialize Pydantic extractor: {}", e);
                pb.finish_and_clear();
                return (0, 0);
            }
        };

        // Detect endpoints and calls
        let mut all_endpoints = Vec::new();
        let mut all_calls = Vec::new();
        let mut all_schemas = Vec::new();

        for (path, content) in &python_files {
            let file_path = path.to_string_lossy();

            // Detect FastAPI endpoints
            let endpoints = fastapi_detector.detect_endpoints(content, &file_path);
            all_endpoints.extend(endpoints);

            // Detect httpx/requests calls
            let calls = httpx_detector.detect_calls(content, &file_path);
            all_calls.extend(calls);

            // Extract Pydantic schemas
            let schemas = pydantic_extractor.extract_schemas(content, &file_path);
            all_schemas.extend(schemas);
        }

        self.debug_log(&format!(
            "HTTP detection: {} endpoints, {} calls, {} schemas",
            all_endpoints.len(),
            all_calls.len(),
            all_schemas.len()
        ));

        // Match integrations for cross-reference insights
        let matcher = IntegrationMatcher::new();
        let _matches = matcher.match_integrations(&all_endpoints, &all_calls, Some(&all_schemas));

        // Store integrations
        let integration_result = self
            .store_http_integrations(storage_dir, project_id, &all_endpoints, &all_calls)
            .await;

        if let Err(e) = integration_result {
            warn!("Failed to store HTTP integrations: {}", e);
        }

        pb.finish_and_clear();

        (all_endpoints.len(), all_calls.len())
    }

    /// Store detected HTTP integrations in the IntegrationStore.
    async fn store_http_integrations(
        &self,
        storage_dir: &Path,
        project_id: &str,
        endpoints: &[code_grapher_core::DetectedHttpEndpoint],
        calls: &[code_grapher_core::DetectedHttpCall],
    ) -> Result<()> {
        // Load or create integration store
        let integration_store = IntegrationStore::load_or_create(storage_dir.to_path_buf())
            .await
            .map_err(|e| anyhow::anyhow!("Failed to load integration store: {}", e))?;

        // Clear old integrations for this project
        integration_store
            .remove_project(project_id)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to remove old integrations: {}", e))?;

        // Add endpoint integrations (providers)
        for endpoint in endpoints {
            let normalized_path = FastApiDetector::normalize_path_pattern(&endpoint.path);

            let link = IntegrationLink::new(
                project_id,
                endpoint.handler_node_id,
                &endpoint.handler_name,
                &endpoint.file_path,
                IntegrationRole::Provider,
            );

            if let Err(e) = integration_store
                .find_or_create(endpoint.method, &normalized_path, link)
                .await
            {
                self.debug_log(&format!(
                    "Failed to store endpoint {}: {}",
                    endpoint.path, e
                ));
            }
        }

        // Add HTTP call integrations (consumers)
        for call in calls {
            let normalized_path = HttpxDetector::normalize_path_pattern(&call.url_pattern);

            let link = IntegrationLink::new(
                project_id,
                call.caller_node_id,
                &call.caller_name,
                &call.file_path,
                IntegrationRole::Consumer,
            );

            if let Err(e) = integration_store
                .find_or_create(call.method, &normalized_path, link)
                .await
            {
                self.debug_log(&format!(
                    "Failed to store HTTP call {}: {}",
                    call.url_pattern, e
                ));
            }
        }

        // Save integration store
        integration_store
            .save()
            .await
            .map_err(|e| anyhow::anyhow!("Failed to save integration store: {}", e))?;

        self.debug_log(&format!(
            "Stored {} endpoints and {} HTTP calls",
            endpoints.len(),
            calls.len()
        ));

        Ok(())
    }
}
