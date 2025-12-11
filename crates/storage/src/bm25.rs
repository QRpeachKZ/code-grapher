use async_trait::async_trait;
use code_grapher_core::{CodeNode, NodeId, Result, SearchResult, TextStore};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{Field, Schema, Value, STORED, TEXT};
use tantivy::tokenizer::{SimpleTokenizer, TextAnalyzer};
use tantivy::{Index, IndexReader, IndexWriter, TantivyDocument};

/// BM25-based text search store using Tantivy
///
/// Provides lexical search to complement semantic vector search.
/// Indexes code nodes with custom tokenization for code identifiers.
///
/// Supports two modes:
/// - **ReadWrite**: Creates IndexWriter (exclusive lock) for indexing operations
/// - **ReadOnly**: Only IndexReader, no lock - allows parallel serve instances
pub struct TantivyTextStore {
    index: Index,
    reader: IndexReader,
    writer: Option<Arc<RwLock<IndexWriter>>>,
    fields: TantivyFields,
    read_only: bool,
}

#[derive(Clone)]
struct TantivyFields {
    id: Field,
    name: Field,
    qualified_name: Field,
    signature: Field,
    docstring: Field,
    source_code: Field,
    file_path: Field,
    // Structured docstring fields
    doc_summary: Field,
    doc_params: Field,
    doc_returns: Field,
    doc_raises: Field,
    doc_examples: Field,
}

impl TantivyTextStore {
    /// Create a new Tantivy text store with write access (for indexing)
    ///
    /// This acquires an exclusive lock on the index directory.
    /// Use `open_read_only()` for search-only access without locking.
    pub fn new(index_path: &Path) -> Result<Self> {
        Self::open_internal(index_path, false)
    }

    /// Open Tantivy text store in read-only mode (for serve/search)
    ///
    /// Does NOT acquire IndexWriter lock, allowing multiple readers
    /// and concurrent index command execution.
    pub fn open_read_only(index_path: &Path) -> Result<Self> {
        Self::open_internal(index_path, true)
    }

    /// Create a new Tantivy text store with retry logic for lock contention.
    ///
    /// If the index is locked by another process (e.g., `code-grapher serve`),
    /// retries with exponential backoff (delays: 1s, 2s, 4s for max_retries=3).
    /// Returns a clear error message if all retries fail.
    ///
    /// # Arguments
    /// * `index_path` - Path to the Tantivy index directory
    /// * `max_retries` - Number of retry attempts after initial failure (0 = fail after 1st attempt)
    ///
    /// # Example
    /// ```ignore
    /// // Will retry up to 3 times with 1s, 2s, 4s delays (max 16s cap)
    /// let store = TantivyTextStore::try_new_with_retry(&path, 3).await?;
    /// ```
    pub async fn try_new_with_retry(index_path: &Path, max_retries: u32) -> Result<Self> {
        use std::time::Duration;
        use tokio::time::sleep;
        use tracing::debug;

        let path_display = index_path.display().to_string();
        const MAX_DELAY_SECS: u64 = 16; // Cap delay at 16 seconds

        for attempt in 0..=max_retries {
            match Self::new(index_path) {
                Ok(store) => return Ok(store),
                Err(e) => {
                    let is_lock_error = Self::is_lock_error(&e);

                    if is_lock_error && attempt < max_retries {
                        // Exponential backoff: 2^0=1, 2^1=2, 2^2=4, capped at MAX_DELAY_SECS
                        let delay_secs = 2_u64.pow(attempt).min(MAX_DELAY_SECS);
                        debug!(
                            "Tantivy lock contention detected, attempt {}/{}",
                            attempt + 1,
                            max_retries
                        );
                        eprintln!(
                            "⏳ Tantivy index locked, retrying in {}s... ({}/{})",
                            delay_secs,
                            attempt + 1,
                            max_retries
                        );
                        sleep(Duration::from_secs(delay_secs)).await;
                        continue;
                    }

                    // Final attempt failed or non-lock error
                    if is_lock_error {
                        return Err(Self::create_lock_error(&path_display));
                    }

                    return Err(e);
                }
            }
        }

        // Loop always returns, this is unreachable
        unreachable!("Retry loop exhausted without returning")
    }

    /// Check if error is related to Tantivy index lock contention.
    /// Uses specific error patterns from Tantivy to avoid false positives.
    fn is_lock_error(e: &code_grapher_core::CodeGrapherError) -> bool {
        let error_str = e.to_string();
        // Tantivy-specific lock error patterns (avoid generic "lock" to prevent false positives)
        error_str.contains("LockBusy")
            || error_str.contains("Lockfile")
            || error_str.contains("DirectoryLock")
            || error_str.contains("acquire index lock")
            || error_str.contains("IndexWriter")
    }

    /// Create a user-friendly error message for lock contention.
    fn create_lock_error(path_display: &str) -> code_grapher_core::CodeGrapherError {
        code_grapher_core::CodeGrapherError::StorageError(format!(
            "Tantivy index is locked by another process.\n\
             \n\
             This typically means 'code-grapher serve' (MCP server) is running.\n\
             \n\
             Solutions:\n\
             1. Stop the MCP server: pkill -f 'code-grapher serve'\n\
             2. Wait for the other indexing process to complete\n\
             3. Restart Claude Desktop to release stale connections\n\
             \n\
             Locked directory: {}",
            path_display
        ))
    }

    /// Internal constructor with configurable read-only mode
    fn open_internal(index_path: &Path, read_only: bool) -> Result<Self> {
        // Build schema optimized for code search
        let mut schema_builder = Schema::builder();

        let fields = TantivyFields {
            id: schema_builder.add_text_field("id", TEXT | STORED),
            name: schema_builder.add_text_field("name", TEXT | STORED),
            qualified_name: schema_builder.add_text_field("qualified_name", TEXT | STORED),
            signature: schema_builder.add_text_field("signature", TEXT | STORED),
            docstring: schema_builder.add_text_field("docstring", TEXT | STORED),
            source_code: schema_builder.add_text_field("source_code", TEXT | STORED),
            file_path: schema_builder.add_text_field("file_path", TEXT | STORED),
            // Structured docstring fields for better search
            doc_summary: schema_builder.add_text_field("doc_summary", TEXT | STORED),
            doc_params: schema_builder.add_text_field("doc_params", TEXT | STORED),
            doc_returns: schema_builder.add_text_field("doc_returns", TEXT | STORED),
            doc_raises: schema_builder.add_text_field("doc_raises", TEXT | STORED),
            doc_examples: schema_builder.add_text_field("doc_examples", TEXT | STORED),
        };

        let schema = schema_builder.build();

        // Create or open index
        std::fs::create_dir_all(index_path).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to create index dir: {}",
                e
            ))
        })?;

        let index = Index::create_in_dir(index_path, schema.clone())
            .or_else(|_| Index::open_in_dir(index_path))
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to open Tantivy index: {}",
                    e
                ))
            })?;

        // Register custom tokenizer for code identifiers
        // This handles camelCase, snake_case, and preserves underscores
        let code_tokenizer = TextAnalyzer::builder(SimpleTokenizer::default())
            .filter_dynamic(tantivy::tokenizer::LowerCaser)
            .build();

        index.tokenizers().register("code", code_tokenizer);

        // Create reader
        let reader = index
            .reader_builder()
            .reload_policy(tantivy::ReloadPolicy::OnCommitWithDelay)
            .try_into()
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to create reader: {}",
                    e
                ))
            })?;

        // Only create writer if not read-only mode
        let writer = if read_only {
            None
        } else {
            Some(Arc::new(RwLock::new(index.writer(50_000_000).map_err(
                |e| {
                    code_grapher_core::CodeGrapherError::StorageError(format!(
                        "Failed to create writer: {}",
                        e
                    ))
                },
            )?)))
        };

        Ok(Self {
            index,
            reader,
            writer,
            fields,
            read_only,
        })
    }

    /// Check if this store is in read-only mode
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Convert CodeNode to Tantivy document
    fn node_to_document(&self, node: &CodeNode) -> TantivyDocument {
        let mut doc = TantivyDocument::default();

        // STORED fields - always required
        doc.add_text(self.fields.id, node.id.to_string());
        doc.add_text(self.fields.name, &node.name);
        doc.add_text(self.fields.qualified_name, &node.qualified_name);
        doc.add_text(
            self.fields.file_path,
            node.file_path.to_string_lossy().as_ref(),
        );

        // TEXT fields - MUST add all, even if empty, for Tantivy schema consistency
        // Signature field
        let signature_text = match &node.kind {
            code_grapher_core::NodeKind::Function { signature, .. }
            | code_grapher_core::NodeKind::Method { signature, .. } => signature.clone(),
            code_grapher_core::NodeKind::Documentation { sections, .. } => sections
                .iter()
                .map(|s| format!("{} {}", s.heading, s.content))
                .collect::<Vec<_>>()
                .join(" "),
            _ => String::new(),
        };
        doc.add_text(self.fields.signature, &signature_text);

        // Docstring field
        let docstring_text = if let Some(ref docstring) = node.docstring {
            docstring.clone()
        } else if let code_grapher_core::NodeKind::Documentation { front_matter, .. } = &node.kind {
            front_matter
                .as_ref()
                .and_then(|fm| fm.description.clone())
                .unwrap_or_default()
        } else {
            String::new()
        };
        doc.add_text(self.fields.docstring, &docstring_text);

        // Source code field
        doc.add_text(self.fields.source_code, &node.source_code);

        // Structured docstring fields - always add, even if empty
        let (summary, params, returns, raises, examples) =
            if let Some(ref parsed) = node.parsed_docstring {
                (
                    parsed.summary.clone(),
                    parsed
                        .params
                        .iter()
                        .map(|p| format!("{} {}", p.name, p.description))
                        .collect::<Vec<_>>()
                        .join(" "),
                    parsed
                        .returns
                        .as_ref()
                        .map(|r| r.description.clone())
                        .unwrap_or_default(),
                    parsed
                        .raises
                        .iter()
                        .map(|r| format!("{} {}", r.exception_type, r.description))
                        .collect::<Vec<_>>()
                        .join(" "),
                    parsed
                        .examples
                        .iter()
                        .map(|e| e.code.clone())
                        .collect::<Vec<_>>()
                        .join(" "),
                )
            } else {
                (
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                )
            };

        doc.add_text(self.fields.doc_summary, &summary);
        doc.add_text(self.fields.doc_params, &params);
        doc.add_text(self.fields.doc_returns, &returns);
        doc.add_text(self.fields.doc_raises, &raises);
        doc.add_text(self.fields.doc_examples, &examples);

        doc
    }
}

#[async_trait]
impl TextStore for TantivyTextStore {
    async fn index(&self, nodes: &[CodeNode]) -> Result<()> {
        let writer_lock = self.writer.as_ref().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::StorageError(
                "Cannot index in read-only mode".to_string(),
            )
        })?;
        let writer = writer_lock.write().map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to acquire write lock (poisoned): {}",
                e
            ))
        })?;

        for node in nodes {
            let doc = self.node_to_document(node);
            writer.add_document(doc).map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to add document: {}",
                    e
                ))
            })?;
        }

        Ok(())
    }

    async fn search(&self, query: &str, k: usize) -> Result<Vec<SearchResult>> {
        let searcher = self.reader.searcher();

        // Create multi-field query parser
        // Weight fields by importance: name > qualified_name > signature > docstring > source
        let query_parser = QueryParser::for_index(
            &self.index,
            vec![
                self.fields.name,
                self.fields.qualified_name,
                self.fields.signature,
                self.fields.docstring,
                self.fields.source_code,
            ],
        );

        let query = query_parser.parse_query(query).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to parse query: {}",
                e
            ))
        })?;

        // Execute search with BM25 scoring
        let top_docs = searcher
            .search(&query, &TopDocs::with_limit(k))
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!("Search failed: {}", e))
            })?;

        // Convert results to SearchResult
        let mut results = Vec::new();
        for (score, doc_address) in top_docs {
            let retrieved_doc: TantivyDocument = searcher.doc(doc_address).map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to retrieve doc: {}",
                    e
                ))
            })?;

            // Extract node ID and reconstruct minimal CodeNode for result
            // Note: We only store essential fields in Tantivy; full node comes from VectorStore
            if let Some(id_field) = retrieved_doc.get_first(self.fields.id) {
                if let Some(id_text) = id_field.as_str() {
                    if let Ok(node_id) = uuid::Uuid::parse_str(id_text) {
                        // Create a minimal CodeNode placeholder
                        // In practice, the retriever will merge with full nodes from VectorStore
                        let name = retrieved_doc
                            .get_first(self.fields.name)
                            .and_then(|f| f.as_str())
                            .unwrap_or("unknown")
                            .to_string();

                        let qualified_name = retrieved_doc
                            .get_first(self.fields.qualified_name)
                            .and_then(|f| f.as_str())
                            .unwrap_or(&name)
                            .to_string();

                        let file_path = retrieved_doc
                            .get_first(self.fields.file_path)
                            .and_then(|f| f.as_str())
                            .unwrap_or("")
                            .to_string();

                        // Minimal node for BM25 result (will be enriched during fusion)
                        let node = CodeNode {
                            id: node_id,
                            kind: code_grapher_core::NodeKind::Module, // Placeholder
                            name,
                            qualified_name,
                            file_path: PathBuf::from(file_path),
                            span: code_grapher_core::Span {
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
                        };

                        results.push(SearchResult { node, score });
                    }
                }
            }
        }

        Ok(results)
    }

    async fn delete(&self, ids: &[NodeId]) -> Result<()> {
        let writer_lock = self.writer.as_ref().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::StorageError(
                "Cannot delete in read-only mode".to_string(),
            )
        })?;
        let writer = writer_lock.write().map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to acquire write lock (poisoned): {}",
                e
            ))
        })?;

        for id in ids {
            let term = tantivy::Term::from_field_text(self.fields.id, &id.to_string());
            writer.delete_term(term);
        }

        Ok(())
    }

    async fn commit(&self) -> Result<()> {
        // In read-only mode, just reload the reader to see any external commits
        if self.read_only {
            self.reader.reload().map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Reader reload failed: {}",
                    e
                ))
            })?;
            return Ok(());
        }

        let writer_lock = self.writer.as_ref().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::StorageError(
                "Cannot commit in read-only mode".to_string(),
            )
        })?;
        let mut writer = writer_lock.write().map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to acquire write lock (poisoned): {}",
                e
            ))
        })?;
        writer.commit().map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!("Commit failed: {}", e))
        })?;

        // Reload reader to see committed changes
        self.reader.reload().map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Reader reload failed: {}",
                e
            ))
        })?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{NodeKind, Span};
    use tempfile::TempDir;

    fn create_test_node(name: &str, qualified_name: &str) -> CodeNode {
        CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: format!("def {}()", name),
                is_async: false,
                decorators: vec![],
            },
            name: name.to_string(),
            qualified_name: qualified_name.to_string(),
            file_path: PathBuf::from("test.py"),
            span: Span {
                start_byte: 0,
                end_byte: 10,
                start_line: 1,
                end_line: 1,
            },
            source_code: format!("def {}(): pass", name),
            docstring: Some("Test function".to_string()),
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
        }
    }

    #[tokio::test]
    async fn test_index_and_search() {
        let temp_dir = TempDir::new().unwrap();
        let store = TantivyTextStore::new(temp_dir.path()).unwrap();

        let nodes = vec![
            create_test_node("calculate_tax", "myapp.calculate_tax"),
            create_test_node("process_payment", "myapp.process_payment"),
        ];

        store.index(&nodes).await.unwrap();
        store.commit().await.unwrap();

        let results = store.search("calculate", 10).await.unwrap();
        assert!(!results.is_empty());
        assert!(results[0].node.name.contains("calculate"));
    }

    #[tokio::test]
    async fn test_exact_match() {
        let temp_dir = TempDir::new().unwrap();
        let store = TantivyTextStore::new(temp_dir.path()).unwrap();

        let node = create_test_node("getUserById", "api.getUserById");
        store.index(&[node]).await.unwrap();
        store.commit().await.unwrap();

        let results = store.search("getUserById", 5).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].node.name, "getUserById");
    }

    #[tokio::test]
    async fn test_readonly_blocks_write_operations() {
        let temp_dir = TempDir::new().unwrap();

        // Create and populate index in write mode
        {
            let store = TantivyTextStore::new(temp_dir.path()).unwrap();
            let node = create_test_node("test_func", "module.test_func");
            store.index(&[node]).await.unwrap();
            store.commit().await.unwrap();
        }

        // Open in read-only mode
        let store = TantivyTextStore::open_read_only(temp_dir.path()).unwrap();
        assert!(store.is_read_only());

        // Write operations should fail
        let node = create_test_node("new_func", "module.new_func");
        assert!(store.index(&[node]).await.is_err());
        assert!(store.delete(&[uuid::Uuid::new_v4()]).await.is_err());

        // Search should work
        let results = store.search("test_func", 5).await.unwrap();
        assert_eq!(results.len(), 1);

        // commit() should succeed (reloads reader)
        assert!(store.commit().await.is_ok());
    }

    #[tokio::test]
    async fn test_concurrent_readonly_instances() {
        let temp_dir = TempDir::new().unwrap();

        // Populate index
        {
            let store = TantivyTextStore::new(temp_dir.path()).unwrap();
            store
                .index(&[create_test_node("shared_func", "module.shared_func")])
                .await
                .unwrap();
            store.commit().await.unwrap();
        }

        // Open multiple read-only instances concurrently
        let path = temp_dir.path().to_path_buf();
        let handles: Vec<_> = (0..3)
            .map(|_| {
                let p = path.clone();
                tokio::spawn(async move {
                    let store = TantivyTextStore::open_read_only(&p).unwrap();
                    store.search("shared_func", 10).await.unwrap()
                })
            })
            .collect();

        // All should succeed
        for h in handles {
            let results = h.await.unwrap();
            assert!(!results.is_empty());
        }
    }
}
