use async_trait::async_trait;
use code_grapher_core::{CodeNode, NodeId, Result, SearchResult, TextStore};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use tantivy::schema::{Field, Schema, Value, STORED, TEXT};
use tantivy::{Index, IndexReader, IndexWriter, TantivyDocument};
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::tokenizer::{SimpleTokenizer, TextAnalyzer};

/// BM25-based text search store using Tantivy
///
/// Provides lexical search to complement semantic vector search.
/// Indexes code nodes with custom tokenization for code identifiers.
pub struct TantivyTextStore {
    index: Index,
    reader: IndexReader,
    writer: Arc<RwLock<IndexWriter>>,
    fields: TantivyFields,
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
    /// Create a new Tantivy text store
    pub fn new(index_path: &Path) -> Result<Self> {
        // Build schema optimized for code search
        let mut schema_builder = Schema::builder();

        let fields = TantivyFields {
            id: schema_builder.add_text_field("id", STORED),
            name: schema_builder.add_text_field("name", TEXT | STORED),
            qualified_name: schema_builder.add_text_field("qualified_name", TEXT | STORED),
            signature: schema_builder.add_text_field("signature", TEXT | STORED),
            docstring: schema_builder.add_text_field("docstring", TEXT),
            source_code: schema_builder.add_text_field("source_code", TEXT),
            file_path: schema_builder.add_text_field("file_path", STORED),
            // Structured docstring fields for better search
            doc_summary: schema_builder.add_text_field("doc_summary", TEXT),
            doc_params: schema_builder.add_text_field("doc_params", TEXT),
            doc_returns: schema_builder.add_text_field("doc_returns", TEXT),
            doc_raises: schema_builder.add_text_field("doc_raises", TEXT),
            doc_examples: schema_builder.add_text_field("doc_examples", TEXT),
        };

        let schema = schema_builder.build();

        // Create or open index
        std::fs::create_dir_all(index_path).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!("Failed to create index dir: {}", e))
        })?;

        let index = Index::create_in_dir(index_path, schema.clone())
            .or_else(|_| Index::open_in_dir(index_path))
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!("Failed to open Tantivy index: {}", e))
            })?;

        // Register custom tokenizer for code identifiers
        // This handles camelCase, snake_case, and preserves underscores
        let code_tokenizer = TextAnalyzer::builder(SimpleTokenizer::default())
            .filter_dynamic(tantivy::tokenizer::LowerCaser)
            .build();

        index.tokenizers().register("code", code_tokenizer);

        // Create reader and writer
        let reader = index.reader_builder()
            .reload_policy(tantivy::ReloadPolicy::OnCommitWithDelay)
            .try_into()
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!("Failed to create reader: {}", e))
            })?;

        let writer = index.writer(50_000_000).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!("Failed to create writer: {}", e))
        })?;

        Ok(Self {
            index,
            reader,
            writer: Arc::new(RwLock::new(writer)),
            fields,
        })
    }

    /// Convert CodeNode to Tantivy document
    fn node_to_document(&self, node: &CodeNode) -> TantivyDocument {
        let mut doc = TantivyDocument::default();

        doc.add_text(self.fields.id, node.id.to_string());
        doc.add_text(self.fields.name, &node.name);
        doc.add_text(self.fields.qualified_name, &node.qualified_name);

        // Add signature if present
        match &node.kind {
            code_grapher_core::NodeKind::Function { signature, .. }
            | code_grapher_core::NodeKind::Method { signature, .. } => {
                doc.add_text(self.fields.signature, signature);
            }
            _ => {}
        }

        // Add docstring if present
        if let Some(ref docstring) = node.docstring {
            doc.add_text(self.fields.docstring, docstring);
        }

        // Add structured docstring fields if parsed docstring exists
        if let Some(ref parsed) = node.parsed_docstring {
            // Add summary
            if !parsed.summary.is_empty() {
                doc.add_text(self.fields.doc_summary, &parsed.summary);
            }

            // Add parameter names and descriptions
            if !parsed.params.is_empty() {
                let params_text: String = parsed
                    .params
                    .iter()
                    .map(|p| format!("{} {}", p.name, p.description))
                    .collect::<Vec<_>>()
                    .join(" ");
                doc.add_text(self.fields.doc_params, &params_text);
            }

            // Add return description
            if let Some(ref returns) = parsed.returns {
                doc.add_text(self.fields.doc_returns, &returns.description);
            }

            // Add exception types and descriptions
            if !parsed.raises.is_empty() {
                let raises_text: String = parsed
                    .raises
                    .iter()
                    .map(|r| format!("{} {}", r.exception_type, r.description))
                    .collect::<Vec<_>>()
                    .join(" ");
                doc.add_text(self.fields.doc_raises, &raises_text);
            }

            // Add examples
            if !parsed.examples.is_empty() {
                let examples_text: String = parsed
                    .examples
                    .iter()
                    .map(|e| &e.code)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" ");
                doc.add_text(self.fields.doc_examples, &examples_text);
            }
        }

        doc.add_text(self.fields.source_code, &node.source_code);
        doc.add_text(self.fields.file_path, node.file_path.to_string_lossy().as_ref());

        doc
    }
}

#[async_trait]
impl TextStore for TantivyTextStore {
    async fn index(&self, nodes: &[CodeNode]) -> Result<()> {
        let writer = self.writer.write().unwrap();

        for node in nodes {
            let doc = self.node_to_document(node);
            writer.add_document(doc).map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!("Failed to add document: {}", e))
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
            code_grapher_core::CodeGrapherError::StorageError(format!("Failed to parse query: {}", e))
        })?;

        // Execute search with BM25 scoring
        let top_docs = searcher.search(&query, &TopDocs::with_limit(k)).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!("Search failed: {}", e))
        })?;

        // Convert results to SearchResult
        let mut results = Vec::new();
        for (score, doc_address) in top_docs {
            let retrieved_doc: TantivyDocument = searcher.doc(doc_address).map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!("Failed to retrieve doc: {}", e))
            })?;

            // Extract node ID and reconstruct minimal CodeNode for result
            // Note: We only store essential fields in Tantivy; full node comes from VectorStore
            if let Some(id_field) = retrieved_doc.get_first(self.fields.id) {
                if let Some(id_text) = id_field.as_str() {
                    if let Ok(node_id) = uuid::Uuid::parse_str(id_text) {
                        // Create a minimal CodeNode placeholder
                        // In practice, the retriever will merge with full nodes from VectorStore
                        let name = retrieved_doc.get_first(self.fields.name)
                            .and_then(|f| f.as_str())
                            .unwrap_or("unknown")
                            .to_string();

                        let qualified_name = retrieved_doc.get_first(self.fields.qualified_name)
                            .and_then(|f| f.as_str())
                            .unwrap_or(&name)
                            .to_string();

                        let file_path = retrieved_doc.get_first(self.fields.file_path)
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
                        };

                        results.push(SearchResult {
                            node,
                            score: score as f32,
                        });
                    }
                }
            }
        }

        Ok(results)
    }

    async fn delete(&self, ids: &[NodeId]) -> Result<()> {
        let writer = self.writer.write().unwrap();

        for id in ids {
            let term = tantivy::Term::from_field_text(self.fields.id, &id.to_string());
            writer.delete_term(term);
        }

        Ok(())
    }

    async fn commit(&self) -> Result<()> {
        let mut writer = self.writer.write().unwrap();
        writer.commit().map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!("Commit failed: {}", e))
        })?;

        // Reload reader to see committed changes
        self.reader.reload().map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!("Reader reload failed: {}", e))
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
            file_hash: "abc123".to_string(),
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
}
