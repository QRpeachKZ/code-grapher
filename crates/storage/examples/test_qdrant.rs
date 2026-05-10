use code_grapher_core::{BranchTag, CodeNode, NodeKind, Span, VectorStore};
use code_grapher_embedder::{create_embedder, EmbeddingModel};
use code_grapher_storage::QdrantVectorStore;
use std::path::PathBuf;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let embedder = create_embedder(EmbeddingModel::NomicCodeRank).await?;
    let vector_store =
        QdrantVectorStore::new("http://localhost:6334", Some("test_collection"), 768).await?;
    vector_store.clear("test").await?;

    let text = "fn test() { println!(\"hello\"); }";
    let embedding = embedder.embed(text).await?;
    println!("Embedding length before upsert: {}", embedding.len());

    let node = CodeNode {
        id: uuid::Uuid::new_v4(),
        name: "test".to_string(),
        qualified_name: "test".to_string(),
        kind: NodeKind::Function {
            signature: "fn test()".to_string(),
            is_async: false,
            decorators: vec![],
        },
        file_path: PathBuf::from("test.rs"),
        span: Span {
            start_byte: 0,
            end_byte: text.len(),
            start_line: 1,
            end_line: 1,
        },
        source_code: text.to_string(),
        docstring: None,
        parsed_docstring: None,
        file_hash: String::new(),
        comments: None,
        chunks: vec![],
        branch_tag: BranchTag::default(),
        commit_sha: None,
        remote_url: None,
        contract: None,
    };

    vector_store.upsert(&[node], &[embedding]).await?;
    println!("Upsert successful!");

    Ok(())
}
