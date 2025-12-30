use code_grapher_core::{CodeNode, NodeKind, VectorStore};
use code_grapher_embedder::{create_embedder, EmbeddingModel};
use code_grapher_storage::QdrantVectorStore;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let embedder = create_embedder(EmbeddingModel::NomicCodeRank).await?;
    let vector_store = QdrantVectorStore::new("http://localhost:6334", "test_collection").await?;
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
        },
        language: "rust".to_string(),
        path: "test.rs".to_string(),
        start_line: 1,
        end_line: 1,
        docstring: None,
        source_code: text.to_string(),
        chunks: vec![],
    };

    vector_store.upsert(&[node], &[embedding]).await?;
    println!("Upsert successful!");

    Ok(())
}
