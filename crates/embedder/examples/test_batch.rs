use code_grapher_core::Embedder;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let embedder = code_grapher_embedder::NomicEmbedder::new().await?;
    let texts = vec![
        "fn test() { println!(\"hello\"); }".to_string(),
        "fn add(a, b) { a + b }".to_string(),
    ];
    let embeddings = embedder.embed_batch(&texts).await?;
    println!("Batch embeddings length: {}", embeddings.len());
    for (i, emb) in embeddings.iter().enumerate() {
        println!("Embedding {} length: {}", i, emb.len());
    }
    Ok(())
}
