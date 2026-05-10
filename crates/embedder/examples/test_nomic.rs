use code_grapher_core::Embedder;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let embedder = code_grapher_embedder::NomicEmbedder::new().await?;
    let text = "fn test() { println!(\"hello\"); }";
    let embedding = embedder.embed(text).await?;
    println!("Embedding length: {}", embedding.len());
    if !embedding.is_empty() {
        println!("First 5 values: {:?}", &embedding[..5]);
    }
    Ok(())
}
