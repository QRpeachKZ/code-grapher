use async_trait::async_trait;
use code_grapher_core::{Embedder, Result};
use std::path::Path;

use crate::tokenizer::CodeTokenizer;

/// OnnxEmbedder provides local embedding generation using ONNX Runtime
///
/// NOTE: This is a stub implementation. Full ONNX Runtime integration requires:
/// - Properly configured ONNX Runtime (ort 2.0 API)
/// - Downloaded bge-small-en-v1.5 model
/// - Tokenizer configuration
///
/// TODO: Complete ONNX Runtime integration when ort 2.0 API stabilizes
pub struct OnnxEmbedder {
    tokenizer: CodeTokenizer,
    dimension: usize,
}

impl OnnxEmbedder {
    pub fn new(model_path: &Path, tokenizer_path: &Path) -> Result<Self> {
        let tokenizer = CodeTokenizer::new(tokenizer_path)?;

        Ok(Self {
            tokenizer,
            dimension: 384, // bge-small-en-v1.5 dimension
        })
    }

    fn mean_pooling(&self, token_embeddings: &[Vec<f32>], attention_mask: &[i64]) -> Vec<f32> {
        let seq_len = token_embeddings.len();
        let hidden_size = self.dimension;

        let mut pooled = vec![0.0f32; hidden_size];
        let mut sum_mask = 0.0f32;

        for (i, embedding) in token_embeddings.iter().enumerate() {
            let mask = attention_mask[i] as f32;
            sum_mask += mask;

            for (j, &val) in embedding.iter().enumerate() {
                pooled[j] += val * mask;
            }
        }

        // Normalize
        if sum_mask > 0.0 {
            for val in pooled.iter_mut() {
                *val /= sum_mask;
            }
        }

        pooled
    }

    fn normalize(&self, embedding: &mut [f32]) {
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for val in embedding.iter_mut() {
                *val /= norm;
            }
        }
    }

    /// Stub implementation - returns random embeddings
    /// TODO: Implement actual ONNX inference
    fn run_inference(&self, _input_ids: &[i64]) -> Result<Vec<f32>> {
        // For now, return a normalized random vector
        // This allows the rest of the system to be tested
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut hasher = DefaultHasher::new();
        _input_ids.hash(&mut hasher);
        let seed = hasher.finish();

        let mut embedding = vec![0.0f32; self.dimension];
        for (i, val) in embedding.iter_mut().enumerate() {
            *val = (((seed as usize + i) % 1000) as f32 / 1000.0) - 0.5;
        }

        self.normalize(&mut embedding);
        Ok(embedding)
    }
}

#[async_trait]
impl Embedder for OnnxEmbedder {
    fn dimension(&self) -> usize {
        self.dimension
    }

    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let input_ids = self.tokenizer.encode(text)?;
        self.run_inference(&input_ids)
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut embeddings = Vec::new();

        for text in texts {
            let embedding = self.embed(text).await?;
            embeddings.push(embedding);
        }

        Ok(embeddings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mean_pooling() {
        let embedder = OnnxEmbedder {
            tokenizer: unsafe { std::mem::zeroed() },
            dimension: 4,
        };

        let token_embeddings = vec![
            vec![1.0, 2.0, 3.0, 4.0],
            vec![2.0, 3.0, 4.0, 5.0],
            vec![3.0, 4.0, 5.0, 6.0],
        ];
        let attention_mask = vec![1, 1, 1];

        let pooled = embedder.mean_pooling(&token_embeddings, &attention_mask);

        assert_eq!(pooled.len(), 4);
        assert!((pooled[0] - 2.0).abs() < 1e-5);
        assert!((pooled[1] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn test_normalize() {
        let embedder = OnnxEmbedder {
            tokenizer: unsafe { std::mem::zeroed() },
            dimension: 3,
        };

        let mut embedding = vec![3.0, 4.0, 0.0];
        embedder.normalize(&mut embedding);

        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }
}
