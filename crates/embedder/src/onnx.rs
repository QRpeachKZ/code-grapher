use async_trait::async_trait;
use code_grapher_core::{Embedder, Result};
use ort::{ExecutionProvider, Session, SessionBuilder, Value};
use std::path::Path;

use crate::tokenizer::CodeTokenizer;

pub struct OnnxEmbedder {
    session: Session,
    tokenizer: CodeTokenizer,
    dimension: usize,
}

impl OnnxEmbedder {
    pub fn new(model_path: &Path, tokenizer_path: &Path) -> Result<Self> {
        // Initialize ONNX Runtime
        let session = SessionBuilder::new()
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::EmbeddingError(format!(
                    "Failed to create session builder: {}",
                    e
                ))
            })?
            .with_execution_providers([ExecutionProvider::CPU])
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::EmbeddingError(format!(
                    "Failed to set execution provider: {}",
                    e
                ))
            })?
            .commit_from_file(model_path)
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::EmbeddingError(format!(
                    "Failed to load model: {}",
                    e
                ))
            })?;

        let tokenizer = CodeTokenizer::new(tokenizer_path)?;

        Ok(Self {
            session,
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

    fn run_inference(&self, input_ids: &[i64]) -> Result<Vec<f32>> {
        let seq_len = input_ids.len();

        // Create attention mask (all 1s)
        let attention_mask: Vec<i64> = vec![1i64; seq_len];

        // Prepare input tensors
        let input_ids_array = ndarray::Array2::from_shape_vec(
            (1, seq_len),
            input_ids.to_vec(),
        )
        .map_err(|e| {
            code_grapher_core::CodeGrapherError::EmbeddingError(format!(
                "Failed to create input array: {}",
                e
            ))
        })?;

        let attention_mask_array = ndarray::Array2::from_shape_vec(
            (1, seq_len),
            attention_mask.clone(),
        )
        .map_err(|e| {
            code_grapher_core::CodeGrapherError::EmbeddingError(format!(
                "Failed to create attention mask array: {}",
                e
            ))
        })?;

        // Run inference
        let outputs = self
            .session
            .run(ort::inputs![
                "input_ids" => Value::from_array(input_ids_array)?,
                "attention_mask" => Value::from_array(attention_mask_array)?
            ])
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::EmbeddingError(format!(
                    "ONNX inference failed: {}",
                    e
                ))
            })?;

        // Extract output (last_hidden_state)
        let output_tensor = outputs
            .get("last_hidden_state")
            .or_else(|| outputs.get(0))
            .ok_or_else(|| {
                code_grapher_core::CodeGrapherError::EmbeddingError(
                    "No output tensor found".to_string(),
                )
            })?;

        let output_array = output_tensor
            .try_extract_tensor::<f32>()
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::EmbeddingError(format!(
                    "Failed to extract output tensor: {}",
                    e
                ))
            })?;

        // Convert to Vec<Vec<f32>> for pooling
        let shape = output_array.shape();
        let token_embeddings: Vec<Vec<f32>> = (0..seq_len)
            .map(|i| {
                (0..self.dimension)
                    .map(|j| output_array[[0, i, j]])
                    .collect()
            })
            .collect();

        // Mean pooling
        let mut pooled = self.mean_pooling(&token_embeddings, &attention_mask);

        // Normalize
        self.normalize(&mut pooled);

        Ok(pooled)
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
            session: unsafe { std::mem::zeroed() }, // Dummy session for testing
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
            session: unsafe { std::mem::zeroed() },
            tokenizer: unsafe { std::mem::zeroed() },
            dimension: 3,
        };

        let mut embedding = vec![3.0, 4.0, 0.0];
        embedder.normalize(&mut embedding);

        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }
}
