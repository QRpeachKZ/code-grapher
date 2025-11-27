use code_grapher_core::Result;
use tokenizers::Tokenizer;

pub struct CodeTokenizer {
    tokenizer: Tokenizer,
    max_length: usize,
}

impl CodeTokenizer {
    pub fn new(tokenizer_path: &std::path::Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|e| {
            code_grapher_core::CodeGrapherError::EmbeddingError(format!(
                "Failed to load tokenizer: {}",
                e
            ))
        })?;

        Ok(Self {
            tokenizer,
            max_length: 512,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i64>> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::EmbeddingError(format!(
                    "Failed to encode text: {}",
                    e
                ))
            })?;

        let mut ids: Vec<i64> = encoding
            .get_ids()
            .iter()
            .map(|&id| id as i64)
            .collect();

        // Truncate to max length
        if ids.len() > self.max_length {
            ids.truncate(self.max_length);
        }

        Ok(ids)
    }

    pub fn encode_batch(&self, texts: &[String]) -> Result<Vec<Vec<i64>>> {
        texts.iter().map(|text| self.encode(text)).collect()
    }
}
