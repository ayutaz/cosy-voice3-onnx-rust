//! Qwen2 BPE Tokenizer

use crate::error::{CosyVoiceError, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use tokenizers::Tokenizer;

/// Qwen2 tokenizer wrapper
pub struct Qwen2Tokenizer {
    tokenizer: Tokenizer,
    special_tokens: HashMap<String, u32>,
}

/// Special tokens configuration
#[derive(Debug, Deserialize, Serialize)]
pub struct SpecialTokensConfig {
    #[serde(default)]
    pub bos_token: Option<String>,
    #[serde(default)]
    pub eos_token: Option<String>,
    #[serde(default)]
    pub unk_token: Option<String>,
    #[serde(default)]
    pub pad_token: Option<String>,
}

impl Qwen2Tokenizer {
    /// Load tokenizer from a tokenizer.json file (HuggingFace format)
    ///
    /// # Arguments
    /// * `tokenizer_path` - Path to tokenizer.json file
    pub fn from_file(tokenizer_path: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|e| {
            CosyVoiceError::TokenizerError(format!("Failed to load tokenizer: {}", e))
        })?;

        Ok(Self {
            tokenizer,
            special_tokens: HashMap::new(),
        })
    }

    /// Load tokenizer from vocab.json (simple vocab format)
    ///
    /// # Arguments
    /// * `vocab_path` - Path to qwen2_vocab.json
    /// * `special_tokens_path` - Optional path to special tokens config
    pub fn from_vocab_file(
        vocab_path: &Path,
        special_tokens_path: Option<&Path>,
    ) -> Result<Self> {
        // Read vocab file
        let vocab_content = std::fs::read_to_string(vocab_path)?;
        let vocab: HashMap<String, u32> = serde_json::from_str(&vocab_content)?;

        // Build tokenizer using tokenizers library
        // For now, we'll use a simple approach - in production, you'd want
        // to properly configure the BPE tokenizer with merges
        let tokenizer = Self::build_tokenizer_from_vocab(&vocab)?;

        // Load special tokens if provided
        let special_tokens = if let Some(st_path) = special_tokens_path {
            let st_content = std::fs::read_to_string(st_path)?;
            serde_json::from_str(&st_content).unwrap_or_default()
        } else {
            HashMap::new()
        };

        Ok(Self {
            tokenizer,
            special_tokens,
        })
    }

    fn build_tokenizer_from_vocab(vocab: &HashMap<String, u32>) -> Result<Tokenizer> {
        use tokenizers::models::bpe::BPE;
        use tokenizers::AddedToken;

        // Create BPE model from vocab
        // Note: This is a simplified approach - full Qwen2 tokenizer
        // requires proper merge rules
        let mut builder = BPE::builder();

        // Convert vocab to the expected format
        let vocab_vec: Vec<(String, u32)> = vocab
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();

        // For a proper implementation, we'd need the merges file
        // For now, create an empty merges list
        let merges: Vec<(String, String)> = Vec::new();

        let bpe = builder
            .vocab_and_merges(vocab_vec, merges)
            .unk_token("<|endoftext|>".to_string())
            .build()
            .map_err(|e| CosyVoiceError::TokenizerError(format!("Failed to build BPE: {}", e)))?;

        let mut tokenizer = Tokenizer::new(bpe);

        // Add special tokens
        let special_tokens = vec![
            AddedToken::from("<|endoftext|>", true),
            AddedToken::from("<|im_start|>", true),
            AddedToken::from("<|im_end|>", true),
        ];
        tokenizer.add_special_tokens(&special_tokens);

        Ok(tokenizer)
    }

    /// Encode text to token IDs
    ///
    /// # Arguments
    /// * `text` - Input text
    ///
    /// # Returns
    /// * Vector of token IDs
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| CosyVoiceError::TokenizerError(format!("Encoding failed: {}", e)))?;

        Ok(encoding.get_ids().to_vec())
    }

    /// Encode text without adding special tokens
    ///
    /// # Arguments
    /// * `text` - Input text
    ///
    /// # Returns
    /// * Vector of token IDs
    pub fn encode_no_special(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| CosyVoiceError::TokenizerError(format!("Encoding failed: {}", e)))?;

        Ok(encoding.get_ids().to_vec())
    }

    /// Decode token IDs to text
    ///
    /// # Arguments
    /// * `ids` - Token IDs
    ///
    /// # Returns
    /// * Decoded text
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| CosyVoiceError::TokenizerError(format!("Decoding failed: {}", e)))
    }

    /// Get vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    /// Get token ID for a specific token string
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    /// Get token string for a specific token ID
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenizer_creation() {
        // Create a simple vocab for testing
        let mut vocab = HashMap::new();
        vocab.insert("hello".to_string(), 0);
        vocab.insert("world".to_string(), 1);
        vocab.insert("<|endoftext|>".to_string(), 2);

        let tokenizer = Qwen2Tokenizer::build_tokenizer_from_vocab(&vocab);
        assert!(tokenizer.is_ok());
    }

    // Note: Full tokenizer tests require actual vocab files
    // These would be added as integration tests with test fixtures
}
