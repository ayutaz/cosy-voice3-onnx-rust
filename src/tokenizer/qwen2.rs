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

    /// Load tokenizer from vocab.json and merges.txt (HuggingFace BPE format)
    ///
    /// # Arguments
    /// * `vocab_path` - Path to vocab.json
    /// * `special_tokens_path` - Optional path to special tokens config (unused, kept for API compat)
    pub fn from_vocab_file(
        vocab_path: &Path,
        _special_tokens_path: Option<&Path>,
    ) -> Result<Self> {
        // Try to find merges.txt in the same directory
        let vocab_dir = vocab_path.parent().ok_or_else(|| {
            CosyVoiceError::TokenizerError("Cannot determine vocab directory".to_string())
        })?;
        let merges_path = vocab_dir.join("merges.txt");

        // Read vocab file
        let vocab_content = std::fs::read_to_string(vocab_path)?;
        let vocab: HashMap<String, u32> = serde_json::from_str(&vocab_content)?;

        // Read merges file
        let merges = if merges_path.exists() {
            Self::load_merges(&merges_path)?
        } else {
            tracing::warn!("merges.txt not found at {:?}, BPE tokenization may not work correctly", merges_path);
            Vec::new()
        };

        tracing::info!("Loaded vocab with {} entries and {} merges", vocab.len(), merges.len());

        // Build tokenizer with vocab and merges
        let tokenizer = Self::build_tokenizer_from_vocab_and_merges(&vocab, merges)?;

        Ok(Self {
            tokenizer,
            special_tokens: HashMap::new(),
        })
    }

    /// Load merges from merges.txt file
    fn load_merges(merges_path: &Path) -> Result<Vec<(String, String)>> {
        let content = std::fs::read_to_string(merges_path)?;
        let mut merges = Vec::new();

        for line in content.lines() {
            // Skip header line (e.g., "#version: 0.2")
            if line.starts_with('#') || line.is_empty() {
                continue;
            }

            // Each line is "token1 token2"
            let parts: Vec<&str> = line.split(' ').collect();
            if parts.len() == 2 {
                merges.push((parts[0].to_string(), parts[1].to_string()));
            }
        }

        Ok(merges)
    }

    fn build_tokenizer_from_vocab_and_merges(
        vocab: &HashMap<String, u32>,
        merges: Vec<(String, String)>,
    ) -> Result<Tokenizer> {
        use tokenizers::models::bpe::BPE;
        use tokenizers::AddedToken;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;

        // Create BPE model from vocab and merges
        let bpe = BPE::builder()
            .vocab_and_merges(vocab.clone(), merges)
            .unk_token("<|endoftext|>".to_string())
            .build()
            .map_err(|e| CosyVoiceError::TokenizerError(format!("Failed to build BPE: {}", e)))?;

        let mut tokenizer = Tokenizer::new(bpe);

        // Add byte-level pre-tokenizer (like GPT-2/Qwen)
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));

        // Add byte-level decoder
        tokenizer.with_decoder(Some(ByteLevelDecoder::new(false, true, false)));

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

        // Use empty merges for simple test
        let merges: Vec<(String, String)> = vec![];
        let tokenizer = Qwen2Tokenizer::build_tokenizer_from_vocab_and_merges(&vocab, merges);
        assert!(tokenizer.is_ok());
    }

    // Note: Full tokenizer tests require actual vocab files
    // These would be added as integration tests with test fixtures
}
