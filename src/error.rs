//! Error types for CosyVoice

use thiserror::Error;

/// Result type alias for CosyVoice operations
pub type Result<T> = std::result::Result<T, CosyVoiceError>;

/// Error types for CosyVoice operations
#[derive(Error, Debug)]
pub enum CosyVoiceError {
    /// ONNX Runtime error
    #[error("ONNX Runtime error: {0}")]
    OrtError(#[from] ort::Error),

    /// Audio I/O error
    #[error("Audio I/O error: {0}")]
    AudioError(String),

    /// Tokenizer error
    #[error("Tokenizer error: {0}")]
    TokenizerError(String),

    /// Model file not found
    #[error("Model file not found: {0}")]
    ModelNotFound(String),

    /// Shape mismatch error
    #[error("Shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch { expected: String, actual: String },

    /// Invalid input error
    #[error("Invalid input: {0}")]
    InvalidInput(String),

    /// IO error
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    /// JSON parsing error
    #[error("JSON error: {0}")]
    JsonError(#[from] serde_json::Error),

    /// Inference error
    #[error("Inference error: {0}")]
    InferenceError(String),
}

impl From<hound::Error> for CosyVoiceError {
    fn from(err: hound::Error) -> Self {
        CosyVoiceError::AudioError(err.to_string())
    }
}

impl From<tokenizers::Error> for CosyVoiceError {
    fn from(err: tokenizers::Error) -> Self {
        CosyVoiceError::TokenizerError(err.to_string())
    }
}
