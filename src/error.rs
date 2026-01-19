//! CosyVoiceのエラー型

use thiserror::Error;

/// CosyVoice操作用のResult型エイリアス
pub type Result<T> = std::result::Result<T, CosyVoiceError>;

/// CosyVoice操作のエラー型
#[derive(Error, Debug)]
pub enum CosyVoiceError {
    /// ONNX Runtimeエラー
    #[error("ONNX Runtimeエラー: {0}")]
    OrtError(#[from] ort::Error),

    /// 音声I/Oエラー
    #[error("音声I/Oエラー: {0}")]
    AudioError(String),

    /// トークナイザーエラー
    #[error("トークナイザーエラー: {0}")]
    TokenizerError(String),

    /// モデルファイルが見つからない
    #[error("モデルファイルが見つかりません: {0}")]
    ModelNotFound(String),

    /// 形状不一致エラー
    #[error("形状不一致: 期待値 {expected}, 実際 {actual}")]
    ShapeMismatch { expected: String, actual: String },

    /// 無効な入力エラー
    #[error("無効な入力: {0}")]
    InvalidInput(String),

    /// IOエラー
    #[error("IOエラー: {0}")]
    IoError(#[from] std::io::Error),

    /// JSON解析エラー
    #[error("JSONエラー: {0}")]
    JsonError(#[from] serde_json::Error),

    /// 推論エラー
    #[error("推論エラー: {0}")]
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
