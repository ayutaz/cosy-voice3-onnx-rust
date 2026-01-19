//! CosyVoice3 ONNX推論 - Pure Rust実装
//!
//! CosyVoice3のONNXモデルを使用したテキスト音声合成ライブラリです。
//! 参照音声を使ったゼロショット音声クローンをサポートしています。

pub mod audio;
pub mod config;
pub mod error;
pub mod models;
pub mod pipeline;
pub mod tokenizer;

pub use config::*;
pub use error::{CosyVoiceError, Result};
pub use pipeline::CosyVoiceEngine;
