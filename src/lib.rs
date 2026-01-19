//! CosyVoice3 ONNX Inference in Pure Rust
//!
//! This library provides text-to-speech inference using CosyVoice3 ONNX models.
//! It supports zero-shot voice cloning with a reference audio prompt.

pub mod audio;
pub mod config;
pub mod error;
pub mod models;
pub mod pipeline;
pub mod tokenizer;

pub use config::*;
pub use error::{CosyVoiceError, Result};
pub use pipeline::CosyVoiceEngine;
