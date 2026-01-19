//! Speech Tokenizer - Audio to discrete tokens

use crate::audio::{io::resample, MelExtractor};
use crate::config::*;
use crate::error::Result;
use crate::models::OnnxSession;
use ndarray::{Array1, Array2, ArrayD, Axis};
use std::path::Path;

/// Speech tokenizer for converting audio to discrete tokens
pub struct SpeechTokenizer {
    session: OnnxSession,
    mel_extractor: MelExtractor,
}

impl SpeechTokenizer {
    /// Load speech tokenizer from ONNX file
    ///
    /// # Arguments
    /// * `model_dir` - Directory containing ONNX files
    /// * `use_gpu` - Whether to use GPU acceleration
    pub fn load(model_dir: &Path, use_gpu: bool) -> Result<Self> {
        let session = OnnxSession::load(
            &model_dir.join(model_files::SPEECH_TOKENIZER),
            use_gpu,
        )?;

        let mel_extractor = MelExtractor::speech_tokenizer();

        Ok(Self {
            session,
            mel_extractor,
        })
    }

    /// Tokenize audio to discrete speech tokens
    ///
    /// # Arguments
    /// * `audio` - Audio samples
    /// * `sample_rate` - Sample rate of the input audio
    ///
    /// # Returns
    /// * Speech tokens with shape [1, token_seq_len]
    pub fn tokenize(&mut self, audio: &[f32], sample_rate: u32) -> Result<Array2<i64>> {
        // Resample to 16kHz if needed
        let audio_16k = if sample_rate != SAMPLE_RATE_16K {
            resample(audio, sample_rate, SAMPLE_RATE_16K)
        } else {
            audio.to_vec()
        };

        // Extract Whisper-style mel features
        let mel = self.mel_extractor.extract_whisper_style(&audio_16k);

        // Get frames before consuming mel
        let frames = mel.shape()[1] as i32;

        // Prepare input: [batch, n_mels, frames]
        let mel_3d = mel.insert_axis(Axis(0)).into_dyn();
        let feats_length = ArrayD::from_elem(ndarray::IxDyn(&[1]), frames);

        // Run inference (feats_length expects int32, output is int32)
        let outputs = self.session.run_mixed_i32_to_i32(
            vec![("feats", mel_3d)],
            vec![("feats_length", feats_length)],
        )?;

        // Extract tokens (convert i32 to i64)
        let tokens = &outputs[0];
        let batch = tokens.shape()[0];
        let seq_len = tokens.shape()[1];

        // Convert i32 values to i64
        let tokens_i64: Array2<i64> = tokens
            .clone()
            .into_shape_with_order((batch, seq_len))
            .unwrap()
            .mapv(|x| x as i64);

        Ok(tokens_i64)
    }

    /// Get the number of mel frames for a given audio length
    pub fn get_mel_frames(&self, audio_len: usize, sample_rate: u32) -> usize {
        let audio_16k_len = if sample_rate != SAMPLE_RATE_16K {
            (audio_len as f64 * SAMPLE_RATE_16K as f64 / sample_rate as f64) as usize
        } else {
            audio_len
        };

        // frames = (audio_len + hop_length/2) / hop_length
        (audio_16k_len + SPEECH_TOK_HOP_LENGTH / 2) / SPEECH_TOK_HOP_LENGTH
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Integration tests would require actual model files
}
