//! Campplus Speaker Embedding Extractor

use crate::audio::{io::resample, MelExtractor};
use crate::config::*;
use crate::error::Result;
use crate::models::OnnxSession;
use ndarray::{Array2, Axis};
use std::path::Path;

/// Campplus encoder for speaker embedding extraction
pub struct CampplusEncoder {
    session: OnnxSession,
    mel_extractor: MelExtractor,
}

impl CampplusEncoder {
    /// Load Campplus encoder from ONNX file
    ///
    /// # Arguments
    /// * `model_dir` - Directory containing ONNX files
    /// * `use_gpu` - Whether to use GPU acceleration
    pub fn load(model_dir: &Path, use_gpu: bool) -> Result<Self> {
        let session = OnnxSession::load(
            &model_dir.join(model_files::CAMPPLUS),
            use_gpu,
        )?;

        let mel_extractor = MelExtractor::campplus();

        Ok(Self {
            session,
            mel_extractor,
        })
    }

    /// Extract speaker embedding from audio
    ///
    /// # Arguments
    /// * `audio` - Audio samples at any sample rate
    /// * `sample_rate` - Sample rate of the input audio
    ///
    /// # Returns
    /// * Speaker embedding with shape [1, 192]
    pub fn extract_embedding(&mut self, audio: &[f32], sample_rate: u32) -> Result<Array2<f32>> {
        // Resample to 16kHz if needed
        let audio_16k = if sample_rate != SAMPLE_RATE_16K {
            resample(audio, sample_rate, SAMPLE_RATE_16K)
        } else {
            audio.to_vec()
        };

        // Extract Kaldi-style mel features
        let mel = self.mel_extractor.extract_kaldi_style(&audio_16k);

        // Prepare input: [batch, frames, n_mels]
        let mel_3d = mel.insert_axis(Axis(0)).into_dyn();

        // Run inference
        let outputs = self.session.run_f32(vec![("input", mel_3d)])?;

        // Extract embedding: already [batch, 192] from model
        let embedding = &outputs[0];
        let batch = embedding.shape()[0];
        let embed_dim = embedding.shape()[1];

        // Reshape to Array2
        let result = embedding
            .clone()
            .into_shape_with_order((batch, embed_dim))
            .unwrap();

        Ok(result)
    }

    /// Extract and normalize speaker embedding
    ///
    /// # Arguments
    /// * `audio` - Audio samples
    /// * `sample_rate` - Sample rate of the input audio
    ///
    /// # Returns
    /// * L2-normalized speaker embedding with shape [1, 192]
    pub fn extract_normalized_embedding(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
    ) -> Result<Array2<f32>> {
        let embedding = self.extract_embedding(audio, sample_rate)?;

        // L2 normalize
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        let normalized = embedding.mapv(|x| x / (norm + 1e-8));

        Ok(normalized)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Integration tests would require actual model files
    // #[test]
    // #[ignore]
    // fn test_campplus_embedding_shape() {
    //     let encoder = CampplusEncoder::load(
    //         Path::new("../CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B"),
    //         false
    //     ).unwrap();
    //
    //     let audio = vec![0.0f32; 24000]; // 1 second
    //     let embedding = encoder.extract_embedding(&audio, 24000).unwrap();
    //     assert_eq!(embedding.shape(), &[1, 192]);
    // }
}
