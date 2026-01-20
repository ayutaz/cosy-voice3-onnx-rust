//! HiFT Vocoder - Mel spectrogram to waveform

use crate::audio::StftProcessor;
use crate::config::*;
use crate::error::Result;
use crate::models::OnnxSession;
use ndarray::{Array2, Array3, ArrayD, Axis};
use std::path::Path;

/// HiFT Vocoder for mel-to-waveform conversion
pub struct HiftVocoder {
    f0_predictor: OnnxSession,
    source_generator: OnnxSession,
    decoder: OnnxSession,
    stft_processor: StftProcessor,
}

impl HiftVocoder {
    /// Load HiFT vocoder from ONNX files
    ///
    /// # Arguments
    /// * `model_dir` - Directory containing ONNX files
    /// * `use_gpu` - Whether to use GPU acceleration
    pub fn load(model_dir: &Path, use_gpu: bool) -> Result<Self> {
        let f0_predictor = OnnxSession::load(
            &model_dir.join(model_files::HIFT_F0_PREDICTOR),
            use_gpu,
        )?;

        let source_generator = OnnxSession::load(
            &model_dir.join(model_files::HIFT_SOURCE_GENERATOR),
            use_gpu,
        )?;

        let decoder = OnnxSession::load(
            &model_dir.join(model_files::HIFT_DECODER),
            use_gpu,
        )?;

        let stft_processor = StftProcessor::new(HIFT_N_FFT, HIFT_HOP_LEN);

        Ok(Self {
            f0_predictor,
            source_generator,
            decoder,
            stft_processor,
        })
    }

    /// Synthesize audio from mel spectrogram
    ///
    /// # Arguments
    /// * `mel` - Mel spectrogram with shape [batch, 80, mel_len]
    ///
    /// # Returns
    /// * Audio waveform samples
    pub fn synthesize(&mut self, mel: &Array3<f32>) -> Result<Vec<f32>> {
        let _mel_len = mel.shape()[2];

        // 1. Predict F0
        let f0 = self.predict_f0(mel)?;
        tracing::debug!(
            "F0: shape [{}, {}], range: [{:.4}, {:.4}]",
            f0.shape()[0], f0.shape()[1],
            f0.iter().cloned().fold(f32::INFINITY, f32::min),
            f0.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
        );

        // 2. Generate source signal from F0
        let source = self.generate_source(&f0)?;
        tracing::debug!(
            "Source: shape [{}, {}], range: [{:.8}, {:.8}], RMS: {:.8}",
            source.shape()[0], source.shape()[1],
            source.iter().cloned().fold(f32::INFINITY, f32::min),
            source.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            (source.iter().map(|x| x * x).sum::<f32>() / source.len() as f32).sqrt()
        );

        // 3. Apply STFT to source
        let source_vec: Vec<f32> = source.iter().cloned().collect();
        let source_stft = self.stft_processor.stft_for_onnx(&source_vec);
        tracing::debug!(
            "Source STFT: shape [{}, {}], range: [{:.8}, {:.8}], RMS: {:.8}",
            source_stft.shape()[0], source_stft.shape()[1],
            source_stft.iter().cloned().fold(f32::INFINITY, f32::min),
            source_stft.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            (source_stft.iter().map(|x| x * x).sum::<f32>() / source_stft.len() as f32).sqrt()
        );

        // Reshape for ONNX: [batch, 2*(n_fft/2+1), stft_frames]
        let stft_frames = source_stft.shape()[1];
        let source_stft_3d = source_stft
            .into_shape_with_order((1, 2 * (HIFT_N_FFT / 2 + 1), stft_frames))
            .unwrap()
            .into_dyn();

        // 4. Run HiFT decoder
        let mel_dyn = mel.clone().into_dyn();
        let outputs = self.decoder.run_f32(vec![
            ("mel", mel_dyn),
            ("source_stft", source_stft_3d),
        ])?;

        // Extract magnitude and phase (two separate outputs)
        // Note: ONNX model already applies exp() to magnitude and sin() to phase internally
        // (see export_hift_onnx.py lines 124-125)
        // So we use the outputs directly without additional transformations
        let magnitude_raw = &outputs[0]; // [batch, 9, out_len]
        let phase_raw = &outputs[1]; // [batch, 9, out_len]

        let freq_bins = magnitude_raw.shape()[1];
        let out_frames = magnitude_raw.shape()[2];

        // Copy magnitude and phase (no additional transformation needed)
        let mut magnitude = Array2::zeros((freq_bins, out_frames));
        let mut phase = Array2::zeros((freq_bins, out_frames));

        for i in 0..freq_bins {
            for j in 0..out_frames {
                magnitude[[i, j]] = magnitude_raw[[0, i, j]];
                phase[[i, j]] = phase_raw[[0, i, j]];
            }
        }

        tracing::debug!(
            "Magnitude: shape [{}, {}], range: [{:.8}, {:.8}], mean: {:.8}",
            magnitude.shape()[0], magnitude.shape()[1],
            magnitude.iter().cloned().fold(f32::INFINITY, f32::min),
            magnitude.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            magnitude.iter().sum::<f32>() / magnitude.len() as f32
        );
        tracing::debug!(
            "Phase: shape [{}, {}], range: [{:.8}, {:.8}], mean: {:.8}",
            phase.shape()[0], phase.shape()[1],
            phase.iter().cloned().fold(f32::INFINITY, f32::min),
            phase.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            phase.iter().sum::<f32>() / phase.len() as f32
        );

        // 5. ISTFT to reconstruct waveform
        let audio = self.stft_processor.istft_from_mag_phase(&magnitude, &phase);

        // Find peak amplitude for logging and normalization
        let peak = audio
            .iter()
            .map(|&x| x.abs())
            .fold(0.0f32, f32::max);

        tracing::debug!(
            "ISTFT output: {} samples, peak amplitude: {:.4}",
            audio.len(),
            peak
        );

        // Normalize if peak exceeds threshold to prevent clipping
        let audio: Vec<f32> = if peak > 0.95 {
            let scale = 0.95 / peak;
            tracing::debug!("Normalizing audio by factor: {:.4}", scale);
            audio.iter().map(|&x| x * scale).collect()
        } else {
            audio
        };

        Ok(audio)
    }

    /// Predict F0 from mel spectrogram
    ///
    /// # Arguments
    /// * `mel` - Mel spectrogram with shape [batch, 80, mel_len]
    ///
    /// # Returns
    /// * F0 contour with shape [batch, mel_len]
    pub fn predict_f0(&mut self, mel: &Array3<f32>) -> Result<Array2<f32>> {
        let mel_dyn = mel.clone().into_dyn();
        let outputs = self.f0_predictor.run_f32(vec![("mel", mel_dyn)])?;

        let f0 = &outputs[0];
        let batch = f0.shape()[0];
        let mel_len = f0.shape()[1];

        Ok(f0.clone().into_shape_with_order((batch, mel_len)).unwrap())
    }

    /// Generate source signal from F0
    ///
    /// # Arguments
    /// * `f0` - F0 contour with shape [batch, mel_len]
    ///
    /// # Returns
    /// * Source signal with shape [batch, source_len] (upsampled)
    pub fn generate_source(&mut self, f0: &Array2<f32>) -> Result<Array2<f32>> {
        // Reshape F0 for ONNX: [batch, 1, mel_len]
        let f0_3d = f0
            .clone()
            .insert_axis(Axis(1))
            .into_dyn();

        let outputs = self.source_generator.run_f32(vec![("f0", f0_3d)])?;

        // Output is [batch, 1, source_len], squeeze to [batch, source_len]
        let source = &outputs[0];
        let batch = source.shape()[0];
        let source_len = source.shape()[2]; // Time dimension is at index 2

        // Manually reshape from 3D to 2D
        let mut result = Array2::zeros((batch, source_len));
        for b in 0..batch {
            for t in 0..source_len {
                result[[b, t]] = source[[b, 0, t]];
            }
        }

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Integration tests would require actual model files
    // #[test]
    // #[ignore]
    // fn test_hift_f0_predictor_shape() {
    //     let vocoder = HiftVocoder::load(
    //         Path::new("../CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B/onnx"),
    //         false
    //     ).unwrap();
    //
    //     let mel = Array3::<f32>::zeros((1, 80, 100));
    //     let f0 = vocoder.predict_f0(&mel).unwrap();
    //     assert_eq!(f0.shape(), &[1, 100]);
    // }
}
