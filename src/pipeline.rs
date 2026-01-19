//! End-to-end inference pipeline

use crate::audio::{io::resample, MelExtractor};
use crate::config::*;
use crate::error::Result;
use crate::models::{CampplusEncoder, FlowInference, HiftVocoder, LlmInference, SpeechTokenizer};
use crate::tokenizer::Qwen2Tokenizer;
use ndarray::{Array2, Array3, Axis};
use std::path::Path;
use tracing::{debug, info};

/// CosyVoice3 inference engine
pub struct CosyVoiceEngine {
    tokenizer: Qwen2Tokenizer,
    campplus: CampplusEncoder,
    speech_tokenizer: SpeechTokenizer,
    llm: LlmInference,
    flow: FlowInference,
    hift: HiftVocoder,
    mel_extractor: MelExtractor,
}

impl CosyVoiceEngine {
    /// Load all models from directory
    ///
    /// # Arguments
    /// * `model_dir` - Path to the ONNX model directory
    /// * `use_gpu` - Whether to use GPU acceleration
    pub fn load(model_dir: &Path, use_gpu: bool) -> Result<Self> {
        info!("Loading CosyVoice3 models from {:?}", model_dir);

        // Load tokenizer
        debug!("Loading tokenizer...");
        let tokenizer_path = model_dir.join(model_files::QWEN2_VOCAB);
        let tokenizer = if tokenizer_path.exists() {
            Qwen2Tokenizer::from_vocab_file(&tokenizer_path, None)?
        } else {
            // Try loading from HuggingFace format
            let hf_path = model_dir.join("tokenizer.json");
            Qwen2Tokenizer::from_file(&hf_path)?
        };

        // Load Campplus (in parent directory)
        debug!("Loading Campplus...");
        let campplus = CampplusEncoder::load(model_dir.parent().unwrap_or(model_dir), use_gpu)?;

        // Load Speech Tokenizer (in parent directory)
        debug!("Loading Speech Tokenizer...");
        let speech_tokenizer = SpeechTokenizer::load(model_dir.parent().unwrap_or(model_dir), use_gpu)?;

        // Load LLM
        debug!("Loading LLM...");
        let llm = LlmInference::load(model_dir, use_gpu)?;

        // Load Flow
        debug!("Loading Flow...");
        let flow = FlowInference::load(model_dir, use_gpu)?;

        // Load HiFT
        debug!("Loading HiFT...");
        let hift = HiftVocoder::load(model_dir, use_gpu)?;

        let mel_extractor = MelExtractor::flow();

        info!("All models loaded successfully");

        Ok(Self {
            tokenizer,
            campplus,
            speech_tokenizer,
            llm,
            flow,
            hift,
            mel_extractor,
        })
    }

    /// Zero-shot voice cloning inference
    ///
    /// # Arguments
    /// * `text` - Text to synthesize
    /// * `prompt_text` - Transcription of the prompt audio
    /// * `prompt_audio` - Reference audio samples
    /// * `config` - Inference configuration
    ///
    /// # Returns
    /// * Synthesized audio samples at 24kHz
    pub fn inference_zero_shot(
        &mut self,
        text: &str,
        prompt_text: &str,
        prompt_audio: &[f32],
        config: &InferenceConfig,
    ) -> Result<Vec<f32>> {
        info!("Starting zero-shot inference for: \"{}\"", text);

        // 1. Tokenize text
        debug!("Tokenizing text...");
        let text_tokens: Vec<i64> = self
            .tokenizer
            .encode(text)?
            .iter()
            .map(|&x| x as i64)
            .collect();
        let prompt_text_tokens: Vec<i64> = self
            .tokenizer
            .encode(prompt_text)?
            .iter()
            .map(|&x| x as i64)
            .collect();

        debug!(
            "Text tokens: {}, Prompt text tokens: {}",
            text_tokens.len(),
            prompt_text_tokens.len()
        );

        // 2. Extract speaker embedding
        debug!("Extracting speaker embedding...");
        let speaker_embedding = self
            .campplus
            .extract_normalized_embedding(prompt_audio, SAMPLE_RATE)?;

        // 3. Tokenize prompt speech
        debug!("Tokenizing prompt speech...");
        let prompt_speech_tokens = self.speech_tokenizer.tokenize(prompt_audio, SAMPLE_RATE)?;
        debug!("Prompt speech tokens: {}", prompt_speech_tokens.shape()[1]);

        // 4. Generate speech tokens with LLM
        debug!("Generating speech tokens...");
        let speech_tokens = self.llm.generate(
            &text_tokens,
            &prompt_text_tokens,
            &prompt_speech_tokens,
            config,
        )?;
        debug!("Generated {} speech tokens", speech_tokens.shape()[1]);

        // 5. Extract prompt mel for conditioning
        debug!("Extracting prompt mel...");
        let prompt_mel = self.mel_extractor.extract(prompt_audio);
        let prompt_mel_3d = prompt_mel.insert_axis(Axis(0));

        // 6. Generate mel with Flow
        debug!("Generating mel spectrogram with Flow...");
        let mel = self.flow.generate_mel(
            &speech_tokens,
            &speaker_embedding,
            Some(&prompt_mel_3d),
            config.flow_timesteps,
        )?;
        debug!(
            "Generated mel spectrogram: [{}, {}, {}]",
            mel.shape()[0],
            mel.shape()[1],
            mel.shape()[2]
        );

        // 7. Synthesize audio with HiFT
        debug!("Synthesizing audio with HiFT...");
        let audio = self.hift.synthesize(&mel)?;
        info!("Generated {} audio samples ({:.2}s)", audio.len(), audio.len() as f32 / SAMPLE_RATE as f32);

        Ok(audio)
    }

    /// Get the tokenizer for external use
    pub fn tokenizer(&self) -> &Qwen2Tokenizer {
        &self.tokenizer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Integration tests would require actual model files
    // #[test]
    // #[ignore]
    // fn test_full_pipeline() {
    //     let engine = CosyVoiceEngine::load(
    //         Path::new("../CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B/onnx"),
    //         false
    //     ).unwrap();
    //
    //     let prompt_audio = vec![0.0f32; 24000]; // 1 second silence
    //     let output = engine.inference_zero_shot(
    //         "こんにちは",
    //         "テスト",
    //         &prompt_audio,
    //         &InferenceConfig::default()
    //     ).unwrap();
    //
    //     assert!(!output.is_empty());
    // }
}
