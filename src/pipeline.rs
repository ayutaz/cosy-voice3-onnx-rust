//! エンドツーエンド推論パイプライン

use crate::audio::{io::resample, MelExtractor};
use crate::config::*;
use crate::error::Result;
use crate::models::{CampplusEncoder, FlowInference, HiftVocoder, LlmInference, SpeechTokenizer};
use crate::tokenizer::Qwen2Tokenizer;
use ndarray::{Array2, Array3, Axis};
use std::path::Path;
use tracing::{debug, info};

/// CosyVoice3推論エンジン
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
    /// ディレクトリから全モデルを読み込む
    ///
    /// # 引数
    /// * `model_dir` - ONNXモデルディレクトリのパス
    /// * `use_gpu` - GPU推論を使用するかどうか
    pub fn load(model_dir: &Path, use_gpu: bool) -> Result<Self> {
        info!("Loading CosyVoice3 models from {:?}", model_dir);

        // Load tokenizer
        // Prefer CosyVoice-BlankEN directory (has merges.txt for proper BPE)
        debug!("Loading tokenizer...");
        let parent_dir = model_dir.parent().unwrap_or(model_dir);
        let blank_en_dir = parent_dir.join("CosyVoice-BlankEN");
        let tokenizer = if blank_en_dir.exists() {
            let vocab_path = blank_en_dir.join("vocab.json");
            info!("Loading tokenizer from {:?}", vocab_path);
            Qwen2Tokenizer::from_vocab_file(&vocab_path, None)?
        } else {
            // Fallback to onnx directory (may not have merges.txt)
            let tokenizer_path = model_dir.join(model_files::QWEN2_VOCAB);
            if tokenizer_path.exists() {
                info!("Loading tokenizer from {:?} (fallback, may lack merges)", tokenizer_path);
                Qwen2Tokenizer::from_vocab_file(&tokenizer_path, None)?
            } else {
                // Try loading from HuggingFace format
                let hf_path = model_dir.join("tokenizer.json");
                info!("Loading tokenizer from {:?}", hf_path);
                Qwen2Tokenizer::from_file(&hf_path)?
            }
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

    /// ゼロショット音声クローン推論
    ///
    /// # 引数
    /// * `text` - 合成するテキスト
    /// * `prompt_text` - プロンプト音声の書き起こし
    /// * `prompt_audio` - 参照音声サンプル
    /// * `config` - 推論設定
    ///
    /// # 戻り値
    /// * 24kHzの合成音声サンプル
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

        info!(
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
        info!("Prompt speech tokens: {}", prompt_speech_tokens.shape()[1]);

        // 4. Generate speech tokens with LLM
        debug!("Generating speech tokens...");
        let speech_tokens = self.llm.generate(
            &text_tokens,
            &prompt_text_tokens,
            &prompt_speech_tokens,
            config,
        )?;
        info!("Generated {} speech tokens", speech_tokens.shape()[1]);

        // 5. Extract prompt mel for conditioning
        // Python互換: extract() -> [80, frames] -> transpose -> [frames, 80] -> batch -> [1, frames, 80]
        debug!("Extracting prompt mel...");
        let prompt_mel = self.mel_extractor.extract(prompt_audio); // [80, frames]
        let prompt_mel_t = prompt_mel.t().to_owned(); // [frames, 80]
        let prompt_mel_3d = prompt_mel_t.insert_axis(Axis(0)); // [1, frames, 80]
        info!(
            "Prompt mel shape: [{}, {}, {}]",
            prompt_mel_3d.shape()[0],
            prompt_mel_3d.shape()[1],
            prompt_mel_3d.shape()[2]
        );

        // 6. Generate mel with Flow
        debug!("Generating mel spectrogram with Flow...");
        let mel = self.flow.generate_mel(
            &speech_tokens,
            &speaker_embedding,
            Some(&prompt_speech_tokens),
            Some(&prompt_mel_3d),
            config.flow_timesteps,
        )?;
        info!(
            "Generated mel spectrogram: [{}, {}, {}], range: [{:.4}, {:.4}], mean: {:.4}",
            mel.shape()[0],
            mel.shape()[1],
            mel.shape()[2],
            mel.iter().cloned().fold(f32::INFINITY, f32::min),
            mel.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            mel.iter().sum::<f32>() / mel.len() as f32
        );

        // 7. Synthesize audio with HiFT
        debug!("Synthesizing audio with HiFT...");
        let audio = self.hift.synthesize(&mel)?;
        info!("Generated {} audio samples ({:.2}s)", audio.len(), audio.len() as f32 / SAMPLE_RATE as f32);

        Ok(audio)
    }

    /// 外部使用のためのトークナイザーを取得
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
