//! CosyVoice3の設定定数

// 音声パラメータ
pub const SAMPLE_RATE: u32 = 24000;
pub const SAMPLE_RATE_16K: u32 = 16000;

// LLMパラメータ
pub const HIDDEN_DIM: usize = 896;
pub const NUM_LAYERS: usize = 24;
pub const NUM_HEADS: usize = 16;
pub const NUM_KV_HEADS: usize = 2; // Grouped Query Attention
pub const HEAD_DIM: usize = 64;

// 音声トークン語彙
pub const SPEECH_TOKEN_SIZE: usize = 6561;
pub const SOS_TOKEN: i64 = 6561;
pub const EOS_TOKEN: i64 = 6562;
pub const TASK_ID_TOKEN: i64 = 6563;

// Flowパラメータ
pub const TOKEN_MEL_RATIO: usize = 2;
pub const FLOW_TIMESTEPS: usize = 10;
pub const FLOW_INPUT_DIM: usize = 896;
pub const FLOW_OUTPUT_DIM: usize = 80;
pub const SPEAKER_EMBED_DIM: usize = 192;

// HiFT STFTパラメータ
pub const HIFT_N_FFT: usize = 16;
pub const HIFT_HOP_LEN: usize = 4;
pub const HIFT_UPSAMPLE_FACTOR: usize = 120; // 8 * 5 * 3

// メルスペクトログラムパラメータ（Flow条件付け用）
pub const MEL_N_FFT: usize = 1024;
pub const MEL_HOP_LENGTH: usize = 256;
pub const MEL_N_MELS: usize = 80;
pub const MEL_FMIN: f32 = 0.0;
pub const MEL_FMAX: f32 = 12000.0;

// メルスペクトログラムパラメータ（Campplus用 - 16kHz）
pub const CAMPPLUS_N_FFT: usize = 400;
pub const CAMPPLUS_HOP_LENGTH: usize = 160;
pub const CAMPPLUS_N_MELS: usize = 80;
pub const CAMPPLUS_FMIN: f32 = 20.0;
pub const CAMPPLUS_FMAX: f32 = 7600.0;

// メルスペクトログラムパラメータ（Speech Tokenizer用 - Whisperスタイル）
pub const SPEECH_TOK_N_FFT: usize = 400;
pub const SPEECH_TOK_HOP_LENGTH: usize = 160;
pub const SPEECH_TOK_N_MELS: usize = 128;
pub const SPEECH_TOK_FMIN: f32 = 0.0;
pub const SPEECH_TOK_FMAX: f32 = 8000.0;

// サンプリングパラメータ
pub const DEFAULT_TOP_K: usize = 25;
pub const DEFAULT_MAX_LEN: usize = 500;
pub const DEFAULT_MIN_LEN: usize = 10;

/// 推論設定
#[derive(Debug, Clone)]
pub struct InferenceConfig {
    /// Top-Kサンプリングパラメータ
    pub sampling_k: usize,
    /// 最大生成トークン長
    pub max_len: usize,
    /// 最小生成トークン長
    pub min_len: usize,
    /// Eulerソルバーのタイムステップ数
    pub flow_timesteps: usize,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            sampling_k: DEFAULT_TOP_K,
            max_len: DEFAULT_MAX_LEN,
            min_len: DEFAULT_MIN_LEN,
            flow_timesteps: FLOW_TIMESTEPS,
        }
    }
}

/// ONNXモデルファイル名
pub mod model_files {
    // LLMモデル
    pub const TEXT_EMBEDDING: &str = "text_embedding_fp32.onnx";
    pub const LLM_BACKBONE_INITIAL: &str = "llm_backbone_initial_fp16.onnx";
    pub const LLM_BACKBONE_DECODE: &str = "llm_backbone_decode_fp16.onnx";
    pub const LLM_DECODER: &str = "llm_decoder_fp16.onnx";
    pub const LLM_SPEECH_EMBEDDING: &str = "llm_speech_embedding_fp16.onnx";

    // Flowモデル
    pub const FLOW_TOKEN_EMBEDDING: &str = "flow_token_embedding_fp16.onnx";
    pub const FLOW_SPEAKER_PROJECTION: &str = "flow_speaker_projection_fp16.onnx";
    pub const FLOW_PRE_LOOKAHEAD: &str = "flow_pre_lookahead_fp16.onnx";
    pub const FLOW_ESTIMATOR: &str = "flow.decoder.estimator.fp16.onnx";

    // HiFTモデル
    pub const HIFT_F0_PREDICTOR: &str = "hift_f0_predictor_fp32.onnx";
    pub const HIFT_SOURCE_GENERATOR: &str = "hift_source_generator_fp32.onnx";
    pub const HIFT_DECODER: &str = "hift_decoder_fp32.onnx";

    // 補助モデル（親ディレクトリに配置）
    pub const CAMPPLUS: &str = "campplus.onnx";
    pub const SPEECH_TOKENIZER: &str = "speech_tokenizer_v3.onnx";

    // トークナイザーファイル
    pub const QWEN2_VOCAB: &str = "qwen2_vocab.json";
    pub const QWEN2_SPECIAL_TOKENS: &str = "qwen2_special_tokens.json";
}
