# CosyVoice3 ONNX Rust

Pure Rust implementation of [CosyVoice3](https://github.com/FunAudioLLM/CosyVoice) text-to-speech inference using ONNX models.

## Features

- **Pure Rust**: No Python dependencies at runtime
- **ONNX Runtime**: Uses `ort` crate for cross-platform inference
- **Zero-shot Voice Cloning**: Clone any voice with a short audio sample
- **Multi-language Support**: Supports Japanese, Chinese, English, and more

## Requirements

- Rust 1.70+
- ONNX models from CosyVoice3 (Fun-CosyVoice3-0.5B)

## Installation

```bash
git clone https://github.com/ayutaz/cosy-voice3-onnx-rust.git
cd cosy-voice3-onnx-rust
cargo build --release
```

## Model Setup

1. Download CosyVoice3 models:

```python
from modelscope import snapshot_download

snapshot_download(
    'FunAudioLLM/Fun-CosyVoice3-0.5B-2512',
    local_dir='pretrained_models/Fun-CosyVoice3-0.5B'
)
```

2. Export ONNX models using the scripts in the original CosyVoice repository, or download pre-exported models.

Required ONNX files in `onnx/` directory:
- `text_embedding_fp32.onnx`
- `llm_backbone_initial_fp16.onnx`
- `llm_backbone_decode_fp16.onnx`
- `llm_decoder_fp16.onnx`
- `llm_speech_embedding_fp16.onnx`
- `flow_token_embedding_fp16.onnx`
- `flow_speaker_projection_fp16.onnx`
- `flow_pre_lookahead_fp16.onnx`
- `flow.decoder.estimator.fp16.onnx`
- `hift_f0_predictor_fp32.onnx`
- `hift_source_generator_fp32.onnx`
- `hift_decoder_fp32.onnx`

Required files in parent directory:
- `campplus.onnx`
- `speech_tokenizer_v3.onnx`
- `tokenizer.json` or `qwen2_vocab.json`

## Usage

### Command Line

```bash
./target/release/cosyvoice \
    --model-dir path/to/Fun-CosyVoice3-0.5B/onnx \
    --text "こんにちは、今日はいい天気ですね。" \
    --prompt-wav prompt.wav \
    --prompt-text "プロンプト音声のテキスト" \
    --output output.wav
```

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `-m, --model-dir` | Path to ONNX model directory | Required |
| `-t, --text` | Text to synthesize | Required |
| `-p, --prompt-wav` | Path to prompt audio (WAV) | Required |
| `--prompt-text` | Transcription of prompt audio | Required |
| `-o, --output` | Output audio file path | `output.wav` |
| `--gpu` | Use GPU acceleration | `false` |
| `--top-k` | Top-K sampling parameter | `25` |
| `--flow-steps` | Number of Flow timesteps | `10` |

### As a Library

```rust
use cosyvoice_rs::{CosyVoiceEngine, InferenceConfig};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    // Load engine
    let mut engine = CosyVoiceEngine::load(
        Path::new("path/to/onnx"),
        false, // use_gpu
    )?;

    // Load prompt audio
    let (prompt_audio, _) = cosyvoice_rs::audio::io::load_wav(
        Path::new("prompt.wav")
    )?;

    // Configure inference
    let config = InferenceConfig {
        sampling_k: 25,
        flow_timesteps: 10,
        ..Default::default()
    };

    // Generate speech
    let output = engine.inference_zero_shot(
        "こんにちは",
        "プロンプトテキスト",
        &prompt_audio,
        &config,
    )?;

    // Save output
    cosyvoice_rs::audio::io::save_wav(
        Path::new("output.wav"),
        &output,
        24000,
    )?;

    Ok(())
}
```

## Project Structure

```
cosyvoice-rs/
├── Cargo.toml
├── src/
│   ├── lib.rs              # Public API
│   ├── main.rs             # CLI
│   ├── config.rs           # Constants and configuration
│   ├── error.rs            # Error types
│   ├── pipeline.rs         # End-to-end inference
│   ├── audio/
│   │   ├── mod.rs
│   │   ├── io.rs           # WAV read/write
│   │   ├── mel.rs          # Mel spectrogram
│   │   └── stft.rs         # STFT/ISTFT
│   ├── models/
│   │   ├── mod.rs
│   │   ├── session.rs      # ONNX session wrapper
│   │   ├── campplus.rs     # Speaker embedding
│   │   ├── speech_tokenizer.rs
│   │   ├── llm.rs          # LLM with KV cache
│   │   ├── flow.rs         # Flow matching
│   │   └── hift.rs         # HiFT vocoder
│   └── tokenizer/
│       ├── mod.rs
│       └── qwen2.rs        # Qwen2 tokenizer
└── tests/
```

## Architecture

CosyVoice3 uses a 3-stage pipeline:

1. **LLM Stage**: Text tokens → Speech tokens
   - Qwen2 text embedding
   - Autoregressive speech token generation with KV cache

2. **Flow Stage**: Speech tokens → Mel spectrogram
   - Token embedding with repeat interleave
   - Euler ODE solver (10 steps)
   - Classifier-free guidance

3. **HiFT Stage**: Mel spectrogram → Waveform
   - F0 prediction
   - Source signal generation
   - Neural vocoder with STFT/ISTFT

## Performance

| Text Length | Inference Time (CPU) | Audio Duration |
|-------------|---------------------|----------------|
| 5 chars | ~38s | 1.88s |
| 20 chars | ~65s | 3.72s |

*Tested on AMD Ryzen 9 5900X*

## Dependencies

- `ort` - ONNX Runtime bindings
- `ndarray` - N-dimensional arrays
- `tokenizers` - HuggingFace tokenizers
- `hound` - WAV I/O
- `rustfft` / `realfft` - FFT operations
- `clap` - CLI argument parsing

## License

This project is for research and educational purposes. Please refer to the original [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) repository for model licensing.

## Acknowledgments

- [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) by FunAudioLLM
- [ort](https://github.com/pykeio/ort) for ONNX Runtime Rust bindings

## Related Projects

- [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) - Original Python implementation
