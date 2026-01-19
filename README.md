# CosyVoice3 ONNX Rust

[CosyVoice3](https://github.com/FunAudioLLM/CosyVoice) のテキスト音声合成をONNXモデルで実行するPure Rust実装です。

## 特徴

- **Pure Rust**: 実行時にPython依存なし
- **ONNX Runtime**: `ort`クレートによるクロスプラットフォーム推論
- **ゼロショット音声クローン**: 短い音声サンプルから任意の声をクローン
- **多言語対応**: 日本語、中国語、英語など9言語以上をサポート

## 必要条件

- Rust 1.70以上
- CosyVoice3のONNXモデル（Fun-CosyVoice3-0.5B）

## インストール

```bash
git clone https://github.com/ayutaz/cosy-voice3-onnx-rust.git
cd cosy-voice3-onnx-rust
cargo build --release
```

## モデルのセットアップ

### 1. CosyVoice3モデルのダウンロード

```python
from modelscope import snapshot_download

snapshot_download(
    'FunAudioLLM/Fun-CosyVoice3-0.5B-2512',
    local_dir='pretrained_models/Fun-CosyVoice3-0.5B'
)
```

### 2. ONNXモデルのエクスポート

オリジナルのCosyVoiceリポジトリのスクリプトを使用してONNXモデルをエクスポートするか、事前にエクスポートされたモデルをダウンロードしてください。

### 必要なONNXファイル

`onnx/`ディレクトリに必要なファイル:
| ファイル名 | 説明 |
|-----------|------|
| `text_embedding_fp32.onnx` | テキスト埋め込み |
| `llm_backbone_initial_fp16.onnx` | LLM初期パス |
| `llm_backbone_decode_fp16.onnx` | LLMデコードパス |
| `llm_decoder_fp16.onnx` | LLMデコーダー |
| `llm_speech_embedding_fp16.onnx` | 音声トークン埋め込み |
| `flow_token_embedding_fp16.onnx` | Flowトークン埋め込み |
| `flow_speaker_projection_fp16.onnx` | 話者投影 |
| `flow_pre_lookahead_fp16.onnx` | Pre-lookahead層 |
| `flow.decoder.estimator.fp16.onnx` | Flow推定器 |
| `hift_f0_predictor_fp32.onnx` | F0予測 |
| `hift_source_generator_fp32.onnx` | ソース生成 |
| `hift_decoder_fp32.onnx` | HiFTデコーダー |

親ディレクトリに必要なファイル:
| ファイル名 | 説明 |
|-----------|------|
| `campplus.onnx` | 話者埋め込み抽出 |
| `speech_tokenizer_v3.onnx` | 音声トークナイザー |
| `tokenizer.json` または `qwen2_vocab.json` | テキストトークナイザー |

## 使用方法

### コマンドライン

```bash
./target/release/cosyvoice \
    --model-dir path/to/Fun-CosyVoice3-0.5B/onnx \
    --text "こんにちは、今日はいい天気ですね。" \
    --prompt-wav prompt.wav \
    --prompt-text "プロンプト音声のテキスト" \
    --output output.wav
```

### オプション一覧

| オプション | 説明 | デフォルト |
|-----------|------|-----------|
| `-m, --model-dir` | ONNXモデルディレクトリのパス | 必須 |
| `-t, --text` | 合成するテキスト | 必須 |
| `-p, --prompt-wav` | プロンプト音声ファイル（WAV） | 必須 |
| `--prompt-text` | プロンプト音声の書き起こし | 必須 |
| `-o, --output` | 出力音声ファイルパス | `output.wav` |
| `--gpu` | GPU推論を使用 | `false` |
| `--top-k` | Top-Kサンプリングパラメータ | `25` |
| `--flow-steps` | Flowのタイムステップ数 | `10` |

### ライブラリとして使用

```rust
use cosyvoice_rs::{CosyVoiceEngine, InferenceConfig};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    // エンジンの読み込み
    let mut engine = CosyVoiceEngine::load(
        Path::new("path/to/onnx"),
        false, // use_gpu
    )?;

    // プロンプト音声の読み込み
    let (prompt_audio, _) = cosyvoice_rs::audio::io::load_wav(
        Path::new("prompt.wav")
    )?;

    // 推論設定
    let config = InferenceConfig {
        sampling_k: 25,
        flow_timesteps: 10,
        ..Default::default()
    };

    // 音声生成
    let output = engine.inference_zero_shot(
        "こんにちは",
        "プロンプトテキスト",
        &prompt_audio,
        &config,
    )?;

    // 出力の保存
    cosyvoice_rs::audio::io::save_wav(
        Path::new("output.wav"),
        &output,
        24000,
    )?;

    Ok(())
}
```

## プロジェクト構成

```
cosyvoice-rs/
├── Cargo.toml
├── src/
│   ├── lib.rs              # 公開API
│   ├── main.rs             # CLI
│   ├── config.rs           # 定数と設定
│   ├── error.rs            # エラー型
│   ├── pipeline.rs         # エンドツーエンド推論
│   ├── audio/
│   │   ├── mod.rs
│   │   ├── io.rs           # WAV読み書き
│   │   ├── mel.rs          # メルスペクトログラム
│   │   └── stft.rs         # STFT/ISTFT
│   ├── models/
│   │   ├── mod.rs
│   │   ├── session.rs      # ONNXセッションラッパー
│   │   ├── campplus.rs     # 話者埋め込み
│   │   ├── speech_tokenizer.rs  # 音声トークナイザー
│   │   ├── llm.rs          # LLM（KVキャッシュ付き）
│   │   ├── flow.rs         # Flow Matching
│   │   └── hift.rs         # HiFTボコーダー
│   └── tokenizer/
│       ├── mod.rs
│       └── qwen2.rs        # Qwen2トークナイザー
└── tests/
```

## アーキテクチャ

CosyVoice3は3段階のパイプラインを使用します：

### 1. LLMステージ: テキストトークン → 音声トークン
- Qwen2テキスト埋め込み
- KVキャッシュを使用した自己回帰的な音声トークン生成

### 2. Flowステージ: 音声トークン → メルスペクトログラム
- repeat interleaveによるトークン埋め込み
- Euler ODEソルバー（10ステップ）
- Classifier-Free Guidance

### 3. HiFTステージ: メルスペクトログラム → 波形
- F0予測
- ソース信号生成
- STFT/ISTFTを使用したニューラルボコーダー

## パフォーマンス

| テキスト長 | 推論時間（CPU） | 音声長 |
|-----------|----------------|--------|
| 5文字 | 約38秒 | 1.88秒 |
| 20文字 | 約65秒 | 3.72秒 |

*AMD Ryzen 9 5900Xでテスト*

## 依存クレート

| クレート | 用途 |
|---------|------|
| `ort` | ONNX Runtimeバインディング |
| `ndarray` | N次元配列 |
| `tokenizers` | HuggingFaceトークナイザー |
| `hound` | WAV入出力 |
| `rustfft` / `realfft` | FFT演算 |
| `clap` | CLIパーサー |

## ライセンス

このプロジェクトは研究・教育目的です。モデルのライセンスについては、オリジナルの[CosyVoice](https://github.com/FunAudioLLM/CosyVoice)リポジトリを参照してください。

## 謝辞

- [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) by FunAudioLLM
- [ort](https://github.com/pykeio/ort) - ONNX Runtime Rustバインディング

## 関連プロジェクト

- [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) - オリジナルのPython実装
