//! CosyVoice3 CLI - Text-to-Speech with ONNX models

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use tracing::info;
use tracing_subscriber::EnvFilter;

use cosyvoice_rs::{CosyVoiceEngine, InferenceConfig};

#[derive(Parser)]
#[command(name = "cosyvoice")]
#[command(about = "CosyVoice3 Text-to-Speech inference using ONNX models")]
struct Cli {
    /// Path to the ONNX model directory
    #[arg(long, short = 'm')]
    model_dir: PathBuf,

    /// Text to synthesize
    #[arg(long, short = 't')]
    text: String,

    /// Path to the prompt audio file (WAV)
    #[arg(long, short = 'p')]
    prompt_wav: PathBuf,

    /// Prompt text (transcription of the prompt audio)
    #[arg(long)]
    prompt_text: String,

    /// Output audio file path
    #[arg(long, short = 'o', default_value = "output.wav")]
    output: PathBuf,

    /// Use GPU for inference
    #[arg(long)]
    gpu: bool,

    /// Top-K sampling parameter
    #[arg(long, default_value = "25")]
    top_k: usize,

    /// Number of Flow timesteps
    #[arg(long, default_value = "10")]
    flow_steps: usize,
}

fn main() -> Result<()> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("cosyvoice=info".parse()?))
        .init();

    let cli = Cli::parse();

    info!("Loading model from {:?}", cli.model_dir);
    let mut engine = CosyVoiceEngine::load(&cli.model_dir, cli.gpu)?;

    info!("Loading prompt audio from {:?}", cli.prompt_wav);
    let (prompt_audio, _sample_rate) = cosyvoice_rs::audio::io::load_wav(&cli.prompt_wav)?;

    let config = InferenceConfig {
        sampling_k: cli.top_k,
        flow_timesteps: cli.flow_steps,
        ..Default::default()
    };

    info!("Synthesizing: \"{}\"", cli.text);
    let output = engine.inference_zero_shot(&cli.text, &cli.prompt_text, &prompt_audio, &config)?;

    info!("Saving output to {:?}", cli.output);
    cosyvoice_rs::audio::io::save_wav(&cli.output, &output, cosyvoice_rs::SAMPLE_RATE)?;

    info!("Done!");
    Ok(())
}
