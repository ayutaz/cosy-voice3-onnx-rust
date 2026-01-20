//! Integration tests for CosyVoice3 Rust implementation

use std::path::Path;

/// Placeholder test - actual tests require model files
#[test]
fn test_placeholder() {
    assert!(true);
}

// Integration tests below are ignored by default as they require model files
// Run with: cargo test --test integration_tests -- --ignored

#[test]
#[ignore]
fn test_audio_io_roundtrip() {
    use cosyvoice_rs::audio::io::{load_wav, save_wav};
    use std::f32::consts::PI;

    // Generate test audio
    let samples: Vec<f32> = (0..24000)
        .map(|i| (2.0 * PI * 440.0 * i as f32 / 24000.0).sin())
        .collect();

    // Save and load
    let path = Path::new("test_output.wav");
    save_wav(path, &samples, 24000).unwrap();
    let (loaded, rate) = load_wav(path).unwrap();

    assert_eq!(rate, 24000);
    assert_eq!(loaded.len(), samples.len());

    // Clean up
    std::fs::remove_file(path).ok();
}

#[test]
#[ignore]
fn test_full_pipeline_zero_shot() {
    use cosyvoice_rs::{CosyVoiceEngine, InferenceConfig};

    let model_dir = Path::new("../CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B/onnx");
    if !model_dir.exists() {
        println!("Skipping test: model directory not found");
        return;
    }

    let mut engine = CosyVoiceEngine::load(model_dir, false).expect("Failed to load engine");

    // Use silence as prompt (would need real audio for proper test)
    let prompt_audio = vec![0.0f32; 24000];

    let output = engine
        .inference_zero_shot(
            "こんにちは",
            "テスト",
            &prompt_audio,
            &InferenceConfig::default(),
        )
        .expect("Inference failed");

    assert!(!output.is_empty());
    assert!(output.len() > 1000); // At least some audio generated
}
