//! Audio I/O operations using hound

use crate::error::{CosyVoiceError, Result};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::path::Path;

/// Load a WAV file and return samples as f32 in range [-1, 1]
///
/// # Arguments
/// * `path` - Path to the WAV file
///
/// # Returns
/// * Tuple of (samples, sample_rate)
pub fn load_wav(path: &Path) -> Result<(Vec<f32>, u32)> {
    let reader = WavReader::open(path)?;
    let spec = reader.spec();
    let sample_rate = spec.sample_rate;

    let samples: Vec<f32> = match spec.sample_format {
        SampleFormat::Int => {
            let max_value = (1 << (spec.bits_per_sample - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max_value))
                .collect::<std::result::Result<Vec<_>, _>>()?
        }
        SampleFormat::Float => reader
            .into_samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()?,
    };

    // Convert stereo to mono if needed
    let samples = if spec.channels == 2 {
        samples
            .chunks(2)
            .map(|chunk| (chunk[0] + chunk[1]) / 2.0)
            .collect()
    } else {
        samples
    };

    Ok((samples, sample_rate))
}

/// Save samples to a WAV file
///
/// # Arguments
/// * `path` - Output path
/// * `samples` - Audio samples in range [-1, 1]
/// * `sample_rate` - Sample rate in Hz
pub fn save_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };

    let mut writer = WavWriter::create(path, spec)?;

    for &sample in samples {
        // Clamp to [-1, 1] and convert to i16
        let clamped = sample.clamp(-1.0, 1.0);
        let value = (clamped * 32767.0) as i16;
        writer.write_sample(value)?;
    }

    writer.finalize()?;
    Ok(())
}

/// Resample audio from one sample rate to another using linear interpolation
///
/// # Arguments
/// * `samples` - Input samples
/// * `from_rate` - Source sample rate
/// * `to_rate` - Target sample rate
///
/// # Returns
/// * Resampled audio
pub fn resample(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate {
        return samples.to_vec();
    }

    let ratio = from_rate as f64 / to_rate as f64;
    let new_len = (samples.len() as f64 / ratio).ceil() as usize;
    let mut output = Vec::with_capacity(new_len);

    for i in 0..new_len {
        let src_idx = i as f64 * ratio;
        let idx_floor = src_idx.floor() as usize;
        let idx_ceil = (idx_floor + 1).min(samples.len() - 1);
        let frac = (src_idx - idx_floor as f64) as f32;

        let sample = samples[idx_floor] * (1.0 - frac) + samples[idx_ceil] * frac;
        output.push(sample);
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn generate_sine_wave(freq: f32, num_samples: usize, sample_rate: u32) -> Vec<f32> {
        (0..num_samples)
            .map(|i| (2.0 * PI * freq * i as f32 / sample_rate as f32).sin())
            .collect()
    }

    #[test]
    fn test_resample_same_rate() {
        let samples = vec![1.0, 2.0, 3.0, 4.0];
        let resampled = resample(&samples, 24000, 24000);
        assert_eq!(samples, resampled);
    }

    #[test]
    fn test_resample_downsample() {
        let samples = generate_sine_wave(440.0, 48000, 48000);
        let resampled = resample(&samples, 48000, 24000);
        // Should be approximately half the length
        assert!((resampled.len() as f32 - 24000.0).abs() < 10.0);
    }

    #[test]
    fn test_resample_upsample() {
        let samples = generate_sine_wave(440.0, 16000, 16000);
        let resampled = resample(&samples, 16000, 24000);
        // Should be approximately 1.5x the length
        assert!((resampled.len() as f32 - 24000.0).abs() < 10.0);
    }
}
