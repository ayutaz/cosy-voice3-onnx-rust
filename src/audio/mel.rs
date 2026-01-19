//! Mel spectrogram extraction

use crate::config::*;
use ndarray::{Array1, Array2};
use realfft::RealFftPlanner;
use std::f32::consts::PI;

/// Mel spectrogram extractor with configurable parameters
pub struct MelExtractor {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub fmin: f32,
    pub fmax: f32,
    mel_filterbank: Array2<f32>,
    window: Vec<f32>,
}

impl MelExtractor {
    /// Create a new mel extractor with custom parameters
    pub fn new(
        sample_rate: u32,
        n_fft: usize,
        hop_length: usize,
        n_mels: usize,
        fmin: f32,
        fmax: f32,
    ) -> Self {
        let mel_filterbank = create_mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax);
        let window = create_hann_window(n_fft);

        Self {
            sample_rate,
            n_fft,
            hop_length,
            n_mels,
            fmin,
            fmax,
            mel_filterbank,
            window,
        }
    }

    /// Create extractor for Flow conditioning (24kHz, 80 mels)
    pub fn flow() -> Self {
        Self::new(
            SAMPLE_RATE,
            MEL_N_FFT,
            MEL_HOP_LENGTH,
            MEL_N_MELS,
            MEL_FMIN,
            MEL_FMAX,
        )
    }

    /// Create extractor for Campplus speaker embedding (16kHz, 80 mels, Kaldi-style)
    pub fn campplus() -> Self {
        Self::new(
            SAMPLE_RATE_16K,
            CAMPPLUS_N_FFT,
            CAMPPLUS_HOP_LENGTH,
            CAMPPLUS_N_MELS,
            CAMPPLUS_FMIN,
            CAMPPLUS_FMAX,
        )
    }

    /// Create extractor for Speech Tokenizer (16kHz, 128 mels, Whisper-style)
    pub fn speech_tokenizer() -> Self {
        Self::new(
            SAMPLE_RATE_16K,
            SPEECH_TOK_N_FFT,
            SPEECH_TOK_HOP_LENGTH,
            SPEECH_TOK_N_MELS,
            SPEECH_TOK_FMIN,
            SPEECH_TOK_FMAX,
        )
    }

    /// Extract mel spectrogram from audio
    ///
    /// # Arguments
    /// * `audio` - Audio samples
    ///
    /// # Returns
    /// * Mel spectrogram with shape [n_mels, num_frames]
    pub fn extract(&self, audio: &[f32]) -> Array2<f32> {
        // Compute power spectrogram
        let power_spec = self.compute_power_spectrogram(audio);

        // Apply mel filterbank
        let mel = self.mel_filterbank.dot(&power_spec);

        // Log transform
        mel.mapv(|x| (x.max(1e-10)).ln())
    }

    /// Extract mel spectrogram with Whisper-style normalization
    ///
    /// # Arguments
    /// * `audio` - Audio samples
    ///
    /// # Returns
    /// * Normalized mel spectrogram with shape [n_mels, num_frames]
    pub fn extract_whisper_style(&self, audio: &[f32]) -> Array2<f32> {
        let power_spec = self.compute_power_spectrogram(audio);
        let mel = self.mel_filterbank.dot(&power_spec);

        // Log10 transform
        let log_mel = mel.mapv(|x| (x.max(1e-10)).log10());

        // Whisper normalization
        let max_val = log_mel
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);
        let log_mel = log_mel.mapv(|x| (x).max(max_val - 8.0));
        log_mel.mapv(|x| (x + 4.0) / 4.0)
    }

    /// Extract mel spectrogram with Kaldi-style normalization (for Campplus)
    ///
    /// # Arguments
    /// * `audio` - Audio samples
    ///
    /// # Returns
    /// * Normalized mel spectrogram with shape [num_frames, n_mels] (transposed)
    pub fn extract_kaldi_style(&self, audio: &[f32]) -> Array2<f32> {
        let mel = self.extract(audio);

        // Transpose to [frames, mels]
        let mel_t = mel.t().to_owned();

        // Mean normalization per frame
        let mean = mel_t.mean_axis(ndarray::Axis(1)).unwrap();
        let mut normalized = mel_t.clone();
        for (i, mut row) in normalized.rows_mut().into_iter().enumerate() {
            row.mapv_inplace(|x| x - mean[i]);
        }

        normalized
    }

    fn compute_power_spectrogram(&self, audio: &[f32]) -> Array2<f32> {
        let pad_length = self.n_fft / 2;
        let padded = reflect_pad(audio, pad_length);

        let num_frames = (padded.len() - self.n_fft) / self.hop_length + 1;
        let freq_bins = self.n_fft / 2 + 1;

        let mut power_spec = Array2::zeros((freq_bins, num_frames));

        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(self.n_fft);

        let mut input_buffer = vec![0.0f32; self.n_fft];
        let mut output_buffer = fft.make_output_vec();

        for (frame_idx, start) in (0..padded.len() - self.n_fft + 1)
            .step_by(self.hop_length)
            .enumerate()
        {
            // Apply window
            for (i, sample) in padded[start..start + self.n_fft].iter().enumerate() {
                input_buffer[i] = sample * self.window[i];
            }

            // FFT
            fft.process(&mut input_buffer, &mut output_buffer).unwrap();

            // Power spectrum
            for (bin, complex) in output_buffer.iter().enumerate() {
                power_spec[[bin, frame_idx]] = complex.re * complex.re + complex.im * complex.im;
            }
        }

        power_spec
    }
}

/// Create a Hann window
fn create_hann_window(length: usize) -> Vec<f32> {
    (0..length)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / length as f32).cos()))
        .collect()
}

/// Reflect pad a signal
fn reflect_pad(signal: &[f32], pad_length: usize) -> Vec<f32> {
    let mut padded = Vec::with_capacity(signal.len() + 2 * pad_length);

    // Left reflection
    for i in (1..=pad_length).rev() {
        let idx = i.min(signal.len() - 1);
        padded.push(signal[idx]);
    }

    // Original signal
    padded.extend_from_slice(signal);

    // Right reflection
    for i in 1..=pad_length {
        let idx = signal.len().saturating_sub(i + 1);
        padded.push(signal[idx]);
    }

    padded
}

/// Convert frequency in Hz to mel scale
fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

/// Convert mel scale to frequency in Hz
fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

/// Create mel filterbank matrix
fn create_mel_filterbank(
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
) -> Array2<f32> {
    let fmax = if fmax <= 0.0 {
        sample_rate as f32 / 2.0
    } else {
        fmax
    };

    let freq_bins = n_fft / 2 + 1;
    let mut filterbank = Array2::zeros((n_mels, freq_bins));

    // Mel points
    let mel_min = hz_to_mel(fmin);
    let mel_max = hz_to_mel(fmax);
    let mel_points: Vec<f32> = (0..=n_mels + 1)
        .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * i as f32 / (n_mels + 1) as f32))
        .collect();

    // FFT bin frequencies
    let fft_freqs: Vec<f32> = (0..freq_bins)
        .map(|i| i as f32 * sample_rate as f32 / n_fft as f32)
        .collect();

    // Create triangular filters
    for m in 0..n_mels {
        let f_left = mel_points[m];
        let f_center = mel_points[m + 1];
        let f_right = mel_points[m + 2];

        for (k, &freq) in fft_freqs.iter().enumerate() {
            if freq >= f_left && freq <= f_center {
                filterbank[[m, k]] = (freq - f_left) / (f_center - f_left);
            } else if freq > f_center && freq <= f_right {
                filterbank[[m, k]] = (f_right - freq) / (f_right - f_center);
            }
        }
    }

    filterbank
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generate_sine_wave(freq: f32, num_samples: usize, sample_rate: u32) -> Vec<f32> {
        (0..num_samples)
            .map(|i| (2.0 * PI * freq * i as f32 / sample_rate as f32).sin())
            .collect()
    }

    #[test]
    fn test_mel_extractor_shape() {
        let audio = vec![0.0f32; 24000]; // 1 second at 24kHz
        let extractor = MelExtractor::flow();
        let mel = extractor.extract(&audio);

        assert_eq!(mel.shape()[0], 80); // n_mels
        // frames ≈ (24000 + 512 - 1024) / 256 + 1
    }

    #[test]
    fn test_mel_range() {
        let audio = generate_sine_wave(440.0, 24000, 24000);
        let extractor = MelExtractor::flow();
        let mel = extractor.extract(&audio);

        // Log-mel values should be in reasonable range
        assert!(mel.iter().all(|&v| v > -30.0 && v < 10.0));
    }

    #[test]
    fn test_campplus_mel_config() {
        let extractor = MelExtractor::campplus();
        assert_eq!(extractor.sample_rate, 16000);
        assert_eq!(extractor.n_mels, 80);
    }

    #[test]
    fn test_speech_tokenizer_mel_config() {
        let extractor = MelExtractor::speech_tokenizer();
        assert_eq!(extractor.sample_rate, 16000);
        assert_eq!(extractor.n_mels, 128);
    }

    #[test]
    fn test_hz_to_mel_conversion() {
        // 1000 Hz should be approximately 1000 mels
        let mel = hz_to_mel(1000.0);
        assert!((mel - 1000.0).abs() < 100.0);

        // Roundtrip
        let hz = mel_to_hz(mel);
        assert!((hz - 1000.0).abs() < 1.0);
    }

    #[test]
    fn test_mel_filterbank_shape() {
        let fb = create_mel_filterbank(24000, 1024, 80, 0.0, 12000.0);
        assert_eq!(fb.shape(), &[80, 513]); // n_mels x (n_fft/2 + 1)
    }
}
