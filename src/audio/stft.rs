//! STFT/ISTFT implementation for HiFT vocoder

use ndarray::{Array1, Array2};
use num_complex::Complex;
use realfft::RealFftPlanner;
use std::f32::consts::PI;

/// STFT processor for HiFT vocoder
pub struct StftProcessor {
    n_fft: usize,
    hop_length: usize,
    window: Vec<f32>,
}

impl StftProcessor {
    /// Create a new STFT processor with Hann window
    ///
    /// # Arguments
    /// * `n_fft` - FFT size
    /// * `hop_length` - Hop length between frames
    pub fn new(n_fft: usize, hop_length: usize) -> Self {
        let window = create_hann_window(n_fft);
        Self {
            n_fft,
            hop_length,
            window,
        }
    }

    /// Perform Short-Time Fourier Transform
    ///
    /// # Arguments
    /// * `signal` - Input signal
    ///
    /// # Returns
    /// * Tuple of (real, imaginary) components with shape [n_fft/2+1, num_frames]
    pub fn stft(&self, signal: &[f32]) -> (Array2<f32>, Array2<f32>) {
        let pad_length = self.n_fft / 2;
        let padded = reflect_pad(signal, pad_length);

        let num_frames = (padded.len() - self.n_fft) / self.hop_length + 1;
        let freq_bins = self.n_fft / 2 + 1;

        let mut real = Array2::zeros((freq_bins, num_frames));
        let mut imag = Array2::zeros((freq_bins, num_frames));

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

            // Extract real and imaginary parts
            for (bin, complex) in output_buffer.iter().enumerate() {
                real[[bin, frame_idx]] = complex.re;
                imag[[bin, frame_idx]] = complex.im;
            }
        }

        (real, imag)
    }

    /// Perform Inverse Short-Time Fourier Transform
    ///
    /// # Arguments
    /// * `magnitude` - Magnitude spectrogram [n_fft/2+1, num_frames]
    /// * `phase` - Phase spectrogram [n_fft/2+1, num_frames]
    ///
    /// # Returns
    /// * Reconstructed signal
    pub fn istft(&self, magnitude: &Array2<f32>, phase: &Array2<f32>) -> Vec<f32> {
        use rustfft::FftPlanner;

        let num_frames = magnitude.shape()[1];
        let freq_bins = magnitude.shape()[0];
        let output_len = self.n_fft + (num_frames - 1) * self.hop_length;

        let mut output = vec![0.0f32; output_len];
        let mut window_sum = vec![0.0f32; output_len];

        let mut planner = FftPlanner::<f32>::new();
        let ifft = planner.plan_fft_inverse(self.n_fft);

        let mut spectrum = vec![Complex::new(0.0f32, 0.0f32); self.n_fft];

        for frame_idx in 0..num_frames {
            // Build full spectrum from magnitude and phase
            // Clip magnitude to prevent numerical issues (same as Python)
            //
            // The HiFT ONNX model outputs phase values bounded in [-1, 1] (via sin transform).
            // Python's ISTFT uses: complex_spec = magnitude * np.exp(1j * phase)
            // This treats the phase values as angles and computes cos(phase) + i*sin(phase).
            // We follow the same approach for consistency with the Python implementation.
            for bin in 0..freq_bins {
                let mag = magnitude[[bin, frame_idx]].min(100.0);
                let ph = phase[[bin, frame_idx]];
                spectrum[bin] = Complex::new(mag * ph.cos(), mag * ph.sin());
            }

            // Mirror conjugate for bins n_fft/2+1 to n_fft-1
            for bin in 1..freq_bins - 1 {
                let mirror_bin = self.n_fft - bin;
                spectrum[mirror_bin] = spectrum[bin].conj();
            }

            // Perform IFFT in-place
            // rustfft doesn't normalize, but numpy.fft.irfft DOES normalize by 1/n_fft
            // We need to apply the same normalization
            ifft.process(&mut spectrum);
            let scale = 1.0 / self.n_fft as f32;

            // Overlap-add with window
            let start = frame_idx * self.hop_length;
            for i in 0..self.n_fft {
                let sample = spectrum[i].re * scale;
                output[start + i] += sample * self.window[i];
                window_sum[start + i] += self.window[i] * self.window[i];
            }
        }

        // Normalize by window sum
        for (i, sample) in output.iter_mut().enumerate() {
            if window_sum[i] > 1e-8 {
                *sample /= window_sum[i];
            }
        }

        output
    }

    /// Perform STFT and return complex spectrum as interleaved [real, imag] for ONNX
    ///
    /// # Arguments
    /// * `signal` - Input signal
    ///
    /// # Returns
    /// * Array with shape [2 * (n_fft/2+1), num_frames] where first half is real, second half is imag
    pub fn stft_for_onnx(&self, signal: &[f32]) -> Array2<f32> {
        let (real, imag) = self.stft(signal);
        let freq_bins = real.shape()[0];
        let num_frames = real.shape()[1];

        let mut output = Array2::zeros((2 * freq_bins, num_frames));
        for i in 0..freq_bins {
            for j in 0..num_frames {
                output[[i, j]] = real[[i, j]];
                output[[freq_bins + i, j]] = imag[[i, j]];
            }
        }

        output
    }

    /// Perform ISTFT from interleaved format
    ///
    /// # Arguments
    /// * `stft_output` - Array with shape [2 * (n_fft/2+1), num_frames]
    ///
    /// # Returns
    /// * Reconstructed signal
    pub fn istft_from_mag_phase(&self, magnitude: &Array2<f32>, phase: &Array2<f32>) -> Vec<f32> {
        self.istft(magnitude, phase)
    }
}

/// Create a Hann window
pub fn create_hann_window(length: usize) -> Vec<f32> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use std::f32::consts::PI;

    fn generate_sine_wave(freq: f32, num_samples: usize, sample_rate: u32) -> Vec<f32> {
        (0..num_samples)
            .map(|i| (2.0 * PI * freq * i as f32 / sample_rate as f32).sin())
            .collect()
    }

    #[test]
    fn test_hann_window() {
        let window = create_hann_window(16);
        assert_eq!(window.len(), 16);
        // Hann window should be 0 at endpoints and 1 at center
        assert_relative_eq!(window[0], 0.0, epsilon = 1e-6);
        assert_relative_eq!(window[8], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_stft_shape() {
        let processor = StftProcessor::new(16, 4);
        let signal = generate_sine_wave(440.0, 1000, 24000);
        let (real, imag) = processor.stft(&signal);

        // freq_bins = n_fft/2 + 1 = 9
        assert_eq!(real.shape()[0], 9);
        assert_eq!(imag.shape()[0], 9);
        // Same number of frames
        assert_eq!(real.shape()[1], imag.shape()[1]);
    }

    #[test]
    fn test_stft_istft_roundtrip() {
        // Use typical HiFT parameters for better reconstruction accuracy
        let processor = StftProcessor::new(16, 4);
        let original = generate_sine_wave(440.0, 1000, 24000);

        let (real, imag) = processor.stft(&original);

        // Convert to magnitude and phase
        let mut magnitude = Array2::zeros(real.raw_dim());
        let mut phase = Array2::zeros(real.raw_dim());
        for i in 0..real.shape()[0] {
            for j in 0..real.shape()[1] {
                let r = real[[i, j]];
                let im = imag[[i, j]];
                magnitude[[i, j]] = (r * r + im * im).sqrt();
                phase[[i, j]] = im.atan2(r);
            }
        }

        let reconstructed = processor.istft(&magnitude, &phase);

        // Check that reconstruction produces output of similar length
        assert!(reconstructed.len() >= original.len() - 100);

        // Check that RMS energy is similar (allowing for edge effects)
        let start = 100;
        let end = original.len().min(reconstructed.len()) - 100;
        let orig_rms: f32 = (original[start..end].iter().map(|x| x * x).sum::<f32>()
            / (end - start) as f32)
            .sqrt();
        let recon_rms: f32 = (reconstructed[start..end].iter().map(|x| x * x).sum::<f32>()
            / (end - start) as f32)
            .sqrt();
        // RMS should be within 50% of original
        assert!(
            (orig_rms - recon_rms).abs() / orig_rms < 0.5,
            "RMS mismatch: orig={}, recon={}",
            orig_rms,
            recon_rms
        );
    }

    #[test]
    fn test_reflect_pad() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let padded = reflect_pad(&signal, 2);

        // numpy reflect pad: [3, 2, 1, 2, 3, 4, 5, 4, 3]
        assert_eq!(padded.len(), 9);
        assert_eq!(padded[0], 3.0); // signal[2] reflected
        assert_eq!(padded[1], 2.0); // signal[1] reflected
        assert_eq!(padded[2], 1.0); // Original signal start
    }
}
