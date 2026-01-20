//! Flow Matching Inference - Speech tokens to mel spectrogram

use crate::config::*;
use crate::error::Result;
use crate::models::OnnxSession;
use ndarray::{Array2, Array3, ArrayD, Axis};
use std::path::Path;

/// Flow inference for speech token to mel conversion
pub struct FlowInference {
    token_embedding: OnnxSession,
    speaker_projection: OnnxSession,
    pre_lookahead: OnnxSession,
    estimator: OnnxSession,
}

impl FlowInference {
    /// Load Flow models from ONNX files
    ///
    /// # Arguments
    /// * `model_dir` - Directory containing ONNX files
    /// * `use_gpu` - Whether to use GPU acceleration
    pub fn load(model_dir: &Path, use_gpu: bool) -> Result<Self> {
        let token_embedding = OnnxSession::load(
            &model_dir.join(model_files::FLOW_TOKEN_EMBEDDING),
            use_gpu,
        )?;

        let speaker_projection = OnnxSession::load(
            &model_dir.join(model_files::FLOW_SPEAKER_PROJECTION),
            use_gpu,
        )?;

        let pre_lookahead = OnnxSession::load(
            &model_dir.join(model_files::FLOW_PRE_LOOKAHEAD),
            use_gpu,
        )?;

        let estimator = OnnxSession::load(
            &model_dir.join(model_files::FLOW_ESTIMATOR),
            use_gpu,
        )?;

        Ok(Self {
            token_embedding,
            speaker_projection,
            pre_lookahead,
            estimator,
        })
    }

    /// Generate mel spectrogram from speech tokens
    ///
    /// # Arguments
    /// * `speech_tokens` - Speech tokens with shape [batch, seq_len]
    /// * `speaker_embedding` - Normalized speaker embedding [batch, 192]
    /// * `prompt_tokens` - Optional prompt speech tokens [batch, prompt_seq_len]
    /// * `prompt_mel` - Optional prompt mel for conditioning [batch, frames, 80] (Python互換)
    /// * `n_timesteps` - Number of Euler solver timesteps
    ///
    /// # Returns
    /// * Mel spectrogram with shape [batch, 80, mel_len]
    pub fn generate_mel(
        &mut self,
        speech_tokens: &Array2<i64>,
        speaker_embedding: &Array2<f32>,
        prompt_tokens: Option<&Array2<i64>>,
        prompt_mel: Option<&Array3<f32>>,
        n_timesteps: usize,
    ) -> Result<Array3<f32>> {
        let batch = speech_tokens.shape()[0];

        // Concatenate prompt_tokens and speech_tokens if prompt is provided
        let (all_tokens, prompt_token_len) = match prompt_tokens {
            Some(prompt) => {
                let prompt_len = prompt.shape()[1];
                let speech_len = speech_tokens.shape()[1];
                let mut combined = Array2::zeros((batch, prompt_len + speech_len));
                for b in 0..batch {
                    for i in 0..prompt_len {
                        combined[[b, i]] = prompt[[b, i]];
                    }
                    for i in 0..speech_len {
                        combined[[b, prompt_len + i]] = speech_tokens[[b, i]];
                    }
                }
                (combined, prompt_len)
            }
            None => (speech_tokens.clone(), 0),
        };

        // 1. Token embedding (with combined tokens)
        let token_embed = self.embed_tokens(&all_tokens)?;

        // 2. Speaker projection
        let spk_proj = self.project_speaker(speaker_embedding)?;

        // 3. Pre-lookahead (with repeat interleave)
        let h = self.pre_lookahead(&token_embed)?;
        let mel_len = h.shape()[1]; // After repeat interleave (token_mel_ratio=2)

        // Calculate mel lengths for prompt and generated parts
        let token_mel_ratio = 2;
        let mel_len1 = prompt_token_len * token_mel_ratio; // Prompt mel length
        let mel_len2 = mel_len - mel_len1; // Generated mel length

        // 4. Prepare mu (target features from pre-lookahead output)
        // Transpose h from [batch, mel_len, dim] to [batch, dim, mel_len]
        let mu = h.clone().permuted_axes([0, 2, 1]);

        // 5. Prepare condition (prompt mel resized to mel_len1, or zeros)
        // prompt_mel is [batch, frames, 80], transpose to [batch, 80, frames] for cond
        let mut cond = Array3::zeros((batch, 80, mel_len));
        if let Some(prompt) = prompt_mel {
            if mel_len1 > 0 {
                // Transpose from [batch, frames, 80] to [batch, 80, frames]
                let prompt_t = prompt.clone().permuted_axes([0, 2, 1]);
                let src_len = prompt_t.shape()[2]; // frames

                // scipy.ndimage.zoom相当のリサイズ（線形補間）
                for b in 0..batch {
                    for i in 0..80 {
                        for j in 0..mel_len1 {
                            // Map target index to source position with linear interpolation
                            let src_pos = if mel_len1 > 1 {
                                j as f32 * (src_len - 1) as f32 / (mel_len1 - 1) as f32
                            } else {
                                0.0
                            };
                            let src_idx0 = (src_pos.floor() as usize).min(src_len - 1);
                            let src_idx1 = (src_idx0 + 1).min(src_len - 1);
                            let frac = src_pos - src_pos.floor();

                            // 線形補間
                            cond[[b, i, j]] = prompt_t[[b, i, src_idx0]] * (1.0 - frac)
                                + prompt_t[[b, i, src_idx1]] * frac;
                        }
                    }
                }
            }
        }

        // 6. Create mask (all ones for valid positions)
        let mask = Array3::ones((batch, 1, mel_len));

        // 7. Euler solver
        let full_mel = self.euler_solve(&mu, &spk_proj, &cond, &mask, n_timesteps)?;

        // 8. Extract only the generated portion (exclude prompt)
        let mel = if mel_len1 > 0 {
            full_mel.slice(ndarray::s![.., .., mel_len1..]).to_owned()
        } else {
            full_mel
        };

        Ok(mel)
    }

    /// Embed speech tokens
    fn embed_tokens(&mut self, tokens: &Array2<i64>) -> Result<Array3<f32>> {
        let tokens_dyn = tokens.clone().into_dyn();
        let outputs = self.token_embedding.run_i64_to_f32(vec![("token", tokens_dyn)])?;

        let embedded = &outputs[0];
        let batch = embedded.shape()[0];
        let seq_len = embedded.shape()[1];
        let dim = embedded.shape()[2];

        Ok(embedded.clone().into_shape_with_order((batch, seq_len, dim)).unwrap())
    }

    /// Project speaker embedding
    fn project_speaker(&mut self, embedding: &Array2<f32>) -> Result<Array2<f32>> {
        let embedding_dyn = embedding.clone().into_dyn();
        let outputs = self.speaker_projection.run_f32(vec![("embedding", embedding_dyn)])?;

        let projected = &outputs[0];
        let batch = projected.shape()[0];
        let dim = projected.shape()[1];

        Ok(projected.clone().into_shape_with_order((batch, dim)).unwrap())
    }

    /// Apply pre-lookahead convolution with repeat interleave
    fn pre_lookahead(&mut self, token_embed: &Array3<f32>) -> Result<Array3<f32>> {
        let token_embed_dyn = token_embed.clone().into_dyn();
        let outputs = self.pre_lookahead.run_f32(vec![("token_embedded", token_embed_dyn)])?;

        let h = &outputs[0];
        let batch = h.shape()[0];
        let mel_len = h.shape()[1];
        let dim = h.shape()[2];

        Ok(h.clone().into_shape_with_order((batch, mel_len, dim)).unwrap())
    }

    /// Euler solver for flow matching
    /// Note: The ONNX estimator model expects batch size 2
    fn euler_solve(
        &mut self,
        mu: &Array3<f32>,
        spk_proj: &Array2<f32>,
        cond: &Array3<f32>,
        mask: &Array3<f32>,
        n_timesteps: usize,
    ) -> Result<Array3<f32>> {
        let mel_bins = 80; // Fixed: mel spectrogram always has 80 bins
        let mel_len = mu.shape()[2];

        // Initialize x with standard normal noise (batch=1)
        // Using Box-Muller transform: Z = sqrt(-2*ln(U1)) * cos(2*pi*U2)
        let x_single = Array3::from_shape_fn((1, mel_bins, mel_len), |_| {
            let u1: f32 = rand::random::<f32>().max(1e-10); // Avoid log(0)
            let u2: f32 = rand::random();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        });

        // Duplicate to batch=2 for estimator model
        let mut x_batch = Self::concat_batch(&x_single, &x_single);
        let mask_batch = Self::concat_batch(mask, mask);
        let mu_batch = Self::concat_batch(mu, mu);
        let cond_batch = Self::concat_batch(cond, cond);
        let spk_batch = Self::concat_batch_2d(spk_proj, spk_proj);

        let dt = 1.0 / n_timesteps as f32;

        for step in 0..n_timesteps {
            let t = step as f32 / n_timesteps as f32;
            let t_tensor = ArrayD::from_elem(ndarray::IxDyn(&[2]), t);

            // Run estimator
            let outputs = self.estimator.run_f32(vec![
                ("x", x_batch.clone().into_dyn()),
                ("mask", mask_batch.clone().into_dyn()),
                ("mu", mu_batch.clone().into_dyn()),
                ("t", t_tensor),
                ("spks", spk_batch.clone().into_dyn()),
                ("cond", cond_batch.clone().into_dyn()),
            ])?;

            let velocity = &outputs[0];

            // Euler step: x = x + dt * velocity
            for b in 0..2 {
                for i in 0..mel_bins {
                    for j in 0..mel_len {
                        x_batch[[b, i, j]] += dt * velocity[[b, i, j]];
                    }
                }
            }
        }

        // Return only first batch
        let result = x_batch.slice(ndarray::s![0..1, .., ..]).to_owned();
        Ok(result)
    }

    /// Concatenate two Array3 along batch dimension
    fn concat_batch(a: &Array3<f32>, b: &Array3<f32>) -> Array3<f32> {
        let batch_a = a.shape()[0];
        let batch_b = b.shape()[0];
        let dim1 = a.shape()[1];
        let dim2 = a.shape()[2];

        let mut result = Array3::zeros((batch_a + batch_b, dim1, dim2));
        for i in 0..batch_a {
            for j in 0..dim1 {
                for k in 0..dim2 {
                    result[[i, j, k]] = a[[i, j, k]];
                }
            }
        }
        for i in 0..batch_b {
            for j in 0..dim1 {
                for k in 0..dim2 {
                    result[[batch_a + i, j, k]] = b[[i, j, k]];
                }
            }
        }
        result
    }

    /// Concatenate two Array2 along batch dimension
    fn concat_batch_2d(a: &Array2<f32>, b: &Array2<f32>) -> Array2<f32> {
        let batch_a = a.shape()[0];
        let batch_b = b.shape()[0];
        let dim = a.shape()[1];

        let mut result = Array2::zeros((batch_a + batch_b, dim));
        for i in 0..batch_a {
            for j in 0..dim {
                result[[i, j]] = a[[i, j]];
            }
        }
        for i in 0..batch_b {
            for j in 0..dim {
                result[[batch_a + i, j]] = b[[i, j]];
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Integration tests would require actual model files
}
