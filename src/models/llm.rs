//! LLM Inference with KV Cache - Text to speech tokens

use crate::config::*;
use crate::error::Result;
use crate::models::OnnxSession;
use ndarray::{Array2, Array3, Array5, ArrayD, Axis};
use rand::Rng;
use std::path::Path;

/// LLM inference for text-to-speech token generation
pub struct LlmInference {
    text_embedding: OnnxSession,
    speech_embedding: OnnxSession,
    backbone_initial: OnnxSession,
    backbone_decode: OnnxSession,
    decoder: OnnxSession,
}

impl LlmInference {
    /// Load LLM models from ONNX files
    ///
    /// # Arguments
    /// * `model_dir` - Directory containing ONNX files
    /// * `use_gpu` - Whether to use GPU acceleration
    pub fn load(model_dir: &Path, use_gpu: bool) -> Result<Self> {
        let text_embedding = OnnxSession::load(
            &model_dir.join(model_files::TEXT_EMBEDDING),
            use_gpu,
        )?;

        let speech_embedding = OnnxSession::load(
            &model_dir.join(model_files::LLM_SPEECH_EMBEDDING),
            use_gpu,
        )?;

        let backbone_initial = OnnxSession::load(
            &model_dir.join(model_files::LLM_BACKBONE_INITIAL),
            use_gpu,
        )?;

        let backbone_decode = OnnxSession::load(
            &model_dir.join(model_files::LLM_BACKBONE_DECODE),
            use_gpu,
        )?;

        let decoder = OnnxSession::load(
            &model_dir.join(model_files::LLM_DECODER),
            use_gpu,
        )?;

        Ok(Self {
            text_embedding,
            speech_embedding,
            backbone_initial,
            backbone_decode,
            decoder,
        })
    }

    /// Generate speech tokens from text
    ///
    /// # Arguments
    /// * `text_tokens` - Text token IDs from Qwen2 tokenizer
    /// * `prompt_text_tokens` - Prompt text token IDs
    /// * `prompt_speech_tokens` - Prompt speech tokens from speech tokenizer
    /// * `config` - Inference configuration
    ///
    /// # Returns
    /// * Generated speech tokens with shape [1, generated_len]
    pub fn generate(
        &mut self,
        text_tokens: &[i64],
        prompt_text_tokens: &[i64],
        prompt_speech_tokens: &Array2<i64>,
        config: &InferenceConfig,
    ) -> Result<Array2<i64>> {
        // 1. Embed text tokens
        let text_embed = self.embed_text(text_tokens)?;
        let prompt_text_embed = self.embed_text(prompt_text_tokens)?;

        // 2. Embed prompt speech tokens
        let prompt_speech_embed = self.embed_speech(prompt_speech_tokens)?;

        // 3. Build initial LM input: [SOS, prompt_text, tts_text, TASK_ID, prompt_speech]
        let lm_input = self.build_lm_input(
            &text_embed,
            &prompt_text_embed,
            &prompt_speech_embed,
        )?;

        // 4. Initial forward pass to get KV cache
        let seq_len = lm_input.shape()[1];
        let (hidden_states, kv_cache) = self.initial_forward(&lm_input)?;

        // 5. Calculate dynamic min/max length based on TTS text length (Python互換)
        let tts_text_len = text_tokens.len();
        let dynamic_min = config.min_len.max(tts_text_len * 2);
        let dynamic_max = config.max_len.min(tts_text_len * 20);

        // 6. Autoregressive generation
        let generated = self.autoregressive_generate(
            &hidden_states,
            kv_cache,
            seq_len,
            dynamic_min,
            dynamic_max,
            config.sampling_k,
        )?;

        Ok(generated)
    }

    /// Embed text tokens
    fn embed_text(&mut self, tokens: &[i64]) -> Result<Array3<f32>> {
        let tokens_arr = Array2::from_shape_vec(
            (1, tokens.len()),
            tokens.to_vec(),
        ).unwrap();

        let outputs = self.text_embedding.run_i64_to_f32(
            vec![("input_ids", tokens_arr.into_dyn())],
        )?;

        let embedded = &outputs[0];
        let batch = embedded.shape()[0];
        let seq_len = embedded.shape()[1];
        let dim = embedded.shape()[2];

        Ok(embedded.clone().into_shape_with_order((batch, seq_len, dim)).unwrap())
    }

    /// Embed speech tokens
    fn embed_speech(&mut self, tokens: &Array2<i64>) -> Result<Array3<f32>> {
        let outputs = self.speech_embedding.run_i64_to_f32(
            vec![("token", tokens.clone().into_dyn())],
        )?;

        let embedded = &outputs[0];
        let batch = embedded.shape()[0];
        let seq_len = embedded.shape()[1];
        let dim = embedded.shape()[2];

        Ok(embedded.clone().into_shape_with_order((batch, seq_len, dim)).unwrap())
    }

    /// Build the initial LM input sequence
    /// Python互換: [SOS, prompt_text, tts_text, TASK_ID, prompt_speech]
    fn build_lm_input(
        &mut self,
        text_embed: &Array3<f32>,
        prompt_text_embed: &Array3<f32>,
        prompt_speech_embed: &Array3<f32>,
    ) -> Result<Array3<f32>> {
        let batch = 1;
        let dim = HIDDEN_DIM;

        // Get SOS and TASK_ID embeddings
        let sos_token = Array2::from_elem((1, 1), SOS_TOKEN);
        let task_id_token = Array2::from_elem((1, 1), TASK_ID_TOKEN);

        let sos_embed = self.embed_speech(&sos_token)?;
        let task_id_embed = self.embed_speech(&task_id_token)?;

        // Python互換シーケンス: [SOS, prompt_text, tts_text, TASK_ID, prompt_speech]
        let total_len = 1  // SOS
            + prompt_text_embed.shape()[1]  // prompt text
            + text_embed.shape()[1]  // target text
            + 1  // TASK_ID
            + prompt_speech_embed.shape()[1]; // prompt speech

        // Concatenate embeddings
        let mut lm_input = Array3::zeros((batch, total_len, dim));
        let mut pos = 0;

        // SOS
        for i in 0..dim {
            lm_input[[0, pos, i]] = sos_embed[[0, 0, i]];
        }
        pos += 1;

        // Prompt text (first part of combined text)
        for j in 0..prompt_text_embed.shape()[1] {
            for i in 0..dim {
                lm_input[[0, pos, i]] = prompt_text_embed[[0, j, i]];
            }
            pos += 1;
        }

        // Target text (second part of combined text)
        for j in 0..text_embed.shape()[1] {
            for i in 0..dim {
                lm_input[[0, pos, i]] = text_embed[[0, j, i]];
            }
            pos += 1;
        }

        // TASK_ID
        for i in 0..dim {
            lm_input[[0, pos, i]] = task_id_embed[[0, 0, i]];
        }
        pos += 1;

        // Prompt speech
        for j in 0..prompt_speech_embed.shape()[1] {
            for i in 0..dim {
                lm_input[[0, pos, i]] = prompt_speech_embed[[0, j, i]];
            }
            pos += 1;
        }

        Ok(lm_input)
    }

    /// Initial forward pass to generate KV cache
    fn initial_forward(&mut self, lm_input: &Array3<f32>) -> Result<(Array3<f32>, ArrayD<f32>)> {
        let seq_len = lm_input.shape()[1];
        let attention_mask = Array2::ones((1, seq_len));

        let outputs = self.backbone_initial.run_f32(vec![
            ("inputs_embeds", lm_input.clone().into_dyn()),
            ("attention_mask", attention_mask.into_dyn()),
        ])?;

        let hidden_states = &outputs[0];
        let kv_cache = outputs[1].clone();

        let batch = hidden_states.shape()[0];
        let seq = hidden_states.shape()[1];
        let dim = hidden_states.shape()[2];

        Ok((
            hidden_states.clone().into_shape_with_order((batch, seq, dim)).unwrap(),
            kv_cache,
        ))
    }

    /// Decode step with KV cache update
    fn decode_step(
        &mut self,
        next_embed: &Array3<f32>,
        kv_cache: &ArrayD<f32>,
        total_seq_len: usize,
    ) -> Result<(Array3<f32>, ArrayD<f32>)> {
        let attention_mask = Array2::ones((1, total_seq_len));

        let outputs = self.backbone_decode.run_f32(vec![
            ("inputs_embeds", next_embed.clone().into_dyn()),
            ("attention_mask", attention_mask.into_dyn()),
            ("past_key_values", kv_cache.clone()),
        ])?;

        let hidden_states = &outputs[0];
        let new_kv_cache = outputs[1].clone();

        let batch = hidden_states.shape()[0];
        let seq = hidden_states.shape()[1];
        let dim = hidden_states.shape()[2];

        Ok((
            hidden_states.clone().into_shape_with_order((batch, seq, dim)).unwrap(),
            new_kv_cache,
        ))
    }

    /// Get logits from hidden states
    fn get_logits(&mut self, hidden_state: &Array3<f32>) -> Result<Array2<f32>> {
        // Take last hidden state
        let last_hidden = hidden_state.slice(ndarray::s![.., -1.., ..]).to_owned();

        let outputs = self.decoder.run_f32(vec![
            ("hidden_state", last_hidden.into_dyn()),
        ])?;

        let logits = &outputs[0];
        let batch = logits.shape()[0];
        let vocab = logits.shape()[1];

        Ok(logits.clone().into_shape_with_order((batch, vocab)).unwrap())
    }

    /// Autoregressive generation loop
    fn autoregressive_generate(
        &mut self,
        initial_hidden: &Array3<f32>,
        mut kv_cache: ArrayD<f32>,
        initial_seq_len: usize,
        min_len: usize,
        max_len: usize,
        sampling_k: usize,
    ) -> Result<Array2<i64>> {
        let mut generated_tokens: Vec<i64> = Vec::new();
        let mut current_hidden = initial_hidden.clone();
        let mut total_seq_len = initial_seq_len;

        for step in 0..max_len {
            // Get logits
            let logits = self.get_logits(&current_hidden)?;

            // Top-K sampling
            let token_id = top_k_sample(&logits.row(0).to_vec(), sampling_k);

            // Check for EOS
            if token_id == EOS_TOKEN && step >= min_len {
                break;
            }

            generated_tokens.push(token_id);

            // Embed the new token
            let token_arr = Array2::from_elem((1, 1), token_id);
            let next_embed = self.embed_speech(&token_arr)?;

            // Decode step
            total_seq_len += 1;
            let (hidden, new_cache) = self.decode_step(&next_embed, &kv_cache, total_seq_len)?;
            current_hidden = hidden;
            kv_cache = new_cache;
        }

        let seq_len = generated_tokens.len();
        Ok(Array2::from_shape_vec((1, seq_len), generated_tokens).unwrap())
    }
}

/// Top-K sampling from logits
pub fn top_k_sample(logits: &[f32], k: usize) -> i64 {
    // Find top-K indices and values
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let top_k: Vec<(usize, f32)> = indexed.into_iter().take(k).collect();

    // Apply softmax to top-K
    let max_logit = top_k.iter().map(|(_, v)| *v).fold(f32::NEG_INFINITY, f32::max);
    let exp_sum: f32 = top_k.iter().map(|(_, v)| (v - max_logit).exp()).sum();
    let probs: Vec<f32> = top_k.iter().map(|(_, v)| (v - max_logit).exp() / exp_sum).collect();

    // Sample from distribution
    let mut rng = rand::thread_rng();
    let r: f32 = rng.gen();
    let mut cumsum = 0.0;

    for (i, prob) in probs.iter().enumerate() {
        cumsum += prob;
        if r < cumsum {
            return top_k[i].0 as i64;
        }
    }

    top_k.last().map(|(idx, _)| *idx as i64).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_top_k_sample() {
        // Create logits where index 3 has the highest value
        let logits = vec![0.1, 0.2, 0.3, 10.0, 0.5];

        // Sample multiple times, should mostly get index 3
        let mut count_3 = 0;
        for _ in 0..100 {
            let sampled = top_k_sample(&logits, 3);
            if sampled == 3 {
                count_3 += 1;
            }
        }

        // With such a dominant logit, we expect > 90% to be index 3
        assert!(count_3 > 80, "Expected mostly index 3, got {} out of 100", count_3);
    }

    #[test]
    fn test_top_k_sample_uniform() {
        // Create uniform logits
        let logits = vec![1.0, 1.0, 1.0, 1.0, 1.0];

        // Sample multiple times, should be roughly uniform
        let mut counts = [0; 5];
        for _ in 0..500 {
            let sampled = top_k_sample(&logits, 5) as usize;
            counts[sampled] += 1;
        }

        // Each should be roughly 100 (20% of 500)
        for (i, &count) in counts.iter().enumerate() {
            assert!(count > 50 && count < 150, "Index {} has count {}, expected ~100", i, count);
        }
    }
}
