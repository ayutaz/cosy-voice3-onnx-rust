//! ONNX Runtime session management

use crate::error::{CosyVoiceError, Result};
use ndarray::{ArrayD, ArrayViewD, IxDyn};
use ort::{
    inputs, GraphOptimizationLevel, Session, SessionBuilder, Value,
};
use std::path::Path;

/// ONNX session wrapper for model inference
pub struct OnnxSession {
    session: Session,
    input_names: Vec<String>,
    output_names: Vec<String>,
}

impl OnnxSession {
    /// Load an ONNX model from file
    ///
    /// # Arguments
    /// * `path` - Path to the ONNX model file
    /// * `use_gpu` - Whether to use GPU acceleration
    pub fn load(path: &Path, use_gpu: bool) -> Result<Self> {
        if !path.exists() {
            return Err(CosyVoiceError::ModelNotFound(
                path.to_string_lossy().to_string(),
            ));
        }

        let mut builder = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(4)?;

        // Note: GPU support requires additional configuration
        // For now, we use CPU execution
        if use_gpu {
            // GPU providers would be configured here
            // builder = builder.with_execution_providers([...])?;
            tracing::warn!("GPU support not yet implemented, using CPU");
        }

        let session = builder.commit_from_file(path)?;

        let input_names: Vec<String> = session
            .inputs
            .iter()
            .map(|i| i.name.clone())
            .collect();

        let output_names: Vec<String> = session
            .outputs
            .iter()
            .map(|o| o.name.clone())
            .collect();

        Ok(Self {
            session,
            input_names,
            output_names,
        })
    }

    /// Get input names
    pub fn input_names(&self) -> &[String] {
        &self.input_names
    }

    /// Get output names
    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// Run inference with f32 inputs
    ///
    /// # Arguments
    /// * `inputs` - Vector of (name, tensor) pairs
    ///
    /// # Returns
    /// * Vector of output tensors as ArrayD<f32>
    pub fn run_f32(
        &self,
        input_data: Vec<(&str, ArrayD<f32>)>,
    ) -> Result<Vec<ArrayD<f32>>> {
        let input_values: Vec<(String, Value)> = input_data
            .into_iter()
            .map(|(name, arr)| {
                let value = Value::from_array(arr).unwrap();
                (name.to_string(), value)
            })
            .collect();

        let outputs = self.session.run(ort::inputs![input_values]?)?;

        let mut results = Vec::new();
        for output in outputs.iter() {
            let tensor = output.try_extract_tensor::<f32>()?;
            results.push(tensor.to_owned().into_dyn());
        }

        Ok(results)
    }

    /// Run inference with i64 inputs
    ///
    /// # Arguments
    /// * `inputs` - Vector of (name, tensor) pairs
    ///
    /// # Returns
    /// * Vector of output tensors as ArrayD<f32>
    pub fn run_i64_to_f32(
        &self,
        input_data: Vec<(&str, ArrayD<i64>)>,
    ) -> Result<Vec<ArrayD<f32>>> {
        let input_values: Vec<(String, Value)> = input_data
            .into_iter()
            .map(|(name, arr)| {
                let value = Value::from_array(arr).unwrap();
                (name.to_string(), value)
            })
            .collect();

        let outputs = self.session.run(ort::inputs![input_values]?)?;

        let mut results = Vec::new();
        for output in outputs.iter() {
            let tensor = output.try_extract_tensor::<f32>()?;
            results.push(tensor.to_owned().into_dyn());
        }

        Ok(results)
    }

    /// Run inference with mixed inputs (f32 and i64)
    pub fn run_mixed(
        &self,
        f32_inputs: Vec<(&str, ArrayD<f32>)>,
        i64_inputs: Vec<(&str, ArrayD<i64>)>,
    ) -> Result<Vec<ArrayD<f32>>> {
        let mut input_values: Vec<(String, Value)> = Vec::new();

        for (name, arr) in f32_inputs {
            let value = Value::from_array(arr)?;
            input_values.push((name.to_string(), value));
        }

        for (name, arr) in i64_inputs {
            let value = Value::from_array(arr)?;
            input_values.push((name.to_string(), value));
        }

        let outputs = self.session.run(ort::inputs![input_values]?)?;

        let mut results = Vec::new();
        for output in outputs.iter() {
            let tensor = output.try_extract_tensor::<f32>()?;
            results.push(tensor.to_owned().into_dyn());
        }

        Ok(results)
    }

    /// Run inference and return i64 outputs
    pub fn run_to_i64(
        &self,
        f32_inputs: Vec<(&str, ArrayD<f32>)>,
        i32_inputs: Vec<(&str, ArrayD<i32>)>,
    ) -> Result<Vec<ArrayD<i64>>> {
        let mut input_values: Vec<(String, Value)> = Vec::new();

        for (name, arr) in f32_inputs {
            let value = Value::from_array(arr)?;
            input_values.push((name.to_string(), value));
        }

        for (name, arr) in i32_inputs {
            let value = Value::from_array(arr)?;
            input_values.push((name.to_string(), value));
        }

        let outputs = self.session.run(ort::inputs![input_values]?)?;

        let mut results = Vec::new();
        for output in outputs.iter() {
            let tensor = output.try_extract_tensor::<i64>()?;
            results.push(tensor.to_owned().into_dyn());
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Integration tests would go here, requiring actual model files
    // Example:
    // #[test]
    // #[ignore]
    // fn test_load_text_embedding() {
    //     let session = OnnxSession::load(
    //         Path::new("../CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B/onnx/text_embedding_fp32.onnx"),
    //         false
    //     ).unwrap();
    //     assert!(session.input_names().contains(&"input_ids".to_string()));
    // }
}
