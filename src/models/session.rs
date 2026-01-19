//! ONNX Runtime session management

use crate::error::{CosyVoiceError, Result};
use ndarray::{ArrayD, IxDyn};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{DynValue, Value};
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

        let builder = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(4)?;

        if use_gpu {
            tracing::warn!("GPU support not yet implemented, using CPU");
        }

        let session = builder.commit_from_file(path)?;

        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();

        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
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

    /// Convert ArrayD to (shape, data) tuple for ort
    fn array_to_tuple<T: Clone>(arr: ArrayD<T>) -> (Vec<i64>, Vec<T>) {
        let shape: Vec<i64> = arr.shape().iter().map(|&x| x as i64).collect();
        let data: Vec<T> = arr.into_raw_vec_and_offset().0;
        (shape, data)
    }

    /// Run inference with f32 inputs
    pub fn run_f32(
        &mut self,
        input_data: Vec<(&str, ArrayD<f32>)>,
    ) -> Result<Vec<ArrayD<f32>>> {
        let mut inputs: Vec<(String, DynValue)> = Vec::new();

        for (name, arr) in input_data.into_iter() {
            let (shape, data) = Self::array_to_tuple(arr);
            let value = Value::from_array((shape, data))?.into_dyn();
            inputs.push((name.to_string(), value));
        }

        let input_refs: Vec<(&str, &DynValue)> = inputs
            .iter()
            .map(|(name, val)| (name.as_str(), val))
            .collect();

        let outputs = self.session.run(input_refs)?;

        let mut results = Vec::new();
        for (_, value) in outputs.iter() {
            let (shape, data) = value.try_extract_tensor::<f32>()?;
            let shape_vec: Vec<usize> = shape.iter().map(|&x| x as usize).collect();
            results.push(ArrayD::from_shape_vec(IxDyn(&shape_vec), data.to_vec()).unwrap());
        }

        Ok(results)
    }

    /// Run inference with i64 inputs returning f32
    pub fn run_i64_to_f32(
        &mut self,
        input_data: Vec<(&str, ArrayD<i64>)>,
    ) -> Result<Vec<ArrayD<f32>>> {
        let mut inputs: Vec<(String, DynValue)> = Vec::new();

        for (name, arr) in input_data.into_iter() {
            let (shape, data) = Self::array_to_tuple(arr);
            let value = Value::from_array((shape, data))?.into_dyn();
            inputs.push((name.to_string(), value));
        }

        let input_refs: Vec<(&str, &DynValue)> = inputs
            .iter()
            .map(|(name, val)| (name.as_str(), val))
            .collect();

        let outputs = self.session.run(input_refs)?;

        let mut results = Vec::new();
        for (_, value) in outputs.iter() {
            let (shape, data) = value.try_extract_tensor::<f32>()?;
            let shape_vec: Vec<usize> = shape.iter().map(|&x| x as usize).collect();
            results.push(ArrayD::from_shape_vec(IxDyn(&shape_vec), data.to_vec()).unwrap());
        }

        Ok(results)
    }

    /// Run inference with mixed inputs
    pub fn run_mixed(
        &mut self,
        f32_inputs: Vec<(&str, ArrayD<f32>)>,
        i64_inputs: Vec<(&str, ArrayD<i64>)>,
    ) -> Result<Vec<ArrayD<f32>>> {
        let mut inputs: Vec<(String, DynValue)> = Vec::new();

        for (name, arr) in f32_inputs.into_iter() {
            let (shape, data) = Self::array_to_tuple(arr);
            let value = Value::from_array((shape, data))?.into_dyn();
            inputs.push((name.to_string(), value));
        }

        for (name, arr) in i64_inputs.into_iter() {
            let (shape, data) = Self::array_to_tuple(arr);
            let value = Value::from_array((shape, data))?.into_dyn();
            inputs.push((name.to_string(), value));
        }

        let input_refs: Vec<(&str, &DynValue)> = inputs
            .iter()
            .map(|(name, val)| (name.as_str(), val))
            .collect();

        let outputs = self.session.run(input_refs)?;

        let mut results = Vec::new();
        for (_, value) in outputs.iter() {
            let (shape, data) = value.try_extract_tensor::<f32>()?;
            let shape_vec: Vec<usize> = shape.iter().map(|&x| x as usize).collect();
            results.push(ArrayD::from_shape_vec(IxDyn(&shape_vec), data.to_vec()).unwrap());
        }

        Ok(results)
    }

    /// Run inference with mixed f32 and i32 inputs, returning i32 output
    pub fn run_mixed_i32_to_i32(
        &mut self,
        f32_inputs: Vec<(&str, ArrayD<f32>)>,
        i32_inputs: Vec<(&str, ArrayD<i32>)>,
    ) -> Result<Vec<ArrayD<i32>>> {
        let mut inputs: Vec<(String, DynValue)> = Vec::new();

        for (name, arr) in f32_inputs.into_iter() {
            let (shape, data) = Self::array_to_tuple(arr);
            let value = Value::from_array((shape, data))?.into_dyn();
            inputs.push((name.to_string(), value));
        }

        for (name, arr) in i32_inputs.into_iter() {
            let (shape, data) = Self::array_to_tuple(arr);
            let value = Value::from_array((shape, data))?.into_dyn();
            inputs.push((name.to_string(), value));
        }

        let input_refs: Vec<(&str, &DynValue)> = inputs
            .iter()
            .map(|(name, val)| (name.as_str(), val))
            .collect();

        let outputs = self.session.run(input_refs)?;

        let mut results = Vec::new();
        for (_, value) in outputs.iter() {
            let (shape, data) = value.try_extract_tensor::<i32>()?;
            let shape_vec: Vec<usize> = shape.iter().map(|&x| x as usize).collect();
            results.push(ArrayD::from_shape_vec(IxDyn(&shape_vec), data.to_vec()).unwrap());
        }

        Ok(results)
    }

    /// Run inference returning i64 outputs
    pub fn run_to_i64(
        &mut self,
        f32_inputs: Vec<(&str, ArrayD<f32>)>,
        i32_inputs: Vec<(&str, ArrayD<i32>)>,
    ) -> Result<Vec<ArrayD<i64>>> {
        let mut inputs: Vec<(String, DynValue)> = Vec::new();

        for (name, arr) in f32_inputs.into_iter() {
            let (shape, data) = Self::array_to_tuple(arr);
            let value = Value::from_array((shape, data))?.into_dyn();
            inputs.push((name.to_string(), value));
        }

        for (name, arr) in i32_inputs.into_iter() {
            let (shape, data) = Self::array_to_tuple(arr);
            let value = Value::from_array((shape, data))?.into_dyn();
            inputs.push((name.to_string(), value));
        }

        let input_refs: Vec<(&str, &DynValue)> = inputs
            .iter()
            .map(|(name, val)| (name.as_str(), val))
            .collect();

        let outputs = self.session.run(input_refs)?;

        let mut results = Vec::new();
        for (_, value) in outputs.iter() {
            let (shape, data) = value.try_extract_tensor::<i64>()?;
            let shape_vec: Vec<usize> = shape.iter().map(|&x| x as usize).collect();
            results.push(ArrayD::from_shape_vec(IxDyn(&shape_vec), data.to_vec()).unwrap());
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    // Integration tests would go here, requiring actual model files
}
