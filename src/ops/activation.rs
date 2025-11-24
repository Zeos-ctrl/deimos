use crate::tensor::Tensor;
use crate::nn::module::Module;

pub struct ReLU {
    cached_input: Option<Tensor>,
}

impl ReLU {
    pub fn new() -> Self {
        Self {
            cached_input: None,
        }
    }

    pub fn forward_impl(&mut self, input: &Tensor) -> Tensor {
        let output_data: Vec<f32> = input.data.iter()
            .map(|&x| if x <= 0.0 { 0.0 } else { x })
            .collect();
        
        self.cached_input = Some(input.clone());
        Tensor::new(output_data, input.shape.clone())
    }

    pub fn backward_impl(&self, grad_output: &Tensor) -> Tensor {
        let input = self.cached_input.as_ref().expect("Must call forward before backward");
        
        let grad_input_data: Vec<f32> = input.data.iter()
            .zip(grad_output.data.iter())
            .map(|(&x, &grad)| if x > 0.0 { grad } else { 0.0 })
            .collect();
        
        Tensor::new(grad_input_data, grad_output.shape.clone())
    }
}

impl Module for ReLU {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        self.forward_impl(input)
    }
    
    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        self.backward_impl(grad_output)
    }
    
    fn parameters(&mut self) -> Vec<&mut Tensor> {
        vec![] // ReLU has no trainable parameters
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_relu_forward() {
        let mut relu = ReLU::new();
        let input = Tensor::new(vec![-2.0, -1.0, 0.0, 1.0, 2.0], vec![1, 5]);
        let output = relu.forward(&input);
        
        assert_eq!(output.data, vec![0.0, 0.0, 0.0, 1.0, 2.0]);
    }
}
