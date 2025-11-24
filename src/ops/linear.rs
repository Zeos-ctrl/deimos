use crate::tensor::Tensor;
use crate::nn::module::Module;


pub struct Linear {
    pub weight: Tensor,
    pub bias: Tensor,
    // We'll need to cache the input during forward pass for backward
    cached_input: Option<Tensor>,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize) -> Self {
        let weights_tensor = Tensor::zeros(vec![out_features, in_features]).requires_grad();
        let bias_tensor = Tensor::zeros(vec![out_features]).requires_grad();

        Linear { weight: weights_tensor, bias: bias_tensor, cached_input: None }
    }

    pub fn forward_impl(&mut self, input: &Tensor) -> Tensor {
        // Compute y = x @ W^T + b
        let weight_t = self.weight.transpose();
        let output = input.multiply(&weight_t).add_broadcast(&self.bias);
        self.cached_input = Some(input.clone());
        output
    }

    pub fn backward_impl(&mut self, grad_output: &Tensor) -> Tensor {
        let input = self.cached_input.as_ref().expect("Must call forward before backward");
        
        // Compute grad_input = grad_output @ W
        let grad_input = grad_output.multiply(&self.weight);
        
        // Compute grad_weight = grad_output^T @ input
        let grad_weight = grad_output.transpose().multiply(input);
        
        // Compute grad_bias = sum of grad_output along batch dimension
        let grad_bias_data: Vec<f32> = (0..grad_output.shape[1])  // for each output feature
            .map(|j| {
                (0..grad_output.shape[0])  // sum over batch dimension
                    .map(|i| grad_output.get(&[i, j]))
                    .sum()
            })
            .collect();
        
        // Accumulate gradients into self.weight.grad and self.bias.grad
        if let Some(ref mut w_grad) = self.weight.grad {
            for i in 0..w_grad.len() {
                w_grad[i] += grad_weight.data[i];
            }
        }

        if let Some(ref mut b_grad) = self.bias.grad {
            for i in 0..b_grad.len() {
                b_grad[i] += grad_bias_data[i];
            }
        }
        
        grad_input
    }
}

impl Module for Linear {
    fn forward(&mut self, input: &Tensor) -> Tensor {
        self.forward_impl(input)
    }
    
    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        self.backward_impl(grad_output)
    }
    
    fn parameters(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.weight, &mut self.bias]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_forward() {
        let mut layer = Linear::new(3, 2); // 3 inputs, 2 outputs
        let input = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]);
        let output = layer.forward(&input);
        
        assert_eq!(output.shape, vec![1, 2]);
        println!("Output: {:?}", output.data);
    }
}
