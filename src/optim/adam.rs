use crate::tensor::Tensor;

pub struct Adam {
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    timestep: usize,
    // Each parameter gets an entry: (m, v)
    state: Vec<(Vec<f32>, Vec<f32>)>,
}

impl Adam {
    pub fn new(learning_rate: f32) -> Self {
        Self {
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            timestep: 0,
            state: Vec::new(),
        }
    }

    pub fn step(&mut self, parameters: &mut [&mut Tensor]) {
        // Initialize state on first call
        if self.state.is_empty() {
            for param in parameters.iter() {
                let size = param.data.len();
                self.state.push((vec![0.0; size], vec![0.0; size]));
            }
        }
        
        self.timestep += 1;
        let t = self.timestep as f32;
        
        for (i, param) in parameters.iter_mut().enumerate() {
            if let Some(ref grad) = param.grad {
                let (m, v) = &mut self.state[i];
                
                // Update biased first moment estimate
                for j in 0..grad.len() {
                    m[j] = self.beta1 * m[j] + (1.0 - self.beta1) * grad[j];
                }
                
                // Update biased second moment estimate
                for j in 0..grad.len() {
                    v[j] = self.beta2 * v[j] + (1.0 - self.beta2) * grad[j] * grad[j];
                }
                
                // Bias correction
                let bias_correction1 = 1.0 - self.beta1.powf(t);
                let bias_correction2 = 1.0 - self.beta2.powf(t);
                
                // Update parameters
                for j in 0..param.data.len() {
                    let m_hat = m[j] / bias_correction1;
                    let v_hat = v[j] / bias_correction2;
                    param.data[j] -= self.learning_rate * m_hat / (v_hat.sqrt() + self.epsilon);
                }
            }
        }
    }
}
