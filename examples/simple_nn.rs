use deimos::tensor::Tensor;
use deimos::nn::sequential::Sequential;
use deimos::ops::linear::Linear;
use deimos::ops::activation::ReLU;
use deimos::loss::{mse_loss, mse_loss_backward};
use deimos::optim::adam::Adam;

fn main() {
    // Create a simple 2-layer network: input(2) -> hidden(4) -> output(1)
    let mut model = Sequential::new();
    model.add(Linear::new(2, 4));
    model.add(ReLU::new());
    model.add(Linear::new(4, 1));
    
    // Create optimizer
    let mut optimizer = Adam::new(0.01);
    
    // Simple training data: XOR-like problem
    let x = Tensor::new(vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], vec![4, 2]);
    let y = Tensor::new(vec![0.0, 1.0, 1.0, 0.0], vec![4, 1]);
    
    // Training loop
    for epoch in 0..100 {
        // Forward pass
        let output = model.forward(&x);
        
        // Compute loss
        let loss = mse_loss(&output, &y);
        
        // Zero gradients
        model.zero_grad();
        
        // Backward pass
        let grad_output = mse_loss_backward(&output, &y);
        let _grad = model.backward(&grad_output);
        
        // Update weights
        let mut params = model.parameters();
        optimizer.step(&mut params);
        
        if epoch % 10 == 0 {
            println!("Epoch {}: Loss = {}", epoch, loss);
        }
    }
}
