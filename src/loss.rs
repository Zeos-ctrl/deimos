use crate::tensor::Tensor;

pub fn mse_loss(predictions: &Tensor, targets: &Tensor) -> f32 {
    assert_eq!(predictions.shape, targets.shape, "Predictions and targets must have same shape");
    
    let diff: f32 = predictions.data.iter()
        .zip(targets.data.iter())
        .map(|(p, t)| (p - t).powi(2))
        .sum();
    
    diff / predictions.data.len() as f32
}

pub fn mse_loss_backward(predictions: &Tensor, targets: &Tensor) -> Tensor {
    assert_eq!(predictions.shape, targets.shape, "Predictions and targets must have same shape");

    let derivative = predictions.subtract(&targets).scale(2.0);
    let mean = derivative.scale(1.0 / (predictions.data.len() as f32));

    mean 
}
