#[derive(Clone)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
    pub grad: Option<Vec<f32>>,
    requires_grad: bool,
}

impl Tensor {
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let total_size: usize = shape.iter().product();

        if data.len() == total_size {
            Self {
                data,
                shape,
                grad: None,
                requires_grad: false,
            }
        } else {
            panic!("Incorrect shape provided for data: shape {}, data {}", total_size, data.len());
        }
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        Self::new(vec![0.0; size], shape)
    }

    pub fn ones(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        Self::new(vec![1.0; size], shape)
    }

    pub fn requires_grad(mut self) -> Self {
        self.requires_grad = true;
        self.grad = Some(vec![0.0; self.data.len()]);
        self
    }

    pub fn zero_grad(&mut self) {
        if let Some(ref mut grad) = self.grad {
            grad.fill(0.0);
        }
    }

    pub fn flat_index(&self, indices: &[usize]) -> usize {
        assert_eq!(indices.len(), self.shape.len(), "Index dimensions don't match tensor dimensions");
        
        let mut flat_idx = 0;
        let mut stride = 1;
        
        // Iterate backwards through dimensions
        for i in (0..self.shape.len()).rev() {
            flat_idx += indices[i] * stride;
            stride *= self.shape[i];
        }
        
        flat_idx
    }

    pub fn get(&self, indices: &[usize]) -> f32 {
        let idx = self.flat_index(indices);
        self.data[idx]
    }

    pub fn set(&mut self, indices: &[usize], value: f32) {
        let idx = self.flat_index(indices);
        self.data[idx] = value;
    }

    pub fn multiply(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape.len(), 2, "multiply only supports 2D tensors for now");
        assert_eq!(other.shape.len(), 2, "multiply only supports 2D tensors for now");
        
        let m = self.shape[0];
        let n = self.shape[1];
        let p = other.shape[1];
        
        assert_eq!(n, other.shape[0], "Inner dimensions must match for multiply");
        
        let mut result_data = vec![0.0; m * p];
        
        for i in 0..m {
            for j in 0..p {
                let mut sum = 0.0;
                for k in 0..n {
                    sum += self.get(&[i, k]) * other.get(&[k, j]);
                }
                result_data[i * p + j] = sum;
            }
        }
        
        Tensor::new(result_data, vec![m, p])
    }

    pub fn transpose(&self) -> Tensor {
        assert_eq!(self.shape.len(), 2, "transpose only supports 2D tensors for now");
        
        let rows = self.shape[0];
        let cols = self.shape[1];
        let mut result_data = vec![0.0; rows * cols];
        
        for i in 0..rows {
            for j in 0..cols {
                result_data[j * rows + i] = self.get(&[i, j]);
            }
        }
        
        Tensor::new(result_data, vec![cols, rows])
    }

    pub fn add_broadcast(&self, other: &Tensor) -> Tensor {
        // Assumes other is 1D and self is 2D, broadcasts other across rows
        assert_eq!(self.shape.len(), 2);
        assert_eq!(other.shape.len(), 1);
        assert_eq!(self.shape[1], other.shape[0], "Last dim of self must match other's dim");
        
        let mut result = self.data.clone();
        let cols = self.shape[1];
        
        for i in 0..result.len() {
            result[i] += other.data[i % cols];
        }
        
        Tensor::new(result, self.shape.clone())
    }

    pub fn subtract(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape, "Shapes must match for subtraction");
        
        let result_data: Vec<f32> = self.data.iter()
            .zip(other.data.iter())
            .map(|(a, b)| a - b)
            .collect();
        
        Tensor::new(result_data, self.shape.clone())
    }

    pub fn scale(&self, scalar: f32) -> Tensor {
        let result_data: Vec<f32> = self.data.iter()
            .map(|x| x * scalar)
            .collect();
        
        Tensor::new(result_data, self.shape.clone())
    }
} 

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_tensor() {
        let shape = vec![2, 3]; // 2x3 tensor
        let tensor = Tensor::zeros(shape);
        
        assert_eq!(tensor.data.len(), 6);
        assert_eq!(tensor.shape, vec![2, 3]);
        assert!(tensor.data.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_new_tensor() {
        let shape = vec![2, 3]; // 2x3 tensor
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let tensor = Tensor::new(data, shape);
        
        assert_eq!(tensor.data.len(), 6);
        assert_eq!(tensor.shape, vec![2, 3]);
        assert!(tensor.data.iter().all(|&x| x != 0.0));
    }

    #[test]
    fn test_index_get() {
        let shape = vec![2, 3]; // 2x3 tensor
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let tensor = Tensor::new(data, shape);
        let value = tensor.get(&[1, 2]);

        assert_eq!(value, 6.0); // row 1 column 2
    }

    #[test]
    fn test_index_set() {
        let shape = vec![2, 3]; // 2x3 tensor
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut tensor = Tensor::new(data, shape);
        tensor.set(&[1,2], 4.0);

        let index = tensor.get(&[1,2]);

        assert_eq!(index, 4.0);
    }

    #[test]
    #[should_panic]
    fn test_new_tensor_data_mismatch() {
        let shape = vec![2, 3]; // 2x3 tensor
        let data = vec![1.0, 2.0, 3.0];
        Tensor::new(data, shape);
    }
}
