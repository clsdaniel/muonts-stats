use num_traits::Float;
use ndarray::prelude::*;

/// Apply a moving average
/// 
/// # Arguments
/// 
/// - `data`: The data to smooth
/// - `window`: The moving average window
/// 
/// # Returns
/// 
/// The smoothed data
/// 
/// # Examples
/// 
/// ```
/// use muonts_stats::utils::moving_average;
/// use ndarray::prelude::*;
/// 
/// let data = array![1.0, 2.0, 3.0, 4.0, 5.0];
/// let smoothed = moving_average(&data, 3);
/// 
/// assert_eq!(smoothed, array![2.0, 3.0, 4.0]);
/// ```
pub fn moving_average<T: Float>(data: &Array1<T>, window : usize) -> Array1<T> {
    if window == 0 || window > data.len() {
        return Array1::zeros(0);
    }
    let window_size = T::from(window).unwrap();

    let result : Vec<T> = (window - 1..data.len())
    .map(|i| {
        let start = i + 1 - window;
        let end = i + 1;
        let window_data = data.slice(s![start..end]);
        window_data.sum() / window_size
    }).collect();

    Array1::from_vec(result)
}


#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_moving_average_normal() {
        let data = array![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = moving_average(&data, 3);
        let expected = array![2.0, 3.0, 4.0];
        assert_eq!(result.len(), expected.len());
        result.iter().zip(expected.iter()).for_each(|(a, e)| {
            assert_relative_eq!(a, e, epsilon = 1e-10);
        });
    }

    #[test]
    fn test_moving_average_window_one() {
        let data = array![1.0, 2.0, 3.0];
        let result = moving_average(&data, 1);
        let expected = array![1.0, 2.0, 3.0];
        assert_eq!(result.len(), expected.len());
        result.iter().zip(expected.iter()).for_each(|(a, e)| {
            assert_relative_eq!(a, e, epsilon = 1e-10);
        });
    }

    #[test]
    fn test_moving_average_window_equals_length() {
        let data = array![2.0, 4.0, 6.0, 8.0];
        let result = moving_average(&data, 4);
        let expected = array![5.0];
        assert_eq!(result.len(), expected.len());
        result.iter().zip(expected.iter()).for_each(|(a, e)| {
            assert_relative_eq!(a, e, epsilon = 1e-10);
        });
    }

    #[test]
    fn test_moving_average_large_window() {
        let data = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let result = moving_average(&data, 5);
        let expected = array![3.0, 4.0, 5.0];
        assert_eq!(result.len(), expected.len());
        result.iter().zip(expected.iter()).for_each(|(a, e)| {
            assert_relative_eq!(a, e, epsilon = 1e-10);
        });
    }

    #[test]
    fn test_moving_average_single_result() {
        let data = array![10.0, 20.0, 30.0];
        let result = moving_average(&data, 3);
        let expected = array![20.0];
        assert_eq!(result.len(), expected.len());
        result.iter().zip(expected.iter()).for_each(|(a, e)| {
            assert_relative_eq!(a, e, epsilon = 1e-10);
        });
    }
}