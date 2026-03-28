use ndarray::prelude::*;
use num_traits::Float;
use crate::errors::ForecastingError;

/// Generates a prediction based on Simple Exponential Smoothing method
/// 
/// $$ l_t = \alpha y_t + (1 - \alpha) l_{t-1} $$
/// 
/// # Arguments
/// 
/// - `data`: Input data timeseries
/// - `alpha`: Smoothing parameter, must be between 0 <= alpha <= 1
/// - `prediction_length`: The number of prediction data points to produce
pub fn simple_exponential_smoothing<T: Float>(data: &Array1<T>, alpha: T, prediction_length : usize) -> Result<Array1<T>, ForecastingError> {
    if data.len() < 2 {
        return Err(ForecastingError::InvalidParameter {
            parameter: "data".to_string(),
            reason: "Input data must be at least 2 data points long".to_string()
        });
    }

    if prediction_length < 1 {
        return Err(ForecastingError::InvalidParameter {
            parameter: "prediction_length".to_string(),
            reason: "Prediction length must be a at least 1".to_string()
        });
    }

    if alpha < T::zero() || alpha > T::one() {
        return Err(ForecastingError::InvalidParameter {
            parameter: "alpha".to_string(),
            reason: "Alpha must be between 0 and 1".to_string()
        });
    }

    let mut previous_level = data[0];

    (1..data.len())
    .for_each(|t| {
        previous_level = alpha * data[t] + (T::one() - alpha) * previous_level;
    });

    let forecast : Vec<T> = (0..prediction_length)
    .map(|_| {
        let current_level = previous_level;
        previous_level = alpha * current_level + (T::one() - alpha) * previous_level;
        current_level
    }).collect();

    Ok(Array1::from_vec(forecast))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use approx::assert_relative_eq;
    use serde::Deserialize;

    use super::*;

    #[derive(Debug, Deserialize)]
    struct TestItem {
        pub data: Vec<f64>,
        pub alpha: f64,
        pub prediction_length: usize,
        pub prediction: Vec<f64>,
    }

    #[test]
    fn validate_statsmodels_results () {
        // Path to test_datasets folder
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let path = path.join("test_datasets").join("ses_test_data.json");

        let test_items : Vec<TestItem> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();

        for test_item in test_items {
            let result = simple_exponential_smoothing(&Array1::from_vec(test_item.data), test_item.alpha, test_item.prediction_length).unwrap();
            assert_eq!(result.len(), test_item.prediction.len());
            test_item.prediction.iter().zip(result.iter()).for_each(|(expected, actual)| {
                assert_relative_eq!(expected, actual, epsilon = 1e-6, max_relative = 1e-6);
            });
        }
    }

    #[test]
    fn test_empty_data () {
        let data = Array1::<f64>::zeros(0);
        let result = simple_exponential_smoothing(&data, 0.5, 1);
        assert!(result.is_err());
    }

    #[test]
    fn test_alpha_range () {
        let data = Array1::<f64>::ones(10);
        let result = simple_exponential_smoothing(&data, -0.1, 1);
        assert!(result.is_err());

        let result = simple_exponential_smoothing(&data, 1.1, 1);
        assert!(result.is_err());
    }

    #[test]
    fn test_prediction_length () {
        let data = Array1::<f64>::ones(10);
        let result = simple_exponential_smoothing(&data, 0.5, 0);
        assert!(result.is_err());
    }
}
