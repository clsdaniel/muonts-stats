use ndarray::prelude::*;
use num_traits::Float;
use crate::errors::ForecastingError;
use std::fmt;

pub struct HoltsLinearTrendResult<T: Float + fmt::Debug> {
    pub prediction: Array1<T>,
    pub in_sample: Array1<T>,
}


/// Holt's linear trend method
///
/// # Arguments
///
/// * `data` - A 1D array of data points
/// * `alpha` - Level smoothing parameter, must be 0 <= alpha <= 1
/// * `beta` - Trend smoothing parameter, must be 0 <= beta <= 1
/// * `prediction_length` - Number of periods to forecast
///
/// # Returns
///
/// A HoltsLinearTrendResult containing the prediction and in-sample values
///
/// # Errors
///
/// Returns a ForecastingError if any of the parameters are invalid
///
/// # References
///
/// Hyndman, R. J., & Athanasopoulos, G. (2018). Forecasting: principles and practice.
/// OTexts. https://otexts.com/fpp2/holt.html
///
/// # Example
///
/// ```
/// use muonts_stats::models::holts::holts_linear_trend;
/// use ndarray::array;
///
/// let data = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
/// let result = holts_linear_trend(&data, 0.5, 0.5, 4).unwrap();
/// println!("{:?}", result.prediction);
/// ```
pub fn holts_linear_trend<T: Float + fmt::Debug>(data: &Array1<T>, alpha: T, beta: T, prediction_length: usize) -> Result<HoltsLinearTrendResult<T>, ForecastingError> {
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

    if beta < T::zero() || beta > T::one() {
        return Err(ForecastingError::InvalidParameter {
            parameter: "beta".to_string(),
            reason: "Beta must be between 0 and 1".to_string()
        });
    }

    let mut previous_level = data[0];
    let mut previous_trend = data[1] - data[0];

    let in_sample : Vec<T> = (0..data.len())
    .map(|t| {
        let in_prediction = previous_level + previous_trend;
        
        let level = alpha * data[t] + (T::one() - alpha) * (previous_level + previous_trend);
        let trend = beta * (level - previous_level) + (T::one() - beta) * previous_trend;

        previous_level = level;
        previous_trend = trend;

        in_prediction
    }).collect();

    let prediction : Vec<T> = (0..prediction_length)
    .map(|t| {
        previous_level + (T::from(t+1).unwrap() * previous_trend)
    }).collect();

    let result = HoltsLinearTrendResult { 
        prediction: Array1::from_vec(prediction), 
        in_sample: Array1::from_vec(in_sample),
    };


    Ok(result)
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
        pub beta: f64,
        pub prediction_length: usize,
        pub prediction: Vec<f64>,
        pub in_sample: Vec<f64>,
    }

    #[test]
    fn validate_statsmodels_results() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let path = path.join("test_datasets").join("holts_test_data.json");

        let test_items: Vec<TestItem> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();

        for test_item in test_items {
            let result = holts_linear_trend(&Array1::from_vec(test_item.data), test_item.alpha, test_item.beta, test_item.prediction_length).unwrap();
            assert_eq!(result.prediction.len(), test_item.prediction.len());
            test_item.prediction
            .iter()
            .zip(result.prediction.iter())
            .for_each(|(expected, actual)| {
                assert_relative_eq!(expected, actual, epsilon = 1e-6, max_relative = 1e-6);
            });
        }
    }

    #[test]
    fn test_empty_data() {
        let data = Array1::<f64>::zeros(0);
        let result = holts_linear_trend(&data, 0.5, 0.5, 1);
        assert!(result.is_err());
    }

    #[test]
    fn test_alpha_range() {
        let data = Array1::<f64>::ones(10);
        let result = holts_linear_trend(&data, -0.1, 0.5, 1);
        assert!(result.is_err());

        let result = holts_linear_trend(&data, 1.1, 0.5, 1);
        assert!(result.is_err());
    }

    #[test]
    fn test_beta_range() {
        let data = Array1::<f64>::ones(10);
        let result = holts_linear_trend(&data, 0.5, -0.1, 1);
        assert!(result.is_err());

        let result = holts_linear_trend(&data, 0.5, 1.1, 1);
        assert!(result.is_err());
    }

    #[test]
    fn test_prediction_length() {
        let data = Array1::<f64>::ones(10);
        let result = holts_linear_trend(&data, 0.5, 0.5, 0);
        assert!(result.is_err());
    }
}
