use core::fmt;

use ndarray::prelude::*;
use num_traits::{Float, FromPrimitive};
use crate::errors::ForecastingError;

pub struct HoltWintersResult<T: Float + fmt::Debug> {
    pub prediction: Array1<T>,
    pub in_sample: Array1<T>,
}

/// Holt-Winters seasonal method
///
/// # Arguments
///
/// * `data` - A 1D array of data points
/// * `alpha` - Level smoothing parameter, must be 0 <= alpha <= 1
/// * `beta` - Trend smoothing parameter, must be 0 <= beta <= 1
/// * `gamma` - Seasonal smoothing parameter, must be 0 <= gamma <= 1
/// * `m` - Seasonal period
/// * `prediction_length` - Number of periods to forecast
///
/// # Returns
///
/// A HoltWintersResult containing the prediction and in-sample values
///
/// # Errors
///
/// Returns a ForecastingError if any of the parameters are invalid
///
/// # References
///
/// Hyndman, R. J., & Athanasopoulos, G. (2018). Forecasting: principles and practice.
/// OTexts. https://otexts.com/fpp2/holt-winters.html
///
/// # Example
///
/// ```
/// use muonts_stats::models::holt_winters::holt_winters;
/// use ndarray::array;
///
/// let data = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
/// let result = holt_winters(&data, 0.5, 0.5, 0.5, 4, 4).unwrap();
/// println!("{:?}", result.prediction);
/// ```
pub fn holt_winters<T: Float + fmt::Debug + FromPrimitive>(
    data: &Array1<T>,
    alpha: T,
    beta: T,
    gamma: T,
    m: usize,
    prediction_length: usize,
) -> Result<HoltWintersResult<T>, ForecastingError> {
    if m < 2 {
        return Err(ForecastingError::InvalidParameter {
            parameter: "m".to_string(),
            reason: "Seasonal period must be at least 2".to_string(),
        });
    }

    if data.len() < 2 * m {
        return Err(ForecastingError::InvalidParameter {
            parameter: "data".to_string(),
            reason: format!(
                "Input data must be at least 2 full seasonal cycles ({} points for m={})",
                2 * m,
                m
            ),
        });
    }

    if prediction_length < 1 {
        return Err(ForecastingError::InvalidParameter {
            parameter: "prediction_length".to_string(),
            reason: "Prediction length must be at least 1".to_string(),
        });
    }

    if alpha < T::zero() || alpha > T::one() {
        return Err(ForecastingError::InvalidParameter {
            parameter: "alpha".to_string(),
            reason: "Alpha must be between 0 and 1".to_string(),
        });
    }

    if beta < T::zero() || beta > T::one() {
        return Err(ForecastingError::InvalidParameter {
            parameter: "beta".to_string(),
            reason: "Beta must be between 0 and 1".to_string(),
        });
    }

    if gamma < T::zero() || gamma > T::one() {
        return Err(ForecastingError::InvalidParameter {
            parameter: "gamma".to_string(),
            reason: "Gamma must be between 0 and 1".to_string(),
        });
    }

    let n = data.len();
    let m_t = T::from(m).unwrap();

    // Initialization: level = mean of first season
    let mut level = data.slice(s![..m]).sum() / m_t;

    // Initialization: trend = (mean of 2nd season - mean of 1st season) / m
    let second_mean = data.slice(s![m..2 * m]).sum() / m_t;
    let mut trend = (second_mean - level) / m_t;

    // Initialization: seasonal[i] = data[i] - level for first season
    let mut seasonal: Vec<T> = (0..m).map(|i| data[i] - level).collect();

    // First m fitted values are the raw data (initialization period)
    let mut in_sample: Vec<T> = data.slice(s![..m]).to_vec();

    // Smoothing from t=m onwards
    for t in m..n {
        let s_idx = t % m;
        let yhat = level + trend + seasonal[s_idx];
        in_sample.push(yhat);

        let new_level = alpha * (data[t] - seasonal[s_idx]) + (T::one() - alpha) * (level + trend);
        let new_trend = beta * (new_level - level) + (T::one() - beta) * trend;
        let new_seasonal =
            gamma * (data[t] - level - trend) + (T::one() - gamma) * seasonal[s_idx];

        level = new_level;
        trend = new_trend;
        seasonal[s_idx] = new_seasonal;
    }

    // Forecast: ŷ_{n+h} = l_n + h * b_n + s_{(n+h-1) % m}
    let prediction: Vec<T> = (1..=prediction_length)
        .map(|h| level + T::from(h).unwrap() * trend + seasonal[(n + h - 1) % m])
        .collect();

    Ok(HoltWintersResult {
        prediction: Array1::from_vec(prediction),
        in_sample: Array1::from_vec(in_sample),
    })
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
        pub gamma: f64,
        pub seasonal_period: usize,
        pub prediction_length: usize,
        pub prediction: Vec<f64>,
        pub in_sample: Vec<f64>,
    }

    #[test]
    fn validate_reference_results() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let path = path.join("test_datasets").join("holt_winters_additive_test_data.json");

        let test_items: Vec<TestItem> =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();

        for (i, test_item) in test_items.iter().enumerate() {
            let result = holt_winters(
                &Array1::from_vec(test_item.data.clone()),
                test_item.alpha,
                test_item.beta,
                test_item.gamma,
                test_item.seasonal_period,
                test_item.prediction_length,
            )
            .unwrap();

            assert_eq!(result.in_sample.len(), test_item.in_sample.len(), "case {i}: in_sample length mismatch");
            test_item.in_sample.iter().zip(result.in_sample.iter()).enumerate().for_each(|(_, (expected, actual))| {
                assert_relative_eq!(expected, actual, epsilon = 1e-6, max_relative = 1e-6);
            });

            assert_eq!(result.prediction.len(), test_item.prediction.len(), "case {i}: prediction length mismatch");
            test_item.prediction.iter().zip(result.prediction.iter()).enumerate().for_each(|(_, (expected, actual))| {
                assert_relative_eq!(expected, actual, epsilon = 1e-6, max_relative = 1e-6);
            });
        }
    }

    #[test]
    fn test_insufficient_data() {
        let data = Array1::from_vec(vec![1.0; 6]);
        let result = holt_winters(&data, 0.5, 0.5, 0.5, 4, 1);
        assert!(result.is_err());
    }

    #[test]
    fn test_seasonal_period_too_small() {
        let data = Array1::from_vec(vec![1.0; 10]);
        let result = holt_winters(&data, 0.5, 0.5, 0.5, 1, 1);
        assert!(result.is_err());
    }

    #[test]
    fn test_alpha_range() {
        let data = Array1::from_vec(vec![1.0; 10]);
        assert!(holt_winters(&data, -0.1, 0.5, 0.5, 4, 1).is_err());
        assert!(holt_winters(&data, 1.1, 0.5, 0.5, 4, 1).is_err());
    }

    #[test]
    fn test_beta_range() {
        let data = Array1::from_vec(vec![1.0; 10]);
        assert!(holt_winters(&data, 0.5, -0.1, 0.5, 4, 1).is_err());
        assert!(holt_winters(&data, 0.5, 1.1, 0.5, 4, 1).is_err());
    }

    #[test]
    fn test_gamma_range() {
        let data = Array1::from_vec(vec![1.0; 10]);
        assert!(holt_winters(&data, 0.5, 0.5, -0.1, 4, 1).is_err());
        assert!(holt_winters(&data, 0.5, 0.5, 1.1, 4, 1).is_err());
    }

    #[test]
    fn test_prediction_length_zero() {
        let data = Array1::from_vec(vec![1.0; 10]);
        assert!(holt_winters(&data, 0.5, 0.5, 0.5, 4, 0).is_err());
    }
}
