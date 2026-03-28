use thiserror::Error;

#[derive(Debug, Error)]
pub enum ForecastingError {
    #[error("Invalid parameter value for {parameter:?}: {reason:?}")]
    InvalidParameter {
        parameter: String, 
        reason: String,
    }
}