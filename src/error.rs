use rmcp::model::ErrorData;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AppError {
    #[error("OPENAI_API_KEY is not set")]
    MissingApiKey,
    #[error("invalid environment variable {name}: {value}")]
    InvalidEnvironment { name: String, value: String },
    #[error("at least one image source is required")]
    MissingImageSource,
    #[error("HOME is not set, so `~` cannot be expanded")]
    HomeDirectoryUnavailable,
    #[error("failed to read image file `{path}`: {source}")]
    ReadImage {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("file `{path}` is not a supported image")]
    UnsupportedImage { path: String },
    #[error("HTTP request failed: {0}")]
    Request(#[from] reqwest::Error),
    #[error("failed to parse JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("OpenAI API error: {0}")]
    Api(String),
    #[error("OpenAI response did not include text output")]
    MissingOutputText,
}

impl From<AppError> for ErrorData {
    fn from(value: AppError) -> Self {
        let message = value.to_string();

        match value {
            AppError::MissingImageSource
            | AppError::HomeDirectoryUnavailable
            | AppError::ReadImage { .. }
            | AppError::UnsupportedImage { .. } => ErrorData::invalid_params(message, None),
            AppError::MissingApiKey
            | AppError::InvalidEnvironment { .. }
            | AppError::Request(_)
            | AppError::Json(_)
            | AppError::Api(_)
            | AppError::MissingOutputText => ErrorData::internal_error(message, None),
        }
    }
}
