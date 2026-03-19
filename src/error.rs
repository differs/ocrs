use rmcp::model::ErrorData;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AppError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("OPENAI_API_KEY is not set")]
    MissingApiKey,
    #[error("invalid environment variable {name}: {value}")]
    InvalidEnvironment { name: String, value: String },
    #[error("invalid benchmark configuration: {0}")]
    InvalidBenchmarkConfig(String),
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
    #[error("command `{command}` failed: {stderr}")]
    CommandFailed { command: String, stderr: String },
    #[error("invalid command output: {0}")]
    InvalidCommandOutput(String),
}

impl From<AppError> for ErrorData {
    fn from(value: AppError) -> Self {
        let message = value.to_string();

        match value {
            AppError::Io(_)
            | AppError::InvalidBenchmarkConfig(_)
            | AppError::MissingImageSource
            | AppError::HomeDirectoryUnavailable
            | AppError::ReadImage { .. }
            | AppError::UnsupportedImage { .. }
            | AppError::InvalidCommandOutput(_) => ErrorData::invalid_params(message, None),
            AppError::MissingApiKey
            | AppError::InvalidEnvironment { .. }
            | AppError::Request(_)
            | AppError::Json(_)
            | AppError::Api(_)
            | AppError::MissingOutputText
            | AppError::CommandFailed { .. } => ErrorData::internal_error(message, None),
        }
    }
}
