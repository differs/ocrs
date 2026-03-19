use std::env;

use crate::error::AppError;

pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
pub const DEFAULT_MODEL: &str = "gpt-5.4";
pub const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 1_200;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiConfig {
    pub api_key: String,
    pub base_url: String,
    pub model: String,
    pub default_max_output_tokens: u32,
}

impl OpenAiConfig {
    pub fn from_env() -> Result<Self, AppError> {
        let api_key = env::var("OPENAI_API_KEY")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .ok_or(AppError::MissingApiKey)?;

        let base_url = env::var("OPENAI_BASE_URL")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned());

        let model = env::var("OPENAI_MODEL")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_MODEL.to_owned());

        let default_max_output_tokens = match env::var("OPENAI_MAX_OUTPUT_TOKENS") {
            Ok(value) => parse_positive_u32("OPENAI_MAX_OUTPUT_TOKENS", &value)?,
            Err(_) => DEFAULT_MAX_OUTPUT_TOKENS,
        };

        Ok(Self {
            api_key,
            base_url: base_url.trim_end_matches('/').to_owned(),
            model,
            default_max_output_tokens,
        })
    }

    pub fn resolve_model(&self, override_model: Option<String>) -> String {
        override_model
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| self.model.clone())
    }

    pub fn resolve_max_output_tokens(&self, override_value: Option<u32>) -> u32 {
        override_value.unwrap_or(self.default_max_output_tokens)
    }
}

fn parse_positive_u32(name: &str, value: &str) -> Result<u32, AppError> {
    let parsed = value
        .parse::<u32>()
        .map_err(|_| AppError::InvalidEnvironment {
            name: name.to_owned(),
            value: value.to_owned(),
        })?;

    if parsed == 0 {
        return Err(AppError::InvalidEnvironment {
            name: name.to_owned(),
            value: value.to_owned(),
        });
    }

    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_defaults_and_overrides() {
        let config = OpenAiConfig {
            api_key: "test-key".to_owned(),
            base_url: DEFAULT_BASE_URL.to_owned(),
            model: DEFAULT_MODEL.to_owned(),
            default_max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
        };

        assert_eq!(config.resolve_model(None), DEFAULT_MODEL);
        assert_eq!(
            config.resolve_model(Some("gpt-5.4-pro".to_owned())),
            "gpt-5.4-pro"
        );
        assert_eq!(config.resolve_max_output_tokens(Some(2048)), 2048);
        assert_eq!(
            config.resolve_max_output_tokens(None),
            DEFAULT_MAX_OUTPUT_TOKENS
        );
    }

    #[test]
    fn rejects_zero_tokens() {
        let error = parse_positive_u32("OPENAI_MAX_OUTPUT_TOKENS", "0").unwrap_err();
        assert!(matches!(error, AppError::InvalidEnvironment { .. }));
    }
}
