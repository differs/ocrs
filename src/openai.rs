use reqwest::StatusCode;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{config::OpenAiConfig, error::AppError, image::ImageSource};

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum ImageDetail {
    Low,
    High,
    Original,
    #[default]
    Auto,
}

impl ImageDetail {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
            Self::Original => "original",
            Self::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzeVisionRequest {
    pub model: String,
    pub prompt: String,
    pub detail: ImageDetail,
    pub max_output_tokens: u32,
    pub images: Vec<ImageSource>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalysisResult {
    pub model: String,
    pub image_count: usize,
    pub answer: String,
}

impl AnalysisResult {
    pub fn render(&self) -> String {
        format!(
            "model: {}\nimages: {}\n\n{}",
            self.model, self.image_count, self.answer
        )
    }
}

#[derive(Debug, Clone)]
pub struct OpenAiVisionClient {
    http: reqwest::Client,
}

impl Default for OpenAiVisionClient {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenAiVisionClient {
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .user_agent(format!("ocrs-mcp/{}", env!("CARGO_PKG_VERSION")))
            .build()
            .expect("reqwest client should build");

        Self { http }
    }

    pub async fn analyze(
        &self,
        config: &OpenAiConfig,
        request: AnalyzeVisionRequest,
    ) -> Result<AnalysisResult, AppError> {
        let body = build_responses_body(&request).await?;
        let response = self
            .http
            .post(format!("{}/responses", config.base_url))
            .bearer_auth(&config.api_key)
            .json(&body)
            .send()
            .await?;

        let status = response.status();
        let payload: Value = response.json().await?;

        if !status.is_success() {
            return Err(AppError::Api(format_api_error(status, &payload)));
        }

        let answer = extract_output_text(&payload).ok_or(AppError::MissingOutputText)?;

        Ok(AnalysisResult {
            model: request.model,
            image_count: request.images.len(),
            answer,
        })
    }

    pub async fn analyze_chat_completions(
        &self,
        config: &OpenAiConfig,
        request: AnalyzeVisionRequest,
    ) -> Result<AnalysisResult, AppError> {
        let body = build_chat_completions_body(&request).await?;
        let response = self
            .http
            .post(format!("{}/chat/completions", config.base_url))
            .bearer_auth(&config.api_key)
            .json(&body)
            .send()
            .await?;

        let status = response.status();
        let payload: Value = response.json().await?;

        if !status.is_success() {
            return Err(AppError::Api(format_api_error(status, &payload)));
        }

        let answer = extract_chat_output_text(&payload).ok_or(AppError::MissingOutputText)?;

        Ok(AnalysisResult {
            model: request.model,
            image_count: request.images.len(),
            answer,
        })
    }
}

pub async fn build_responses_body(request: &AnalyzeVisionRequest) -> Result<Value, AppError> {
    let mut content = Vec::with_capacity(request.images.len() + 1);
    content.push(json!({
        "type": "input_text",
        "text": request.prompt,
    }));

    for image in &request.images {
        content.push(image.to_input_content(request.detail.as_str()).await?);
    }

    Ok(json!({
        "model": request.model,
        "input": [{
            "role": "user",
            "content": content,
        }],
        "max_output_tokens": request.max_output_tokens,
    }))
}

pub async fn build_chat_completions_body(
    request: &AnalyzeVisionRequest,
) -> Result<Value, AppError> {
    let mut content = Vec::with_capacity(request.images.len() + 1);
    content.push(json!({
        "type": "text",
        "text": request.prompt,
    }));

    for image in &request.images {
        content.push(image.to_chat_content_part().await?);
    }

    Ok(json!({
        "model": request.model,
        "messages": [{
            "role": "user",
            "content": content,
        }],
        "max_tokens": request.max_output_tokens,
        "stream": false,
    }))
}

pub fn extract_output_text(payload: &Value) -> Option<String> {
    if let Some(text) = payload.get("output_text").and_then(Value::as_str) {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }

    let mut fragments = Vec::new();

    let outputs = payload.get("output")?.as_array()?;
    for item in outputs {
        let Some(contents) = item.get("content").and_then(Value::as_array) else {
            continue;
        };

        for content in contents {
            let Some(kind) = content.get("type").and_then(Value::as_str) else {
                continue;
            };

            if matches!(kind, "output_text" | "text")
                && let Some(text) = content.get("text").and_then(Value::as_str)
            {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    fragments.push(trimmed.to_owned());
                }
            }
        }
    }

    if fragments.is_empty() {
        None
    } else {
        Some(fragments.join("\n\n"))
    }
}

pub fn extract_chat_output_text(payload: &Value) -> Option<String> {
    let content = payload
        .get("choices")?
        .as_array()?
        .first()?
        .get("message")?
        .get("content")?;

    match content {
        Value::String(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        }
        Value::Array(parts) => {
            let mut fragments = Vec::new();

            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        fragments.push(trimmed.to_owned());
                    }
                }
            }

            if fragments.is_empty() {
                None
            } else {
                Some(fragments.join("\n\n"))
            }
        }
        _ => None,
    }
}

fn format_api_error(status: StatusCode, payload: &Value) -> String {
    if let Some(message) = payload
        .get("error")
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
    {
        return format!("HTTP {}: {}", status.as_u16(), message);
    }

    if let Some(message) = payload.get("message").and_then(Value::as_str) {
        return format!("HTTP {}: {}", status.as_u16(), message);
    }

    format!("HTTP {}: {}", status.as_u16(), payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn builds_expected_responses_payload_for_remote_images() {
        let request = AnalyzeVisionRequest {
            model: "gpt-5.4".to_owned(),
            prompt: "Extract visible text".to_owned(),
            detail: ImageDetail::Original,
            max_output_tokens: 2048,
            images: vec![ImageSource::Remote(
                "https://example.com/doc.png".to_owned(),
            )],
        };

        let body = build_responses_body(&request).await.unwrap();

        assert_eq!(body.get("model").and_then(Value::as_str), Some("gpt-5.4"));
        assert_eq!(
            body.get("max_output_tokens").and_then(Value::as_u64),
            Some(2048)
        );
        assert_eq!(
            body["input"][0]["content"][0]["text"].as_str(),
            Some("Extract visible text")
        );
        assert_eq!(
            body["input"][0]["content"][1]["image_url"].as_str(),
            Some("https://example.com/doc.png")
        );
        assert_eq!(
            body["input"][0]["content"][1]["detail"].as_str(),
            Some("original")
        );
    }

    #[tokio::test]
    async fn builds_expected_chat_completions_payload_for_remote_images() {
        let request = AnalyzeVisionRequest {
            model: "glm-ocr".to_owned(),
            prompt: "Extract visible text".to_owned(),
            detail: ImageDetail::Auto,
            max_output_tokens: 1024,
            images: vec![ImageSource::Remote(
                "https://example.com/doc.png".to_owned(),
            )],
        };

        let body = build_chat_completions_body(&request).await.unwrap();

        assert_eq!(body.get("model").and_then(Value::as_str), Some("glm-ocr"));
        assert_eq!(body.get("max_tokens").and_then(Value::as_u64), Some(1024));
        assert_eq!(
            body["messages"][0]["content"][1]["image_url"]["url"].as_str(),
            Some("https://example.com/doc.png")
        );
    }

    #[test]
    fn extracts_text_from_top_level_field() {
        let payload = json!({
            "output_text": "hello world"
        });

        assert_eq!(
            extract_output_text(&payload),
            Some("hello world".to_owned())
        );
    }

    #[test]
    fn extracts_text_from_nested_output_blocks() {
        let payload = json!({
            "output": [{
                "content": [
                    {"type": "output_text", "text": "line one"},
                    {"type": "output_text", "text": "line two"}
                ]
            }]
        });

        assert_eq!(
            extract_output_text(&payload),
            Some("line one\n\nline two".to_owned())
        );
    }

    #[test]
    fn extracts_text_from_chat_completions_string_content() {
        let payload = json!({
            "choices": [{
                "message": {
                    "content": "recognized text"
                }
            }]
        });

        assert_eq!(
            extract_chat_output_text(&payload),
            Some("recognized text".to_owned())
        );
    }
}
