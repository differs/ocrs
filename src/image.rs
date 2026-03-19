use std::{env, path::PathBuf};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use tokio::fs;

use crate::{error::AppError, server::AnalyzeImageRequest};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageSource {
    Local(String),
    Remote(String),
}

impl ImageSource {
    pub async fn to_input_content(&self, detail: &str) -> Result<Value, AppError> {
        match self {
            Self::Local(path) => {
                let expanded_path = expand_tilde(path)?;
                let display_path = expanded_path.display().to_string();

                let bytes =
                    fs::read(&expanded_path)
                        .await
                        .map_err(|source| AppError::ReadImage {
                            path: display_path.clone(),
                            source,
                        })?;

                let kind = infer::get(&bytes).ok_or_else(|| AppError::UnsupportedImage {
                    path: display_path.clone(),
                })?;

                if !kind.mime_type().starts_with("image/") {
                    return Err(AppError::UnsupportedImage { path: display_path });
                }

                let data_url = format!(
                    "data:{};base64,{}",
                    kind.mime_type(),
                    STANDARD.encode(bytes)
                );

                Ok(json!({
                    "type": "input_image",
                    "image_url": data_url,
                    "detail": detail,
                }))
            }
            Self::Remote(url) => Ok(json!({
                "type": "input_image",
                "image_url": url,
                "detail": detail,
            })),
        }
    }
}

pub fn collect_sources(request: &AnalyzeImageRequest) -> Result<Vec<ImageSource>, AppError> {
    let mut sources = Vec::new();

    if let Some(path) = request
        .image_path
        .as_ref()
        .filter(|value| !value.trim().is_empty())
    {
        sources.push(ImageSource::Local(path.clone()));
    }

    if let Some(url) = request
        .image_url
        .as_ref()
        .filter(|value| !value.trim().is_empty())
    {
        sources.push(ImageSource::Remote(url.clone()));
    }

    if let Some(paths) = &request.image_paths {
        sources.extend(
            paths
                .iter()
                .filter(|value| !value.trim().is_empty())
                .cloned()
                .map(ImageSource::Local),
        );
    }

    if let Some(urls) = &request.image_urls {
        sources.extend(
            urls.iter()
                .filter(|value| !value.trim().is_empty())
                .cloned()
                .map(ImageSource::Remote),
        );
    }

    if sources.is_empty() {
        return Err(AppError::MissingImageSource);
    }

    Ok(sources)
}

fn expand_tilde(path: &str) -> Result<PathBuf, AppError> {
    if path == "~" || path.starts_with("~/") {
        let home = env::var("HOME").map_err(|_| AppError::HomeDirectoryUnavailable)?;
        let suffix = path.strip_prefix("~/").unwrap_or_default();
        return Ok(PathBuf::from(home).join(suffix));
    }

    Ok(PathBuf::from(path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn one_pixel_png() -> Vec<u8> {
        vec![
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04, 0x00, 0x00,
            0x00, 0xb5, 0x1c, 0x0c, 0x02, 0x00, 0x00, 0x00, 0x0b, 0x49, 0x44, 0x41, 0x54, 0x78,
            0xda, 0x63, 0xfc, 0xff, 0x1f, 0x00, 0x03, 0x03, 0x02, 0x00, 0xef, 0xef, 0x4f, 0x95,
            0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
        ]
    }

    #[test]
    fn collects_all_supported_source_fields() {
        let request = AnalyzeImageRequest {
            image_path: Some("a.png".to_owned()),
            image_url: Some("https://example.com/a.png".to_owned()),
            image_paths: Some(vec!["b.png".to_owned()]),
            image_urls: Some(vec!["https://example.com/b.png".to_owned()]),
            prompt: None,
            detail: None,
            model: None,
            max_output_tokens: None,
        };

        let sources = collect_sources(&request).unwrap();

        assert_eq!(
            sources,
            vec![
                ImageSource::Local("a.png".to_owned()),
                ImageSource::Remote("https://example.com/a.png".to_owned()),
                ImageSource::Local("b.png".to_owned()),
                ImageSource::Remote("https://example.com/b.png".to_owned()),
            ]
        );
    }

    #[tokio::test]
    async fn local_image_is_converted_to_data_url() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("sample.png");
        fs::write(&path, one_pixel_png()).await.unwrap();

        let content = ImageSource::Local(path.display().to_string())
            .to_input_content("high")
            .await
            .unwrap();

        let image_url = content.get("image_url").and_then(Value::as_str).unwrap();

        assert!(image_url.starts_with("data:image/png;base64,"));
        assert_eq!(content.get("detail").and_then(Value::as_str), Some("high"));
    }
}
