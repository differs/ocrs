use rmcp::{
    ServerHandler,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{ErrorData, ServerCapabilities, ServerInfo},
    tool, tool_handler, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::{
    config::OpenAiConfig,
    image::collect_sources,
    openai::{AnalyzeVisionRequest, ImageDetail, OpenAiVisionClient},
};

#[derive(Debug, Deserialize, JsonSchema)]
pub struct AnalyzeImageRequest {
    #[schemars(
        description = "Single local image path, for example ./invoice.png or ~/Desktop/screen.png"
    )]
    pub image_path: Option<String>,
    #[schemars(description = "Single remote image URL")]
    pub image_url: Option<String>,
    #[schemars(description = "Multiple local image paths")]
    pub image_paths: Option<Vec<String>>,
    #[schemars(description = "Multiple remote image URLs")]
    pub image_urls: Option<Vec<String>>,
    #[schemars(
        description = "Optional prompt. Defaults to OCR plus layout-aware image understanding."
    )]
    pub prompt: Option<String>,
    #[schemars(description = "Image detail level: low, high, original, or auto")]
    pub detail: Option<ImageDetail>,
    #[schemars(description = "Optional model override. Defaults to OPENAI_MODEL or gpt-5.4.")]
    pub model: Option<String>,
    #[schemars(description = "Optional max output tokens override")]
    pub max_output_tokens: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct OcrServer {
    tool_router: ToolRouter<Self>,
    client: OpenAiVisionClient,
}

impl OcrServer {
    pub fn new() -> Self {
        Self {
            tool_router: Self::tool_router(),
            client: OpenAiVisionClient::new(),
        }
    }
}

impl Default for OcrServer {
    fn default() -> Self {
        Self::new()
    }
}

#[tool_router]
impl OcrServer {
    #[tool(
        name = "analyze_image",
        description = "Run OCR or general image understanding on one or more images with OpenAI Responses API."
    )]
    pub async fn analyze_image(
        &self,
        Parameters(request): Parameters<AnalyzeImageRequest>,
    ) -> Result<String, ErrorData> {
        let config = OpenAiConfig::from_env()?;
        let sources = collect_sources(&request)?;

        let prompt = request.prompt.unwrap_or_else(default_prompt);
        let analysis = self
            .client
            .analyze(
                &config,
                AnalyzeVisionRequest {
                    model: config.resolve_model(request.model),
                    prompt,
                    detail: request.detail.unwrap_or_default(),
                    max_output_tokens: config.resolve_max_output_tokens(request.max_output_tokens),
                    images: sources,
                },
            )
            .await?;

        Ok(analysis.render())
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for OcrServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "Use `analyze_image` for OCR, screenshot reading, UI inspection, or general image understanding. Configure OPENAI_API_KEY before calling the tool.",
        )
    }
}

fn default_prompt() -> String {
    "Extract all visible text exactly as written, then summarize the image and note any important layout, table, chart, or UI details.".to_owned()
}
