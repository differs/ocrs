mod metrics;

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use clap::{Args, Subcommand};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use tokio::{
    fs,
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStderr, ChildStdin, ChildStdout, Command},
    task::JoinHandle,
};

use crate::{
    config::{DEFAULT_MAX_OUTPUT_TOKENS, OpenAiConfig},
    error::AppError,
    image::{ImageSource, expand_user_path},
    openai::{AnalyzeVisionRequest, ImageDetail, OpenAiVisionClient},
};

use self::metrics::{TextMetrics, evaluate_text};

const DEFAULT_BENCHMARK_OUTPUT_DIR: &str = "benchmark-runs";

#[derive(Debug, Subcommand)]
pub enum BenchmarkCommand {
    Run(RunArgs),
    Report(ReportArgs),
}

#[derive(Debug, Clone, Args)]
pub struct RunArgs {
    #[arg(long)]
    pub models: PathBuf,
    #[arg(long)]
    pub dataset: PathBuf,
    #[arg(long, default_value = DEFAULT_BENCHMARK_OUTPUT_DIR)]
    pub out_dir: PathBuf,
}

#[derive(Debug, Clone, Args)]
pub struct ReportArgs {
    #[arg(long)]
    pub input: PathBuf,
    #[arg(long)]
    pub output: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct ModelManifest {
    name: Option<String>,
    models: Vec<ModelConfig>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "backend", rename_all = "kebab-case")]
enum ModelConfig {
    #[serde(rename = "openai-compatible")]
    OpenAiCompatible(OpenAiCompatibleModel),
    Command(CommandModel),
}

#[derive(Debug, Deserialize)]
struct OpenAiCompatibleModel {
    id: String,
    base_url: String,
    model: String,
    api_key: Option<String>,
    api_key_env: Option<String>,
    detail: Option<ImageDetail>,
    max_output_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct CommandModel {
    id: String,
    command: String,
    #[serde(default)]
    args: Vec<String>,
    working_dir: Option<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    execution_mode: CommandExecutionMode,
    detail: Option<ImageDetail>,
    max_output_tokens: Option<u32>,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum CommandExecutionMode {
    #[default]
    OneShot,
    Worker,
}

#[derive(Debug, Deserialize)]
struct DatasetManifest {
    name: Option<String>,
    default_prompt: Option<String>,
    cases: Vec<DatasetCase>,
}

#[derive(Debug, Deserialize)]
struct DatasetCase {
    id: String,
    images: Vec<String>,
    prompt: Option<String>,
    reference_text: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BenchmarkRun {
    run_id: String,
    created_at_unix_seconds: u64,
    models_name: Option<String>,
    dataset_name: Option<String>,
    models_manifest: String,
    dataset_manifest: String,
    aggregates: Vec<ModelAggregate>,
    cases: Vec<CaseRunResult>,
}

#[derive(Debug, Serialize, Deserialize)]
struct CaseRunResult {
    case_id: String,
    prompt: String,
    images: Vec<String>,
    reference_text: Option<String>,
    tags: Vec<String>,
    results: Vec<ModelCaseResult>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ModelCaseResult {
    model_id: String,
    backend: String,
    elapsed_ms: u64,
    output_text: Option<String>,
    error: Option<String>,
    metrics: Option<TextMetrics>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ModelAggregate {
    model_id: String,
    backend: String,
    total_cases: usize,
    success_count: usize,
    failure_count: usize,
    reference_count: usize,
    avg_latency_ms: Option<f64>,
    avg_normalized_similarity: Option<f64>,
    avg_character_error_rate: Option<f64>,
    exact_match_rate: Option<f64>,
}

#[derive(Debug, Serialize)]
struct CommandInput {
    prompt: String,
    images: Vec<String>,
    detail: String,
    max_output_tokens: u32,
}

struct CommandWorker {
    printable_command: String,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    stderr_tail: Arc<Mutex<String>>,
    stderr_task: Option<JoinHandle<()>>,
}

pub async fn handle(command: BenchmarkCommand) -> Result<(), AppError> {
    match command {
        BenchmarkCommand::Run(args) => run_benchmark(args).await,
        BenchmarkCommand::Report(args) => render_report(args).await,
    }
}

async fn run_benchmark(args: RunArgs) -> Result<(), AppError> {
    let models: ModelManifest = read_json_file(&args.models).await?;
    let dataset: DatasetManifest = read_json_file(&args.dataset).await?;

    validate_models(&models)?;
    validate_dataset(&dataset)?;

    let run = execute_benchmark(&models, &dataset, &args.models, &args.dataset).await?;
    let markdown = render_markdown_report(&run);

    fs::create_dir_all(&args.out_dir).await?;

    let json_path = args.out_dir.join(format!("{}.json", run.run_id));
    let markdown_path = args.out_dir.join(format!("{}.md", run.run_id));

    fs::write(&json_path, serde_json::to_string_pretty(&run)?).await?;
    fs::write(&markdown_path, markdown).await?;

    print_run_summary(&run, &json_path, &markdown_path);

    Ok(())
}

async fn render_report(args: ReportArgs) -> Result<(), AppError> {
    let run: BenchmarkRun = read_json_file(&args.input).await?;
    let markdown = render_markdown_report(&run);

    if let Some(output) = args.output {
        fs::write(&output, markdown).await?;
        println!("wrote report to {}", output.display());
    } else {
        println!("{markdown}");
    }

    Ok(())
}

async fn execute_benchmark(
    models: &ModelManifest,
    dataset: &DatasetManifest,
    models_manifest: &Path,
    dataset_manifest: &Path,
) -> Result<BenchmarkRun, AppError> {
    let client = OpenAiVisionClient::new();
    let mut command_workers = spawn_command_workers(models).await?;
    let created_at_unix_seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default();
    let run_id = format!(
        "{}-{}",
        slugify(dataset.name.as_deref().unwrap_or("benchmark")),
        created_at_unix_seconds
    );

    let mut cases = Vec::with_capacity(dataset.cases.len());

    for case in &dataset.cases {
        let prompt = case
            .prompt
            .clone()
            .or_else(|| dataset.default_prompt.clone())
            .unwrap_or_else(default_benchmark_prompt);
        let images = parse_case_images(&case.images)?;
        let mut results = Vec::with_capacity(models.models.len());

        for (model_index, model) in models.models.iter().enumerate() {
            let started = Instant::now();
            let outcome = run_single_model(
                &client,
                model,
                command_workers
                    .get_mut(model_index)
                    .and_then(Option::as_mut),
                &prompt,
                &images,
            )
            .await;
            let elapsed_ms = started.elapsed().as_millis() as u64;

            match outcome {
                Ok(text) => {
                    let metrics = case
                        .reference_text
                        .as_deref()
                        .map(|reference| evaluate_text(reference, &text));

                    results.push(ModelCaseResult {
                        model_id: model.id().to_owned(),
                        backend: model.backend().to_owned(),
                        elapsed_ms,
                        output_text: Some(text),
                        error: None,
                        metrics,
                    });
                }
                Err(error) => {
                    results.push(ModelCaseResult {
                        model_id: model.id().to_owned(),
                        backend: model.backend().to_owned(),
                        elapsed_ms,
                        output_text: None,
                        error: Some(error.to_string()),
                        metrics: None,
                    });
                }
            }
        }

        cases.push(CaseRunResult {
            case_id: case.id.clone(),
            prompt,
            images: case.images.clone(),
            reference_text: case.reference_text.clone(),
            tags: case.tags.clone(),
            results,
        });
    }

    let aggregates = aggregate_results(models, &cases);

    Ok(BenchmarkRun {
        run_id,
        created_at_unix_seconds,
        models_name: models.name.clone(),
        dataset_name: dataset.name.clone(),
        models_manifest: models_manifest.display().to_string(),
        dataset_manifest: dataset_manifest.display().to_string(),
        aggregates,
        cases,
    })
}

async fn run_single_model(
    client: &OpenAiVisionClient,
    model: &ModelConfig,
    command_worker: Option<&mut CommandWorker>,
    prompt: &str,
    images: &[ImageSource],
) -> Result<String, AppError> {
    match model {
        ModelConfig::OpenAiCompatible(config) => {
            let request = AnalyzeVisionRequest {
                model: config.model.clone(),
                prompt: prompt.to_owned(),
                detail: config.detail.clone().unwrap_or_default(),
                max_output_tokens: config
                    .max_output_tokens
                    .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS),
                images: images.to_vec(),
            };

            let response = client
                .analyze_chat_completions(&config.to_runtime_config()?, request)
                .await?;

            Ok(response.answer)
        }
        ModelConfig::Command(config) => {
            run_command_model(config, command_worker, prompt, images).await
        }
    }
}

async fn run_command_model(
    config: &CommandModel,
    command_worker: Option<&mut CommandWorker>,
    prompt: &str,
    images: &[ImageSource],
) -> Result<String, AppError> {
    let input = CommandInput {
        prompt: prompt.to_owned(),
        images: images
            .iter()
            .map(ImageSource::to_command_input)
            .collect::<Result<Vec<_>, _>>()?,
        detail: config
            .detail
            .clone()
            .unwrap_or_default()
            .as_str()
            .to_owned(),
        max_output_tokens: config
            .max_output_tokens
            .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS),
    };

    match (config.execution_mode, command_worker) {
        (CommandExecutionMode::Worker, Some(worker)) => worker.run(&input).await,
        (CommandExecutionMode::Worker, None) => Err(AppError::InvalidBenchmarkConfig(format!(
            "worker runtime was not initialized for model `{}`",
            config.id
        ))),
        (CommandExecutionMode::OneShot, _) => run_command_model_oneshot(config, &input).await,
    }
}

async fn run_command_model_oneshot(
    config: &CommandModel,
    input: &CommandInput,
) -> Result<String, AppError> {
    let printable_command = printable_command(config);
    let mut command = prepare_command(config)?;

    command.stdin(Stdio::piped());
    command.stdout(Stdio::piped());
    command.stderr(Stdio::piped());

    let mut child = command.spawn()?;
    let Some(mut stdin) = child.stdin.take() else {
        return Err(AppError::InvalidCommandOutput(
            "failed to open command stdin".to_owned(),
        ));
    };

    stdin
        .write_all(serde_json::to_string(input)?.as_bytes())
        .await?;
    stdin.shutdown().await?;
    drop(stdin);

    let output = child.wait_with_output().await?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(AppError::CommandFailed {
            command: printable_command,
            stderr: if stderr.is_empty() {
                "process exited with non-zero status and empty stderr".to_owned()
            } else {
                stderr
            },
        });
    }

    parse_command_stdout(&output.stdout, &printable_command)
}

async fn spawn_command_workers(
    models: &ModelManifest,
) -> Result<Vec<Option<CommandWorker>>, AppError> {
    let mut workers = Vec::with_capacity(models.models.len());

    for model in &models.models {
        match model {
            ModelConfig::Command(config)
                if config.execution_mode == CommandExecutionMode::Worker =>
            {
                workers.push(Some(CommandWorker::spawn(config)?));
            }
            _ => workers.push(None),
        }
    }

    Ok(workers)
}

fn prepare_command(config: &CommandModel) -> Result<Command, AppError> {
    let mut command = Command::new(&config.command);
    command.args(&config.args);
    command.envs(config.env.iter());

    if let Some(working_dir) = &config.working_dir {
        command.current_dir(expand_user_path(working_dir)?);
    }

    Ok(command)
}

fn printable_command(config: &CommandModel) -> String {
    if config.args.is_empty() {
        config.command.clone()
    } else {
        format!("{} {}", config.command, config.args.join(" "))
    }
}

fn parse_command_stdout(stdout: &[u8], printable_command: &str) -> Result<String, AppError> {
    let raw = String::from_utf8_lossy(stdout).trim().to_owned();
    if raw.is_empty() {
        return Err(AppError::InvalidCommandOutput(
            "command returned empty stdout".to_owned(),
        ));
    }

    if let Ok(value) = serde_json::from_str::<Value>(&raw) {
        if let Some(error) = value.get("error").and_then(Value::as_str) {
            return Err(AppError::CommandFailed {
                command: printable_command.to_owned(),
                stderr: error.trim().to_owned(),
            });
        }

        for key in ["text", "output_text", "answer"] {
            if let Some(text) = value.get(key).and_then(Value::as_str) {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    return Ok(trimmed.to_owned());
                }
            }
        }

        return Err(AppError::InvalidCommandOutput(
            "JSON stdout must contain `text`, `output_text`, or `answer`".to_owned(),
        ));
    }

    Ok(raw)
}

fn aggregate_results(models: &ModelManifest, cases: &[CaseRunResult]) -> Vec<ModelAggregate> {
    models
        .models
        .iter()
        .map(|model| {
            let mut success_count = 0usize;
            let mut failure_count = 0usize;
            let mut latency_sum = 0f64;
            let mut reference_count = 0usize;
            let mut similarity_sum = 0f64;
            let mut cer_sum = 0f64;
            let mut exact_sum = 0usize;

            for case in cases {
                if let Some(result) = case
                    .results
                    .iter()
                    .find(|result| result.model_id == model.id())
                {
                    if result.error.is_some() {
                        failure_count += 1;
                        continue;
                    }

                    success_count += 1;
                    latency_sum += result.elapsed_ms as f64;

                    if let Some(metrics) = &result.metrics {
                        reference_count += 1;
                        similarity_sum += metrics.normalized_similarity;
                        cer_sum += metrics.character_error_rate;
                        if metrics.exact_match {
                            exact_sum += 1;
                        }
                    }
                }
            }

            ModelAggregate {
                model_id: model.id().to_owned(),
                backend: model.backend().to_owned(),
                total_cases: cases.len(),
                success_count,
                failure_count,
                reference_count,
                avg_latency_ms: average_or_none(latency_sum, success_count),
                avg_normalized_similarity: average_or_none(similarity_sum, reference_count),
                avg_character_error_rate: average_or_none(cer_sum, reference_count),
                exact_match_rate: average_or_none(exact_sum as f64, reference_count),
            }
        })
        .collect()
}

fn average_or_none(sum: f64, count: usize) -> Option<f64> {
    if count == 0 {
        None
    } else {
        Some(sum / count as f64)
    }
}

fn parse_case_images(images: &[String]) -> Result<Vec<ImageSource>, AppError> {
    if images.is_empty() {
        return Err(AppError::MissingImageSource);
    }

    Ok(images
        .iter()
        .map(|image| {
            if image.starts_with("http://") || image.starts_with("https://") {
                ImageSource::Remote(image.clone())
            } else {
                ImageSource::Local(image.clone())
            }
        })
        .collect())
}

async fn read_json_file<T: DeserializeOwned>(path: &Path) -> Result<T, AppError> {
    let content = fs::read_to_string(path).await?;
    Ok(serde_json::from_str(&content)?)
}

fn validate_models(manifest: &ModelManifest) -> Result<(), AppError> {
    if manifest.models.is_empty() {
        return Err(AppError::InvalidBenchmarkConfig(
            "models manifest must contain at least one model".to_owned(),
        ));
    }

    let mut ids = BTreeSet::new();
    for model in &manifest.models {
        if !ids.insert(model.id().to_owned()) {
            return Err(AppError::InvalidBenchmarkConfig(format!(
                "duplicate model id `{}`",
                model.id()
            )));
        }
    }

    Ok(())
}

fn validate_dataset(manifest: &DatasetManifest) -> Result<(), AppError> {
    if manifest.cases.is_empty() {
        return Err(AppError::InvalidBenchmarkConfig(
            "dataset manifest must contain at least one case".to_owned(),
        ));
    }

    let mut ids = BTreeSet::new();
    for case in &manifest.cases {
        if case.images.is_empty() {
            return Err(AppError::InvalidBenchmarkConfig(format!(
                "dataset case `{}` must contain at least one image",
                case.id
            )));
        }

        if !ids.insert(case.id.clone()) {
            return Err(AppError::InvalidBenchmarkConfig(format!(
                "duplicate dataset case id `{}`",
                case.id
            )));
        }
    }

    Ok(())
}

fn render_markdown_report(run: &BenchmarkRun) -> String {
    let mut out = String::new();
    out.push_str("# OCR Benchmark Report\n\n");
    out.push_str(&format!("- run id: `{}`\n", run.run_id));
    out.push_str(&format!(
        "- dataset: `{}`\n",
        run.dataset_name.as_deref().unwrap_or("unnamed")
    ));
    out.push_str(&format!(
        "- models: `{}`\n",
        run.models_name.as_deref().unwrap_or("unnamed")
    ));
    out.push_str(&format!(
        "- generated at: `{}`\n\n",
        run.created_at_unix_seconds
    ));

    out.push_str("## Overall\n\n");
    out.push_str(
        "| model | backend | success | avg latency ms | avg similarity | avg CER | exact match |\n",
    );
    out.push_str("| --- | --- | ---: | ---: | ---: | ---: | ---: |\n");

    for aggregate in &run.aggregates {
        out.push_str(&format!(
            "| {} | {} | {}/{} | {} | {} | {} | {} |\n",
            aggregate.model_id,
            aggregate.backend,
            aggregate.success_count,
            aggregate.total_cases,
            format_optional_float(aggregate.avg_latency_ms, 1),
            format_optional_float(aggregate.avg_normalized_similarity, 4),
            format_optional_float(aggregate.avg_character_error_rate, 4),
            format_optional_percent(aggregate.exact_match_rate),
        ));
    }

    out.push_str("\n## Cases\n\n");

    for case in &run.cases {
        out.push_str(&format!("### {}\n\n", case.case_id));
        if !case.tags.is_empty() {
            out.push_str(&format!("- tags: `{}`\n", case.tags.join("`, `")));
        }
        out.push_str(&format!("- images: `{}`\n", case.images.join("`, `")));
        out.push('\n');
        out.push_str("| model | status | latency ms | similarity | CER | exact |\n");
        out.push_str("| --- | --- | ---: | ---: | ---: | ---: |\n");

        for result in &case.results {
            let status = if let Some(error) = &result.error {
                format!("error: {}", error)
            } else {
                "ok".to_owned()
            };

            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} |\n",
                result.model_id,
                status.replace('|', "/"),
                result.elapsed_ms,
                format_optional_float(
                    result
                        .metrics
                        .as_ref()
                        .map(|metrics| metrics.normalized_similarity),
                    4
                ),
                format_optional_float(
                    result
                        .metrics
                        .as_ref()
                        .map(|metrics| metrics.character_error_rate),
                    4
                ),
                result
                    .metrics
                    .as_ref()
                    .map(|metrics| if metrics.exact_match { "yes" } else { "no" })
                    .unwrap_or("-"),
            ));
        }

        out.push('\n');

        let has_outputs = case.results.iter().any(|result| {
            result
                .output_text
                .as_deref()
                .is_some_and(|text| !text.is_empty())
        });
        if has_outputs {
            out.push_str("#### Outputs\n\n");

            for result in &case.results {
                if let Some(output_text) = &result.output_text {
                    out.push_str(&format!("##### {}\n\n", result.model_id));
                    out.push_str(&render_fenced_block(output_text));
                    out.push('\n');
                }
            }
        }
    }

    out
}

fn print_run_summary(run: &BenchmarkRun, json_path: &Path, markdown_path: &Path) {
    println!("benchmark completed");
    println!("run id: {}", run.run_id);
    println!("json: {}", json_path.display());
    println!("markdown: {}", markdown_path.display());
    println!();

    for aggregate in &run.aggregates {
        println!(
            "{} [{}] success {}/{} avg_similarity={} avg_latency_ms={}",
            aggregate.model_id,
            aggregate.backend,
            aggregate.success_count,
            aggregate.total_cases,
            format_optional_float(aggregate.avg_normalized_similarity, 4),
            format_optional_float(aggregate.avg_latency_ms, 1),
        );
    }
}

fn format_optional_float(value: Option<f64>, precision: usize) -> String {
    match value {
        Some(value) => format!("{value:.precision$}"),
        None => "-".to_owned(),
    }
}

fn format_optional_percent(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{:.1}%", value * 100.0),
        None => "-".to_owned(),
    }
}

fn render_fenced_block(content: &str) -> String {
    let fence = if content.contains("```") {
        "~~~~"
    } else {
        "```"
    };
    format!("{fence}\n{}\n{fence}\n", content.trim())
}

fn slugify(value: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = false;

    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash {
            slug.push('-');
            last_dash = true;
        }
    }

    slug.trim_matches('-').to_owned().chars().take(48).collect()
}

fn default_benchmark_prompt() -> String {
    "Extract all visible text exactly as written. Preserve reading order and keep tables or formulas structurally understandable.".to_owned()
}

impl ModelConfig {
    fn id(&self) -> &str {
        match self {
            Self::OpenAiCompatible(config) => &config.id,
            Self::Command(config) => &config.id,
        }
    }

    fn backend(&self) -> &'static str {
        match self {
            Self::OpenAiCompatible(_) => "openai-compatible",
            Self::Command(config) => config.execution_mode.backend_label(),
        }
    }
}

impl CommandExecutionMode {
    fn backend_label(self) -> &'static str {
        match self {
            Self::OneShot => "command",
            Self::Worker => "command-worker",
        }
    }
}

impl CommandWorker {
    fn spawn(config: &CommandModel) -> Result<Self, AppError> {
        let printable_command = printable_command(config);
        let mut command = prepare_command(config)?;
        command.stdin(Stdio::piped());
        command.stdout(Stdio::piped());
        command.stderr(Stdio::piped());
        command.kill_on_drop(true);

        let mut child = command.spawn()?;
        let Some(stdin) = child.stdin.take() else {
            return Err(AppError::InvalidCommandOutput(
                "failed to open worker stdin".to_owned(),
            ));
        };
        let Some(stdout) = child.stdout.take() else {
            return Err(AppError::InvalidCommandOutput(
                "failed to open worker stdout".to_owned(),
            ));
        };
        let Some(stderr) = child.stderr.take() else {
            return Err(AppError::InvalidCommandOutput(
                "failed to open worker stderr".to_owned(),
            ));
        };
        let stderr_tail = Arc::new(Mutex::new(String::new()));
        let stderr_task = Some(spawn_stderr_drain(stderr, Arc::clone(&stderr_tail)));

        Ok(Self {
            printable_command,
            child,
            stdin,
            stdout: BufReader::new(stdout),
            stderr_tail,
            stderr_task,
        })
    }

    async fn run(&mut self, input: &CommandInput) -> Result<String, AppError> {
        self.stdin
            .write_all(serde_json::to_string(input)?.as_bytes())
            .await?;
        self.stdin.write_all(b"\n").await?;
        self.stdin.flush().await?;

        let mut response = String::new();
        let bytes_read = self.stdout.read_line(&mut response).await?;
        if bytes_read == 0 {
            return Err(self.worker_exit_error().await);
        }

        parse_command_stdout(response.as_bytes(), &self.printable_command)
    }

    async fn worker_exit_error(&mut self) -> AppError {
        let status = self.child.wait().await.ok();
        if let Some(stderr_task) = self.stderr_task.take() {
            let _ = stderr_task.await;
        }
        let stderr = self.current_stderr_tail();

        let reason = if stderr.is_empty() {
            match status {
                Some(status) => format!("worker exited before returning a response ({status})"),
                None => "worker exited before returning a response".to_owned(),
            }
        } else {
            stderr
        };

        AppError::CommandFailed {
            command: self.printable_command.clone(),
            stderr: reason,
        }
    }

    fn current_stderr_tail(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|tail| tail.trim().to_owned())
            .unwrap_or_default()
    }
}

impl Drop for CommandWorker {
    fn drop(&mut self) {
        if let Some(stderr_task) = self.stderr_task.take() {
            stderr_task.abort();
        }
    }
}

fn spawn_stderr_drain(stderr: ChildStderr, tail: Arc<Mutex<String>>) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut stderr = BufReader::new(stderr);
        let mut buffer = String::new();

        loop {
            buffer.clear();
            match stderr.read_line(&mut buffer).await {
                Ok(0) => break,
                Ok(_) => append_stderr_tail(&tail, &buffer),
                Err(_) => break,
            }
        }
    })
}

fn append_stderr_tail(tail: &Arc<Mutex<String>>, line: &str) {
    const STDERR_TAIL_LIMIT: usize = 16 * 1024;

    if let Ok(mut current) = tail.lock() {
        current.push_str(line);
        if current.len() > STDERR_TAIL_LIMIT {
            let keep_from = current.len() - STDERR_TAIL_LIMIT;
            let trimmed = current
                .char_indices()
                .find(|(index, _)| *index >= keep_from)
                .map(|(index, _)| index)
                .unwrap_or(0);
            current.replace_range(..trimmed, "");
        }
    }
}

impl OpenAiCompatibleModel {
    fn to_runtime_config(&self) -> Result<OpenAiConfig, AppError> {
        let api_key = if let Some(env_name) = &self.api_key_env {
            std::env::var(env_name).map_err(|_| {
                AppError::InvalidBenchmarkConfig(format!(
                    "environment variable `{env_name}` is not set for model `{}`",
                    self.id
                ))
            })?
        } else {
            self.api_key.clone().unwrap_or_else(|| "EMPTY".to_owned())
        };

        Ok(OpenAiConfig {
            api_key,
            base_url: self.base_url.trim_end_matches('/').to_owned(),
            model: self.model.clone(),
            default_max_output_tokens: self.max_output_tokens.unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_both_model_backends() {
        let manifest = r#"{
          "models": [
            {
              "id": "glm-ocr",
              "backend": "openai-compatible",
              "base_url": "http://127.0.0.1:8000/v1",
              "model": "zai-org/GLM-OCR"
            },
            {
              "id": "lighton-wrapper",
              "backend": "command",
              "command": "python3",
              "args": ["wrapper.py"]
            },
            {
              "id": "persistent-wrapper",
              "backend": "command",
              "command": "python3",
              "args": ["wrapper.py", "--worker"],
              "execution_mode": "worker"
            }
          ]
        }"#;

        let parsed: ModelManifest = serde_json::from_str(manifest).unwrap();
        assert_eq!(parsed.models.len(), 3);
        assert_eq!(parsed.models[0].backend(), "openai-compatible");
        assert_eq!(parsed.models[1].backend(), "command");
        assert_eq!(parsed.models[2].backend(), "command-worker");
    }

    #[test]
    fn parses_command_stdout_as_plain_text_or_json() {
        assert_eq!(
            parse_command_stdout(b" hello \n", "wrapper").unwrap(),
            "hello".to_owned()
        );
        assert_eq!(
            parse_command_stdout(br#"{"text":"world"}"#, "wrapper").unwrap(),
            "world".to_owned()
        );
    }

    #[test]
    fn surfaces_command_json_errors() {
        let error = parse_command_stdout(br#"{"error":"model crashed"}"#, "wrapper").unwrap_err();
        assert!(matches!(
            error,
            AppError::CommandFailed { command, stderr }
                if command == "wrapper" && stderr == "model crashed"
        ));
    }

    #[test]
    fn renders_markdown_report() {
        let run = BenchmarkRun {
            run_id: "demo-1".to_owned(),
            created_at_unix_seconds: 1,
            models_name: Some("demo models".to_owned()),
            dataset_name: Some("demo dataset".to_owned()),
            models_manifest: "models.json".to_owned(),
            dataset_manifest: "dataset.json".to_owned(),
            aggregates: vec![ModelAggregate {
                model_id: "glm-ocr".to_owned(),
                backend: "openai-compatible".to_owned(),
                total_cases: 1,
                success_count: 1,
                failure_count: 0,
                reference_count: 1,
                avg_latency_ms: Some(120.0),
                avg_normalized_similarity: Some(0.95),
                avg_character_error_rate: Some(0.05),
                exact_match_rate: Some(1.0),
            }],
            cases: vec![CaseRunResult {
                case_id: "case-1".to_owned(),
                prompt: "extract".to_owned(),
                images: vec!["a.png".to_owned()],
                reference_text: Some("hello".to_owned()),
                tags: vec!["invoice".to_owned()],
                results: vec![ModelCaseResult {
                    model_id: "glm-ocr".to_owned(),
                    backend: "openai-compatible".to_owned(),
                    elapsed_ms: 120,
                    output_text: Some("hello".to_owned()),
                    error: None,
                    metrics: Some(TextMetrics {
                        normalized_similarity: 1.0,
                        character_error_rate: 0.0,
                        exact_match: true,
                        reference_chars: 5,
                        prediction_chars: 5,
                        edit_distance: 0,
                    }),
                }],
            }],
        };

        let markdown = render_markdown_report(&run);
        assert!(markdown.contains("glm-ocr"));
        assert!(markdown.contains("case-1"));
        assert!(markdown.contains("#### Outputs"));
        assert!(markdown.contains("hello"));
    }
}
