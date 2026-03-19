mod benchmark;
mod config;
mod error;
mod image;
mod openai;
mod server;

use benchmark::BenchmarkCommand;
use clap::{Parser, Subcommand};
use rmcp::{ServiceExt, transport::stdio};
use server::OcrServer;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "ocrs-mcp",
    version,
    about = "MCP OCR server and local benchmark runner"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    Serve,
    Benchmark {
        #[command(subcommand)]
        command: BenchmarkCommand,
    },
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_tracing();

    match Cli::parse().command {
        Some(Command::Benchmark { command }) => benchmark::handle(command).await?,
        Some(Command::Serve) | None => {
            let service = OcrServer::new().serve(stdio()).await?;
            service.waiting().await?;
        }
    }

    Ok(())
}

fn init_tracing() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn,ocrs_mcp=info"));

    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .without_time()
        .try_init();
}
