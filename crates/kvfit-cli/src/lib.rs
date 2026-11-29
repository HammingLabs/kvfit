//! Library entrypoint for `kvfit-cli` exposing subcommands and mock SSE server for integration tests.

#![forbid(unsafe_code)]
#![warn(clippy::all, clippy::pedantic)]
// Intentional crate-wide allow: CLI argument structs mirror command module names.
#![allow(clippy::module_name_repetitions)]

pub mod commands;
pub mod hf_fetch;
pub mod render;

use std::fs;
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use kvfit_core::{inspect_config_header, ConfigHeader, SCHEMA_VERSION, VERSION};
use serde::Serialize;

use commands::bench::{run_bench, BenchArgs};
use commands::calibrate::{run_calibrate, CalibrateArgs};
use commands::mock::{run_mock_server, MockServerArgs};
use commands::size::{run_size, SizeArgs};

/// Output formatting mode supported across all `kvfit` subcommands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    Table,
    Json,
}

/// Top-level `kvfit` CLI definition.
#[derive(Debug, Parser)]
#[command(
    name = "kvfit",
    version = VERSION,
    about = "Queueing-theoretic vLLM/SGLang capacity sizer, KV-cache budgeter, and bursty SSE load profiler"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

/// Available `kvfit` subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Offline KV-cache budgeting, Kingman/DES burst cliff sizing, and serving flag synthesis.
    Size(SizeArgs),
    /// Live bursty SSE load profiler paired with local radix-tree prefix-cache auditing.
    Bench(BenchArgs),
    /// Run a <30s 3-point live micro-probe to fit `(eta_c, eta_m, t_sched_ms)`.
    Calibrate(CalibrateArgs),
    /// Run a deterministic OpenAI-compatible SSE mock server driven by `kvfit-core`.
    MockServer(MockServerArgs),
    /// Inspect a local Hugging Face `config.json` and print normalized header metadata.
    InspectConfig {
        /// Path to a local Hugging Face `config.json` file.
        path: PathBuf,
        /// Output format.
        #[arg(long, value_enum, default_value_t = OutputFormat::Table)]
        format: OutputFormat,
    },
}

#[derive(Debug, Serialize)]
struct InspectEnvelope {
    schema_version: u32,
    kvfit_version: &'static str,
    header: ConfigHeader,
}

/// Executes a parsed [`Cli`] command and returns its formatted output string.
///
/// # Errors
///
/// Returns an error string on I/O, HTTP, validation, or serialization failure.
pub async fn run_cli(cli: Cli) -> Result<String, String> {
    match cli.command {
        Command::Size(args) => run_size(args).await,
        Command::Bench(args) => run_bench(args).await,
        Command::Calibrate(args) => run_calibrate(args).await,
        Command::MockServer(args) => run_mock_server(args).await,
        Command::InspectConfig { path, format } => {
            let raw = fs::read_to_string(&path)
                .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
            let header = inspect_config_header(&raw)
                .map_err(|err| format!("failed to parse {}: {err}", path.display()))?;

            match format {
                OutputFormat::Table => {
                    let archs = if header.architectures.is_empty() {
                        "none".to_owned()
                    } else {
                        header.architectures.join(", ")
                    };
                    Ok(format!(
                        "model_type:       {}\narchitectures:    {}\nuses_text_config: {}",
                        header.model_type, archs, header.uses_text_config
                    ))
                }
                OutputFormat::Json => {
                    let envelope = InspectEnvelope {
                        schema_version: SCHEMA_VERSION,
                        kvfit_version: VERSION,
                        header,
                    };
                    serde_json::to_string_pretty(&envelope)
                        .map_err(|err| format!("failed to serialize output: {err}"))
                }
            }
        }
    }
}
