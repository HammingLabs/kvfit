//! Native CLI binary for `kvfit`.

#![forbid(unsafe_code)]
#![warn(clippy::all, clippy::pedantic)]

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use kvfit_core::{inspect_config_header, ConfigHeader, SCHEMA_VERSION, VERSION};
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(
    name = "kvfit",
    version = VERSION,
    about = "Queueing-theoretic vLLM/SGLang capacity sizer and KV-cache budgeter"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Inspect a local Hugging Face config.json file and print normalized header metadata.
    InspectConfig {
        /// Path to a local Hugging Face config.json file.
        path: PathBuf,

        /// Output format.
        #[arg(long, value_enum, default_value_t = OutputFormat::Table)]
        format: OutputFormat,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OutputFormat {
    Table,
    Json,
}

#[derive(Debug, Serialize)]
struct InspectEnvelope {
    schema_version: u32,
    kvfit_version: &'static str,
    header: ConfigHeader,
}

fn run(cli: Cli) -> Result<String, String> {
    match cli.command {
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

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(output) => {
            println!("{output}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_config_json_output_round_trips() {
        let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/configs/deepseek-v3.json");
        let output = run(Cli {
            command: Command::InspectConfig {
                path: fixture_path,
                format: OutputFormat::Json,
            },
        })
        .expect("fixture inspection should succeed");
        let parsed: serde_json::Value =
            serde_json::from_str(&output).expect("output should be valid JSON");
        assert_eq!(parsed["schema_version"], SCHEMA_VERSION);
        assert_eq!(parsed["header"]["model_type"], "deepseek_v3");
    }
}
