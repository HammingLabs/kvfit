//! `kvfit size` subcommand: offline KV-cache budgeting, Kingman/DES cliff sizing, and flag synthesis.

use std::fs;
use std::path::PathBuf;

use clap::Args;
use kvfit_core::hardware::{lookup_gpu, CalibrationProfile, GpuSpec};
use kvfit_core::memory::MemoryConfig;
use kvfit_core::model::attention::DType;
use kvfit_core::queueing::{SlaSpec, WorkloadSpec};
use kvfit_core::sim::SimConfig;
use kvfit_core::{analyze, SizingRequest};

use crate::hf_fetch::load_model_spec;
use crate::render::{parse_duration_ms, render_sizing_table};
use crate::OutputFormat;

/// Arguments for `kvfit size`.
#[derive(Debug, Args)]
pub struct SizeArgs {
    /// Hugging Face repository ID (e.g. `Qwen/Qwen3-32B`) or path to a local `config.json`.
    pub model: String,

    /// Target GPU from built-in catalog (e.g. `H100-80GB-SXM`, `RTX-4090`, `L40S`).
    #[arg(long, default_value = "H100-80GB-SXM")]
    pub gpu: String,

    /// Path to a custom GPU specification JSON file (overrides `--gpu`).
    #[arg(long)]
    pub gpu_spec: Option<PathBuf>,

    /// Single-node tensor parallelism degree (1..=8).
    #[arg(long, default_value_t = 1)]
    pub tp: u32,

    /// Model weight precision (`bf16`, `fp16`, `fp8`, `int8`, `int4`). Defaults to model config dtype.
    #[arg(long)]
    pub weight_dtype: Option<String>,

    /// KV-cache precision (`bf16`, `fp16`, `fp8`, `int4`).
    #[arg(long, default_value = "bf16")]
    pub kv_dtype: String,

    /// GPU memory utilization fraction (`--gpu-memory-utilization`).
    #[arg(long, default_value_t = 0.90)]
    pub gpu_memory_utilization: f64,

    /// PagedAttention block size in tokens.
    #[arg(long, default_value_t = 16)]
    pub block_size: u32,

    /// Chunked prefill step token budget (`--max-num-batched-tokens`).
    #[arg(long, default_value_t = 4096)]
    pub max_num_batched_tokens: u32,

    /// Mean prompt length in tokens.
    #[arg(long, default_value_t = 2048)]
    pub prompt_tokens: u32,

    /// Prompt length coefficient of variation (`std / mean`).
    #[arg(long, default_value_t = 0.25)]
    pub prompt_cv: f64,

    /// Mean generated output length in tokens.
    #[arg(long, default_value_t = 256)]
    pub output_tokens: u32,

    /// Output length coefficient of variation (`std / mean`).
    #[arg(long, default_value_t = 0.25)]
    pub output_cv: f64,

    /// Target request arrival rate (requests per second).
    #[arg(long, default_value_t = 4.0)]
    pub rps: f64,

    /// Arrival burstiness squared coefficient of variation `c_a^2` (0=uniform, 1=Poisson, 4=bursty).
    #[arg(long, default_value_t = 4.0)]
    pub burstiness: f64,

    /// Expected aligned prefix-cache hit rate (`0.0..=0.95`).
    #[arg(long, default_value_t = 0.0)]
    pub prefix_hit: f64,

    /// Target p99 Time-to-First-Token SLA (e.g. `800ms`, `1.2s`).
    #[arg(long, default_value = "800ms")]
    pub p99_ttft: String,

    /// Target p99 Time-Per-Output-Token SLA (e.g. `40ms`).
    #[arg(long, default_value = "40ms")]
    pub p99_tpot: String,

    /// Path to a calibration JSON file emitted by `kvfit calibrate`.
    #[arg(long)]
    pub calibration: Option<PathBuf>,

    /// Number of simulated requests for target-point DES.
    #[arg(long, default_value_t = 800)]
    pub sim_requests: usize,

    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Skip local `~/.cache/kvfit` disk cache when fetching from Hugging Face.
    #[arg(long, default_value_t = false)]
    pub no_cache: bool,

    /// Output format.
    #[arg(long, value_enum, default_value_t = OutputFormat::Table)]
    pub format: OutputFormat,
}

/// Executes `kvfit size` and returns rendered table or JSON output.
///
/// # Errors
///
/// Returns an error string on model loading, hardware lookup, validation, or serialization failure.
pub async fn run_size(args: SizeArgs) -> Result<String, String> {
    let loaded = load_model_spec(&args.model, args.no_cache).await?;

    let gpu = if let Some(spec_path) = &args.gpu_spec {
        let raw = fs::read_to_string(spec_path)
            .map_err(|err| format!("failed to read {}: {err}", spec_path.display()))?;
        GpuSpec::from_json(&raw).map_err(|err| format!("invalid GPU spec: {err}"))?
    } else {
        lookup_gpu(&args.gpu).map_err(|err| err.to_string())?
    };

    let weight_dtype = match &args.weight_dtype {
        Some(raw) => DType::parse_str(raw).map_err(|err| err.to_string())?,
        None => loaded.spec.default_weight_dtype,
    };
    let kv_dtype = DType::parse_str(&args.kv_dtype).map_err(|err| err.to_string())?;

    let calibration = if let Some(cal_path) = &args.calibration {
        let raw = fs::read_to_string(cal_path)
            .map_err(|err| format!("failed to read {}: {err}", cal_path.display()))?;
        serde_json::from_str::<CalibrationProfile>(&raw)
            .map_err(|err| format!("invalid calibration JSON: {err}"))?
    } else {
        CalibrationProfile::default()
    };

    let sla = SlaSpec {
        p99_ttft_ms: parse_duration_ms(&args.p99_ttft)?,
        p99_tpot_ms: parse_duration_ms(&args.p99_tpot)?,
    };

    let req = SizingRequest {
        model_id: loaded.model_id,
        model: loaded.spec,
        gpu,
        memory: MemoryConfig {
            tp_size: args.tp,
            weight_dtype,
            kv_dtype,
            gpu_memory_utilization: args.gpu_memory_utilization,
            block_size: args.block_size,
            max_num_batched_tokens: args.max_num_batched_tokens,
            enforce_eager: false,
            dp_attention: false,
        },
        calibration,
        workload: WorkloadSpec {
            prompt_tokens_mean: args.prompt_tokens,
            prompt_tokens_cv: args.prompt_cv,
            output_tokens_mean: args.output_tokens,
            output_tokens_cv: args.output_cv,
            rps: args.rps,
            arrival_cv2: args.burstiness,
            prefix_hit_rate: args.prefix_hit,
            max_model_len: None,
        },
        sla,
        sim: SimConfig {
            num_requests: args.sim_requests,
            warmup_requests: (args.sim_requests / 10).min(100),
            max_num_seqs: 256,
            enable_prefix_caching: args.prefix_hit > 0.0,
            seed: args.seed,
        },
        sweep_points: 12,
    };

    let report = analyze(&req).map_err(|err| err.to_string())?;
    match args.format {
        OutputFormat::Table => Ok(render_sizing_table(&report)),
        OutputFormat::Json => serde_json::to_string_pretty(&report)
            .map_err(|err| format!("failed to serialize sizing report: {err}")),
    }
}
