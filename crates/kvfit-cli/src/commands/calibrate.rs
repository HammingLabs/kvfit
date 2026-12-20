//! `kvfit calibrate` subcommand: <30s 3-point live micro-probe fitting `(eta_c, eta_m, t_sched_ms)`.

use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use clap::Args;
use kvfit_core::hardware::{lookup_gpu, CalibrationProfile};
use kvfit_core::memory::{MemoryBudget, MemoryConfig};
use kvfit_core::prefix::tokenize_approx;
use kvfit_core::roofline::{fit_calibration, CalibrationObservation};
use kvfit_core::sim::metrics::QuantileSummary;

use crate::commands::bench::send_sse_request;
use crate::hf_fetch::load_model_spec;
use crate::OutputFormat;

/// CLI arguments for `kvfit calibrate`.
#[derive(Debug, Args)]
pub struct CalibrateArgs {
    /// OpenAI-compatible base URL (e.g. `http://127.0.0.1:8000/v1`).
    #[arg(long)]
    pub url: String,

    /// Model HF repo ID or local `config.json` path.
    #[arg(long)]
    pub model: String,

    /// Target GPU from built-in catalog.
    #[arg(long, default_value = "H100-80GB-SXM")]
    pub gpu: String,

    /// Tensor parallelism degree.
    #[arg(long, default_value_t = 1)]
    pub tp: u32,

    /// Output path for the fitted `.kvfit-cal.json` calibration profile.
    #[arg(long, default_value = ".kvfit-cal.json")]
    pub out: PathBuf,

    /// Optional time-scale divisor when calibrating against an accelerated `kvfit mock-server`.
    #[arg(long, default_value_t = 1.0)]
    pub time_scale: f64,

    /// Output format.
    #[arg(long, value_enum, default_value_t = OutputFormat::Table)]
    pub format: OutputFormat,
}

/// Runs the 3-point calibration probe and returns the fitted [`CalibrationProfile`].
///
/// # Errors
///
/// Returns an error string if probes fail or calibration cannot be fitted.
#[allow(clippy::cast_possible_truncation)]
pub async fn execute_calibrate(args: &CalibrateArgs) -> Result<CalibrationProfile, String> {
    let loaded = load_model_spec(&args.model, false).await?;
    let gpu = lookup_gpu(&args.gpu).map_err(|err| err.to_string())?;
    let mem_cfg = MemoryConfig::default_for_model(&loaded.spec, args.tp);
    let budget = MemoryBudget::compute(&loaded.spec, &gpu, &mem_cfg).map_err(|e| e.to_string())?;

    let client = reqwest::Client::builder()
        .tcp_nodelay(true)
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|err| format!("failed to build HTTP client: {err}"))?;
    let inv_scale = 1.0 / args.time_scale.clamp(1e-4, 10.0);

    // Warmup request (discarded) to avoid cold JIT / CUDA-graph overhead skewing Probe 1.
    let warmup_prompt = unique_token_prompt(99, 32);
    let _ = send_sse_request(&client, &args.url, &loaded.model_id, &warmup_prompt, 8).await;

    // Probe 1: B=1 short unique prompts (median of 3), 32 output tokens -> single-request decode TPOT.
    let mut short_tpots = Vec::with_capacity(3);
    let mut short_len = 128_u32;
    for rep in 0..3_u64 {
        let short_prompt = unique_token_prompt(101 + rep, 128);
        let p1 = send_sse_request(&client, &args.url, &loaded.model_id, &short_prompt, 32).await?;
        short_len = p1
            .prompt_tokens
            .unwrap_or_else(|| tokenize_approx(&short_prompt).len() as u32);
        short_tpots.push((p1.tpot_ms * inv_scale).max(0.01));
    }
    let short_decode_tpot_ms = QuantileSummary::from_samples(&mut short_tpots)
        .p50_ms
        .max(0.01);

    // Probe 2: B=1 long unique prompts (median of 3, ~2048 BPE tokens), 4 output tokens -> prefill TTFT.
    let mut long_ttfts = Vec::with_capacity(3);
    let mut long_len = 2048_u32;
    for rep in 0..3_u64 {
        let long_prompt = unique_token_prompt(202 + rep, 2048);
        let p2 = send_sse_request(&client, &args.url, &loaded.model_id, &long_prompt, 4).await?;
        long_len = p2
            .prompt_tokens
            .unwrap_or_else(|| tokenize_approx(&long_prompt).len() as u32);
        long_ttfts.push((p2.ttft_ms * inv_scale).max(0.1));
    }
    let long_prefill_ttft_ms = QuantileSummary::from_samples(&mut long_ttfts)
        .p50_ms
        .max(0.1);

    // Probe 3: B=16 concurrent unique decode requests -> batched decode TPOT.
    let batch_size: u32 = 16;
    let mut handles = Vec::with_capacity(batch_size as usize);
    let mut batch_prompt_len = 256_u32;
    for i in 0..batch_size {
        let prompt = unique_token_prompt(300 + u64::from(i), 256);
        if i == 0 {
            batch_prompt_len = tokenize_approx(&prompt).len() as u32;
        }
        let c = client.clone();
        let u = args.url.clone();
        let m = loaded.model_id.clone();
        handles.push(tokio::spawn(async move {
            send_sse_request(&c, &u, &m, &prompt, 32).await
        }));
    }
    let mut batch_tpots = Vec::new();
    for h in handles {
        if let Ok(Ok(sample)) = h.await {
            if let Some(pt) = sample.prompt_tokens {
                batch_prompt_len = pt;
            }
            batch_tpots.push(sample.tpot_ms * inv_scale);
        }
    }
    if batch_tpots.is_empty() {
        return Err("all concurrent batch probe requests failed".to_owned());
    }
    let batch_decode_tpot_ms = QuantileSummary::from_samples(&mut batch_tpots)
        .p50_ms
        .max(0.01);

    let obs = CalibrationObservation {
        short_prompt_tokens: short_len,
        short_decode_tpot_ms,
        long_prompt_tokens: long_len,
        long_prefill_ttft_ms,
        batch_size,
        batch_context_tokens: batch_prompt_len + 16,
        batch_decode_tpot_ms,
    };

    let note = format!(
        "calibrated against {} ({} on {})",
        args.url, loaded.model_id, gpu.name
    );
    let profile = fit_calibration(&loaded.spec, &gpu, &mem_cfg, &budget, obs, Some(note))
        .map_err(|e| e.to_string())?;

    let json = serde_json::to_string_pretty(&profile)
        .map_err(|err| format!("failed serializing calibration profile: {err}"))?;
    fs::write(&args.out, &json)
        .map_err(|err| format!("failed writing {}: {err}", args.out.display()))?;

    Ok(profile)
}

/// CLI entrypoint for `kvfit calibrate`.
///
/// # Errors
///
/// Returns an error string if calibration fails.
pub async fn run_calibrate(args: CalibrateArgs) -> Result<String, String> {
    let profile = execute_calibrate(&args).await?;
    match args.format {
        OutputFormat::Json => serde_json::to_string_pretty(&profile)
            .map_err(|err| format!("failed serializing calibration output: {err}")),
        OutputFormat::Table => Ok(format!(
            "kvfit calibrate complete -> {}\n  eta_c:      {:.2}\n  eta_m:      {:.2}\n  t_sched_ms: {:.2} ms\n  usage:      kvfit size {} --calibration {}",
            args.out.display(),
            profile.eta_c,
            profile.eta_m,
            profile.t_sched_ms,
            args.model,
            args.out.display()
        )),
    }
}

/// Generates a deterministic pseudo-random sequence of common single-BPE-token English words
/// so the true BPE token count closely tracks `approx_words` without triggering prefix caching.
fn unique_token_prompt(seed: u64, approx_words: usize) -> String {
    const VOCAB: &[&str] = &[
        "apple", "river", "cloud", "stone", "music", "forest", "paper", "light", "ocean", "metal",
        "glass", "earth", "water", "storm", "field", "plant", "train", "wheel", "clock", "table",
        "chair", "bread", "sugar", "lemon", "grape", "olive", "maple", "cedar", "birch", "coral",
        "amber", "ivory", "pearl", "slate", "flint", "quartz", "copper", "silver", "cobalt",
        "nickel", "harbor", "bridge", "tunnel", "tower", "castle", "garden", "meadow", "valley",
        "canyon", "island", "desert", "glacier", "planet", "comet", "orbit", "signal", "packet",
        "socket", "kernel", "thread", "memory", "cache", "buffer", "stream",
    ];
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xbf58_476d_1ce4_e5b9;
    let mut words = Vec::with_capacity(approx_words);
    for _ in 0..approx_words {
        // SplitMix64 step for deterministic, non-repeating word streams per probe.
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        #[allow(clippy::cast_possible_truncation)]
        let idx = (z as usize) % VOCAB.len();
        words.push(VOCAB[idx]);
    }
    words.join(" ")
}
