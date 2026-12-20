//! `kvfit bench` subcommand: async bursty SSE load driver paired with local
//! block-aligned radix-tree prefix-overlap auditing and TTFT cold/warm stratification.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use clap::{Args, ValueEnum};
use futures_util::StreamExt;
use kvfit_core::prefix::{
    audit_text_prompts, evaluate_prefix_mismatch, PrefixAuditReport, PrefixMismatchDiagnostic,
};
use kvfit_core::sim::metrics::QuantileSummary;
use kvfit_core::{SCHEMA_VERSION, VERSION};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::OutputFormat;

/// Inter-arrival schedule for live SSE load generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BenchArrivalMode {
    Uniform,
    Poisson,
    Bursty,
    Trace,
}

/// CLI arguments for `kvfit bench`.
#[derive(Debug, Args)]
pub struct BenchArgs {
    /// OpenAI-compatible base URL (e.g. `http://127.0.0.1:8000/v1`).
    #[arg(long)]
    pub url: String,

    /// Model name sent in the OpenAI request body.
    #[arg(long)]
    pub model: String,

    /// Path to JSONL prompt corpus (`{"prompt": "...", "max_tokens": 32}`).
    #[arg(long)]
    pub prompts: Option<PathBuf>,

    /// Target arrival rate in requests per second.
    #[arg(long, default_value_t = 4.0)]
    pub rps: f64,

    /// Arrival distribution mode.
    #[arg(long, value_enum, default_value_t = BenchArrivalMode::Bursty)]
    pub arrival: BenchArrivalMode,

    /// Arrival burstiness squared CV `c_a^2` (used for `--arrival bursty`).
    #[arg(long, default_value_t = 4.0)]
    pub cv2: f64,

    /// Total number of requests to dispatch.
    #[arg(long, default_value_t = 24)]
    pub num_requests: usize,

    /// Default max output tokens per request (if omitted in JSONL record).
    #[arg(long, default_value_t = 32)]
    pub max_tokens: u32,

    /// Block size used by the local radix-tree prefix auditor.
    #[arg(long, default_value_t = 16)]
    pub block_size: u32,

    /// Deterministic PRNG seed for inter-arrival schedule generation.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Output format.
    #[arg(long, value_enum, default_value_t = OutputFormat::Table)]
    pub format: OutputFormat,
}

#[derive(Debug, Deserialize)]
struct TracePromptRow {
    prompt: String,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    arrival_ms: Option<f64>,
}

/// Structured result emitted by `kvfit bench --format json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReport {
    /// Schema version.
    pub schema_version: u32,
    /// CLI/core version.
    pub kvfit_version: String,
    /// Target endpoint base URL.
    pub endpoint_url: String,
    /// Target model identifier.
    pub model: String,
    /// Total requests dispatched.
    pub total_requests: usize,
    /// Successful SSE completions.
    pub succeeded_requests: usize,
    /// Failed or errored requests.
    pub failed_requests: usize,
    /// Observed wall-clock elapsed seconds.
    pub elapsed_s: f64,
    /// Observed achieved throughput (req/s).
    pub achieved_rps: f64,
    /// Observed generated output token throughput (tok/s).
    pub output_tokens_per_s: f64,
    /// Client-side Time-to-First-Token distribution (ms).
    pub ttft: QuantileSummary,
    /// Client-side Time-Per-Output-Token distribution (ms).
    pub tpot: QuantileSummary,
    /// Client-side End-to-End latency distribution (ms).
    pub e2e: QuantileSummary,
    /// Local block-aligned radix-tree prefix audit.
    pub prefix_audit: PrefixAuditReport,
    /// Observed cold-vs-warm TTFT mismatch diagnostic.
    pub prefix_mismatch: PrefixMismatchDiagnostic,
}

/// Single SSE request measurement shared by `bench` and `calibrate`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SseSample {
    pub ttft_ms: f64,
    pub tpot_ms: f64,
    pub e2e_ms: f64,
    pub output_tokens: u32,
    pub prompt_tokens: Option<u32>,
}

/// Executes one streaming `/chat/completions` SSE request and measures exact client-side TTFT/TPOT/E2E.
pub(crate) async fn send_sse_request(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    prompt: &str,
    max_tokens: u32,
) -> Result<SseSample, String> {
    let endpoint = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true}
    });

    let start = Instant::now();
    let resp = client
        .post(&endpoint)
        .json(&body)
        .send()
        .await
        .map_err(|err| format!("HTTP request failed: {err}"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        let snippet: String = err_body.chars().take(300).collect();
        return Err(format!("endpoint returned HTTP {status}: {snippet}"));
    }

    let mut stream = resp.bytes_stream();
    let mut buffer = String::new();
    let mut first_token_at: Option<Instant> = None;
    let mut token_count = 0_u32;
    let mut prompt_tokens: Option<u32> = None;

    while let Some(chunk_res) = stream.next().await {
        let bytes = chunk_res.map_err(|err| format!("SSE stream read error: {err}"))?;
        buffer.push_str(&String::from_utf8_lossy(&bytes));

        while let Some(pos) = buffer.find('\n') {
            let line = buffer[..pos].trim().to_owned();
            buffer.drain(..=pos);

            if let Some(data) = line.strip_prefix("data:") {
                let payload = data.trim();
                if payload.is_empty() || payload == "[DONE]" {
                    continue;
                }
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) {
                    if let Some(pt) = val["usage"]["prompt_tokens"].as_u64() {
                        prompt_tokens = u32::try_from(pt).ok();
                    }
                    let has_delta = val["choices"]
                        .as_array()
                        .and_then(|arr| arr.first())
                        .and_then(|c| {
                            c["delta"]["content"]
                                .as_str()
                                .or(c["delta"]["reasoning_content"].as_str())
                                .or(c["text"].as_str())
                        })
                        .is_some_and(|s| !s.is_empty());
                    if has_delta {
                        if first_token_at.is_none() {
                            first_token_at = Some(Instant::now());
                        }
                        token_count += 1;
                    }
                }
            }
        }
    }

    let end = Instant::now();
    let e2e_ms = end.duration_since(start).as_secs_f64() * 1000.0;
    let ttft_ms = first_token_at.map_or(e2e_ms, |t| t.duration_since(start).as_secs_f64() * 1000.0);
    let decode_span_ms = (e2e_ms - ttft_ms).max(0.0);
    let tpot_ms = if token_count > 1 {
        decode_span_ms / f64::from(token_count - 1)
    } else {
        decode_span_ms
    };

    Ok(SseSample {
        ttft_ms,
        tpot_ms,
        e2e_ms,
        output_tokens: token_count,
        prompt_tokens,
    })
}

/// Runs the full `kvfit bench` workload and returns structured [`BenchReport`].
///
/// # Errors
///
/// Returns an error string if prompts cannot be loaded or all requests fail.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub async fn execute_bench(args: &BenchArgs) -> Result<BenchReport, String> {
    if !args.rps.is_finite() || args.rps <= 0.0 {
        return Err("rps must be finite and > 0".to_owned());
    }
    if args.num_requests == 0 {
        return Err("num_requests must be > 0".to_owned());
    }

    let loaded = load_prompts(args)?;
    let prompts = loaded.prompts;
    let max_tokens_vec = loaded.max_tokens;
    let trace_offsets = loaded.trace_offsets;
    let audit = audit_text_prompts(&prompts, args.block_size, 8192);
    let offsets_ms = build_dispatch_schedule(
        prompts.len(),
        args.rps,
        args.arrival,
        args.cv2,
        trace_offsets.as_deref(),
        args.seed,
    );

    let client = reqwest::Client::builder()
        .tcp_nodelay(true)
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|err| format!("failed to build HTTP client: {err}"))?;

    let bench_start = Instant::now();
    let mut handles = Vec::with_capacity(prompts.len());

    for idx in 0..prompts.len() {
        let client_clone = client.clone();
        let url = args.url.clone();
        let model = args.model.clone();
        let prompt = prompts[idx].clone();
        let max_toks = max_tokens_vec[idx];
        let delay_ms = offsets_ms[idx];

        let handle = tokio::spawn(async move {
            if delay_ms > 0.0 {
                tokio::time::sleep(Duration::from_secs_f64(delay_ms / 1000.0)).await;
            }
            let res = send_sse_request(&client_clone, &url, &model, &prompt, max_toks).await;
            (idx, res)
        });
        handles.push(handle);
    }

    let mut ttfts = Vec::new();
    let mut tpots = Vec::new();
    let mut e2es = Vec::new();
    let mut cold_ttfts = Vec::new();
    let mut warm_ttfts = Vec::new();
    let mut total_output_tokens = 0_u64;
    let mut failed = 0_usize;

    for handle in handles {
        match handle.await {
            Ok((idx, Ok(sample))) => {
                ttfts.push(sample.ttft_ms);
                tpots.push(sample.tpot_ms);
                e2es.push(sample.e2e_ms);
                total_output_tokens += u64::from(sample.output_tokens);
                let hit_rate = audit.per_prompt_hit_rates.get(idx).copied().unwrap_or(0.0);
                if hit_rate < 0.20 {
                    cold_ttfts.push(sample.ttft_ms);
                } else if hit_rate >= 0.30 {
                    warm_ttfts.push(sample.ttft_ms);
                }
            }
            Ok((_, Err(_))) | Err(_) => {
                failed += 1;
            }
        }
    }

    let elapsed_s = bench_start.elapsed().as_secs_f64().max(1e-6);
    let succeeded = ttfts.len();
    if succeeded == 0 {
        return Err("all SSE requests failed against target endpoint".to_owned());
    }

    let ttft_summary = QuantileSummary::from_samples(&mut ttfts);
    let tpot_summary = QuantileSummary::from_samples(&mut tpots);
    let e2e_summary = QuantileSummary::from_samples(&mut e2es);

    let cold_p50 = if cold_ttfts.is_empty() {
        ttft_summary.p50_ms
    } else {
        QuantileSummary::from_samples(&mut cold_ttfts).p50_ms
    };
    let warm_p50 = if warm_ttfts.is_empty() {
        ttft_summary.p50_ms
    } else {
        QuantileSummary::from_samples(&mut warm_ttfts).p50_ms
    };
    let mismatch = evaluate_prefix_mismatch(audit.theoretical_hit_rate, cold_p50, warm_p50);

    Ok(BenchReport {
        schema_version: SCHEMA_VERSION,
        kvfit_version: VERSION.to_owned(),
        endpoint_url: args.url.clone(),
        model: args.model.clone(),
        total_requests: prompts.len(),
        succeeded_requests: succeeded,
        failed_requests: failed,
        elapsed_s,
        achieved_rps: (succeeded as f64) / elapsed_s,
        output_tokens_per_s: (total_output_tokens as f64) / elapsed_s,
        ttft: ttft_summary,
        tpot: tpot_summary,
        e2e: e2e_summary,
        prefix_audit: audit,
        prefix_mismatch: mismatch,
    })
}

/// CLI entrypoint for `kvfit bench`.
///
/// # Errors
///
/// Returns an error string if benchmarking or serialization fails.
pub async fn run_bench(args: BenchArgs) -> Result<String, String> {
    let report = execute_bench(&args).await?;
    match args.format {
        OutputFormat::Json => serde_json::to_string_pretty(&report)
            .map_err(|err| format!("failed to serialize bench report: {err}")),
        OutputFormat::Table => Ok(render_bench_table(&report)),
    }
}

fn render_bench_table(r: &BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "kvfit bench v{} | {} @ {}",
        r.kvfit_version, r.model, r.endpoint_url
    );
    let _ = writeln!(
        out,
        "  requests: {}/{} ok ({} failed) in {:.2}s ({:.2} req/s)",
        r.succeeded_requests, r.total_requests, r.failed_requests, r.elapsed_s, r.achieved_rps
    );
    let _ = writeln!(
        out,
        "  TTFT (ms): p50={:.1}  p90={:.1}  p99={:.1}  max={:.1}",
        r.ttft.p50_ms, r.ttft.p90_ms, r.ttft.p99_ms, r.ttft.max_ms
    );
    let _ = writeln!(
        out,
        "  TPOT (ms): p50={:.1}  p90={:.1}  p99={:.1}  max={:.1}",
        r.tpot.p50_ms, r.tpot.p90_ms, r.tpot.p99_ms, r.tpot.max_ms
    );
    let _ = writeln!(
        out,
        "  E2E  (ms): p50={:.1}  p90={:.1}  p99={:.1}  max={:.1}",
        r.e2e.p50_ms, r.e2e.p90_ms, r.e2e.p99_ms, r.e2e.max_ms
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "PREFIX-CACHE AUDIT (block_size={})",
        r.prefix_audit.block_size
    );
    let _ = writeln!(
        out,
        "  theoretical overlap: {:.1}% ({}/{} aligned blocks)",
        r.prefix_audit.theoretical_hit_rate * 100.0,
        r.prefix_audit.cached_hit_blocks,
        r.prefix_audit.total_aligned_blocks
    );
    let _ = writeln!(out, "  status: {}", r.prefix_mismatch.summary);
    out
}

struct LoadedPrompts {
    prompts: Vec<String>,
    max_tokens: Vec<u32>,
    trace_offsets: Option<Vec<f64>>,
}

fn load_prompts(args: &BenchArgs) -> Result<LoadedPrompts, String> {
    if let Some(path) = &args.prompts {
        let raw = fs::read_to_string(path)
            .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
        let mut base_prompts = Vec::new();
        let mut base_max_toks = Vec::new();
        let mut base_arrivals = Vec::new();
        let mut has_trace_times = true;

        for (line_no, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: TracePromptRow = serde_json::from_str(trimmed).map_err(|err| {
                format!("invalid JSONL at {}:{}: {err}", path.display(), line_no + 1)
            })?;
            base_prompts.push(entry.prompt);
            base_max_toks.push(entry.max_tokens.unwrap_or(args.max_tokens));
            if let Some(t) = entry.arrival_ms {
                base_arrivals.push(t);
            } else {
                has_trace_times = false;
            }
        }
        if base_prompts.is_empty() {
            return Err(format!(
                "prompt file {} contained no records",
                path.display()
            ));
        }

        let mut prompts = Vec::with_capacity(args.num_requests);
        let mut max_toks = Vec::with_capacity(args.num_requests);
        for i in 0..args.num_requests {
            let src = i % base_prompts.len();
            prompts.push(base_prompts[src].clone());
            max_toks.push(base_max_toks[src]);
        }
        let offsets = if has_trace_times && base_arrivals.len() == args.num_requests {
            Some(base_arrivals)
        } else {
            None
        };
        return Ok(LoadedPrompts {
            prompts,
            max_tokens: max_toks,
            trace_offsets: offsets,
        });
    }

    // Default synthetic shared-prefix corpus when `--prompts` is omitted.
    let shared_prefix = "System prompt for capacity profiling of continuous batching LLM servers using PagedAttention block tables and chunked prefill scheduling. ".repeat(8);
    let mut prompts = Vec::with_capacity(args.num_requests);
    let mut max_toks = Vec::with_capacity(args.num_requests);
    for i in 0..args.num_requests {
        prompts.push(format!("{shared_prefix} Unique query number {i}."));
        max_toks.push(args.max_tokens);
    }
    Ok(LoadedPrompts {
        prompts,
        max_tokens: max_toks,
        trace_offsets: None,
    })
}

fn build_dispatch_schedule(
    count: usize,
    rps: f64,
    mode: BenchArrivalMode,
    cv2: f64,
    trace_offsets: Option<&[f64]>,
    seed: u64,
) -> Vec<f64> {
    if mode == BenchArrivalMode::Trace {
        if let Some(offsets) = trace_offsets {
            return offsets.to_vec();
        }
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mean_ms = 1000.0 / rps;
    let mut out = Vec::with_capacity(count);
    let mut t = 0.0_f64;

    for i in 0..count {
        if i > 0 {
            let delta = match mode {
                BenchArrivalMode::Uniform | BenchArrivalMode::Trace => mean_ms,
                BenchArrivalMode::Poisson => sample_exp(mean_ms, &mut rng),
                BenchArrivalMode::Bursty => {
                    if cv2 <= 1e-6 {
                        mean_ms
                    } else {
                        // Hyperexponential-like bursty spacing via Gamma approximation
                        let shape = (1.0 / cv2).max(0.05);
                        let scale = mean_ms / shape;
                        sample_gamma(shape, &mut rng) * scale
                    }
                }
            };
            t += delta;
        }
        out.push(t);
    }
    out
}

fn sample_u01(rng: &mut ChaCha8Rng) -> f64 {
    use rand::Rng as _;
    let u: f64 = rng.gen();
    u.clamp(1e-12, 1.0 - 1e-12)
}

fn sample_exp(mean: f64, rng: &mut ChaCha8Rng) -> f64 {
    -mean * sample_u01(rng).ln()
}

fn sample_gamma(shape: f64, rng: &mut ChaCha8Rng) -> f64 {
    if shape < 1.0 {
        let u = sample_u01(rng);
        return sample_gamma(shape + 1.0, rng) * u.powf(1.0 / shape);
    }
    let scale_d = shape - 1.0 / 3.0;
    let coeff_c = 1.0 / (9.0 * scale_d).sqrt();
    loop {
        let u1 = sample_u01(rng);
        let u2 = sample_u01(rng);
        let normal = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        let v_root = 1.0 + coeff_c * normal;
        if v_root <= 0.0 {
            continue;
        }
        let cubed = v_root * v_root * v_root;
        let uniform = sample_u01(rng);
        let n2 = normal * normal;
        if uniform < 1.0 - 0.0331 * n2 * n2
            || uniform.ln() < 0.5 * n2 + scale_d * (1.0 - cubed + cubed.ln())
        {
            return scale_d * cubed;
        }
    }
}
