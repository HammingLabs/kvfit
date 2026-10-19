//! Optimal serving command synthesizer for `vllm serve` and `python -m sglang.launch_server`.

use serde::{Deserialize, Serialize};

use crate::hardware::GpuSpec;
use crate::memory::{MemoryBudget, MemoryConfig};
use crate::model::attention::DType;
use crate::model::ModelSpec;
use crate::queueing::{SlaSpec, WorkloadSpec};
use crate::sim::metrics::CliffComparison;

/// Synthesized deployment flags and horizontal replica count for a target workload and SLA.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServingRecommendation {
    /// Recommended single-node tensor-parallel degree (`--tensor-parallel-size`).
    pub tensor_parallel_size: u32,
    /// Minimum horizontal replicas needed to satisfy `workload.rps` under bursty SLA.
    pub min_replicas_bursty: u32,
    /// Horizontal replicas a naive uniform benchmark would suggest (for comparison).
    pub min_replicas_uniform: u32,
    /// Total GPUs required (`tensor_parallel_size * min_replicas_bursty`).
    pub total_gpus_bursty: u32,
    /// Recommended `--kv-cache-dtype` (`auto` or `fp8`).
    pub kv_cache_dtype: String,
    /// Recommended tight `--max-model-len`.
    pub max_model_len: u32,
    /// Recommended `--max-num-batched-tokens` for chunked prefill.
    pub max_num_batched_tokens: u32,
    /// Recommended `--max-num-seqs` capped below the KV preemption threshold.
    pub max_num_seqs: usize,
    /// Recommended `--gpu-memory-utilization`.
    pub gpu_memory_utilization: f64,
    /// Whether prefix caching should be enabled (`--enable-prefix-caching`).
    pub enable_prefix_caching: bool,
    /// Copy-pasteable `vllm serve` command line.
    pub vllm_command: String,
    /// Copy-pasteable `python -m sglang.launch_server` command line.
    pub sglang_command: String,
    /// Short engineering rationale items explaining the selected parameters.
    pub rationale: Vec<String>,
}

/// Synthesizes optimal `vllm serve` and `sglang.launch_server` commands from sizing outputs.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]
pub fn synthesize_flags(
    model_id: &str,
    model: &ModelSpec,
    gpu: &GpuSpec,
    mem_cfg: &MemoryConfig,
    budget: &MemoryBudget,
    workload: &WorkloadSpec,
    sla: SlaSpec,
    cliff: &CliffComparison,
) -> ServingRecommendation {
    let mut rationale = Vec::new();

    // Tight max_model_len avoids wasting activation/CUDA-graph memory on 128K defaults.
    let target_len = workload
        .max_model_len
        .unwrap_or_else(|| {
            let p99_est = ((f64::from(workload.prompt_tokens_mean)
                * (1.0 + 2.5 * workload.prompt_tokens_cv))
                + (f64::from(workload.output_tokens_mean)
                    * (1.0 + 2.5 * workload.output_tokens_cv)))
                .ceil() as u32;
            round_up_power_step(p99_est.max(workload.mean_total_tokens() + 512), 1024)
        })
        .min(model.max_position_embeddings);

    // Choose chunked-prefill token budget based on TPOT tightness.
    let max_num_batched_tokens = if sla.p99_tpot_ms <= 25.0 {
        rationale.push(
            "Set --max-num-batched-tokens 2048 to bound per-step prefill interference under strict TPOT SLA.".to_owned(),
        );
        2048
    } else if workload.prompt_tokens_mean >= 4096 && sla.p99_tpot_ms >= 35.0 {
        rationale.push(
            "Set --max-num-batched-tokens 8192 for long-prompt prefill throughput with chunked prefill enabled.".to_owned(),
        );
        8192
    } else {
        4096
    };

    // Recommend FP8 KV cache if requested or if static concurrency is tight on FP8-capable GPUs.
    let static_conc = budget.max_static_concurrency(model, workload.mean_total_tokens());
    let recommend_fp8_kv = if mem_cfg.kv_dtype == DType::Fp8 && gpu.supports_fp8_kv {
        true
    } else if gpu.supports_fp8_kv && static_conc < 32 {
        rationale.push(format!(
            "Recommended --kv-cache-dtype fp8 on {} to double KV block pool (BF16 static concurrency = {static_conc}).",
            gpu.name
        ));
        true
    } else {
        if mem_cfg.kv_dtype == DType::Fp8 && !gpu.supports_fp8_kv {
            rationale.push(format!(
                "Kept --kv-cache-dtype auto because {} lacks native FP8 KV scaling hardware.",
                gpu.name
            ));
        }
        false
    };
    let kv_cache_dtype = if recommend_fp8_kv { "fp8" } else { "auto" }.to_owned();

    // Cap max_num_seqs safely below static KV preemption ceiling (85% safety margin).
    let safe_concurrency = ((static_conc as f64) * 0.85).floor() as usize;
    let max_num_seqs = safe_concurrency.clamp(8, 256);

    let enable_prefix_caching = workload.prefix_hit_rate >= 0.10;
    if enable_prefix_caching {
        rationale.push(format!(
            "Enabled prefix caching (workload prefix hit rate = {:.0}%).",
            workload.prefix_hit_rate * 100.0
        ));
    }

    let min_replicas_bursty = if cliff.bursty_cliff_rps > 0.0 {
        (workload.rps / cliff.bursty_cliff_rps).ceil().max(1.0) as u32
    } else {
        0
    };
    let min_replicas_uniform = if cliff.uniform_cliff_rps > 0.0 {
        (workload.rps / cliff.uniform_cliff_rps).ceil().max(1.0) as u32
    } else {
        0
    };
    let total_gpus_bursty = min_replicas_bursty.saturating_mul(mem_cfg.tp_size);

    if min_replicas_bursty > min_replicas_uniform && min_replicas_uniform > 0 {
        rationale.push(format!(
            "Bursty arrivals (c_a^2={:.1}) require {} replicas vs {} under uniform benchmarking.",
            workload.arrival_cv2, min_replicas_bursty, min_replicas_uniform
        ));
    }

    let (vllm_command, sglang_command) = format_launch_commands(
        model_id,
        mem_cfg,
        target_len,
        max_num_batched_tokens,
        max_num_seqs,
        &kv_cache_dtype,
        enable_prefix_caching,
    );

    ServingRecommendation {
        tensor_parallel_size: mem_cfg.tp_size,
        min_replicas_bursty,
        min_replicas_uniform,
        total_gpus_bursty,
        kv_cache_dtype,
        max_model_len: target_len,
        max_num_batched_tokens,
        max_num_seqs,
        gpu_memory_utilization: mem_cfg.gpu_memory_utilization,
        enable_prefix_caching,
        vllm_command,
        sglang_command,
        rationale,
    }
}

fn format_launch_commands(
    model_id: &str,
    mem_cfg: &MemoryConfig,
    target_len: u32,
    max_num_batched_tokens: u32,
    max_num_seqs: usize,
    kv_cache_dtype: &str,
    enable_prefix_caching: bool,
) -> (String, String) {
    let mut vllm_parts = vec![
        format!("vllm serve {model_id}"),
        format!("--tensor-parallel-size {}", mem_cfg.tp_size),
        format!(
            "--gpu-memory-utilization {:.2}",
            mem_cfg.gpu_memory_utilization
        ),
        format!("--max-model-len {target_len}"),
        format!("--max-num-batched-tokens {max_num_batched_tokens}"),
        format!("--max-num-seqs {max_num_seqs}"),
        "--enable-chunked-prefill".to_owned(),
    ];
    if kv_cache_dtype == "fp8" {
        vllm_parts.push("--kv-cache-dtype fp8".to_owned());
    }
    if enable_prefix_caching {
        vllm_parts.push("--enable-prefix-caching".to_owned());
    }
    if mem_cfg.enforce_eager {
        vllm_parts.push("--enforce-eager".to_owned());
    }

    let mut sglang_parts = vec![
        format!("python -m sglang.launch_server --model-path {model_id}"),
        format!("--tp {}", mem_cfg.tp_size),
        format!(
            "--mem-fraction-static {:.2}",
            mem_cfg.gpu_memory_utilization
        ),
        format!("--context-length {target_len}"),
        format!("--chunked-prefill-size {max_num_batched_tokens}"),
        format!("--max-running-requests {max_num_seqs}"),
    ];
    if kv_cache_dtype == "fp8" {
        sglang_parts.push("--kv-cache-dtype fp8_e4m3".to_owned());
    }
    if !enable_prefix_caching {
        sglang_parts.push("--disable-radix-cache".to_owned());
    }

    (vllm_parts.join(" \\\n  "), sglang_parts.join(" \\\n  "))
}

const fn round_up_power_step(val: u32, step: u32) -> u32 {
    if step == 0 {
        return val;
    }
    val.div_ceil(step) * step
}
