//! PagedAttention KV-cache memory budgeter, TP sharding/replication diagnostics,
//! and static concurrency bounds.

use serde::{Deserialize, Serialize};

use crate::error::KvfitError;
use crate::hardware::{GpuSpec, GIB};
use crate::model::attention::{AttentionKind, DType};
use crate::model::ModelSpec;

/// Configuration for per-GPU PagedAttention memory budgeting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryConfig {
    /// Single-node tensor parallelism degree (`1, 2, 4, 8`).
    pub tp_size: u32,
    /// Model weight storage precision.
    pub weight_dtype: DType,
    /// KV-cache element precision.
    pub kv_dtype: DType,
    /// Fraction of total GPU VRAM reserved for vLLM/SGLang (`gpu_memory_utilization`, default `0.90`).
    pub gpu_memory_utilization: f64,
    /// PagedAttention block size in tokens (default `16`).
    pub block_size: u32,
    /// Chunked prefill step token budget (`max_num_batched_tokens`, default `4096`).
    pub max_num_batched_tokens: u32,
    /// Disables decode CUDA graph capture reserve when true (`--enforce-eager`).
    pub enforce_eager: bool,
    /// Enables Data-Parallel Attention for MLA models (avoids per-rank latent replication).
    pub dp_attention: bool,
}

impl MemoryConfig {
    /// Constructs a default memory configuration using the model's detected weight dtype
    /// and BF16 KV cache.
    #[must_use]
    pub const fn default_for_model(model: &ModelSpec, tp_size: u32) -> Self {
        Self {
            tp_size,
            weight_dtype: model.default_weight_dtype,
            kv_dtype: DType::Bf16,
            gpu_memory_utilization: 0.90,
            block_size: 16,
            max_num_batched_tokens: 4096,
            enforce_eager: false,
            dp_attention: false,
        }
    }

    /// Validates domain constraints for [`MemoryConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`KvfitError::InvalidInput`] if any parameter is outside its valid physical range.
    pub fn validate(&self) -> Result<(), KvfitError> {
        if self.tp_size == 0 || self.tp_size > 8 {
            return Err(KvfitError::InvalidInput {
                field: "tp_size",
                message: "single-node tensor parallelism must be in 1..=8".to_owned(),
            });
        }
        if !self.gpu_memory_utilization.is_finite()
            || self.gpu_memory_utilization <= 0.1
            || self.gpu_memory_utilization > 0.99
        {
            return Err(KvfitError::InvalidInput {
                field: "gpu_memory_utilization",
                message: "gpu_memory_utilization must be in (0.1, 0.99]".to_owned(),
            });
        }
        if self.block_size == 0 || !self.block_size.is_power_of_two() || self.block_size > 128 {
            return Err(KvfitError::InvalidInput {
                field: "block_size",
                message: "block_size must be a power of two in 1..=128".to_owned(),
            });
        }
        if self.max_num_batched_tokens == 0 {
            return Err(KvfitError::InvalidInput {
                field: "max_num_batched_tokens",
                message: "max_num_batched_tokens must be greater than zero".to_owned(),
            });
        }
        Ok(())
    }
}

/// Actionable architecture or hardware diagnostics emitted during memory budgeting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MemoryWarning {
    /// KV heads cannot shard cleanly across `tp_size` ranks, causing per-rank KV replication.
    KvHeadReplication {
        /// Model's native KV head count.
        num_kv_heads: u32,
        /// Configured tensor-parallel degree.
        tp_size: u32,
        /// KV heads stored on each rank after replication.
        heads_per_rank: u32,
    },
    /// MLA compressed latent vectors are replicated on every TP rank under standard TP.
    MlaLatentReplication {
        /// Configured tensor-parallel degree.
        tp_size: u32,
    },
    /// Selected GPU lacks native hardware FP8 KV-cache scaling.
    Fp8KvUnsupported {
        /// Selected GPU name.
        gpu_name: String,
    },
    /// Weights plus runtime reserves exceed usable VRAM budget.
    OutOfMemory {
        /// Bytes required before allocating any KV-cache blocks.
        required_bytes: u64,
        /// Usable VRAM budget (`u * M_GPU`).
        usable_bytes: u64,
    },
}

/// Complete per-GPU PagedAttention memory breakdown and block pool sizing result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryBudget {
    /// True when weights and runtime reserves fit with at least 1 physical KV block.
    pub fits: bool,
    /// Total VRAM per GPU in bytes.
    pub total_vram_bytes: u64,
    /// Usable VRAM budget per GPU (`gpu_memory_utilization * total_vram_bytes`).
    pub usable_vram_bytes: u64,
    /// Model weight footprint per TP rank in bytes.
    pub weights_per_rank_bytes: u64,
    /// Peak chunked-prefill activation scratchpad per rank in bytes.
    pub activations_bytes: u64,
    /// Decode CUDA graph capture reserve per rank in bytes.
    pub cuda_graph_bytes: u64,
    /// CUDA context and PyTorch allocator fragmentation reserve in bytes.
    pub runtime_overhead_bytes: u64,
    /// Remaining VRAM available for the PagedAttention KV-cache pool per rank.
    pub available_kv_bytes: u64,
    /// Exact KV-cache bytes per token per rank across all layers (unbounded by SWA).
    pub kv_bytes_per_token_per_rank: f64,
    /// Exact bytes consumed by one full-model PagedAttention block (`block_size` tokens) per rank.
    pub block_bytes_per_rank: u64,
    /// Total physical KV-cache blocks available per GPU rank.
    pub total_kv_blocks: u64,
    /// Total token capacity across all full-layer KV blocks (`total_kv_blocks * block_size`).
    pub total_kv_token_capacity: u64,
    /// Expected internal fragmentation per active sequence (`(block_size - 1) / 2.0`).
    pub expected_internal_frag_tokens: f64,
    /// PagedAttention block size used for this budget.
    pub block_size: u32,
    /// Configured TP degree.
    pub tp_size: u32,
    /// Structured warnings (KV replication, MLA replication, FP8 support, OOM).
    pub warnings: Vec<MemoryWarning>,
}

impl MemoryBudget {
    /// Computes the exact PagedAttention memory budget for `(model, gpu, cfg)`.
    ///
    /// # Errors
    ///
    /// Returns [`KvfitError::InvalidInput`] if `gpu` or `cfg` fails validation.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn compute(
        model: &ModelSpec,
        gpu: &GpuSpec,
        cfg: &MemoryConfig,
    ) -> Result<Self, KvfitError> {
        gpu.validate()?;
        cfg.validate()?;

        let total_vram_bytes = gpu.vram_bytes();
        let usable_vram_bytes =
            ((total_vram_bytes as f64) * cfg.gpu_memory_utilization).floor() as u64;

        let total_weight_bytes =
            ((model.total_params as f64) * cfg.weight_dtype.weight_bytes_per_param()).ceil();
        // Embeddings/norms replicate small slices across ranks (~2% overhead when TP > 1).
        let tp_replication_factor = if cfg.tp_size > 1 { 1.015 } else { 1.0 };
        let weights_per_rank_bytes =
            ((total_weight_bytes / f64::from(cfg.tp_size)) * tp_replication_factor).ceil() as u64;

        let activations_bytes = estimate_activation_bytes(model, cfg);
        let cuda_graph_bytes = estimate_cuda_graph_bytes(model, cfg);
        let runtime_overhead_bytes = estimate_runtime_overhead_bytes(gpu.vram_gib);

        let fixed_required = weights_per_rank_bytes
            .saturating_add(activations_bytes)
            .saturating_add(cuda_graph_bytes)
            .saturating_add(runtime_overhead_bytes);

        let mut warnings = Vec::new();
        collect_warnings(
            model,
            gpu,
            cfg,
            fixed_required,
            usable_vram_bytes,
            &mut warnings,
        );

        let available_kv_bytes = usable_vram_bytes.saturating_sub(fixed_required);
        let kv_bytes_per_token_per_rank =
            model.kv_bytes_per_token_per_rank(cfg.kv_dtype, cfg.tp_size, cfg.dp_attention);
        let block_bytes_per_rank =
            ((kv_bytes_per_token_per_rank * f64::from(cfg.block_size)).ceil() as u64).max(1);

        let total_kv_blocks = available_kv_bytes / block_bytes_per_rank;
        let total_kv_token_capacity = total_kv_blocks.saturating_mul(u64::from(cfg.block_size));
        let fits = available_kv_bytes >= block_bytes_per_rank && total_kv_blocks > 0;
        let expected_internal_frag_tokens = f64::from(cfg.block_size.saturating_sub(1)) / 2.0;

        Ok(Self {
            fits,
            total_vram_bytes,
            usable_vram_bytes,
            weights_per_rank_bytes,
            activations_bytes,
            cuda_graph_bytes,
            runtime_overhead_bytes,
            available_kv_bytes,
            kv_bytes_per_token_per_rank,
            block_bytes_per_rank,
            total_kv_blocks,
            total_kv_token_capacity,
            expected_internal_frag_tokens,
            block_size: cfg.block_size,
            tp_size: cfg.tp_size,
            warnings,
        })
    }

    /// Physical full-model equivalent KV blocks required by a single sequence of length `seq_len`,
    /// accounting for hybrid/pure SWA layer capping and PagedAttention block rounding.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn blocks_for_sequence(&self, model: &ModelSpec, seq_len: u32) -> u64 {
        if seq_len == 0 {
            return 0;
        }
        let b = self.block_size.max(1);
        let full_blocks = u64::from(seq_len.div_ceil(b));
        let topo = model.window_topology;
        if topo.num_swa_layers == 0 {
            return full_blocks;
        }
        let swa_len = topo.sliding_window.map_or(seq_len, |w| seq_len.min(w));
        let swa_blocks = u64::from(swa_len.div_ceil(b));
        let total_layers = u64::from(topo.total_layers().max(1));
        let weighted = u64::from(topo.num_full_layers) * full_blocks
            + u64::from(topo.num_swa_layers) * swa_blocks;
        weighted.div_ceil(total_layers).max(1)
    }

    /// Maximum static concurrent sequences of length `seq_len` that fit in the KV pool.
    #[must_use]
    pub fn max_static_concurrency(&self, model: &ModelSpec, seq_len: u32) -> u64 {
        let per_seq = self.blocks_for_sequence(model, seq_len);
        if per_seq == 0 {
            return 0;
        }
        self.total_kv_blocks / per_seq
    }
}

fn estimate_activation_bytes(model: &ModelSpec, cfg: &MemoryConfig) -> u64 {
    let c_tok = u64::from(cfg.max_num_batched_tokens);
    let h = u64::from(model.hidden_size);
    let inter = u64::from(model.intermediate_size);
    let v = u64::from(model.vocab_size);
    let tp = u64::from(cfg.tp_size);

    // FP32 output logits buffer for the step (capped at 1024 active output rows during prefill chunks
    // since vLLM only materializes logits for the final token of each sequence in a step).
    let logit_rows = c_tok.min(256);
    let logits_bytes = logit_rows * v * 4;

    // Residual stream + attention QKV/output + SwiGLU intermediate buffers (2 bytes/elem in BF16).
    let mlp_bytes = c_tok * (inter / tp.max(1)) * 4;
    let hidden_bytes = c_tok * h * 8;
    // Floor of 128 MiB for FlashAttention / FlashInfer workspace scratchpad.
    let min_workspace = 128 * 1024 * 1024;
    logits_bytes
        .saturating_add(mlp_bytes)
        .saturating_add(hidden_bytes)
        .max(min_workspace)
}

fn estimate_cuda_graph_bytes(model: &ModelSpec, cfg: &MemoryConfig) -> u64 {
    if cfg.enforce_eager {
        return 0;
    }
    // Empirically ~0.6 GiB for 7B-8B models up to ~1.2 GiB for 70B+ hidden dimensions.
    let base_mib: u64 = 512;
    let scaled_mib = u64::from(model.hidden_size) / 16;
    (base_mib + scaled_mib).min(1280) * 1024 * 1024
}

fn estimate_runtime_overhead_bytes(vram_gib: u32) -> u64 {
    // CUDA context + cuBLAS/cuDNN handles + PyTorch caching allocator fragmentation (~0.8-1.4 GiB).
    if vram_gib <= 32 {
        850 * 1024 * 1024
    } else if vram_gib <= 80 {
        1150 * 1024 * 1024
    } else {
        (1400 * 1024 * 1024).min((u64::from(vram_gib) * GIB) / 20)
    }
}

fn collect_warnings(
    model: &ModelSpec,
    gpu: &GpuSpec,
    cfg: &MemoryConfig,
    fixed_required: u64,
    usable_vram_bytes: u64,
    warnings: &mut Vec<MemoryWarning>,
) {
    if cfg.tp_size > 1 {
        match model.attention {
            AttentionKind::Mla { .. } => {
                if !cfg.dp_attention {
                    warnings.push(MemoryWarning::MlaLatentReplication {
                        tp_size: cfg.tp_size,
                    });
                }
            }
            AttentionKind::Mha { num_heads, .. } => {
                if cfg.tp_size > num_heads || num_heads % cfg.tp_size != 0 {
                    warnings.push(MemoryWarning::KvHeadReplication {
                        num_kv_heads: num_heads,
                        tp_size: cfg.tp_size,
                        heads_per_rank: num_heads.div_ceil(cfg.tp_size),
                    });
                }
            }
            AttentionKind::Gqa { num_kv_heads, .. } => {
                if cfg.tp_size > num_kv_heads || num_kv_heads % cfg.tp_size != 0 {
                    warnings.push(MemoryWarning::KvHeadReplication {
                        num_kv_heads,
                        tp_size: cfg.tp_size,
                        heads_per_rank: num_kv_heads.div_ceil(cfg.tp_size),
                    });
                }
            }
            AttentionKind::Mqa { .. } => {
                warnings.push(MemoryWarning::KvHeadReplication {
                    num_kv_heads: 1,
                    tp_size: cfg.tp_size,
                    heads_per_rank: 1,
                });
            }
        }
    }

    if cfg.kv_dtype == DType::Fp8 && !gpu.supports_fp8_kv {
        warnings.push(MemoryWarning::Fp8KvUnsupported {
            gpu_name: gpu.name.clone(),
        });
    }

    if fixed_required >= usable_vram_bytes {
        warnings.push(MemoryWarning::OutOfMemory {
            required_bytes: fixed_required,
            usable_bytes: usable_vram_bytes,
        });
    }
}
