//! Attention geometry, dtype widths, sliding-window topology, and KV-cache sizing formulas.

use serde::{Deserialize, Serialize};

use crate::error::KvfitError;

/// Numeric precision for model weights or KV-cache storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    /// 32-bit floating point (4 bytes/element).
    Fp32,
    /// 16-bit brain floating point (2 bytes/element).
    Bf16,
    /// IEEE 754 16-bit floating point (2 bytes/element).
    Fp16,
    /// 8-bit floating point E4M3/E5M2 (1 byte/element).
    Fp8,
    /// 8-bit integer quantization (1 byte/element + minor scale overhead).
    Int8,
    /// 4-bit group-128 quantization (AWQ/GPTQ/INT4-g128, including scale/zero-point overhead).
    Int4,
}

impl DType {
    /// Effective bytes per stored model weight parameter, including quantization
    /// scale and zero-point overhead for sub-byte formats (INT4-g128 ~ 0.54 B/param).
    #[must_use]
    pub const fn weight_bytes_per_param(self) -> f64 {
        match self {
            Self::Fp32 => 4.0,
            Self::Bf16 | Self::Fp16 => 2.0,
            Self::Fp8 => 1.0,
            Self::Int8 => 1.04,
            Self::Int4 => 0.54,
        }
    }

    /// Effective bytes per KV-cache element (`2.0` for FP16/BF16, `1.0` for FP8/INT8,
    /// `0.55` for INT4-g128 including per-group scales).
    #[must_use]
    pub const fn kv_bytes_per_element(self) -> f64 {
        match self {
            Self::Fp32 => 4.0,
            Self::Bf16 | Self::Fp16 => 2.0,
            Self::Fp8 | Self::Int8 => 1.0,
            Self::Int4 => 0.55,
        }
    }

    /// Returns the vLLM `--kv-cache-dtype` flag value corresponding to this dtype.
    #[must_use]
    pub const fn vllm_kv_flag(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Fp32 | Self::Bf16 | Self::Fp16 | Self::Int8 | Self::Int4 => "auto",
        }
    }

    /// Parses a dtype string from CLI arguments or Hugging Face config fields.
    ///
    /// # Errors
    ///
    /// Returns [`KvfitError::InvalidInput`] if `raw` is not a recognized dtype alias.
    pub fn parse_str(raw: &str) -> Result<Self, KvfitError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp32" | "float32" => Ok(Self::Fp32),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "fp16" | "float16" | "half" => Ok(Self::Fp16),
            "fp8" | "float8" | "fp8_e4m3" | "fp8_e5m2" | "e4m3" => Ok(Self::Fp8),
            "int8" | "w8a8" | "w8a16" => Ok(Self::Int8),
            "int4" | "awq" | "gptq" | "nf4" | "w4a16" => Ok(Self::Int4),
            _ => Err(KvfitError::InvalidInput {
                field: "dtype",
                message: format!(
                    "unsupported dtype `{raw}` (expected bf16, fp16, fp8, int8, int4, fp32)"
                ),
            }),
        }
    }
}

/// Normalized attention architecture family extracted from `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AttentionKind {
    /// Standard Multi-Head Attention (`num_kv_heads == num_heads`).
    Mha {
        /// Number of query (and KV) heads.
        num_heads: u32,
        /// Per-head projection dimension.
        head_dim: u32,
    },
    /// Grouped-Query Attention (`1 < num_kv_heads < num_heads`).
    Gqa {
        /// Number of query heads.
        num_heads: u32,
        /// Number of key/value heads.
        num_kv_heads: u32,
        /// Per-head projection dimension (explicit `head_dim` when present).
        head_dim: u32,
    },
    /// Multi-Query Attention (`num_kv_heads == 1`).
    Mqa {
        /// Number of query heads.
        num_heads: u32,
        /// Per-head projection dimension.
        head_dim: u32,
    },
    /// DeepSeek Multi-Head Latent Attention (compressed KV latent + decoupled RoPE key).
    Mla {
        /// Number of query heads.
        num_heads: u32,
        /// Compressed KV latent dimension (`kv_lora_rank`, e.g., 512).
        kv_lora_rank: u32,
        /// Decoupled RoPE key head dimension (`qk_rope_head_dim`, e.g., 64).
        qk_rope_head_dim: u32,
        /// Non-RoPE query/key head dimension (`qk_nope_head_dim`, e.g., 128).
        qk_nope_head_dim: u32,
        /// Value head dimension (`v_head_dim`, e.g., 128).
        v_head_dim: u32,
        /// Optional low-rank query compression dimension (`q_lora_rank`, e.g., 1536).
        q_lora_rank: Option<u32>,
    },
}

impl AttentionKind {
    /// Total query attention heads.
    #[must_use]
    pub const fn num_heads(&self) -> u32 {
        match *self {
            Self::Mha { num_heads, .. }
            | Self::Gqa { num_heads, .. }
            | Self::Mqa { num_heads, .. }
            | Self::Mla { num_heads, .. } => num_heads,
        }
    }

    /// Key/value heads for non-MLA models, or `None` for MLA (which caches a shared latent).
    #[must_use]
    pub const fn num_kv_heads(&self) -> Option<u32> {
        match *self {
            Self::Mha { num_heads, .. } => Some(num_heads),
            Self::Gqa { num_kv_heads, .. } => Some(num_kv_heads),
            Self::Mqa { .. } => Some(1),
            Self::Mla { .. } => None,
        }
    }

    /// True if this model uses Multi-Head Latent Attention (DeepSeek-V2/V3/R1).
    #[must_use]
    pub const fn is_mla(&self) -> bool {
        matches!(self, Self::Mla { .. })
    }

    /// Number of KV elements stored per token in a single transformer layer (unsharded total).
    ///
    /// - MHA/GQA/MQA: `2 * H_kv * d_h`
    /// - MLA: `kv_lora_rank + qk_rope_head_dim`
    #[must_use]
    pub const fn kv_elements_per_token_per_layer(&self) -> u64 {
        match *self {
            Self::Mha {
                num_heads,
                head_dim,
            } => 2 * (num_heads as u64) * (head_dim as u64),
            Self::Gqa {
                num_kv_heads,
                head_dim,
                ..
            } => 2 * (num_kv_heads as u64) * (head_dim as u64),
            Self::Mqa { head_dim, .. } => 2 * (head_dim as u64),
            Self::Mla {
                kv_lora_rank,
                qk_rope_head_dim,
                ..
            } => (kv_lora_rank as u64) + (qk_rope_head_dim as u64),
        }
    }

    /// Number of KV elements stored per token per layer on a single tensor-parallel rank.
    ///
    /// - For MHA/GQA/MQA, KV heads are sharded across `tp_size` ranks with replication
    ///   when `tp_size > H_kv` or `H_kv % tp_size != 0`: `H_kv_rank = ceil(H_kv / tp_size)`.
    /// - For MLA, the compressed latent is replicated on every TP rank unless
    ///   `dp_attention` is enabled (which shards tokens across ranks instead).
    #[must_use]
    pub const fn kv_elements_per_token_per_layer_per_rank(
        &self,
        tp_size: u32,
        dp_attention: bool,
    ) -> u64 {
        let tp = if tp_size == 0 { 1 } else { tp_size };
        match *self {
            Self::Mha {
                num_heads,
                head_dim,
            } => {
                let kv_per_rank = num_heads.div_ceil(tp);
                2 * (kv_per_rank as u64) * (head_dim as u64)
            }
            Self::Gqa {
                num_kv_heads,
                head_dim,
                ..
            } => {
                let kv_per_rank = num_kv_heads.div_ceil(tp);
                2 * (kv_per_rank as u64) * (head_dim as u64)
            }
            Self::Mqa { head_dim, .. } => {
                // Single KV head cannot be sharded across TP ranks; replicated on every rank.
                2 * (head_dim as u64)
            }
            Self::Mla {
                kv_lora_rank,
                qk_rope_head_dim,
                ..
            } => {
                let total = (kv_lora_rank as u64) + (qk_rope_head_dim as u64);
                if dp_attention {
                    total.div_ceil(tp as u64)
                } else {
                    total
                }
            }
        }
    }

    /// Short human-readable label for CLI and web UI output.
    #[must_use]
    pub const fn short_label(&self) -> &'static str {
        match self {
            Self::Mha { .. } => "MHA",
            Self::Gqa { .. } => "GQA",
            Self::Mqa { .. } => "MQA",
            Self::Mla { .. } => "MLA",
        }
    }
}

/// Partition of transformer layers between full-context attention and Sliding Window Attention (SWA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerWindowTopology {
    /// Layers whose KV cache grows linearly with sequence length `S`.
    pub num_full_layers: u32,
    /// Layers whose KV cache is capped at `min(S, sliding_window)`.
    pub num_swa_layers: u32,
    /// Sliding window size `W` in tokens, if any SWA layers are present.
    pub sliding_window: Option<u32>,
}

impl LayerWindowTopology {
    /// Total number of decoder transformer layers (`num_full_layers + num_swa_layers`).
    #[must_use]
    pub const fn total_layers(self) -> u32 {
        self.num_full_layers + self.num_swa_layers
    }

    /// Effective sum of cached token-layer slots for a sequence of length `seq_len`:
    /// `L_full * S + L_swa * min(S, W)`.
    #[must_use]
    pub const fn effective_token_layers(self, seq_len: u32) -> u64 {
        let s = seq_len as u64;
        let full = (self.num_full_layers as u64) * s;
        let swa = match self.sliding_window {
            Some(w) if self.num_swa_layers > 0 => {
                let capped = if seq_len < w { seq_len } else { w } as u64;
                (self.num_swa_layers as u64) * capped
            }
            _ => (self.num_swa_layers as u64) * s,
        };
        full + swa
    }
}
