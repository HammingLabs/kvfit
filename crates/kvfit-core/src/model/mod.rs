//! Hugging Face `config.json` parser and normalized [`ModelSpec`] representation.

pub mod attention;
pub mod config;
pub mod moe;

use serde::{Deserialize, Serialize};

use crate::error::KvfitError;
use attention::{AttentionKind, DType, LayerWindowTopology};
use config::{RawHfConfig, RawQuantizationConfig, RawVisionConfig};
use moe::MoeConfig;

/// Canonical architectural specification parsed from a Hugging Face `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    /// Model type string (e.g., `llama`, `qwen3`, `qwen3_moe`, `gemma3`, `deepseek_v3`, `mistral`).
    pub model_type: String,
    /// Declared Hugging Face architecture classes.
    pub architectures: Vec<String>,
    /// True when decoder geometry was unwrapped from a multimodal `text_config` block.
    pub uses_text_config: bool,
    /// Transformer hidden dimension (`d_model`).
    pub hidden_size: u32,
    /// Dense FFN intermediate dimension.
    pub intermediate_size: u32,
    /// Total decoder transformer layers (`L`).
    pub num_hidden_layers: u32,
    /// Vocabulary size (`V`).
    pub vocab_size: u32,
    /// Native maximum context length (`max_position_embeddings`).
    pub max_position_embeddings: u32,
    /// Whether input token embeddings and LM head share weights.
    pub tie_word_embeddings: bool,
    /// Normalized attention architecture (MHA, GQA, MQA, or MLA).
    pub attention: AttentionKind,
    /// Full-attention vs. sliding-window layer split.
    pub window_topology: LayerWindowTopology,
    /// Sparse MoE topology if this model uses routed experts.
    pub moe: Option<MoeConfig>,
    /// Default weight dtype inferred from `quantization_config` or `torch_dtype`.
    pub default_weight_dtype: DType,
    /// Total model parameters across all weights (including routed experts and vision tower if present).
    pub total_params: u64,
    /// Active parameters evaluated per token (excluding inactive MoE experts and vision tower).
    pub active_params: u64,
    /// Active non-embedding parameters used in linear-layer GEMM FLOPs (`2 * T * N_active_non_embed`).
    pub active_non_embed_params: u64,
    /// Total routed MoE expert parameters (used for step HBM occupancy scaling).
    pub moe_routed_params: u64,
    /// Vision encoder parameters if `vision_config` is present.
    pub vision_params: u64,
    /// Number of auxiliary multi-token prediction layers declared (e.g., DeepSeek-V3 `num_nextn_predict_layers`).
    pub num_mtp_layers: u32,
}

impl ModelSpec {
    /// Parses a raw Hugging Face `config.json` string into a normalized [`ModelSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`KvfitError::InvalidJson`] if `raw_json` is malformed JSON, or
    /// [`KvfitError::InvalidConfig`] if required transformer geometry fields are missing or zero.
    pub fn from_hf_config_json(raw_json: &str) -> Result<Self, KvfitError> {
        let root: RawHfConfig = serde_json::from_str(raw_json)?;
        let architectures = root.architectures.clone();
        let top_model_type = root.model_type.clone();
        let top_quant = root.quantization_config.as_ref();
        let top_dtype = root.torch_dtype.as_deref().or(root.dtype.as_deref());
        let vision_params = root
            .vision_config
            .as_ref()
            .map_or(0, estimate_vision_params);

        let uses_text_config = root.text_config.is_some();
        let text = root.text_config.as_deref().unwrap_or(&root);

        let model_type = top_model_type
            .or_else(|| text.model_type.clone())
            .ok_or_else(|| KvfitError::InvalidConfig {
                message: "missing string field `model_type`".to_owned(),
            })?;

        let hidden_size = require_positive(text.hidden_size, "hidden_size")?;
        let intermediate_size = require_positive(text.intermediate_size, "intermediate_size")?;
        let num_hidden_layers = require_positive(text.num_hidden_layers, "num_hidden_layers")?;
        let num_attention_heads =
            require_positive(text.num_attention_heads, "num_attention_heads")?;
        let vocab_size = require_positive(text.vocab_size, "vocab_size")?;
        let max_position_embeddings = text.max_position_embeddings.unwrap_or(4096).max(1);

        let tie_word_embeddings = text.tie_word_embeddings.unwrap_or_else(|| {
            // Hugging Face Gemma/Gemma2/Gemma3 tie input embeddings and LM head by default.
            let lower = model_type.to_ascii_lowercase();
            lower.starts_with("gemma")
        });

        let attention = parse_attention(text, hidden_size, num_attention_heads)?;
        let window_topology = parse_window_topology(text, &model_type, num_hidden_layers);
        let moe = parse_moe(text, num_hidden_layers, intermediate_size)?;

        let quant = text.quantization_config.as_ref().or(top_quant);
        let dtype_str = text
            .torch_dtype
            .as_deref()
            .or(text.dtype.as_deref())
            .or(top_dtype);
        let default_weight_dtype = infer_default_weight_dtype(quant, dtype_str);

        let param_counts = compute_param_counts(
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            vocab_size,
            tie_word_embeddings,
            text.attention_bias.unwrap_or(false),
            &attention,
            moe.as_ref(),
            vision_params,
        );

        Ok(Self {
            model_type,
            architectures,
            uses_text_config,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            vocab_size,
            max_position_embeddings,
            tie_word_embeddings,
            attention,
            window_topology,
            moe,
            default_weight_dtype,
            total_params: param_counts.total,
            active_params: param_counts.active,
            active_non_embed_params: param_counts.active_non_embed,
            moe_routed_params: param_counts.moe_routed,
            vision_params,
            num_mtp_layers: text.num_nextn_predict_layers.unwrap_or(0),
        })
    }

    /// Exact total (unsharded) KV-cache bytes for a single token across all layers
    /// (treating every layer as active; for sequences longer than `sliding_window`,
    /// prefer [`Self::kv_bytes_for_sequence`]).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn kv_bytes_per_token_total(&self, kv_dtype: DType) -> f64 {
        let elements_per_layer = self.attention.kv_elements_per_token_per_layer();
        let total_elements = elements_per_layer * u64::from(self.num_hidden_layers);
        (total_elements as f64) * kv_dtype.kv_bytes_per_element()
    }

    /// Exact per-TP-rank KV-cache bytes per token across all layers (before SWA capping).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn kv_bytes_per_token_per_rank(
        &self,
        kv_dtype: DType,
        tp_size: u32,
        dp_attention: bool,
    ) -> f64 {
        let elements_per_layer = self
            .attention
            .kv_elements_per_token_per_layer_per_rank(tp_size, dp_attention);
        let total_elements = elements_per_layer * u64::from(self.num_hidden_layers);
        (total_elements as f64) * kv_dtype.kv_bytes_per_element()
    }

    /// Exact total (unsharded) KV-cache bytes required by one sequence of length `seq_len`,
    /// accounting for full-attention vs. sliding-window layer capping and MLA compression.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn kv_bytes_for_sequence(&self, seq_len: u32, kv_dtype: DType) -> f64 {
        let token_layers = self.window_topology.effective_token_layers(seq_len);
        let elements = token_layers * self.attention.kv_elements_per_token_per_layer();
        (elements as f64) * kv_dtype.kv_bytes_per_element()
    }

    /// Exact per-TP-rank KV-cache bytes required by one sequence of length `seq_len`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn kv_bytes_for_sequence_per_rank(
        &self,
        seq_len: u32,
        kv_dtype: DType,
        tp_size: u32,
        dp_attention: bool,
    ) -> f64 {
        let token_layers = self.window_topology.effective_token_layers(seq_len);
        let elements = token_layers
            * self
                .attention
                .kv_elements_per_token_per_layer_per_rank(tp_size, dp_attention);
        (elements as f64) * kv_dtype.kv_bytes_per_element()
    }
}

fn require_positive(value: Option<u32>, field: &str) -> Result<u32, KvfitError> {
    match value {
        Some(v) if v > 0 => Ok(v),
        Some(_) => Err(KvfitError::InvalidConfig {
            message: format!("field `{field}` must be greater than zero"),
        }),
        None => Err(KvfitError::InvalidConfig {
            message: format!("missing required integer field `{field}`"),
        }),
    }
}

fn parse_attention(
    text: &RawHfConfig,
    hidden_size: u32,
    num_heads: u32,
) -> Result<AttentionKind, KvfitError> {
    if let Some(kv_lora_rank) = text.kv_lora_rank.filter(|&v| v > 0) {
        let rope_dim = text.qk_rope_head_dim.unwrap_or(64);
        let nope_dim = text.qk_nope_head_dim.unwrap_or(128);
        let v_head_dim = text.v_head_dim.unwrap_or(128);
        return Ok(AttentionKind::Mla {
            num_heads,
            kv_lora_rank,
            qk_rope_head_dim: rope_dim,
            qk_nope_head_dim: nope_dim,
            v_head_dim,
            q_lora_rank: text.q_lora_rank.filter(|&v| v > 0),
        });
    }

    let head_dim = match text.head_dim {
        Some(d) if d > 0 => d,
        Some(_) => {
            return Err(KvfitError::InvalidConfig {
                message: "field `head_dim` must be greater than zero".to_owned(),
            });
        }
        None => {
            if hidden_size % num_heads != 0 {
                return Err(KvfitError::InvalidConfig {
                    message: format!(
                        "`hidden_size` ({hidden_size}) is not divisible by `num_attention_heads` ({num_heads}) and `head_dim` is omitted"
                    ),
                });
            }
            hidden_size / num_heads
        }
    };

    let num_kv_heads = text.num_key_value_heads.unwrap_or(num_heads);
    if num_kv_heads == 0 || num_kv_heads > num_heads {
        return Err(KvfitError::InvalidConfig {
            message: format!("`num_key_value_heads` ({num_kv_heads}) must be in 1..={num_heads}"),
        });
    }

    if num_kv_heads == 1 {
        Ok(AttentionKind::Mqa {
            num_heads,
            head_dim,
        })
    } else if num_kv_heads < num_heads {
        Ok(AttentionKind::Gqa {
            num_heads,
            num_kv_heads,
            head_dim,
        })
    } else {
        Ok(AttentionKind::Mha {
            num_heads,
            head_dim,
        })
    }
}

fn parse_window_topology(
    text: &RawHfConfig,
    model_type: &str,
    num_hidden_layers: u32,
) -> LayerWindowTopology {
    let explicit_disabled = text.use_sliding_window == Some(false);
    let sliding_window = if explicit_disabled {
        None
    } else {
        text.sliding_window.filter(|&w| w > 0)
    };

    let Some(window) = sliding_window else {
        return LayerWindowTopology {
            num_full_layers: num_hidden_layers,
            num_swa_layers: 0,
            sliding_window: None,
        };
    };

    if let Some(layer_types) = &text.layer_types {
        if layer_types.len() == num_hidden_layers as usize {
            let mut full = 0_u32;
            let mut swa = 0_u32;
            for lt in layer_types {
                if lt.to_ascii_lowercase().contains("sliding") {
                    swa += 1;
                } else {
                    full += 1;
                }
            }
            return LayerWindowTopology {
                num_full_layers: full,
                num_swa_layers: swa,
                sliding_window: if swa > 0 { Some(window) } else { None },
            };
        }
    }

    if let Some(pattern) = text.sliding_window_pattern.filter(|&p| p > 1) {
        // Gemma-3 convention: every `pattern`-th layer (1-indexed: pattern, 2*pattern, ...) is full attention.
        let num_full_layers = num_hidden_layers / pattern;
        let num_swa_layers = num_hidden_layers - num_full_layers;
        return LayerWindowTopology {
            num_full_layers,
            num_swa_layers,
            sliding_window: Some(window),
        };
    }

    let lower = model_type.to_ascii_lowercase();
    if lower.starts_with("gemma3") {
        let num_full_layers = num_hidden_layers / 6;
        return LayerWindowTopology {
            num_full_layers,
            num_swa_layers: num_hidden_layers - num_full_layers,
            sliding_window: Some(window),
        };
    }

    if lower.starts_with("gemma2") {
        // Gemma-2 alternates SWA (even 0-indexed) and full attention (odd 0-indexed).
        let num_full_layers = num_hidden_layers / 2;
        return LayerWindowTopology {
            num_full_layers,
            num_swa_layers: num_hidden_layers - num_full_layers,
            sliding_window: Some(window),
        };
    }

    if let Some(max_window_layers) = text.max_window_layers {
        if max_window_layers < num_hidden_layers {
            // Qwen2 convention: bottom `max_window_layers` are full attention, upper layers are SWA.
            return LayerWindowTopology {
                num_full_layers: max_window_layers,
                num_swa_layers: num_hidden_layers - max_window_layers,
                sliding_window: Some(window),
            };
        }
    }

    // Pure sliding window (e.g., Mistral-7B-v0.1).
    LayerWindowTopology {
        num_full_layers: 0,
        num_swa_layers: num_hidden_layers,
        sliding_window: Some(window),
    }
}

fn parse_moe(
    text: &RawHfConfig,
    num_hidden_layers: u32,
    dense_intermediate_size: u32,
) -> Result<Option<MoeConfig>, KvfitError> {
    let routed = text
        .n_routed_experts
        .or(text.num_local_experts)
        .or(text.num_experts)
        .filter(|&e| e > 1);

    let Some(num_routed_experts) = routed else {
        return Ok(None);
    };

    let num_experts_per_tok = text.num_experts_per_tok.unwrap_or(2);
    if num_experts_per_tok == 0 || num_experts_per_tok > num_routed_experts {
        return Err(KvfitError::InvalidConfig {
            message: format!(
                "`num_experts_per_tok` ({num_experts_per_tok}) must be in 1..={num_routed_experts}"
            ),
        });
    }

    let num_shared_experts = text.n_shared_experts.unwrap_or(0);
    let moe_intermediate_size = text
        .moe_intermediate_size
        .unwrap_or(dense_intermediate_size);

    let first_k_dense = text.first_k_dense_replace.unwrap_or(0);
    let step = text
        .interleave_moe_layer_step
        .or(text.decoder_sparse_step)
        .or(text.moe_layer_freq)
        .unwrap_or(1)
        .max(1);
    let mlp_only = text.mlp_only_layers.as_deref().unwrap_or(&[]);

    let mut num_moe_layers = 0_u32;
    let mut num_dense_layers = 0_u32;
    for layer_idx in 0..num_hidden_layers {
        let is_dense = layer_idx < first_k_dense
            || mlp_only.contains(&layer_idx)
            || (step > 1 && (layer_idx + 1) % step != 0);
        if is_dense {
            num_dense_layers += 1;
        } else {
            num_moe_layers += 1;
        }
    }

    Ok(Some(MoeConfig {
        num_routed_experts,
        num_experts_per_tok,
        num_shared_experts,
        moe_intermediate_size,
        num_moe_layers,
        num_dense_layers,
    }))
}

fn infer_default_weight_dtype(
    quant: Option<&RawQuantizationConfig>,
    dtype_str: Option<&str>,
) -> DType {
    if let Some(q) = quant {
        let method = q
            .quant_method
            .as_deref()
            .unwrap_or_default()
            .to_ascii_lowercase();
        if method.contains("fp8") || q.fmt.as_deref().is_some_and(|f| f.contains("e4m3")) {
            return DType::Fp8;
        }
        if method.contains("awq") || method.contains("gptq") || q.bits == Some(4) {
            return DType::Int4;
        }
        if q.bits == Some(8) {
            return DType::Int8;
        }
    }

    if let Some(raw) = dtype_str {
        if let Ok(dt) = DType::parse_str(raw) {
            return dt;
        }
    }

    DType::Bf16
}

struct ParamCounts {
    total: u64,
    active: u64,
    active_non_embed: u64,
    moe_routed: u64,
}

fn attention_params_per_layer(h: u64, attention: &AttentionKind, attention_bias: bool) -> u64 {
    match *attention {
        AttentionKind::Mha {
            num_heads,
            head_dim,
        } => {
            let q = u64::from(num_heads) * u64::from(head_dim);
            let proj = 4 * h * q;
            let bias = if attention_bias { 3 * q + h } else { 0 };
            proj + bias
        }
        AttentionKind::Gqa {
            num_heads,
            num_kv_heads,
            head_dim,
        } => {
            let q = u64::from(num_heads) * u64::from(head_dim);
            let kv = u64::from(num_kv_heads) * u64::from(head_dim);
            let proj = 2 * h * q + 2 * h * kv;
            let bias = if attention_bias { q + 2 * kv + h } else { 0 };
            proj + bias
        }
        AttentionKind::Mqa {
            num_heads,
            head_dim,
        } => {
            let q = u64::from(num_heads) * u64::from(head_dim);
            let kv = u64::from(head_dim);
            let proj = 2 * h * q + 2 * h * kv;
            let bias = if attention_bias { q + 2 * kv + h } else { 0 };
            proj + bias
        }
        AttentionKind::Mla {
            num_heads,
            kv_lora_rank,
            qk_rope_head_dim,
            qk_nope_head_dim,
            v_head_dim,
            q_lora_rank,
        } => {
            let nh = u64::from(num_heads);
            let dc = u64::from(kv_lora_rank);
            let dr = u64::from(qk_rope_head_dim);
            let dn = u64::from(qk_nope_head_dim);
            let dv = u64::from(v_head_dim);

            let q_params = match q_lora_rank {
                Some(rq) => {
                    let rq = u64::from(rq);
                    h * rq + rq + rq * nh * (dn + dr)
                }
                None => h * nh * (dn + dr),
            };
            let kv_a = h * (dc + dr) + dc;
            let kv_b = dc * nh * (dn + dv);
            let o_proj = (nh * dv) * h;
            q_params + kv_a + kv_b + o_proj
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_param_counts(
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    vocab_size: u32,
    tie_word_embeddings: bool,
    attention_bias: bool,
    attention: &AttentionKind,
    moe: Option<&MoeConfig>,
    vision_params: u64,
) -> ParamCounts {
    let h = u64::from(hidden_size);
    let inter = u64::from(intermediate_size);
    let v = u64::from(vocab_size);
    let layers = u64::from(num_hidden_layers);

    let embed_params = v * h;
    let lm_head_params = if tie_word_embeddings { 0 } else { v * h };
    let final_norm = h;

    let attn_per_layer = attention_params_per_layer(h, attention, attention_bias);
    let norms_per_layer = 2 * h;
    let total_attn_and_norms = layers * (attn_per_layer + norms_per_layer);

    let (total_ffn, active_ffn, moe_routed) = if let Some(m) = moe {
        let dense_layers = u64::from(m.num_dense_layers);
        let moe_layers = u64::from(m.num_moe_layers);
        let routed_e = u64::from(m.num_routed_experts);
        let active_k = u64::from(m.num_experts_per_tok);
        let shared_e = u64::from(m.num_shared_experts);
        let moe_inter = u64::from(m.moe_intermediate_size);

        let dense_ffn = dense_layers * 3 * h * inter;
        let router = moe_layers * h * routed_e;
        let expert_size = 3 * h * moe_inter;
        let routed_total = moe_layers * routed_e * expert_size;
        let routed_active = moe_layers * active_k * expert_size;
        let shared_total = moe_layers * shared_e * expert_size;

        (
            dense_ffn + router + routed_total + shared_total,
            dense_ffn + router + routed_active + shared_total,
            routed_total,
        )
    } else {
        let ffn = layers * 3 * h * inter;
        (ffn, ffn, 0)
    };

    let active_non_embed = total_attn_and_norms + active_ffn + final_norm;
    let active = embed_params + lm_head_params + active_non_embed;
    let total = embed_params
        + lm_head_params
        + total_attn_and_norms
        + total_ffn
        + final_norm
        + vision_params;

    ParamCounts {
        total,
        active,
        active_non_embed,
        moe_routed,
    }
}

fn estimate_vision_params(v: &RawVisionConfig) -> u64 {
    let Some(h) = v.hidden_size.map(u64::from) else {
        return 0;
    };
    let inter = u64::from(
        v.intermediate_size
            .unwrap_or(v.hidden_size.unwrap_or(0) * 4),
    );
    let layers = u64::from(v.num_hidden_layers.unwrap_or(0));
    let channels = u64::from(v.num_channels.unwrap_or(3));
    let patch = u64::from(v.patch_size.unwrap_or(14));
    let image = u64::from(v.image_size.unwrap_or(224));

    let patch_embed = channels * patch * patch * h;
    let num_patches = (image / patch.max(1)).pow(2);
    let pos_embed = num_patches * h;
    // Standard ViT/SigLIP block: 4*h^2 attention + 2*h*inter MLP + layer norms
    let per_layer = 4 * h * h + 2 * h * inter + 4 * h;
    patch_embed + pos_embed + layers * per_layer + 2 * h
}
