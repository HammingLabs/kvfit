//! Raw Hugging Face `config.json` deserialization structs covering dense, MoE,
//! multimodal `text_config`, sliding-window, and DeepSeek MLA variants.

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub(crate) struct RawHfConfig {
    pub model_type: Option<String>,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub text_config: Option<Box<RawHfConfig>>,
    pub vision_config: Option<RawVisionConfig>,
    pub quantization_config: Option<RawQuantizationConfig>,
    pub torch_dtype: Option<String>,
    pub dtype: Option<String>,

    // Core transformer geometry
    pub hidden_size: Option<u32>,
    pub intermediate_size: Option<u32>,
    pub num_hidden_layers: Option<u32>,
    pub num_attention_heads: Option<u32>,
    pub num_key_value_heads: Option<u32>,
    pub head_dim: Option<u32>,
    pub vocab_size: Option<u32>,
    pub max_position_embeddings: Option<u32>,
    pub tie_word_embeddings: Option<bool>,
    pub attention_bias: Option<bool>,

    // Sliding Window Attention (Mistral, Gemma-2/3, Qwen)
    pub sliding_window: Option<u32>,
    pub use_sliding_window: Option<bool>,
    pub sliding_window_pattern: Option<u32>,
    pub max_window_layers: Option<u32>,
    pub layer_types: Option<Vec<String>>,

    // DeepSeek Multi-Head Latent Attention (MLA)
    pub kv_lora_rank: Option<u32>,
    pub q_lora_rank: Option<u32>,
    pub qk_rope_head_dim: Option<u32>,
    pub qk_nope_head_dim: Option<u32>,
    pub v_head_dim: Option<u32>,

    // Sparse MoE (Mixtral, Qwen3-MoE, DeepSeek-V2/V3, Llama-4)
    pub num_local_experts: Option<u32>,
    pub num_experts: Option<u32>,
    pub n_routed_experts: Option<u32>,
    pub n_shared_experts: Option<u32>,
    pub num_experts_per_tok: Option<u32>,
    pub moe_intermediate_size: Option<u32>,
    pub first_k_dense_replace: Option<u32>,
    pub moe_layer_freq: Option<u32>,
    pub decoder_sparse_step: Option<u32>,
    pub interleave_moe_layer_step: Option<u32>,
    pub mlp_only_layers: Option<Vec<u32>>,

    // Multi-Token Prediction (DeepSeek-V3/R1)
    pub num_nextn_predict_layers: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct RawVisionConfig {
    pub hidden_size: Option<u32>,
    pub intermediate_size: Option<u32>,
    pub num_hidden_layers: Option<u32>,
    pub num_channels: Option<u32>,
    pub patch_size: Option<u32>,
    pub image_size: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct RawQuantizationConfig {
    pub quant_method: Option<String>,
    pub bits: Option<u32>,
    pub fmt: Option<String>,
}
