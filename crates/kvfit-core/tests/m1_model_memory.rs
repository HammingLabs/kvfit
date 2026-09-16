//! Hand-verified analytical unit tests across all 7 Hugging Face `config.json` fixtures
//! plus `proptest` mathematical and memory invariants for Milestone M1.

use kvfit_core::hardware::{builtin_gpus, lookup_gpu, GpuSpec};
use kvfit_core::memory::{MemoryBudget, MemoryConfig, MemoryWarning};
use kvfit_core::model::attention::{AttentionKind, DType};
use kvfit_core::model::ModelSpec;
use proptest::prelude::*;

const LLAMA_8B: &str = include_str!("../../../fixtures/configs/llama-3.1-8b-instruct.json");
const LLAMA_70B: &str = include_str!("../../../fixtures/configs/llama-3.3-70b-instruct.json");
const QWEN3_32B: &str = include_str!("../../../fixtures/configs/qwen3-32b.json");
const QWEN3_30B_A3B: &str = include_str!("../../../fixtures/configs/qwen3-30b-a3b.json");
const GEMMA3_27B: &str = include_str!("../../../fixtures/configs/gemma-3-27b-it.json");
const DEEPSEEK_V3: &str = include_str!("../../../fixtures/configs/deepseek-v3.json");
const MISTRAL_7B: &str = include_str!("../../../fixtures/configs/mistral-7b-v0.1.json");

#[test]
fn hand_verified_llama_3_1_8b_exact_math() {
    let m = ModelSpec::from_hf_config_json(LLAMA_8B).expect("Llama-3.1-8B parses");
    assert_eq!(m.num_hidden_layers, 32);
    assert_eq!(
        m.attention,
        AttentionKind::Gqa {
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
        }
    );
    // Exact KV bytes/token (BF16): 2 * 32 * 8 * 128 * 2 = 131,072 bytes (128 KiB)
    assert!((m.kv_bytes_per_token_total(DType::Bf16) - 131_072.0).abs() < f64::EPSILON);
    assert!((m.kv_bytes_per_token_total(DType::Fp8) - 65_536.0).abs() < f64::EPSILON);
    // Exact param count: ~8.03B (8,030,261,248)
    assert_eq!(m.total_params, 8_030_261_248);
    assert_eq!(m.active_params, m.total_params);
}

#[test]
fn hand_verified_llama_3_3_70b_exact_math() {
    let m = ModelSpec::from_hf_config_json(LLAMA_70B).expect("Llama-3.3-70B parses");
    assert_eq!(m.num_hidden_layers, 80);
    assert_eq!(
        m.attention,
        AttentionKind::Gqa {
            num_heads: 64,
            num_kv_heads: 8,
            head_dim: 128,
        }
    );
    // Exact KV bytes/token (BF16): 2 * 80 * 8 * 128 * 2 = 327,680 bytes (320 KiB)
    assert!((m.kv_bytes_per_token_total(DType::Bf16) - 327_680.0).abs() < f64::EPSILON);
    // Per rank at TP=4: 327,680 / 4 = 81,920 bytes
    assert!((m.kv_bytes_per_token_per_rank(DType::Bf16, 4, false) - 81_920.0).abs() < f64::EPSILON);
    assert!(m.total_params > 70_000_000_000 && m.total_params < 71_000_000_000);
}

#[test]
fn hand_verified_qwen3_32b_explicit_head_dim_exact_math() {
    let m = ModelSpec::from_hf_config_json(QWEN3_32B).expect("Qwen3-32B parses");
    assert_eq!(m.hidden_size, 5120);
    assert_eq!(m.num_hidden_layers, 64);
    // Critical: Qwen3-32B uses explicit head_dim=128 even though 5120 / 64 = 80.
    assert_eq!(
        m.attention,
        AttentionKind::Gqa {
            num_heads: 64,
            num_kv_heads: 8,
            head_dim: 128,
        }
    );
    // Exact KV bytes/token (BF16): 2 * 64 * 8 * 128 * 2 = 262,144 bytes (256 KiB)
    assert!((m.kv_bytes_per_token_total(DType::Bf16) - 262_144.0).abs() < f64::EPSILON);
    assert!(m.total_params > 32_500_000_000 && m.total_params < 33_000_000_000);
}

#[test]
fn hand_verified_qwen3_30b_a3b_moe_exact_math() {
    let m = ModelSpec::from_hf_config_json(QWEN3_30B_A3B).expect("Qwen3-30B-A3B parses");
    let moe = m.moe.as_ref().expect("Qwen3-30B-A3B is MoE");
    assert_eq!(moe.num_routed_experts, 128);
    assert_eq!(moe.num_experts_per_tok, 8);
    assert_eq!(moe.num_moe_layers, 48);
    assert_eq!(moe.num_dense_layers, 0);
    // Exact KV bytes/token (BF16): 2 * 48 * 4 * 128 * 2 = 98,304 bytes (96 KiB)
    assert!((m.kv_bytes_per_token_total(DType::Bf16) - 98_304.0).abs() < f64::EPSILON);
    // TP=8 on 4 KV heads must replicate KV heads (1 head/rank) and emit warning.
    assert!((m.kv_bytes_per_token_per_rank(DType::Bf16, 8, false) - 24_576.0).abs() < f64::EPSILON);
    let h100 = lookup_gpu("H100-80GB-SXM").expect("H100 exists");
    let budget = MemoryBudget::compute(&m, &h100, &MemoryConfig::default_for_model(&m, 8))
        .expect("budget computes");
    assert!(budget.warnings.iter().any(|w| matches!(
        w,
        MemoryWarning::KvHeadReplication {
            num_kv_heads: 4,
            tp_size: 8,
            heads_per_rank: 1
        }
    )));
    // Total ~30.5B, Active ~3.3B
    assert!(m.total_params > 30_000_000_000 && m.total_params < 31_000_000_000);
    assert!(m.active_params > 3_100_000_000 && m.active_params < 3_600_000_000);
    // Occupancy check at T=1 equals k=8, and grows toward E=128 at large T.
    assert!((moe.expected_unique_routed_experts(1) - 8.0).abs() < 1e-9);
    assert!(moe.expected_unique_routed_experts(64) > 120.0);
}

#[test]
fn hand_verified_gemma3_27b_hybrid_swa_exact_math() {
    let m = ModelSpec::from_hf_config_json(GEMMA3_27B).expect("Gemma-3-27B parses");
    assert!(m.uses_text_config);
    assert!(m.tie_word_embeddings);
    assert_eq!(m.num_hidden_layers, 62);
    assert_eq!(m.window_topology.num_full_layers, 10);
    assert_eq!(m.window_topology.num_swa_layers, 52);
    assert_eq!(m.window_topology.sliding_window, Some(1024));
    assert_eq!(
        m.attention,
        AttentionKind::Gqa {
            num_heads: 32,
            num_kv_heads: 16,
            head_dim: 128,
        }
    );
    // Per token per layer in BF16: 2 * 16 * 128 * 2 = 8,192 bytes.
    // At S = 8192: 10 * 8192 + 52 * 1024 = 81,920 + 53,248 = 135,168 token-layers
    // Exact sequence KV bytes = 135,168 * 8,192 = 1,107,296,256 bytes.
    let expected_bytes = 135_168.0 * 8_192.0;
    assert!((m.kv_bytes_for_sequence(8192, DType::Bf16) - expected_bytes).abs() < f64::EPSILON);
    // Vision tower accounted for (~417M params) + ~27.0B text = ~27.4B total.
    assert!(m.vision_params > 350_000_000 && m.vision_params < 500_000_000);
    assert!(m.total_params > 27_000_000_000 && m.total_params < 28_000_000_000);
}

#[test]
fn hand_verified_deepseek_v3_mla_moe_exact_math() {
    let m = ModelSpec::from_hf_config_json(DEEPSEEK_V3).expect("DeepSeek-V3 parses");
    assert_eq!(m.num_hidden_layers, 61);
    assert_eq!(m.default_weight_dtype, DType::Fp8);
    assert_eq!(m.num_mtp_layers, 1);
    assert_eq!(
        m.attention,
        AttentionKind::Mla {
            num_heads: 128,
            kv_lora_rank: 512,
            qk_rope_head_dim: 64,
            qk_nope_head_dim: 128,
            v_head_dim: 128,
            q_lora_rank: Some(1536),
        }
    );
    // Exact MLA KV bytes/token (BF16): 61 * (512 + 64) * 2 = 70,272 bytes.
    assert!((m.kv_bytes_per_token_total(DType::Bf16) - 70_272.0).abs() < f64::EPSILON);
    // Standard TP=8 replicates MLA latent on every rank (identical per-rank bytes!).
    assert!((m.kv_bytes_per_token_per_rank(DType::Bf16, 8, false) - 70_272.0).abs() < f64::EPSILON);
    // Naive MHA (2 * 61 * 128 * 128 * 2 = 3,997,696 B) overestimates by 56.89x!
    let naive_mha = 2.0 * 61.0 * 128.0 * 128.0 * 2.0;
    let compression_ratio = naive_mha / m.kv_bytes_per_token_total(DType::Bf16);
    assert!((compression_ratio - (32_768.0 / 576.0)).abs() < 1e-9);

    let moe = m.moe.as_ref().expect("DeepSeek-V3 is MoE");
    assert_eq!(moe.num_routed_experts, 256);
    assert_eq!(moe.num_shared_experts, 1);
    assert_eq!(moe.num_experts_per_tok, 8);
    assert_eq!(moe.num_dense_layers, 3);
    assert_eq!(moe.num_moe_layers, 58);
    // Published DeepSeek-V3 main model: ~671B total, ~37B active.
    assert!(m.total_params > 668_000_000_000 && m.total_params < 675_000_000_000);
    assert!(m.active_params > 36_500_000_000 && m.active_params < 38_500_000_000);

    // Verify MLA replication warning at TP=8 on H200.
    let h200 = lookup_gpu("H200-141GB-SXM").expect("H200 exists");
    let budget = MemoryBudget::compute(&m, &h200, &MemoryConfig::default_for_model(&m, 8))
        .expect("budget computes");
    assert!(budget.fits);
    assert!(budget
        .warnings
        .contains(&MemoryWarning::MlaLatentReplication { tp_size: 8 }));
}

#[test]
fn hand_verified_mistral_7b_pure_swa_exact_math() {
    let m = ModelSpec::from_hf_config_json(MISTRAL_7B).expect("Mistral-7B parses");
    assert_eq!(m.window_topology.num_full_layers, 0);
    assert_eq!(m.window_topology.num_swa_layers, 32);
    assert_eq!(m.window_topology.sliding_window, Some(4096));
    // Pure SWA caps KV memory at W=4096 even at S=16384.
    let kv_at_w = m.kv_bytes_for_sequence(4096, DType::Bf16);
    let kv_at_4w = m.kv_bytes_for_sequence(16_384, DType::Bf16);
    assert!((kv_at_w - kv_at_4w).abs() < f64::EPSILON);
    // 2 * 32 * 8 * 128 * 2 * 4096 = 536,870,912 bytes (512 MiB)
    assert!((kv_at_w - 536_870_912.0).abs() < f64::EPSILON);
    assert!(m.total_params > 7_200_000_000 && m.total_params < 7_300_000_000);
}

#[test]
fn hardware_catalog_contains_all_12_gpus_and_supports_custom_json() {
    let gpus = builtin_gpus();
    assert_eq!(gpus.len(), 12);
    for gpu in &gpus {
        gpu.validate().expect("built-in GPU must be valid");
        let looked_up = lookup_gpu(&gpu.name).expect("built-in GPU must resolve");
        assert_eq!(looked_up.name, gpu.name);
    }
    assert_eq!(
        lookup_gpu("h100").expect("shorthand works").name,
        "H100-80GB-SXM"
    );
    assert_eq!(
        lookup_gpu("4090").expect("shorthand works").name,
        "RTX-4090"
    );

    let custom = r#"{
        "name": "Custom-GPU-96GB",
        "vram_gib": 96,
        "hbm_bw_tb_s": 3.0,
        "bf16_tflops": 800.0,
        "fp8_tflops": 1600.0,
        "interconnect_bw_gb_s": 400.0,
        "interconnect": "nv_link4",
        "supports_fp8_kv": true,
        "indicative_hourly_usd": 2.5
    }"#;
    let parsed = GpuSpec::from_json(custom).expect("custom GPU parses");
    assert_eq!(parsed.vram_gib, 96);
}

#[test]
fn fp8_kv_warning_on_ampere_gpu() {
    let m = ModelSpec::from_hf_config_json(LLAMA_8B).expect("Llama-8B parses");
    let a100 = lookup_gpu("A100-80GB-SXM").expect("A100 exists");
    let mut cfg = MemoryConfig::default_for_model(&m, 1);
    cfg.kv_dtype = DType::Fp8;
    let budget = MemoryBudget::compute(&m, &a100, &cfg).expect("budget computes");
    assert!(budget.warnings.iter().any(|w| matches!(
        w,
        MemoryWarning::Fp8KvUnsupported { gpu_name } if gpu_name == "A100-80GB-SXM"
    )));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn prop_kv_memory_monotonic_in_seq_len_and_dtype(
        s1 in 1_u32..32_768,
        delta in 0_u32..32_768,
        fixture_idx in 0_usize..7,
    ) {
        let fixtures = [LLAMA_8B, LLAMA_70B, QWEN3_32B, QWEN3_30B_A3B, GEMMA3_27B, DEEPSEEK_V3, MISTRAL_7B];
        let model = ModelSpec::from_hf_config_json(fixtures[fixture_idx]).expect("fixture valid");
        let s2 = s1.saturating_add(delta);
        prop_assert!(model.kv_bytes_for_sequence(s2, DType::Bf16) >= model.kv_bytes_for_sequence(s1, DType::Bf16));
        prop_assert!(model.kv_bytes_for_sequence(s1, DType::Bf16) >= model.kv_bytes_for_sequence(s1, DType::Fp8));
        prop_assert!(model.kv_bytes_for_sequence(s1, DType::Fp8) >= model.kv_bytes_for_sequence(s1, DType::Int4));
    }

    #[test]
    fn prop_pure_swa_ceiling_invariant(
        window in 256_u32..8192,
        layers in 1_u32..64,
        kv_heads in 1_u32..16,
    ) {
        let raw = format!(r#"{{
            "model_type": "mistral",
            "hidden_size": {},
            "intermediate_size": 4096,
            "num_hidden_layers": {layers},
            "num_attention_heads": {},
            "num_key_value_heads": {kv_heads},
            "head_dim": 128,
            "vocab_size": 32000,
            "sliding_window": {window}
        }}"#, kv_heads * 2 * 128, kv_heads * 2);
        let model = ModelSpec::from_hf_config_json(&raw).expect("synthetic SWA valid");
        let at_w = model.kv_bytes_for_sequence(window, DType::Bf16);
        let at_4w = model.kv_bytes_for_sequence(window * 4, DType::Bf16);
        prop_assert!((at_w - at_4w).abs() < f64::EPSILON);
    }

    #[test]
    fn prop_mla_compression_and_tp_replication_invariant(
        num_heads in prop::sample::select(vec![16_u32, 32, 64, 128]),
        layers in 1_u32..80,
        tp_size in prop::sample::select(vec![1_u32, 2, 4, 8]),
    ) {
        let raw = format!(r#"{{
            "model_type": "deepseek_v3",
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_hidden_layers": {layers},
            "num_attention_heads": {num_heads},
            "vocab_size": 64000,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "qk_nope_head_dim": 128,
            "v_head_dim": 128
        }}"#);
        let model = ModelSpec::from_hf_config_json(&raw).expect("synthetic MLA valid");
        let expected = f64::from(layers) * 576.0 * 2.0;
        prop_assert!((model.kv_bytes_per_token_total(DType::Bf16) - expected).abs() < f64::EPSILON);
        // Standard TP replicates MLA latent across every rank.
        prop_assert!((model.kv_bytes_per_token_per_rank(DType::Bf16, tp_size, false) - expected).abs() < f64::EPSILON);
    }

    #[test]
    fn prop_json_round_trip_and_zero_panic_memory_budget(
        fixture_idx in 0_usize..7,
        gpu_idx in 0_usize..12,
        tp_size in prop::sample::select(vec![1_u32, 2, 4, 8]),
        util in 0.5_f64..0.96,
        seq_len in 64_u32..16_384,
    ) {
        let fixtures = [LLAMA_8B, LLAMA_70B, QWEN3_32B, QWEN3_30B_A3B, GEMMA3_27B, DEEPSEEK_V3, MISTRAL_7B];
        let model = ModelSpec::from_hf_config_json(fixtures[fixture_idx]).expect("fixture valid");
        let gpus = builtin_gpus();
        let gpu = &gpus[gpu_idx];
        let mut cfg = MemoryConfig::default_for_model(&model, tp_size);
        cfg.gpu_memory_utilization = util;
        let budget = MemoryBudget::compute(&model, gpu, &cfg).expect("budget computes");

        let json = serde_json::to_string(&budget).expect("serializes");
        let decoded: MemoryBudget = serde_json::from_str(&json).expect("deserializes");
        prop_assert_eq!(budget.total_kv_blocks, decoded.total_kv_blocks);
        prop_assert_eq!(budget.fits, decoded.fits);

        let conc = budget.max_static_concurrency(&model, seq_len);
        if !budget.fits {
            prop_assert_eq!(conc, 0);
        }
    }

    #[test]
    fn prop_parser_never_panics_on_arbitrary_strings(input in "\\PC{0,256}") {
        let _ = ModelSpec::from_hf_config_json(&input);
    }
}
