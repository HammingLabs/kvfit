//! M2 verification suite: roofline, Kingman/Little's Law, continuous-batching DES invariants,
//! calibration recovery, serving flag synthesis, and block-aligned radix-tree prefix auditing.

use kvfit_core::hardware::{lookup_gpu, CalibrationProfile};
use kvfit_core::memory::{MemoryBudget, MemoryConfig};
use kvfit_core::model::ModelSpec;
use kvfit_core::prefix::{audit_text_prompts, evaluate_prefix_mismatch};
use kvfit_core::queueing::{analyze_queueing, QueueRegime, SlaSpec, WorkloadSpec};
use kvfit_core::roofline::{fit_calibration, CalibrationObservation, RooflineModel};
use kvfit_core::sim::arrivals::ArrivalProcess;
use kvfit_core::sim::{run_simulation, SimConfig};
use kvfit_core::{analyze, SizingRequest};
use proptest::prelude::*;

const LLAMA_8B: &str = include_str!("../../../fixtures/configs/llama-3.1-8b-instruct.json");
const QWEN3_32B: &str = include_str!("../../../fixtures/configs/qwen3-32b.json");
const QWEN3_30B_A3B: &str = include_str!("../../../fixtures/configs/qwen3-30b-a3b.json");
const DEEPSEEK_V3: &str = include_str!("../../../fixtures/configs/deepseek-v3.json");

#[test]
fn des_is_bit_identical_across_repeated_seeded_runs() {
    let model = ModelSpec::from_hf_config_json(QWEN3_32B).expect("Qwen3-32B parses");
    let gpu = lookup_gpu("H100-80GB-SXM").expect("H100 exists");
    let mem_cfg = MemoryConfig::default_for_model(&model, 1);
    let budget = MemoryBudget::compute(&model, &gpu, &mem_cfg).expect("budget computes");
    let roofline = RooflineModel::new(
        &model,
        &gpu,
        &mem_cfg,
        &budget,
        &CalibrationProfile::default(),
    )
    .expect("roofline builds");

    let workload = WorkloadSpec {
        prompt_tokens_mean: 2048,
        prompt_tokens_cv: 0.4,
        output_tokens_mean: 256,
        output_tokens_cv: 0.3,
        rps: 3.5,
        arrival_cv2: 4.0,
        prefix_hit_rate: 0.5,
        max_model_len: Some(16_384),
    };
    let cfg = SimConfig {
        num_requests: 600,
        warmup_requests: 50,
        max_num_seqs: 128,
        enable_prefix_caching: true,
        seed: 777,
    };

    let run1 = run_simulation(
        &model,
        &mem_cfg,
        &budget,
        &roofline,
        &workload,
        &ArrivalProcess::BurstyGamma { cv2: 4.0 },
        SlaSpec::default(),
        &cfg,
    )
    .expect("run 1 succeeds");
    let run2 = run_simulation(
        &model,
        &mem_cfg,
        &budget,
        &roofline,
        &workload,
        &ArrivalProcess::BurstyGamma { cv2: 4.0 },
        SlaSpec::default(),
        &cfg,
    )
    .expect("run 2 succeeds");

    assert_eq!(run1, run2);
}

#[test]
fn calibration_fitter_recovers_injected_roofline_parameters() {
    let model = ModelSpec::from_hf_config_json(QWEN3_32B).expect("Qwen3-32B parses");
    let gpu = lookup_gpu("H100-80GB-SXM").expect("H100 exists");
    let mem_cfg = MemoryConfig::default_for_model(&model, 1);
    let budget = MemoryBudget::compute(&model, &gpu, &mem_cfg).expect("budget computes");

    let injected = CalibrationProfile {
        eta_c: 0.64,
        eta_m: 0.78,
        t_sched_ms: 0.50,
        smooth_max_p: None,
        calibrated: true,
        source_note: None,
    };
    let truth = RooflineModel::new(&model, &gpu, &mem_cfg, &budget, &injected)
        .expect("truth roofline builds");

    let obs = CalibrationObservation {
        short_prompt_tokens: 128,
        short_decode_tpot_ms: truth.steady_decode_step_ms(1, 160),
        long_prompt_tokens: 4096,
        long_prefill_ttft_ms: truth.isolated_prefill_ms(0, 4096, mem_cfg.max_num_batched_tokens),
        batch_size: 16,
        batch_context_tokens: 512,
        batch_decode_tpot_ms: truth.steady_decode_step_ms(16, 512),
    };

    let fitted = fit_calibration(
        &model,
        &gpu,
        &mem_cfg,
        &budget,
        obs,
        Some("unit-test".to_owned()),
    )
    .expect("fit succeeds");

    let err_c = (fitted.eta_c - injected.eta_c).abs() / injected.eta_c;
    let err_m = (fitted.eta_m - injected.eta_m).abs() / injected.eta_m;
    assert!(
        err_c <= 0.05,
        "eta_c recovery error {:.2}% > 5% (fitted={}, truth={})",
        err_c * 100.0,
        fitted.eta_c,
        injected.eta_c
    );
    assert!(
        err_m <= 0.05,
        "eta_m recovery error {:.2}% > 5% (fitted={}, truth={})",
        err_m * 100.0,
        fitted.eta_m,
        injected.eta_m
    );
    assert!(fitted.calibrated);
}

#[test]
fn calibration_fitter_recovers_moe_high_sched_overhead_parameters() {
    let model = ModelSpec::from_hf_config_json(QWEN3_30B_A3B).expect("Qwen3-30B-A3B parses");
    let gpu = lookup_gpu("A100-80GB-SXM").expect("A100 exists");
    let mem_cfg = MemoryConfig::default_for_model(&model, 1);
    let budget = MemoryBudget::compute(&model, &gpu, &mem_cfg).expect("budget computes");

    let injected = CalibrationProfile {
        eta_c: 0.48,
        eta_m: 0.74,
        t_sched_ms: 3.40,
        smooth_max_p: None,
        calibrated: true,
        source_note: None,
    };
    let truth = RooflineModel::new(&model, &gpu, &mem_cfg, &budget, &injected)
        .expect("truth roofline builds");

    let obs = CalibrationObservation {
        short_prompt_tokens: 128,
        short_decode_tpot_ms: truth.steady_decode_step_ms(1, 160),
        long_prompt_tokens: 2048,
        long_prefill_ttft_ms: truth.isolated_prefill_ms(0, 2048, mem_cfg.max_num_batched_tokens),
        batch_size: 16,
        batch_context_tokens: 272,
        batch_decode_tpot_ms: truth.steady_decode_step_ms(16, 272),
    };

    let fitted = fit_calibration(
        &model,
        &gpu,
        &mem_cfg,
        &budget,
        obs,
        Some("moe-unit-test".to_owned()),
    )
    .expect("MoE fit succeeds");

    let err_c = (fitted.eta_c - injected.eta_c).abs() / injected.eta_c;
    let err_m = (fitted.eta_m - injected.eta_m).abs() / injected.eta_m;
    let err_s = (fitted.t_sched_ms - injected.t_sched_ms).abs();
    assert!(
        err_c <= 0.05 && err_m <= 0.05 && err_s <= 0.25,
        "MoE recovery failed: fitted=({:.2}, {:.2}, {:.2}ms), truth=({:.2}, {:.2}, {:.2}ms)",
        fitted.eta_c,
        fitted.eta_m,
        fitted.t_sched_ms,
        injected.eta_c,
        injected.eta_m,
        injected.t_sched_ms
    );
}

#[test]
fn radix_tree_auditor_detects_early_uuid_prefix_breakage() {
    let shared_system = "You are an infrastructure capacity planning assistant analyzing vLLM serving topologies and PagedAttention KV block budgets across GPU fleets. ".repeat(12);
    let clean_prompts: Vec<String> = (0..20)
        .map(|i| format!("{shared_system} Request index {i} asks about H100 latency."))
        .collect();
    let broken_prompts: Vec<String> = (0..20)
        .map(|i| {
            format!(
                "req-uuid-{i:08x}-99ab {shared_system} Request index {i} asks about H100 latency."
            )
        })
        .collect();

    let clean_audit = audit_text_prompts(&clean_prompts, 16, 4096);
    let broken_audit = audit_text_prompts(&broken_prompts, 16, 4096);

    assert!(
        clean_audit.theoretical_hit_rate > 0.70,
        "clean shared prefix should achieve >70% aligned block hit rate, got {:.2}",
        clean_audit.theoretical_hit_rate
    );
    assert!(!clean_audit.early_divergence_detected);

    assert!(
        broken_audit.theoretical_hit_rate < 0.05,
        "prepended UUID should destroy aligned block hit rate, got {:.2}",
        broken_audit.theoretical_hit_rate
    );
    assert!(broken_audit.early_divergence_detected);
    assert_eq!(
        broken_audit.first_divergence_histogram[0].token_offset_start,
        0
    );

    // Mismatch detector flags high theoretical overlap when observed warm TTFT shows no gain.
    let mismatch = evaluate_prefix_mismatch(clean_audit.theoretical_hit_rate, 420.0, 410.0);
    assert!(mismatch.mismatch_detected);
    let healthy = evaluate_prefix_mismatch(clean_audit.theoretical_hit_rate, 420.0, 140.0);
    assert!(!healthy.mismatch_detected);
}

#[test]
fn end_to_end_analyze_and_flag_synthesis_golden_smoke() {
    let model = ModelSpec::from_hf_config_json(QWEN3_32B).expect("Qwen3-32B parses");
    let gpu = lookup_gpu("H100-80GB-SXM").expect("H100 exists");
    let req = SizingRequest {
        model_id: "Qwen/Qwen3-32B".to_owned(),
        model: model.clone(),
        gpu,
        memory: MemoryConfig::default_for_model(&model, 1),
        calibration: CalibrationProfile::default(),
        workload: WorkloadSpec {
            prompt_tokens_mean: 4096,
            prompt_tokens_cv: 0.25,
            output_tokens_mean: 512,
            output_tokens_cv: 0.25,
            rps: 2.0,
            arrival_cv2: 4.0,
            prefix_hit_rate: 0.5,
            max_model_len: None,
        },
        sla: SlaSpec::default(),
        sim: SimConfig {
            num_requests: 500,
            warmup_requests: 50,
            max_num_seqs: 128,
            enable_prefix_caching: true,
            seed: 42,
        },
        sweep_points: 8,
    };

    let report = analyze(&req).expect("analyze succeeds");
    assert!(report.memory.fits);
    assert!(report
        .recommendation
        .vllm_command
        .contains("vllm serve Qwen/Qwen3-32B"));
    assert!(report
        .recommendation
        .vllm_command
        .contains("--enable-prefix-caching"));
    assert!(report
        .recommendation
        .sglang_command
        .contains("python -m sglang.launch_server"));
    assert!(report.cliff.uniform_cliff_rps >= report.cliff.bursty_cliff_rps);

    // Full JSON round-trip check
    let serialized = serde_json::to_string(&report).expect("report serializes");
    let decoded: kvfit_core::SizingReport =
        serde_json::from_str(&serialized).expect("report deserializes");
    assert_eq!(decoded.schema_version, kvfit_core::SCHEMA_VERSION);
    assert_eq!(
        decoded.memory.total_kv_blocks,
        report.memory.total_kv_blocks
    );
}

#[test]
fn queueing_explicitly_reports_saturated_regime_without_nan() {
    let model = ModelSpec::from_hf_config_json(DEEPSEEK_V3).expect("DeepSeek-V3 parses");
    let gpu = lookup_gpu("H200-141GB-SXM").expect("H200 exists");
    let mem_cfg = MemoryConfig::default_for_model(&model, 8);
    let budget = MemoryBudget::compute(&model, &gpu, &mem_cfg).expect("budget computes");
    let roofline = RooflineModel::new(
        &model,
        &gpu,
        &mem_cfg,
        &budget,
        &CalibrationProfile::default(),
    )
    .expect("roofline builds");

    let overloaded = WorkloadSpec {
        prompt_tokens_mean: 8192,
        prompt_tokens_cv: 0.3,
        output_tokens_mean: 512,
        output_tokens_cv: 0.3,
        rps: 500.0,
        arrival_cv2: 4.0,
        prefix_hit_rate: 0.0,
        max_model_len: Some(16_384),
    };

    let diag = analyze_queueing(&roofline, &mem_cfg, &overloaded).expect("queueing succeeds");
    assert!(
        matches!(diag.regime, QueueRegime::Saturated { utilization_rho } if utilization_rho >= 1.0)
    );
    assert!(diag.uniform_wait_ms.is_none());
    assert!(diag.burstiness_penalty_ratio.is_finite());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_littles_law_conservation_within_3_percent(
        rps in 0.8_f64..3.5,
        prompt_mean in 256_u32..1024,
        output_mean in 64_u32..192,
        seed in 1_u64..1000,
    ) {
        let model = ModelSpec::from_hf_config_json(LLAMA_8B).expect("Llama-8B parses");
        let gpu = lookup_gpu("H100-80GB-SXM").expect("H100 exists");
        let mem_cfg = MemoryConfig::default_for_model(&model, 1);
        let budget = MemoryBudget::compute(&model, &gpu, &mem_cfg).expect("budget computes");
        let roofline = RooflineModel::new(&model, &gpu, &mem_cfg, &budget, &CalibrationProfile::default())
            .expect("roofline builds");

        let workload = WorkloadSpec {
            prompt_tokens_mean: prompt_mean,
            prompt_tokens_cv: 0.15,
            output_tokens_mean: output_mean,
            output_tokens_cv: 0.15,
            rps,
            arrival_cv2: 1.0,
            prefix_hit_rate: 0.0,
            max_model_len: Some(8192),
        };
        let cfg = SimConfig {
            num_requests: 1200,
            warmup_requests: 150,
            max_num_seqs: 256,
            enable_prefix_caching: false,
            seed,
        };
        let m = run_simulation(
            &model,
            &mem_cfg,
            &budget,
            &roofline,
            &workload,
            &ArrivalProcess::Poisson,
            SlaSpec::default(),
            &cfg,
        ).expect("sim succeeds");

        // Little's Law: N_bar == lambda_completed * W_e2e_mean (in seconds).
        let rhs = m.achieved_rps * (m.e2e.mean_ms / 1000.0);
        let rel_err = (m.mean_active_seqs - rhs).abs() / rhs.max(1e-6);
        prop_assert!(
            rel_err <= 0.03,
            "Little's Law error {:.2}% > 3% (N_bar={:.4}, lambda*W={:.4})",
            rel_err * 100.0,
            m.mean_active_seqs,
            rhs
        );
    }

    #[test]
    fn prop_burstiness_dominance_p99_ttft(
        rps in 1.5_f64..4.5,
        seed in 1_u64..1000,
    ) {
        let model = ModelSpec::from_hf_config_json(QWEN3_30B_A3B).expect("Qwen3-30B-A3B parses");
        let gpu = lookup_gpu("H100-80GB-SXM").expect("H100 exists");
        let mem_cfg = MemoryConfig::default_for_model(&model, 1);
        let budget = MemoryBudget::compute(&model, &gpu, &mem_cfg).expect("budget computes");
        let roofline = RooflineModel::new(&model, &gpu, &mem_cfg, &budget, &CalibrationProfile::default())
            .expect("roofline builds");

        let workload = WorkloadSpec {
            prompt_tokens_mean: 2048,
            prompt_tokens_cv: 0.0,
            output_tokens_mean: 128,
            output_tokens_cv: 0.0,
            rps,
            arrival_cv2: 4.0,
            prefix_hit_rate: 0.0,
            max_model_len: Some(8192),
        };
        let cfg = SimConfig {
            num_requests: 800,
            warmup_requests: 100,
            max_num_seqs: 128,
            enable_prefix_caching: false,
            seed,
        };

        let uniform = run_simulation(
            &model, &mem_cfg, &budget, &roofline, &workload, &ArrivalProcess::Uniform, SlaSpec::default(), &cfg,
        ).expect("uniform sim");
        let bursty = run_simulation(
            &model, &mem_cfg, &budget, &roofline, &workload, &ArrivalProcess::BurstyGamma { cv2: 4.0 }, SlaSpec::default(), &cfg,
        ).expect("bursty sim");

        // Allow 5% Monte Carlo slack in extreme light-load edge cases.
        prop_assert!(
            bursty.ttft.p99_ms >= uniform.ttft.p99_ms * 0.95,
            "bursty p99 TTFT ({:.2}ms) < uniform ({:.2}ms) at rps={:.2}",
            bursty.ttft.p99_ms,
            uniform.ttft.p99_ms,
            rps
        );
    }

    #[test]
    fn prop_prefix_cache_speedup_monotonicity(
        h1 in 0.0_f64..0.4,
        delta in 0.2_f64..0.5,
        seed in 1_u64..1000,
    ) {
        let model = ModelSpec::from_hf_config_json(LLAMA_8B).expect("Llama-8B parses");
        let gpu = lookup_gpu("H100-80GB-SXM").expect("H100 exists");
        let mem_cfg = MemoryConfig::default_for_model(&model, 1);
        let budget = MemoryBudget::compute(&model, &gpu, &mem_cfg).expect("budget computes");
        let roofline = RooflineModel::new(&model, &gpu, &mem_cfg, &budget, &CalibrationProfile::default())
            .expect("roofline builds");

        let mut w1 = WorkloadSpec {
            prompt_tokens_mean: 2048,
            prompt_tokens_cv: 0.0,
            output_tokens_mean: 64,
            output_tokens_cv: 0.0,
            rps: 2.0,
            arrival_cv2: 0.0,
            prefix_hit_rate: h1,
            max_model_len: Some(8192),
        };
        let cfg = SimConfig {
            num_requests: 300,
            warmup_requests: 30,
            max_num_seqs: 128,
            enable_prefix_caching: true,
            seed,
        };
        let m1 = run_simulation(
            &model, &mem_cfg, &budget, &roofline, &w1, &ArrivalProcess::Uniform, SlaSpec::default(), &cfg,
        ).expect("sim 1");

        w1.prefix_hit_rate = (h1 + delta).min(0.95);
        let m2 = run_simulation(
            &model, &mem_cfg, &budget, &roofline, &w1, &ArrivalProcess::Uniform, SlaSpec::default(), &cfg,
        ).expect("sim 2");

        prop_assert!(
            m2.ttft.mean_ms <= m1.ttft.mean_ms * 1.01,
            "higher prefix hit rate ({:.2} vs {:.2}) worsened mean TTFT ({:.2}ms vs {:.2}ms)",
            w1.prefix_hit_rate,
            h1,
            m2.ttft.mean_ms,
            m1.ttft.mean_ms
        );
    }
}
