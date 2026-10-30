//! Release-mode performance regression check for the continuous-batching DES.
//!
//! Asserts that 10,000 continuous-batching requests complete in < 50 ms in release builds.

use std::time::Instant;

use kvfit_core::hardware::{lookup_gpu, CalibrationProfile};
use kvfit_core::memory::{MemoryBudget, MemoryConfig};
use kvfit_core::model::ModelSpec;
use kvfit_core::queueing::{SlaSpec, WorkloadSpec};
use kvfit_core::roofline::RooflineModel;
use kvfit_core::sim::arrivals::ArrivalProcess;
use kvfit_core::sim::{run_simulation, SimConfig};

const QWEN3_32B: &str = include_str!("../../../fixtures/configs/qwen3-32b.json");

#[test]
fn des_10k_requests_under_50ms_in_release() {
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
        prompt_tokens_cv: 0.35,
        output_tokens_mean: 256,
        output_tokens_cv: 0.30,
        rps: 4.0,
        arrival_cv2: 4.0,
        prefix_hit_rate: 0.5,
        max_model_len: Some(16_384),
    };
    let sim_cfg = SimConfig {
        num_requests: 10_000,
        warmup_requests: 500,
        max_num_seqs: 128,
        enable_prefix_caching: true,
        seed: 2026,
    };

    let start = Instant::now();
    let metrics = run_simulation(
        &model,
        &mem_cfg,
        &budget,
        &roofline,
        &workload,
        &ArrivalProcess::BurstyGamma { cv2: 4.0 },
        SlaSpec::default(),
        &sim_cfg,
    )
    .expect("10k DES completes");
    let elapsed = start.elapsed();

    println!(
        "DES 10,000 requests completed in {:.2} ms (steps={}, p99_ttft={:.1}ms, preemptions={})",
        elapsed.as_secs_f64() * 1000.0,
        metrics.total_steps,
        metrics.ttft.p99_ms,
        metrics.preemption_count
    );

    assert_eq!(metrics.completed_requests, 9_500);
    assert!(metrics.ttft.p99_ms.is_finite() && metrics.ttft.p99_ms > 0.0);

    // Enforce the strict < 50 ms budget in optimized release builds (debug builds are ~10x slower).
    if !cfg!(debug_assertions) {
        assert!(
            elapsed.as_millis() < 50,
            "10,000-request DES took {} ms, exceeding 50 ms release budget",
            elapsed.as_millis()
        );
    }
}
