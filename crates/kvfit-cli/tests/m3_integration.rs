//! End-to-end GPU-free integration tests for M3 (`size`, `bench`, `calibrate`, `mock-server`).
//!
//! Spins up the deterministic in-process `mock-server` on ephemeral localhost ports (`127.0.0.1:0`)
//! with accelerated `--time-scale` so the entire integration suite executes in < 3 seconds.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use kvfit_cli::commands::bench::{execute_bench, BenchArgs, BenchArrivalMode};
use kvfit_cli::commands::calibrate::{execute_calibrate, CalibrateArgs};
use kvfit_cli::commands::mock::{spawn_mock_server, MockServerConfig};
use kvfit_cli::commands::size::{run_size, SizeArgs};
use kvfit_cli::OutputFormat;
use kvfit_core::hardware::{lookup_gpu, CalibrationProfile};
use kvfit_core::memory::MemoryConfig;
use kvfit_core::model::ModelSpec;
use kvfit_core::SizingReport;

fn fixture_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

#[tokio::test]
async fn size_offline_emits_valid_json_and_table() {
    let cfg_path = fixture_path("fixtures/configs/qwen3-32b.json");
    let json_out = run_size(SizeArgs {
        model: cfg_path.to_string_lossy().into_owned(),
        gpu: "H100-80GB-SXM".to_owned(),
        gpu_spec: None,
        tp: 1,
        weight_dtype: None,
        kv_dtype: "fp8".to_owned(),
        gpu_memory_utilization: 0.90,
        block_size: 16,
        max_num_batched_tokens: 4096,
        prompt_tokens: 4096,
        prompt_cv: 0.25,
        output_tokens: 512,
        output_cv: 0.25,
        rps: 2.0,
        burstiness: 4.0,
        prefix_hit: 0.5,
        p99_ttft: "800ms".to_owned(),
        p99_tpot: "40ms".to_owned(),
        calibration: None,
        sim_requests: 300,
        seed: 42,
        no_cache: true,
        format: OutputFormat::Json,
    })
    .await
    .expect("offline kvfit size succeeds");

    let report: SizingReport =
        serde_json::from_str(&json_out).expect("JSON output parses into SizingReport");
    assert_eq!(report.schema_version, kvfit_core::SCHEMA_VERSION);
    assert!(report.memory.fits);
    assert!(report
        .recommendation
        .vllm_command
        .contains("--kv-cache-dtype fp8"));
}

#[tokio::test]
async fn bench_detects_prefix_cache_mismatch_when_server_disables_apc() {
    let raw = std::fs::read_to_string(fixture_path("fixtures/configs/qwen3-32b.json"))
        .expect("fixture readable");
    let model = ModelSpec::from_hf_config_json(&raw).expect("model parses");
    let gpu = lookup_gpu("H100-80GB-SXM").expect("H100 exists");
    let mem_cfg = MemoryConfig::default_for_model(&model, 1);

    // Build an 80%-shared-prefix corpus (~3,000 shared tokens) in a temporary JSONL file
    // so cold vs. warm TTFT separation stays well above Linux CI VM scheduling jitter.
    let shared = "context_token ".repeat(1000);
    let mut lines = Vec::new();
    for i in 0..8 {
        let prompt = format!("{shared} unique_tail_question_{i} extra_words_{i}");
        lines.push(format!(r#"{{"prompt":"{prompt}","max_tokens":6}}"#));
    }
    let tmp_trace = std::env::temp_dir().join("kvfit_m3_prefix_audit.jsonl");
    std::fs::write(&tmp_trace, lines.join("\n")).expect("write temp trace");

    let bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);

    // 1. Server WITH prefix caching enabled -> warm prompts get large TTFT speedup -> NO mismatch.
    let server_on = spawn_mock_server(
        bind,
        MockServerConfig {
            model: model.clone(),
            gpu: gpu.clone(),
            memory: mem_cfg.clone(),
            calibration: CalibrationProfile::default(),
            time_scale: 0.30,
            simulate_prefix_cache: true,
        },
    )
    .await
    .expect("mock server ON starts");

    let report_on = execute_bench(&BenchArgs {
        url: server_on.base_url(),
        model: "Qwen/Qwen3-32B".to_owned(),
        prompts: Some(tmp_trace.clone()),
        rps: 10.0,
        arrival: BenchArrivalMode::Uniform,
        cv2: 0.0,
        num_requests: 8,
        max_tokens: 6,
        block_size: 16,
        seed: 7,
        format: OutputFormat::Json,
    })
    .await
    .expect("bench against ON server succeeds");
    server_on.shutdown();

    assert!(
        report_on.prefix_audit.theoretical_hit_rate > 0.70,
        "corpus overlap should exceed 70%, got {:.2}",
        report_on.prefix_audit.theoretical_hit_rate
    );
    assert!(
        !report_on.prefix_mismatch.mismatch_detected,
        "APC-enabled server should not trigger mismatch: {}",
        report_on.prefix_mismatch.summary
    );

    // 2. Server WITH prefix caching DISABLED -> warm prompts get ~0% TTFT reduction -> MISMATCH flagged!
    let server_off = spawn_mock_server(
        bind,
        MockServerConfig {
            model,
            gpu,
            memory: mem_cfg,
            calibration: CalibrationProfile::default(),
            time_scale: 0.30,
            simulate_prefix_cache: false,
        },
    )
    .await
    .expect("mock server OFF starts");

    let report_off = execute_bench(&BenchArgs {
        url: server_off.base_url(),
        model: "Qwen/Qwen3-32B".to_owned(),
        prompts: Some(tmp_trace.clone()),
        rps: 10.0,
        arrival: BenchArrivalMode::Uniform,
        cv2: 0.0,
        num_requests: 8,
        max_tokens: 6,
        block_size: 16,
        seed: 7,
        format: OutputFormat::Json,
    })
    .await
    .expect("bench against OFF server succeeds");
    server_off.shutdown();
    let _ = std::fs::remove_file(&tmp_trace);

    assert!(
        report_off.prefix_mismatch.mismatch_detected,
        "APC-disabled server MUST trigger prefix-cache mismatch warning: {}",
        report_off.prefix_mismatch.summary
    );
}

#[tokio::test]
async fn calibrate_recovers_injected_roofline_params_within_10_percent() {
    let cfg_path = fixture_path("fixtures/configs/qwen3-32b.json");
    let raw = std::fs::read_to_string(&cfg_path).expect("fixture readable");
    let model = ModelSpec::from_hf_config_json(&raw).expect("model parses");
    let gpu = lookup_gpu("H100-80GB-SXM").expect("H100 exists");
    let mem_cfg = MemoryConfig::default_for_model(&model, 1);

    let injected = CalibrationProfile {
        eta_c: 0.62,
        eta_m: 0.78,
        t_sched_ms: 0.45,
        smooth_max_p: None,
        calibrated: true,
        source_note: None,
    };

    // Use time_scale=0.50 so simulated steps sleep ~13ms (fast yet well above OS/debug-build HTTP jitter).
    let time_scale = 0.50;
    let bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let server = spawn_mock_server(
        bind,
        MockServerConfig {
            model,
            gpu,
            memory: mem_cfg,
            calibration: injected.clone(),
            time_scale,
            simulate_prefix_cache: true,
        },
    )
    .await
    .expect("mock server starts");

    let out_cal = std::env::temp_dir().join("kvfit_m3_cal_test.json");
    let fitted = execute_calibrate(&CalibrateArgs {
        url: server.base_url(),
        model: cfg_path.to_string_lossy().into_owned(),
        gpu: "H100-80GB-SXM".to_owned(),
        tp: 1,
        out: out_cal.clone(),
        time_scale,
        format: OutputFormat::Json,
    })
    .await
    .expect("calibrate succeeds");
    server.shutdown();
    let _ = std::fs::remove_file(&out_cal);

    let err_c = (fitted.eta_c - injected.eta_c).abs() / injected.eta_c;
    let err_m = (fitted.eta_m - injected.eta_m).abs() / injected.eta_m;
    eprintln!(
        "m3 calibrate: fitted=(eta_c={:.3}, eta_m={:.3}, t_sched={:.3}ms) injected=(eta_c={:.3}, eta_m={:.3}, t_sched={:.3}ms)",
        fitted.eta_c, fitted.eta_m, fitted.t_sched_ms,
        injected.eta_c, injected.eta_m, injected.t_sched_ms
    );
    assert!(
        err_c <= 0.10,
        "eta_c error {:.2}% > 10% (fitted={:.3}, t_sched={:.3}ms, injected={:.3})",
        err_c * 100.0,
        fitted.eta_c,
        fitted.t_sched_ms,
        injected.eta_c
    );
    assert!(
        err_m <= 0.10,
        "eta_m error {:.2}% > 10% (fitted={:.3}, t_sched={:.3}ms, injected={:.3})",
        err_m * 100.0,
        fitted.eta_m,
        fitted.t_sched_ms,
        injected.eta_m
    );
}
