//! Clean terminal table renderers (zero emojis, explicit calibration assumptions)
//! and duration parsing utilities.

use std::fmt::Write as _;

use kvfit_core::hardware::GIB;
use kvfit_core::memory::MemoryWarning;
use kvfit_core::queueing::QueueRegime;
use kvfit_core::SizingReport;

/// Parses a latency string (`800ms`, `1.2s`, or bare milliseconds `800`) into milliseconds.
///
/// # Errors
///
/// Returns an error string if the value cannot be parsed or is non-positive.
pub fn parse_duration_ms(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    let ms = if let Some(num) = trimmed.strip_suffix("ms") {
        num.trim()
            .parse::<f64>()
            .map_err(|err| format!("invalid duration `{raw}`: {err}"))?
    } else if let Some(num) = trimmed.strip_suffix('s') {
        num.trim()
            .parse::<f64>()
            .map_err(|err| format!("invalid duration `{raw}`: {err}"))?
            * 1000.0
    } else {
        trimmed
            .parse::<f64>()
            .map_err(|err| format!("invalid duration `{raw}`: {err}"))?
    };

    if !ms.is_finite() || ms <= 0.0 {
        return Err(format!("duration `{raw}` must be finite and > 0"));
    }
    Ok(ms)
}

/// Renders a [`SizingReport`] as a crisp ASCII summary table for terminal operators.
#[must_use]
pub fn render_sizing_table(report: &SizingReport) -> String {
    let mut out = String::new();
    write_header_and_memory(&mut out, report);
    write_queueing_and_cliff(&mut out, report);
    write_commands(&mut out, report);
    out
}

#[allow(clippy::cast_precision_loss)]
fn write_header_and_memory(out: &mut String, report: &SizingReport) {
    let gib = GIB as f64;
    let _ = writeln!(
        out,
        "kvfit v{} | {} on {}x {}",
        report.kvfit_version, report.model_id, report.memory.tp_size, report.gpu.name
    );
    if report.calibration.calibrated {
        let _ = writeln!(
            out,
            "calibration: calibrated (eta_c={:.2}, eta_m={:.2}, t_sched={:.2}ms)",
            report.calibration.eta_c, report.calibration.eta_m, report.calibration.t_sched_ms
        );
    } else {
        let _ = writeln!(
            out,
            "calibration: uncalibrated priors (eta_c={:.2}, eta_m={:.2}, t_sched={:.2}ms; run `kvfit calibrate` for endpoint fit)",
            report.calibration.eta_c, report.calibration.eta_m, report.calibration.t_sched_ms
        );
    }
    let _ = writeln!(out);

    let _ = writeln!(out, "MODEL & MEMORY BUDGET (per GPU rank)");
    let _ = writeln!(
        out,
        "  architecture:     {} ({}L, {} full / {} SWA, params={:.2}B total / {:.2}B active)",
        report.model.attention.short_label(),
        report.model.num_hidden_layers,
        report.model.window_topology.num_full_layers,
        report.model.window_topology.num_swa_layers,
        (report.model.total_params as f64) / 1e9,
        (report.model.active_params as f64) / 1e9
    );
    let _ = writeln!(
        out,
        "  weights/rank:     {:>6.2} GiB   activations: {:>5.2} GiB   cuda_graphs: {:>4.2} GiB   runtime: {:>4.2} GiB",
        (report.memory.weights_per_rank_bytes as f64) / gib,
        (report.memory.activations_bytes as f64) / gib,
        (report.memory.cuda_graph_bytes as f64) / gib,
        (report.memory.runtime_overhead_bytes as f64) / gib
    );
    let _ = writeln!(
        out,
        "  available KV:     {:>6.2} GiB   blocks: {} (block={} tok, {:.1} KiB/tok/rank)   fits: {}",
        (report.memory.available_kv_bytes as f64) / gib,
        report.memory.total_kv_blocks,
        report.memory.block_size,
        report.memory.kv_bytes_per_token_per_rank / 1024.0,
        if report.memory.fits { "yes" } else { "NO (OOM)" }
    );

    for warning in &report.memory.warnings {
        let _ = writeln!(out, "  WARNING: {}", format_warning(warning));
    }
}

fn write_queueing_and_cliff(out: &mut String, report: &SizingReport) {
    let _ = writeln!(out);
    let _ = writeln!(out, "QUEUEING & DES TELEMETRY");
    match report.queueing.regime {
        QueueRegime::Stable {
            utilization_rho,
            expected_wait_ms,
            expected_active_seqs,
        } => {
            let _ = writeln!(
                out,
                "  kingman G/G/1:    stable (rho={utilization_rho:.2}, E[Wq]={expected_wait_ms:.1}ms, E[N]={expected_active_seqs:.1} seqs, burst_mult={:.1}x)",
                report.queueing.burstiness_penalty_ratio
            );
        }
        QueueRegime::Saturated { utilization_rho } => {
            let _ = writeln!(
                out,
                "  kingman G/G/1:    SATURATED (rho={utilization_rho:.2} >= 1.00; scale replicas or reduce load)"
            );
        }
    }
    let _ = writeln!(
        out,
        "  DES target point: TTFT p50={:.1}ms p99={:.1}ms | TPOT p50={:.1}ms p99={:.1}ms | preemptions={} | peak_kv={:.0}% | SLA={}",
        report.simulation.ttft.p50_ms,
        report.simulation.ttft.p99_ms,
        report.simulation.tpot.p50_ms,
        report.simulation.tpot.p99_ms,
        report.simulation.preemption_count,
        report.simulation.peak_kv_utilization * 100.0,
        if report.simulation.meets_sla {
            "PASS"
        } else {
            "FAIL"
        }
    );

    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "SATURATION CLIFF SWEEP (Uniform c_a^2=0 vs Bursty c_a^2={:.1})",
        report.cliff.bursty_cv2
    );
    let _ = writeln!(
        out,
        "  {:>7} | {:>13} | {:>13} | {:>10} | {:>6}",
        "RPS", "Unif p99 TTFT", "Burst p99 TTFT", "Preempt(B)", "SLA(B)"
    );
    for (u, b) in report
        .cliff
        .uniform_curve
        .iter()
        .zip(report.cliff.bursty_curve.iter())
    {
        let _ = writeln!(
            out,
            "  {:>7.2} | {:>11.1}ms | {:>12.1}ms | {:>10} | {:>6}",
            b.rps,
            u.p99_ttft_ms,
            b.p99_ttft_ms,
            b.preemption_count,
            if b.meets_sla { "PASS" } else { "FAIL" }
        );
    }
    let _ = writeln!(
        out,
        "  cliff summary:    uniform_max={:.2} rps | bursty_max={:.2} rps | replicas(bursty)={} ({} GPUs) vs uniform={}",
        report.cliff.uniform_cliff_rps,
        report.cliff.bursty_cliff_rps,
        report.recommendation.min_replicas_bursty,
        report.recommendation.total_gpus_bursty,
        report.recommendation.min_replicas_uniform
    );
}

fn write_commands(out: &mut String, report: &SizingReport) {
    let _ = writeln!(out);
    let _ = writeln!(out, "RECOMMENDED vLLM COMMAND");
    let _ = writeln!(out, "{}", report.recommendation.vllm_command);
    let _ = writeln!(out);
    let _ = writeln!(out, "RECOMMENDED SGLANG COMMAND");
    let _ = writeln!(out, "{}", report.recommendation.sglang_command);

    if !report.recommendation.rationale.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "NOTES");
        for note in &report.recommendation.rationale {
            let _ = writeln!(out, "  - {note}");
        }
    }
}

fn format_warning(w: &MemoryWarning) -> String {
    match w {
        MemoryWarning::KvHeadReplication {
            num_kv_heads,
            tp_size,
            heads_per_rank,
        } => format!(
            "KV-head replication: {num_kv_heads} KV heads across TP={tp_size} stores {heads_per_rank} head(s)/rank."
        ),
        MemoryWarning::MlaLatentReplication { tp_size } => format!(
            "MLA latent replication: compressed KV latent is replicated on all {tp_size} TP ranks unless DP-attention is enabled."
        ),
        MemoryWarning::Fp8KvUnsupported { gpu_name } => format!(
            "{gpu_name} lacks native hardware FP8 KV-cache scaling; consider BF16 KV or Hopper/Ada/Blackwell GPU."
        ),
        MemoryWarning::OutOfMemory {
            required_bytes,
            usable_bytes,
        } => {
            #[allow(clippy::cast_precision_loss)]
            let req_gib = (*required_bytes as f64) / (GIB as f64);
            #[allow(clippy::cast_precision_loss)]
            let avail_gib = (*usable_bytes as f64) / (GIB as f64);
            format!(
                "Out of memory: weights + reserves require {req_gib:.2} GiB/rank, exceeding usable budget {avail_gib:.2} GiB/rank."
            )
        }
    }
}
