//! High-level Discrete-Event Simulator orchestration and RPS saturation-cliff sweep.

pub mod arrivals;
pub mod metrics;
pub mod scheduler;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::error::KvfitError;
use crate::memory::{MemoryBudget, MemoryConfig};
use crate::model::ModelSpec;
use crate::queueing::{SlaSpec, WorkloadSpec};
use crate::roofline::RooflineModel;
use arrivals::{generate_arrivals, ArrivalProcess};
use metrics::{CliffComparison, SimMetrics, SweepPoint};
use scheduler::{run_scheduler, SchedulerConfig};

/// Top-level simulation execution controls (deterministic for a fixed `seed`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimConfig {
    /// Total requests simulated (including `warmup_requests`).
    pub num_requests: usize,
    /// Initial requests excluded from quantile aggregation.
    pub warmup_requests: usize,
    /// Maximum concurrent sequences (`--max-num-seqs`).
    pub max_num_seqs: usize,
    /// Enable simulated LRU prefix caching.
    pub enable_prefix_caching: bool,
    /// Explicit PRNG seed guaranteeing bit-identical reproducibility across platforms.
    pub seed: u64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            num_requests: 1000,
            warmup_requests: 100,
            max_num_seqs: 256,
            enable_prefix_caching: true,
            seed: 42,
        }
    }
}

/// Runs a deterministic continuous-batching DES for a single workload operating point.
///
/// # Errors
///
/// Returns [`KvfitError::InvalidInput`] if workload, SLA, or `num_requests` fail validation.
#[allow(clippy::too_many_arguments)]
pub fn run_simulation(
    model: &ModelSpec,
    mem_cfg: &MemoryConfig,
    budget: &MemoryBudget,
    roofline: &RooflineModel,
    workload: &WorkloadSpec,
    process: &ArrivalProcess,
    sla: SlaSpec,
    sim_cfg: &SimConfig,
) -> Result<SimMetrics, KvfitError> {
    workload.validate()?;
    sla.validate()?;

    let mut rng = ChaCha8Rng::seed_from_u64(sim_cfg.seed);
    let arrivals = generate_arrivals(
        workload,
        process,
        sim_cfg.num_requests,
        mem_cfg.block_size,
        &mut rng,
    )?;

    let sched = SchedulerConfig {
        max_num_seqs: sim_cfg.max_num_seqs.max(1),
        max_num_batched_tokens: mem_cfg.max_num_batched_tokens,
        enable_prefix_caching: sim_cfg.enable_prefix_caching,
        warmup_requests: sim_cfg.warmup_requests,
    };

    Ok(run_scheduler(
        model, budget, roofline, &arrivals, sched, sla,
    ))
}

/// Sweeps offered RPS across Uniform (`c_a^2 = 0`) and Bursty (`c_a^2 = workload.arrival_cv2`)
/// arrival processes to locate the exact p99 TTFT / TPOT SLA saturation cliffs.
///
/// # Errors
///
/// Returns [`KvfitError::InvalidInput`] if workload or SLA inputs fail validation.
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
pub fn sweep_saturation_cliff(
    model: &ModelSpec,
    mem_cfg: &MemoryConfig,
    budget: &MemoryBudget,
    roofline: &RooflineModel,
    workload: &WorkloadSpec,
    sla: SlaSpec,
    sim_cfg: &SimConfig,
    effective_service_rps: f64,
    num_points: usize,
) -> Result<CliffComparison, KvfitError> {
    workload.validate()?;
    sla.validate()?;

    let points = num_points.clamp(4, 24);
    let max_rps = (effective_service_rps * 1.35)
        .max(workload.rps * 1.25)
        .max(0.5);
    let min_rps = (max_rps * 0.08).max(0.1);

    let mut uniform_curve = Vec::with_capacity(points);
    let mut bursty_curve = Vec::with_capacity(points);
    let bursty_cv2 = workload.arrival_cv2.max(0.0);

    // Use a fast per-point sample budget during sweeps while keeping target RPS at full fidelity.
    let sweep_cfg = SimConfig {
        num_requests: sim_cfg.num_requests.clamp(160, 600),
        warmup_requests: sim_cfg.warmup_requests.min(60),
        ..sim_cfg.clone()
    };

    for i in 0..points {
        let frac = (i as f64) / ((points - 1) as f64);
        let rps = min_rps + frac * (max_rps - min_rps);
        let mut pt_workload = workload.clone();
        pt_workload.rps = rps;

        let u_metrics = run_simulation(
            model,
            mem_cfg,
            budget,
            roofline,
            &pt_workload,
            &ArrivalProcess::Uniform,
            sla,
            &sweep_cfg,
        )?;
        uniform_curve.push(SweepPoint {
            rps,
            p50_ttft_ms: u_metrics.ttft.p50_ms,
            p99_ttft_ms: u_metrics.ttft.p99_ms,
            p99_tpot_ms: u_metrics.tpot.p99_ms,
            peak_kv_utilization: u_metrics.peak_kv_utilization,
            preemption_count: u_metrics.preemption_count,
            meets_sla: u_metrics.meets_sla,
        });

        let b_process = ArrivalProcess::from_cv2(bursty_cv2);
        let b_metrics = run_simulation(
            model,
            mem_cfg,
            budget,
            roofline,
            &pt_workload,
            &b_process,
            sla,
            &sweep_cfg,
        )?;
        bursty_curve.push(SweepPoint {
            rps,
            p50_ttft_ms: b_metrics.ttft.p50_ms,
            p99_ttft_ms: b_metrics.ttft.p99_ms,
            p99_tpot_ms: b_metrics.tpot.p99_ms,
            peak_kv_utilization: b_metrics.peak_kv_utilization,
            preemption_count: b_metrics.preemption_count,
            meets_sla: b_metrics.meets_sla,
        });
    }

    let uniform_cliff_rps = uniform_curve
        .iter()
        .filter(|p| p.meets_sla)
        .map(|p| p.rps)
        .fold(0.0_f64, f64::max);
    let bursty_cliff_rps = bursty_curve
        .iter()
        .filter(|p| p.meets_sla)
        .map(|p| p.rps)
        .fold(0.0_f64, f64::max);

    let uniform_overestimation_factor = if bursty_cliff_rps > 0.0 {
        uniform_cliff_rps / bursty_cliff_rps
    } else if uniform_cliff_rps > 0.0 {
        f64::INFINITY
    } else {
        1.0
    };

    Ok(CliffComparison {
        bursty_cv2,
        uniform_curve,
        bursty_curve,
        uniform_cliff_rps,
        bursty_cliff_rps,
        uniform_overestimation_factor: if uniform_overestimation_factor.is_finite() {
            uniform_overestimation_factor
        } else {
            0.0
        },
    })
}
