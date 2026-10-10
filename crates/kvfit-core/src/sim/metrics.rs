//! Exact quantile latency summaries and saturation-cliff sweep outputs.

use serde::{Deserialize, Serialize};

/// Exact distribution summary over a slice of latency samples in milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct QuantileSummary {
    /// Arithmetic mean in milliseconds.
    pub mean_ms: f64,
    /// Median (50th percentile) in milliseconds.
    pub p50_ms: f64,
    /// 90th percentile in milliseconds.
    pub p90_ms: f64,
    /// 95th percentile in milliseconds.
    pub p95_ms: f64,
    /// 99th percentile in milliseconds.
    pub p99_ms: f64,
    /// Maximum observed value in milliseconds.
    pub max_ms: f64,
}

impl QuantileSummary {
    /// Computes exact quantiles by sorting `samples` in place.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn from_samples(samples: &mut [f64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        samples.sort_by(f64::total_cmp);
        let sum: f64 = samples.iter().copied().sum();
        let mean_ms = sum / (samples.len() as f64);
        Self {
            mean_ms,
            p50_ms: quantile_sorted(samples, 0.50),
            p90_ms: quantile_sorted(samples, 0.90),
            p95_ms: quantile_sorted(samples, 0.95),
            p99_ms: quantile_sorted(samples, 0.99),
            max_ms: samples[samples.len() - 1],
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let idx = ((n - 1) as f64) * q.clamp(0.0, 1.0);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx - (lo as f64);
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

/// Complete telemetry returned by one continuous-batching DES execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimMetrics {
    /// Number of completed requests measured (excluding warmup requests).
    pub completed_requests: usize,
    /// Total simulated wall-clock duration covering measured requests in seconds.
    pub simulated_duration_s: f64,
    /// Realized request throughput (`completed_requests / simulated_duration_s`).
    pub achieved_rps: f64,
    /// Realized output token generation throughput (tok/s).
    pub output_tokens_per_s: f64,
    /// Time-to-First-Token distribution (ms).
    pub ttft: QuantileSummary,
    /// Time-Per-Output-Token distribution (ms).
    pub tpot: QuantileSummary,
    /// End-to-End request latency distribution (ms).
    pub e2e: QuantileSummary,
    /// Time-averaged active sequences (`N_bar`) for Little's Law conservation verification.
    pub mean_active_seqs: f64,
    /// Peak concurrent running sequences observed.
    pub peak_running_seqs: usize,
    /// Peak PagedAttention KV-cache block utilization (`0.0..=1.0`).
    pub peak_kv_utilization: f64,
    /// Total number of LIFO KV-cache preemptions (evictions + recomputations).
    pub preemption_count: u64,
    /// Effective realized prefix-cache hit rate across prompt tokens (`0.0..=1.0`).
    pub realized_prefix_hit_rate: f64,
    /// Total scheduler iterations simulated.
    pub total_steps: u64,
    /// True if both `p99_ttft_ms` and `p99_tpot_ms` satisfied the configured SLA.
    pub meets_sla: bool,
}

/// Single point on an RPS saturation curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepPoint {
    /// Offered arrival rate (req/s).
    pub rps: f64,
    /// Median TTFT (ms).
    pub p50_ttft_ms: f64,
    /// 99th-percentile TTFT (ms).
    pub p99_ttft_ms: f64,
    /// 99th-percentile TPOT (ms).
    pub p99_tpot_ms: f64,
    /// Peak KV block utilization (`0.0..=1.0`).
    pub peak_kv_utilization: f64,
    /// Total KV preemptions during this sweep point.
    pub preemption_count: u64,
    /// True if point meets both TTFT and TPOT SLAs.
    pub meets_sla: bool,
}

/// Side-by-side Uniform (`c_a^2 = 0`) vs. Bursty (`c_a^2 = configured`) saturation cliff comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CliffComparison {
    /// Offered burstiness `c_a^2` used for the bursty sweep.
    pub bursty_cv2: f64,
    /// Uniform-arrival (`c_a^2 = 0`) curve points.
    pub uniform_curve: Vec<SweepPoint>,
    /// Bursty-arrival curve points.
    pub bursty_curve: Vec<SweepPoint>,
    /// Highest offered RPS meeting SLA under uniform arrivals (0.0 if none).
    pub uniform_cliff_rps: f64,
    /// Highest offered RPS meeting SLA under bursty arrivals (0.0 if none).
    pub bursty_cliff_rps: f64,
    /// Ratio `uniform_cliff_rps / bursty_cliff_rps` quantifying uniform-benchmark overestimation.
    pub uniform_overestimation_factor: f64,
}
