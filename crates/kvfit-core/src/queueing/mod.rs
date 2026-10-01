//! Analytical Kingman G/G/1 VUT queueing diagnostics and Little's Law KV occupancy bounds.

use serde::{Deserialize, Serialize};

use crate::error::KvfitError;
use crate::memory::MemoryConfig;
use crate::roofline::RooflineModel;

/// Target production workload profile for sizing and simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkloadSpec {
    /// Mean prompt length in tokens.
    pub prompt_tokens_mean: u32,
    /// Coefficient of variation (`std / mean`) of prompt length (`0.0` = fixed length).
    pub prompt_tokens_cv: f64,
    /// Mean generated output length in tokens.
    pub output_tokens_mean: u32,
    /// Coefficient of variation (`std / mean`) of output length (`0.0` = fixed length).
    pub output_tokens_cv: f64,
    /// Target arrival rate in requests per second (`lambda`).
    pub rps: f64,
    /// Squared coefficient of variation of inter-arrival times (`c_a^2`: `0` uniform, `1` Poisson, `4..16` bursty).
    pub arrival_cv2: f64,
    /// Fraction of prompt tokens served from aligned prefix cache (`0.0..=0.95`).
    pub prefix_hit_rate: f64,
    /// Maximum sequence length cap (`--max-model-len`); defaults to prompt+output headroom if `None`.
    pub max_model_len: Option<u32>,
}

impl WorkloadSpec {
    /// Validates domain constraints of a [`WorkloadSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`KvfitError::InvalidInput`] if any rate, token count, or CV is out of bounds.
    pub fn validate(&self) -> Result<(), KvfitError> {
        if self.prompt_tokens_mean == 0 {
            return Err(KvfitError::InvalidInput {
                field: "prompt_tokens_mean",
                message: "prompt_tokens_mean must be > 0".to_owned(),
            });
        }
        if self.output_tokens_mean == 0 {
            return Err(KvfitError::InvalidInput {
                field: "output_tokens_mean",
                message: "output_tokens_mean must be > 0".to_owned(),
            });
        }
        if !self.rps.is_finite() || self.rps <= 0.0 {
            return Err(KvfitError::InvalidInput {
                field: "rps",
                message: "rps must be finite and > 0".to_owned(),
            });
        }
        if !self.arrival_cv2.is_finite() || self.arrival_cv2 < 0.0 || self.arrival_cv2 > 25.0 {
            return Err(KvfitError::InvalidInput {
                field: "arrival_cv2",
                message: "arrival_cv2 must be in [0.0, 25.0]".to_owned(),
            });
        }
        if !self.prefix_hit_rate.is_finite()
            || self.prefix_hit_rate < 0.0
            || self.prefix_hit_rate > 0.99
        {
            return Err(KvfitError::InvalidInput {
                field: "prefix_hit_rate",
                message: "prefix_hit_rate must be in [0.0, 0.99]".to_owned(),
            });
        }
        if !self.prompt_tokens_cv.is_finite()
            || self.prompt_tokens_cv < 0.0
            || !self.output_tokens_cv.is_finite()
            || self.output_tokens_cv < 0.0
        {
            return Err(KvfitError::InvalidInput {
                field: "length_cv",
                message: "prompt_tokens_cv and output_tokens_cv must be finite and >= 0".to_owned(),
            });
        }
        Ok(())
    }

    /// Mean total sequence length (`prompt + output`).
    #[must_use]
    pub const fn mean_total_tokens(&self) -> u32 {
        self.prompt_tokens_mean
            .saturating_add(self.output_tokens_mean)
    }

    /// Effective service-time squared coefficient of variation (`c_s^2`) derived from length dispersion.
    #[must_use]
    pub fn service_cv2(&self) -> f64 {
        let p_var = self.prompt_tokens_cv * self.prompt_tokens_cv;
        let o_var = self.output_tokens_cv * self.output_tokens_cv;
        0.5 * (p_var + o_var)
    }
}

/// Target tail-latency Service Level Agreement (SLA).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SlaSpec {
    /// Maximum acceptable p99 Time-to-First-Token in milliseconds.
    pub p99_ttft_ms: f64,
    /// Maximum acceptable p99 Time-Per-Output-Token in milliseconds.
    pub p99_tpot_ms: f64,
}

impl Default for SlaSpec {
    fn default() -> Self {
        Self {
            p99_ttft_ms: 800.0,
            p99_tpot_ms: 40.0,
        }
    }
}

impl SlaSpec {
    /// Validates that SLA targets are finite and strictly positive.
    ///
    /// # Errors
    ///
    /// Returns [`KvfitError::InvalidInput`] if either latency target is non-positive.
    pub fn validate(self) -> Result<(), KvfitError> {
        if !self.p99_ttft_ms.is_finite() || self.p99_ttft_ms <= 0.0 {
            return Err(KvfitError::InvalidInput {
                field: "p99_ttft_ms",
                message: "p99_ttft_ms must be finite and > 0".to_owned(),
            });
        }
        if !self.p99_tpot_ms.is_finite() || self.p99_tpot_ms <= 0.0 {
            return Err(KvfitError::InvalidInput {
                field: "p99_tpot_ms",
                message: "p99_tpot_ms must be finite and > 0".to_owned(),
            });
        }
        Ok(())
    }
}

/// Explicit queueing stability regime (prevents `NaN`/`Inf` sentinel leaks when `rho >= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum QueueRegime {
    /// Queue is sub-saturated (`rho < 1.0`).
    Stable {
        /// Server utilization ratio (`lambda / mu_eff`).
        utilization_rho: f64,
        /// Kingman G/G/1 expected waiting time in queue (`E[W_q]`) in milliseconds.
        expected_wait_ms: f64,
        /// Little's Law expected concurrent active sequences (`E[N] = lambda * E[W_e2e]`).
        expected_active_seqs: f64,
    },
    /// Queue is at or above saturation (`rho >= 1.0`); wait time diverges without admission shedding.
    Saturated {
        /// Offered utilization ratio (`lambda / mu_eff >= 1.0`).
        utilization_rho: f64,
    },
}

/// Closed-form analytical queueing baseline computed before running the full DES.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueueingDiagnostic {
    /// Isolated unqueued prefill service time (ms) at mean prompt length and prefix hit rate.
    pub isolated_prefill_ms: f64,
    /// Baseline single-request decode TPOT (ms) at mean sequence midpoint.
    pub baseline_decode_tpot_ms: f64,
    /// Approximate single-replica sustainable request service rate `mu_eff` (req/s).
    pub effective_service_rps: f64,
    /// Analytical stability regime at the target workload `rps` and `arrival_cv2`.
    pub regime: QueueRegime,
    /// Kingman waiting time under uniform arrivals (`c_a^2 = 0`), if stable.
    pub uniform_wait_ms: Option<f64>,
    /// Kingman waiting time under Poisson arrivals (`c_a^2 = 1`), if stable.
    pub poisson_wait_ms: Option<f64>,
    /// Multiplier `(c_a^2 + c_s^2) / max(c_s^2, 0.05)` showing burstiness amplification vs. uniform.
    pub burstiness_penalty_ratio: f64,
}

/// Computes the analytical Kingman G/G/1 VUT and Little's Law baseline.
///
/// # Errors
///
/// Returns [`KvfitError::InvalidInput`] if `workload` fails validation.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn analyze_queueing(
    roofline: &RooflineModel,
    mem_cfg: &MemoryConfig,
    workload: &WorkloadSpec,
) -> Result<QueueingDiagnostic, KvfitError> {
    workload.validate()?;

    let cached = ((f64::from(workload.prompt_tokens_mean) * workload.prefix_hit_rate).floor()
        as u32)
        .min(workload.prompt_tokens_mean.saturating_sub(1));
    let uncached = workload.prompt_tokens_mean.saturating_sub(cached).max(1);

    let isolated_prefill_ms =
        roofline.isolated_prefill_ms(cached, uncached, mem_cfg.max_num_batched_tokens);

    let mid_seq = workload
        .prompt_tokens_mean
        .saturating_add(workload.output_tokens_mean / 2);
    let baseline_decode_tpot_ms = roofline.steady_decode_step_ms(1, mid_seq);

    // Effective per-request GPU time under continuous batching: prefill time + amortized decode compute/KV share.
    let batched_decode_step_ms = roofline.steady_decode_step_ms(16, mid_seq);
    let amortized_decode_ms =
        (batched_decode_step_ms / 16.0) * f64::from(workload.output_tokens_mean);
    let effective_service_ms = (isolated_prefill_ms + amortized_decode_ms).max(0.01);
    let effective_service_rps = 1000.0 / effective_service_ms;
    let rho = workload.rps / effective_service_rps;

    let cs2 = workload.service_cv2();
    let kingman_wait = |ca2: f64| -> Option<f64> {
        if rho >= 1.0 {
            None
        } else {
            Some((rho / (1.0 - rho)) * (0.5 * (ca2 + cs2)) * effective_service_ms)
        }
    };

    let uniform_wait_ms = kingman_wait(0.0);
    let poisson_wait_ms = kingman_wait(1.0);
    let regime = if let Some(wait_ms) = kingman_wait(workload.arrival_cv2) {
        let expected_e2e_s = (wait_ms
            + isolated_prefill_ms
            + f64::from(workload.output_tokens_mean) * baseline_decode_tpot_ms)
            / 1000.0;
        QueueRegime::Stable {
            utilization_rho: rho,
            expected_wait_ms: wait_ms,
            expected_active_seqs: workload.rps * expected_e2e_s,
        }
    } else {
        QueueRegime::Saturated {
            utilization_rho: rho,
        }
    };

    let burstiness_penalty_ratio = (workload.arrival_cv2 + cs2) / cs2.max(0.05);

    Ok(QueueingDiagnostic {
        isolated_prefill_ms,
        baseline_decode_tpot_ms,
        effective_service_rps,
        regime,
        uniform_wait_ms,
        poisson_wait_ms,
        burstiness_penalty_ratio,
    })
}
