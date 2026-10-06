//! Deterministic arrival processes (Uniform, Poisson, Bursty Gamma, and empirical traces).

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::error::KvfitError;
use crate::queueing::WorkloadSpec;

/// Empirical request record replayed by [`ArrivalProcess::Trace`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceArrival {
    /// Relative arrival timestamp in milliseconds from start of trace.
    pub arrival_ms: f64,
    /// Prompt length in tokens.
    pub prompt_tokens: u32,
    /// Generated output length in tokens.
    pub output_tokens: u32,
    /// Optional block-aligned prefix token count that can hit prefix cache.
    #[serde(default)]
    pub shared_prefix_tokens: u32,
    /// Optional prefix group key (e.g., system prompt hash) for simulated LRU prefix reuse.
    #[serde(default)]
    pub prefix_group_id: u64,
}

/// Arrival time process driving the discrete-event simulator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ArrivalProcess {
    /// Constant inter-arrival spacing `1 / rps` (`c_a^2 = 0.0`).
    Uniform,
    /// Memoryless exponential inter-arrival times (`c_a^2 = 1.0`).
    Poisson,
    /// Gamma-distributed inter-arrivals with exact squared coefficient of variation `cv2 > 0`.
    BurstyGamma {
        /// Squared coefficient of variation (`c_a^2`; values `> 1` are bursty/heavy-tailed).
        cv2: f64,
    },
    /// Replays empirical trace records sorted by `arrival_ms`.
    Trace {
        /// Trace records to replay.
        records: Vec<TraceArrival>,
    },
}

impl ArrivalProcess {
    /// Chooses the appropriate parametric arrival process for a given squared CV `cv2`.
    #[must_use]
    pub fn from_cv2(cv2: f64) -> Self {
        if cv2 <= 1e-6 {
            Self::Uniform
        } else if (cv2 - 1.0).abs() <= 1e-6 {
            Self::Poisson
        } else {
            Self::BurstyGamma { cv2 }
        }
    }
}

/// Materialized request fed into the continuous-batching scheduler arena.
#[derive(Debug, Clone, Copy)]
pub struct GeneratedRequest {
    /// Arrival timestamp on the simulation clock in milliseconds.
    pub arrival_ms: f64,
    /// Total prompt tokens.
    pub prompt_tokens: u32,
    /// Total output tokens to generate.
    pub output_tokens: u32,
    /// Maximum prefix tokens eligible for cache hit (block-aligned).
    pub eligible_prefix_tokens: u32,
    /// Prefix group bucket ID used to track LRU residency in the prefix pool.
    pub prefix_group_id: u64,
}

/// Generates a deterministic sequence of `num_requests` arrivals from `workload` and `process`.
///
/// # Errors
///
/// Returns [`KvfitError::InvalidInput`] if `num_requests == 0` or parameters are out of domain.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn generate_arrivals(
    workload: &WorkloadSpec,
    process: &ArrivalProcess,
    num_requests: usize,
    block_size: u32,
    rng: &mut ChaCha8Rng,
) -> Result<Vec<GeneratedRequest>, KvfitError> {
    workload.validate()?;
    if num_requests == 0 {
        return Err(KvfitError::InvalidInput {
            field: "num_requests",
            message: "num_requests must be > 0".to_owned(),
        });
    }

    if let ArrivalProcess::Trace { records } = process {
        if records.is_empty() {
            return Err(KvfitError::InvalidInput {
                field: "trace.records",
                message: "trace arrival list must not be empty".to_owned(),
            });
        }
        let mut out: Vec<GeneratedRequest> = records
            .iter()
            .map(|r| {
                let prompt = r.prompt_tokens.max(1);
                let aligned_prefix = align_down(r.shared_prefix_tokens.min(prompt - 1), block_size);
                GeneratedRequest {
                    arrival_ms: r.arrival_ms.max(0.0),
                    prompt_tokens: prompt,
                    output_tokens: r.output_tokens.max(1),
                    eligible_prefix_tokens: aligned_prefix,
                    prefix_group_id: r.prefix_group_id,
                }
            })
            .collect();
        out.sort_by(|a, b| a.arrival_ms.total_cmp(&b.arrival_ms));
        return Ok(out);
    }

    let mean_interarrival_ms = 1000.0 / workload.rps;
    let max_len = workload
        .max_model_len
        .unwrap_or_else(|| workload.mean_total_tokens().saturating_mul(2).max(2048));
    let mut requests = Vec::with_capacity(num_requests);
    let mut clock_ms = 0.0_f64;

    // Distribute shared prefixes across 4 hot system-prompt groups so LRU pressure is realistic.
    let num_prefix_groups: u64 = 4;

    for idx in 0..num_requests {
        if idx > 0 {
            let delta_ms = match *process {
                ArrivalProcess::Uniform => mean_interarrival_ms,
                ArrivalProcess::Poisson => sample_exponential(mean_interarrival_ms, rng),
                ArrivalProcess::BurstyGamma { cv2 } => {
                    if cv2 <= 1e-6 {
                        mean_interarrival_ms
                    } else {
                        sample_gamma_with_mean_cv2(mean_interarrival_ms, cv2, rng)
                    }
                }
                ArrivalProcess::Trace { .. } => 0.0,
            };
            clock_ms += delta_ms;
        }

        let prompt_tokens = sample_token_length(
            workload.prompt_tokens_mean,
            workload.prompt_tokens_cv,
            1,
            max_len.saturating_sub(1).max(1),
            rng,
        );
        let max_out = max_len.saturating_sub(prompt_tokens).max(1);
        let output_tokens = sample_token_length(
            workload.output_tokens_mean,
            workload.output_tokens_cv,
            1,
            max_out,
            rng,
        );

        let raw_prefix = (f64::from(prompt_tokens) * workload.prefix_hit_rate).floor() as u32;
        let eligible_prefix_tokens =
            align_down(raw_prefix.min(prompt_tokens.saturating_sub(1)), block_size);
        let prefix_group_id = if eligible_prefix_tokens > 0 {
            (idx as u64) % num_prefix_groups + 1
        } else {
            0
        };

        requests.push(GeneratedRequest {
            arrival_ms: clock_ms,
            prompt_tokens,
            output_tokens,
            eligible_prefix_tokens,
            prefix_group_id,
        });
    }

    Ok(requests)
}

const fn align_down(tokens: u32, block_size: u32) -> u32 {
    if block_size <= 1 {
        return tokens;
    }
    (tokens / block_size) * block_size
}

fn sample_uniform_open01(rng: &mut ChaCha8Rng) -> f64 {
    // Guarantees strictly (0, 1) to avoid ln(0) -> -inf.
    let u: f64 = rng.gen();
    u.clamp(1e-12, 1.0 - 1e-12)
}

fn sample_exponential(mean: f64, rng: &mut ChaCha8Rng) -> f64 {
    -mean * sample_uniform_open01(rng).ln()
}

fn sample_standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    // Box-Muller transform using deterministic PRNG.
    let u1 = sample_uniform_open01(rng);
    let u2 = sample_uniform_open01(rng);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Marsaglia-Tsang Gamma sampler (with Ahrens-Dieter boost for `shape < 1`) yielding
/// exact mean `mean` and exact squared coefficient of variation `cv2`.
pub(crate) fn sample_gamma_with_mean_cv2(mean: f64, cv2: f64, rng: &mut ChaCha8Rng) -> f64 {
    let shape = (1.0 / cv2).max(1e-4);
    let scale = mean / shape;
    let raw = sample_gamma_unit_scale(shape, rng);
    (raw * scale).max(0.0)
}

fn sample_gamma_unit_scale(shape: f64, rng: &mut ChaCha8Rng) -> f64 {
    if shape < 1.0 {
        let uniform = sample_uniform_open01(rng);
        return sample_gamma_unit_scale(shape + 1.0, rng) * uniform.powf(1.0 / shape);
    }
    let scale_d = shape - 1.0 / 3.0;
    let coeff_c = 1.0 / (9.0 * scale_d).sqrt();
    loop {
        let normal = sample_standard_normal(rng);
        let v_root = 1.0 + coeff_c * normal;
        if v_root <= 0.0 {
            continue;
        }
        let cubed = v_root * v_root * v_root;
        let uniform = sample_uniform_open01(rng);
        let n2 = normal * normal;
        if uniform < 1.0 - 0.0331 * n2 * n2 {
            return scale_d * cubed;
        }
        if uniform.ln() < 0.5 * n2 + scale_d * (1.0 - cubed + cubed.ln()) {
            return scale_d * cubed;
        }
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn sample_token_length(
    mean: u32,
    cv: f64,
    min_tokens: u32,
    max_tokens: u32,
    rng: &mut ChaCha8Rng,
) -> u32 {
    if cv <= 1e-6 {
        return mean.clamp(min_tokens, max_tokens);
    }
    let sample = sample_gamma_with_mean_cv2(f64::from(mean), cv * cv, rng);
    (sample.round() as u32).clamp(min_tokens, max_tokens)
}
