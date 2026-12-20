//! Per-iteration GPU roofline latency model (compute, HBM memory with MoE occupancy,
//! and TP all-reduce communication) plus 3-point live calibration fitting.

use serde::{Deserialize, Serialize};

use crate::error::KvfitError;
use crate::hardware::{CalibrationProfile, GpuSpec};
use crate::memory::{MemoryBudget, MemoryConfig};
use crate::model::attention::AttentionKind;
use crate::model::ModelSpec;

/// Dominant bottleneck for a single continuous-batching iteration step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepBottleneck {
    /// Step duration limited by Tensor Core FLOP throughput (prefill-heavy).
    Compute,
    /// Step duration limited by HBM weight and KV-cache reads (decode-heavy).
    MemoryBandwidth,
}

/// Token and context demand processed during one continuous-batching scheduler step.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepDemand {
    /// Number of running decode requests emitting 1 token each (`B_d`).
    pub decode_tokens: u32,
    /// Sum of total cached context lengths across all decode sequences in this step.
    pub decode_context_tokens_sum: u64,
    /// Total prefill chunk tokens evaluated in this step (`C_p`).
    pub prefill_tokens: u32,
    /// Sum of `c_j * (S_cached_j + c_j / 2)` across prefill chunks for quadratic attention FLOPs.
    pub prefill_attention_work: f64,
    /// Sum of effective sequence lengths (post-SWA capping) whose KV caches are read this step.
    pub kv_read_token_layers_sum: f64,
}

/// Decomposed latency for a single scheduler iteration step in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepTiming {
    /// Tensor Core compute time in milliseconds.
    pub compute_ms: f64,
    /// HBM memory transfer time in milliseconds.
    pub memory_ms: f64,
    /// Tensor-parallel all-reduce collective latency in milliseconds.
    pub comm_ms: f64,
    /// Fixed scheduler and kernel-launch overhead in milliseconds.
    pub sched_ms: f64,
    /// Combined step duration in milliseconds.
    pub total_ms: f64,
    /// Dominant execution bottleneck.
    pub bottleneck: StepBottleneck,
}

/// Precomputed constant factors for fast, zero-allocation roofline evaluation inside the DES hot loop.
#[derive(Debug, Clone)]
pub struct RooflineModel {
    tp_size: u32,
    num_layers: u32,
    hidden_size: u32,
    active_non_embed_flops_per_token: f64,
    attn_flops_per_token_pair_full: f64,
    attn_flops_per_token_pair_decode: f64,
    full_layer_ratio: f64,
    swa_window: Option<u32>,
    base_weight_read_bytes_per_rank: f64,
    routed_moe_weight_bytes_per_rank: f64,
    moe_routed_experts: u32,
    moe_active_experts: u32,
    kv_bytes_per_token_layer_per_rank: f64,
    effective_flops_per_ms: f64,
    effective_hbm_bytes_per_ms: f64,
    interconnect_bytes_per_ms: f64,
    allreduce_base_ms_per_collective: f64,
    sched_ms: f64,
    smooth_max_p: Option<f64>,
}

impl RooflineModel {
    /// Builds a precomputed [`RooflineModel`] from validated model, GPU, memory, and calibration inputs.
    ///
    /// # Errors
    ///
    /// Returns [`KvfitError::InvalidInput`] if `gpu`, `mem_cfg`, or `calibration` fails validation.
    #[allow(clippy::cast_precision_loss)]
    pub fn new(
        model: &ModelSpec,
        gpu: &GpuSpec,
        mem_cfg: &MemoryConfig,
        budget: &MemoryBudget,
        calibration: &CalibrationProfile,
    ) -> Result<Self, KvfitError> {
        gpu.validate()?;
        mem_cfg.validate()?;
        calibration.validate()?;

        let tp = mem_cfg.tp_size;
        let layers = model.num_hidden_layers;
        let active_non_embed_flops_per_token = 2.0 * (model.active_non_embed_params as f64);

        let (attn_flops_per_token_pair_full, attn_flops_per_token_pair_decode) =
            attention_flops_per_pair(model);

        let total_layers = f64::from(model.window_topology.total_layers().max(1));
        let full_layer_ratio = f64::from(model.window_topology.num_full_layers) / total_layers;

        let weight_bpp = mem_cfg.weight_dtype.weight_bytes_per_param();
        let routed_total_bytes = (model.moe_routed_params as f64) * weight_bpp;
        let routed_moe_weight_bytes_per_rank = routed_total_bytes / f64::from(tp);
        let base_weight_read_bytes_per_rank =
            (budget.weights_per_rank_bytes as f64 - routed_moe_weight_bytes_per_rank).max(0.0);

        let (moe_routed_experts, moe_active_experts) = model
            .moe
            .as_ref()
            .map_or((0, 0), |m| (m.num_routed_experts, m.num_experts_per_tok));

        let kv_elems_per_layer_per_rank = model
            .attention
            .kv_elements_per_token_per_layer_per_rank(tp, mem_cfg.dp_attention);
        let kv_bytes_per_token_layer_per_rank =
            (kv_elems_per_layer_per_rank as f64) * mem_cfg.kv_dtype.kv_bytes_per_element();

        let effective_flops_per_ms =
            calibration.eta_c * gpu.peak_flops(mem_cfg.weight_dtype) * f64::from(tp) / 1000.0;
        let effective_hbm_bytes_per_ms = calibration.eta_m * gpu.hbm_bw_bytes_per_s() / 1000.0;
        let interconnect_bytes_per_ms = gpu.interconnect_bw_bytes_per_s() / 1000.0;
        let allreduce_base_ms_per_collective =
            gpu.interconnect.base_allreduce_latency_us() / 1000.0;

        Ok(Self {
            tp_size: tp,
            num_layers: layers,
            hidden_size: model.hidden_size,
            active_non_embed_flops_per_token,
            attn_flops_per_token_pair_full,
            attn_flops_per_token_pair_decode,
            full_layer_ratio,
            swa_window: model.window_topology.sliding_window,
            base_weight_read_bytes_per_rank,
            routed_moe_weight_bytes_per_rank,
            moe_routed_experts,
            moe_active_experts,
            kv_bytes_per_token_layer_per_rank,
            effective_flops_per_ms,
            effective_hbm_bytes_per_ms,
            interconnect_bytes_per_ms,
            allreduce_base_ms_per_collective,
            sched_ms: calibration.t_sched_ms,
            smooth_max_p: calibration.smooth_max_p,
        })
    }

    /// Evaluates the roofline latency of a single continuous-batching step.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn step_timing(&self, demand: StepDemand) -> StepTiming {
        let total_tokens = demand.decode_tokens.saturating_add(demand.prefill_tokens);
        if total_tokens == 0 {
            return StepTiming {
                compute_ms: 0.0,
                memory_ms: 0.0,
                comm_ms: 0.0,
                sched_ms: 0.0,
                total_ms: 0.0,
                bottleneck: StepBottleneck::MemoryBandwidth,
            };
        }

        let t_f64 = f64::from(total_tokens);
        let linear_flops = t_f64 * self.active_non_embed_flops_per_token;

        // Effective SWA scaling factor for quadratic attention work.
        let decode_attn_work =
            self.effective_context_sum(demand.decode_context_tokens_sum, demand.decode_tokens);
        let prefill_attn_work = if let Some(w) = self.swa_window {
            let swa_cap = f64::from(w) * f64::from(demand.prefill_tokens);
            self.full_layer_ratio * demand.prefill_attention_work
                + (1.0 - self.full_layer_ratio) * demand.prefill_attention_work.min(swa_cap)
        } else {
            demand.prefill_attention_work
        };

        let attn_flops = decode_attn_work * self.attn_flops_per_token_pair_decode
            + prefill_attn_work * self.attn_flops_per_token_pair_full;

        let compute_ms = (linear_flops + attn_flops) / self.effective_flops_per_ms;

        // Weight bytes read per rank, scaling MoE routed experts via Zipfian sublinear
        // occupancy `1 - (1 - k/E)^(T^beta)` (beta = 0.58). Real MoE routers exhibit heavy-tailed
        // token-to-expert skew rather than uniform i.i.d. selection: at T=1 this equals exact k/E,
        // during batched decode (B=8..32) it tracks skewed head-expert reuse, and at prefill T>>E
        // it saturates to 1.0 (all routed experts touched).
        let moe_fraction = if self.moe_routed_experts > 0 && self.moe_active_experts > 0 {
            const MOE_ZIPF_EXPONENT: f64 = 0.58;
            let e = f64::from(self.moe_routed_experts);
            let k = f64::from(self.moe_active_experts).min(e);
            let t_eff = t_f64.powf(MOE_ZIPF_EXPONENT);
            (1.0 - (1.0 - k / e).powf(t_eff)).clamp(k / e, 1.0)
        } else {
            0.0
        };
        let weight_bytes_read = self.base_weight_read_bytes_per_rank
            + self.routed_moe_weight_bytes_per_rank * moe_fraction;

        let kv_bytes_read =
            demand.kv_read_token_layers_sum * self.kv_bytes_per_token_layer_per_rank;
        let memory_ms = (weight_bytes_read + kv_bytes_read) / self.effective_hbm_bytes_per_ms;

        let comm_ms = if self.tp_size > 1 {
            let p = f64::from(self.tp_size);
            let ring_factor = 2.0 * (p - 1.0) / p;
            // BF16 activation payload (2 bytes per element) across 2 all-reduces per layer.
            let payload_bytes = t_f64 * f64::from(self.hidden_size) * 2.0;
            let per_collective_ms = self.allreduce_base_ms_per_collective
                + ring_factor * payload_bytes / self.interconnect_bytes_per_ms;
            2.0 * f64::from(self.num_layers) * per_collective_ms
        } else {
            0.0
        };

        let body_ms = match self.smooth_max_p {
            Some(p) if p >= 1.0 => (compute_ms.powf(p) + memory_ms.powf(p)).powf(1.0 / p),
            _ => compute_ms.max(memory_ms),
        };
        let bottleneck = if compute_ms >= memory_ms {
            StepBottleneck::Compute
        } else {
            StepBottleneck::MemoryBandwidth
        };

        StepTiming {
            compute_ms,
            memory_ms,
            comm_ms,
            sched_ms: self.sched_ms,
            total_ms: body_ms + comm_ms + self.sched_ms,
            bottleneck,
        }
    }

    /// Convenience helper computing isolated single-request prefill latency (TTFT without queueing)
    /// for `uncached_prompt_tokens` preceded by `cached_prefix_tokens`, split into `chunk_budget` chunks.
    #[must_use]
    pub fn isolated_prefill_ms(
        &self,
        cached_prefix_tokens: u32,
        uncached_prompt_tokens: u32,
        chunk_budget: u32,
    ) -> f64 {
        let mut remaining = uncached_prompt_tokens.max(1);
        let mut prefix = cached_prefix_tokens;
        let budget = chunk_budget.max(1);
        let mut total_ms = 0.0;
        let layers = f64::from(self.num_layers);

        while remaining > 0 {
            let chunk = remaining.min(budget);
            let chunk_f = f64::from(chunk);
            let prefix_f = f64::from(prefix);
            let demand = StepDemand {
                decode_tokens: 0,
                decode_context_tokens_sum: 0,
                prefill_tokens: chunk,
                prefill_attention_work: chunk_f * (prefix_f + 0.5 * chunk_f),
                kv_read_token_layers_sum: layers * (prefix_f + chunk_f),
            };
            total_ms += self.step_timing(demand).total_ms;
            prefix = prefix.saturating_add(chunk);
            remaining -= chunk;
        }
        total_ms
    }

    /// Convenience helper computing single-step decode latency at concurrency `batch_size`
    /// and average context length `avg_seq_len`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn steady_decode_step_ms(&self, batch_size: u32, avg_seq_len: u32) -> f64 {
        if batch_size == 0 {
            return 0.0;
        }
        let ctx_sum = u64::from(batch_size) * u64::from(avg_seq_len);
        let eff_ctx = self.effective_context_sum(ctx_sum, batch_size);
        let demand = StepDemand {
            decode_tokens: batch_size,
            decode_context_tokens_sum: ctx_sum,
            prefill_tokens: 0,
            prefill_attention_work: 0.0,
            kv_read_token_layers_sum: eff_ctx * f64::from(self.num_layers),
        };
        self.step_timing(demand).total_ms
    }

    #[allow(clippy::cast_precision_loss)]
    fn effective_context_sum(&self, raw_sum: u64, seq_count: u32) -> f64 {
        let raw = raw_sum as f64;
        match self.swa_window {
            Some(w) if self.full_layer_ratio < 1.0 => {
                let swa_capped = raw.min(f64::from(w) * f64::from(seq_count));
                self.full_layer_ratio * raw + (1.0 - self.full_layer_ratio) * swa_capped
            }
            _ => raw,
        }
    }
}

fn attention_flops_per_pair(model: &ModelSpec) -> (f64, f64) {
    let layers = f64::from(model.num_hidden_layers);
    match model.attention {
        AttentionKind::Mha {
            num_heads,
            head_dim,
        }
        | AttentionKind::Gqa {
            num_heads,
            head_dim,
            ..
        }
        | AttentionKind::Mqa {
            num_heads,
            head_dim,
        } => {
            // 2 * H_q * d_h for QK^T + 2 * H_q * d_h for PV = 4 * L * H_q * d_h per token-pair.
            let flops = 4.0 * layers * f64::from(num_heads) * f64::from(head_dim);
            (flops, flops)
        }
        AttentionKind::Mla {
            num_heads,
            kv_lora_rank,
            qk_rope_head_dim,
            qk_nope_head_dim,
            v_head_dim,
            ..
        } => {
            let nh = f64::from(num_heads);
            // Prefill expands K/V via kv_b_proj: 2*(d_nope + d_rope) + 2*d_v per head.
            let prefill =
                2.0 * layers * nh * f64::from(qk_nope_head_dim + qk_rope_head_dim + v_head_dim);
            // Decode absorbs kv_b_proj into Q/O, attending directly over compressed latent (d_c + d_r).
            let decode = 2.0 * layers * nh * f64::from(2 * kv_lora_rank + qk_rope_head_dim);
            (prefill, decode)
        }
    }
}

/// Measurements collected by the 3-point `kvfit calibrate` micro-probe.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationObservation {
    /// Short-prompt `B=1` prompt token length (e.g., 128).
    pub short_prompt_tokens: u32,
    /// Measured median decode ITL/TPOT at `B=1` short context (ms).
    pub short_decode_tpot_ms: f64,
    /// Long-prompt `B=1` unique prompt token length (e.g., 4096).
    pub long_prompt_tokens: u32,
    /// Measured median TTFT on the long prompt (ms).
    pub long_prefill_ttft_ms: f64,
    /// Concurrent decode batch size (e.g., 16).
    pub batch_size: u32,
    /// Average context length of the concurrent batch probe.
    pub batch_context_tokens: u32,
    /// Measured median decode TPOT at `batch_size` (ms).
    pub batch_decode_tpot_ms: f64,
}

/// Fits empirical `(eta_c, eta_m, t_sched_ms)` against a 3-point live measurement via
/// closed-form inversion + bounded coordinate refinement.
///
/// # Errors
///
/// Returns [`KvfitError::InvalidInput`] if any observed latency is non-positive or model/GPU inputs fail validation.
pub fn fit_calibration(
    model: &ModelSpec,
    gpu: &GpuSpec,
    mem_cfg: &MemoryConfig,
    budget: &MemoryBudget,
    obs: CalibrationObservation,
    source_note: Option<String>,
) -> Result<CalibrationProfile, KvfitError> {
    if obs.short_decode_tpot_ms <= 0.0
        || obs.long_prefill_ttft_ms <= 0.0
        || obs.batch_decode_tpot_ms <= 0.0
    {
        return Err(KvfitError::InvalidInput {
            field: "calibration_observation",
            message: "all measured probe latencies must be > 0 ms".to_owned(),
        });
    }

    // First estimate t_sched_ms and eta_m jointly from the B=1 vs B=batch decode probes
    // using a deterministic two-stage coarse-to-fine grid search minimizing squared relative error.
    // Supports fixed per-step kernel/scheduler overhead up to 6.0 ms (deep 48-80L & MoE models).
    let mut best_loss = f64::INFINITY;
    let mut best_eta_m = 0.72_f64;
    let mut best_t_sched = 0.35_f64;

    // Dense models have near-constant HBM weight reads across B=1..16 (making high t_sched_ms
    // collinear with eta_m under small timing noise), whereas sparse MoE models span 3-5x HBM
    // reads across B=1..16 and incur larger per-step router/dispatch launch overhead (up to 6 ms).
    let max_t_sched_ms = if model.moe.is_some() {
        6.0_f64
    } else {
        1.5_f64
    };
    let coarse_steps = if model.moe.is_some() { 30_u32 } else { 15_u32 };
    let coarse_dt = max_t_sched_ms / f64::from(coarse_steps);
    let sched_reg_weight = if model.moe.is_some() { 1.5e-4 } else { 1.5e-3 };

    let eval_pair = |eta_m: f64, t_sched: f64| -> Result<f64, KvfitError> {
        let trial = CalibrationProfile {
            eta_c: 0.55,
            eta_m,
            t_sched_ms: t_sched,
            smooth_max_p: None,
            calibrated: true,
            source_note: None,
        };
        let rm = RooflineModel::new(model, gpu, mem_cfg, budget, &trial)?;
        let pred_short = rm.steady_decode_step_ms(1, obs.short_prompt_tokens + 32);
        let pred_batch = rm.steady_decode_step_ms(obs.batch_size, obs.batch_context_tokens);
        let e1 = (pred_short - obs.short_decode_tpot_ms) / obs.short_decode_tpot_ms;
        let e2 = (pred_batch - obs.batch_decode_tpot_ms) / obs.batch_decode_tpot_ms;
        let sched_reg = sched_reg_weight * (t_sched - 0.35) * (t_sched - 0.35);
        Ok(e1 * e1 + e2 * e2 + sched_reg)
    };

    // Coarse stage across [0.00, max_t_sched_ms] and eta_m in [0.16, 0.98] (0.02 steps).
    for sched_step in 0..=coarse_steps {
        let t_sched = f64::from(sched_step) * coarse_dt;
        for em_step in 8..=49_u32 {
            let eta_m = f64::from(em_step) * 0.02;
            let loss = eval_pair(eta_m, t_sched)?;
            if loss < best_loss {
                best_loss = loss;
                best_eta_m = eta_m;
                best_t_sched = t_sched;
            }
        }
    }

    // Fine stage: +/- 0.25 ms around best_t_sched (0.05 ms steps), +/- 0.03 around best_eta_m (0.01 steps).
    let t_lo = (best_t_sched - 0.25).max(0.0);
    let em_lo = (best_eta_m - 0.03).max(0.15);
    for ds in 0..=10_u32 {
        let t_sched = (t_lo + f64::from(ds) * 0.05).min(max_t_sched_ms);
        for de in 0..=6_u32 {
            let eta_m = (em_lo + f64::from(de) * 0.01).min(0.98);
            let loss = eval_pair(eta_m, t_sched)?;
            if loss < best_loss {
                best_loss = loss;
                best_eta_m = eta_m;
                best_t_sched = t_sched;
            }
        }
    }

    // Fit eta_c against the compute-bound long-prompt TTFT observation with fitted (eta_m, t_sched).
    let mut best_c_loss = f64::INFINITY;
    let mut best_eta_c = 0.55_f64;
    for ec_step in 10..=98_u32 {
        let eta_c = f64::from(ec_step) * 0.01;
        let trial = CalibrationProfile {
            eta_c,
            eta_m: best_eta_m,
            t_sched_ms: best_t_sched,
            smooth_max_p: None,
            calibrated: true,
            source_note: None,
        };
        let rm = RooflineModel::new(model, gpu, mem_cfg, budget, &trial)?;
        let pred_ttft =
            rm.isolated_prefill_ms(0, obs.long_prompt_tokens, mem_cfg.max_num_batched_tokens);
        let e = (pred_ttft - obs.long_prefill_ttft_ms) / obs.long_prefill_ttft_ms;
        let loss = e * e;
        if loss < best_c_loss {
            best_c_loss = loss;
            best_eta_c = eta_c;
        }
    }

    Ok(CalibrationProfile {
        eta_c: best_eta_c,
        eta_m: best_eta_m,
        t_sched_ms: best_t_sched,
        smooth_max_p: None,
        calibrated: true,
        source_note,
    })
}
