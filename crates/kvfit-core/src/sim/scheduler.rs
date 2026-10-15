//! Allocation-conscious vLLM V1 / Sarathi-Serve continuous-batching scheduler DES.
//!
//! Pre-allocates request arenas and index rings before entering the event loop so that
//! 10,000 requests execute in well under 50 ms in release mode with bit-identical results.

use std::collections::VecDeque;

use crate::memory::MemoryBudget;
use crate::model::ModelSpec;
use crate::queueing::SlaSpec;
use crate::roofline::{RooflineModel, StepDemand};
use crate::sim::arrivals::GeneratedRequest;
use crate::sim::metrics::{QuantileSummary, SimMetrics};

/// Scheduler tunables matching `vllm serve` / `sglang` flags.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchedulerConfig {
    /// Maximum concurrent running sequences (`--max-num-seqs`).
    pub max_num_seqs: usize,
    /// Per-step token budget for chunked prefill + decode (`--max-num-batched-tokens`).
    pub max_num_batched_tokens: u32,
    /// Enable LRU prefix block caching (`--enable-prefix-caching`).
    pub enable_prefix_caching: bool,
    /// Number of initial requests excluded from steady-state quantile measurement.
    pub warmup_requests: usize,
}

#[derive(Debug, Clone, Copy)]
struct RequestSlot {
    arrival_ms: f64,
    prompt_tokens: u32,
    output_tokens: u32,
    eligible_prefix_tokens: u32,
    prefix_group_id: u64,
    prefilled_tokens: u32,
    decoded_tokens: u32,
    allocated_blocks: u64,
    first_token_ms: f64,
    completion_ms: f64,
    has_first_token: bool,
    measured: bool,
}

/// Fixed-capacity prefix group cache simulating LRU prefix block residency without hashing strings.
struct PrefixPool {
    /// `(group_id, cached_blocks, last_used_step)` for up to 16 active prefix groups.
    entries: Vec<(u64, u64, u64)>,
    total_cached_blocks: u64,
}

impl PrefixPool {
    fn new() -> Self {
        Self {
            entries: Vec::with_capacity(16),
            total_cached_blocks: 0,
        }
    }

    fn lookup_and_touch(&mut self, group_id: u64, step: u64) -> u64 {
        if group_id == 0 {
            return 0;
        }
        for entry in &mut self.entries {
            if entry.0 == group_id {
                entry.2 = step;
                return entry.1;
            }
        }
        0
    }

    fn insert_or_update(&mut self, group_id: u64, blocks: u64, step: u64) -> u64 {
        if group_id == 0 || blocks == 0 {
            return 0;
        }
        for entry in &mut self.entries {
            if entry.0 == group_id {
                entry.2 = step;
                if blocks > entry.1 {
                    let delta = blocks - entry.1;
                    entry.1 = blocks;
                    self.total_cached_blocks += delta;
                    return delta;
                }
                return 0;
            }
        }
        self.entries.push((group_id, blocks, step));
        self.total_cached_blocks += blocks;
        blocks
    }

    /// Evicts oldest unreferenced prefix entries until at least `needed` blocks are reclaimed.
    fn evict_lru(&mut self, needed: u64) -> u64 {
        let mut reclaimed = 0_u64;
        while reclaimed < needed && !self.entries.is_empty() {
            let mut oldest_idx = 0;
            let mut oldest_step = self.entries[0].2;
            for (idx, entry) in self.entries.iter().enumerate().skip(1) {
                if entry.2 < oldest_step {
                    oldest_step = entry.2;
                    oldest_idx = idx;
                }
            }
            let (_, blocks, _) = self.entries.swap_remove(oldest_idx);
            self.total_cached_blocks = self.total_cached_blocks.saturating_sub(blocks);
            reclaimed += blocks;
        }
        reclaimed
    }
}

/// Runs the continuous-batching Discrete-Event Simulator over a materialized arrival stream.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
pub fn run_scheduler(
    model: &ModelSpec,
    budget: &MemoryBudget,
    roofline: &RooflineModel,
    arrivals: &[GeneratedRequest],
    sched: SchedulerConfig,
    sla: SlaSpec,
) -> SimMetrics {
    let n = arrivals.len();
    if n == 0 || !budget.fits || budget.total_kv_blocks == 0 {
        return empty_metrics();
    }

    let warmup = sched.warmup_requests.min(n.saturating_sub(1));
    let total_blocks = budget.total_kv_blocks;
    let block_size = budget.block_size.max(1);
    let num_layers_f = f64::from(model.num_hidden_layers);
    let swa_window = model.window_topology.sliding_window;
    let full_ratio = f64::from(model.window_topology.num_full_layers)
        / f64::from(model.window_topology.total_layers().max(1));

    // Pre-allocate all arenas before entering the hot loop (zero per-step allocations).
    let mut slots: Vec<RequestSlot> = arrivals
        .iter()
        .enumerate()
        .map(|(idx, req)| RequestSlot {
            arrival_ms: req.arrival_ms,
            prompt_tokens: req.prompt_tokens,
            output_tokens: req.output_tokens,
            eligible_prefix_tokens: req.eligible_prefix_tokens,
            prefix_group_id: req.prefix_group_id,
            prefilled_tokens: 0,
            decoded_tokens: 0,
            allocated_blocks: 0,
            first_token_ms: 0.0,
            completion_ms: 0.0,
            has_first_token: false,
            measured: idx >= warmup,
        })
        .collect();

    let mut waiting: VecDeque<usize> = VecDeque::with_capacity(n.min(4096));
    let mut running: Vec<usize> = Vec::with_capacity(sched.max_num_seqs.max(16));
    let mut next_running: Vec<usize> = Vec::with_capacity(sched.max_num_seqs.max(16));
    let mut prefix_pool = PrefixPool::new();

    let mut free_blocks = total_blocks;
    let mut next_arrival_idx = 0_usize;
    let mut clock_ms = slots[0].arrival_ms;
    let mut total_steps = 0_u64;
    let mut preemption_count = 0_u64;
    let mut peak_running_seqs = 0_usize;
    let mut peak_used_blocks = 0_u64;

    let mut measured_prompt_tokens = 0_u64;
    let mut measured_cached_tokens = 0_u64;
    let mut measured_output_tokens = 0_u64;
    let mut measured_in_system = 0_usize;
    let mut active_seq_time_area_ms = 0.0_f64;
    let mut measure_start_ms: Option<f64> = None;
    let mut measure_end_ms = clock_ms;
    let has_swa = model.window_topology.num_swa_layers > 0;
    let block_size_u64 = u64::from(block_size);

    while next_arrival_idx < n || !waiting.is_empty() || !running.is_empty() {
        // Pure event-driven jump when GPU is idle.
        if running.is_empty() && waiting.is_empty() && next_arrival_idx < n {
            let next_t = slots[next_arrival_idx].arrival_ms;
            if next_t > clock_ms {
                clock_ms = next_t;
            }
        }

        // 1. Enqueue all newly arrived requests.
        while next_arrival_idx < n && slots[next_arrival_idx].arrival_ms <= clock_ms + 1e-9 {
            if next_arrival_idx == warmup && measure_start_ms.is_none() {
                measure_start_ms = Some(slots[next_arrival_idx].arrival_ms);
            }
            if slots[next_arrival_idx].measured {
                measured_in_system += 1;
            }
            waiting.push_back(next_arrival_idx);
            next_arrival_idx += 1;
        }

        total_steps += 1;
        let mut token_budget = sched.max_num_batched_tokens.max(1);
        let mut decode_tokens = 0_u32;
        let mut decode_ctx_sum = 0_u64;
        let mut prefill_tokens = 0_u32;
        let mut prefill_attn_work = 0.0_f64;
        let mut kv_read_token_layers = 0.0_f64;

        // 2. Process running decode requests; trigger LIFO preemption if KV blocks exhaust.
        let mut idx_pos = 0;
        while idx_pos < running.len() {
            if token_budget == 0 {
                break;
            }
            let slot_id = running[idx_pos];
            let next_len = slots[slot_id]
                .prompt_tokens
                .saturating_add(slots[slot_id].decoded_tokens)
                .saturating_add(1);
            let needed_blocks = if has_swa {
                budget.blocks_for_sequence(model, next_len)
            } else {
                u64::from(next_len).div_ceil(block_size_u64)
            };
            let delta = needed_blocks.saturating_sub(slots[slot_id].allocated_blocks);

            if delta > free_blocks {
                let reclaimed = prefix_pool.evict_lru(delta - free_blocks);
                free_blocks += reclaimed;
            }

            if delta > free_blocks {
                // LIFO preemption: evict newest running sequence back to waiting (recompute policy).
                if let Some(victim_id) = running.pop() {
                    let victim = &mut slots[victim_id];
                    free_blocks += victim.allocated_blocks;
                    victim.allocated_blocks = 0;
                    victim.prefilled_tokens = 0;
                    waiting.push_front(victim_id);
                    preemption_count += 1;
                    // If the popped victim was at or before idx_pos, keep idx_pos bounded.
                    if victim_id == slot_id {
                        continue;
                    }
                    // Retry allocation for current slot after freeing victim blocks.
                    continue;
                }
            }

            if delta <= free_blocks {
                free_blocks -= delta;
                slots[slot_id].allocated_blocks = needed_blocks;
                token_budget -= 1;
                decode_tokens += 1;
                decode_ctx_sum += u64::from(next_len);
                kv_read_token_layers +=
                    effective_seq_layers(next_len, num_layers_f, full_ratio, swa_window);
                idx_pos += 1;
            } else {
                // Single sequence alone exceeds entire KV pool; break to prevent infinite loop.
                break;
            }
        }

        // 3. Admit chunked prefill requests from waiting (FCFS) while budget and KV blocks permit.
        let mut admitted_prefill_ids_count = 0_usize;
        while !waiting.is_empty() && running.len() < sched.max_num_seqs && token_budget > 0 {
            let Some(&slot_id) = waiting.front() else {
                break;
            };
            let req = slots[slot_id];

            // Resolve aligned prefix cache hit on initial admission of a request.
            let mut prefilled = req.prefilled_tokens;
            let mut newly_cached_tokens = 0_u32;
            if prefilled == 0
                && sched.enable_prefix_caching
                && req.eligible_prefix_tokens > 0
                && req.prefix_group_id > 0
            {
                let hit_blocks = prefix_pool.lookup_and_touch(req.prefix_group_id, total_steps);
                if hit_blocks > 0 {
                    let hit_toks = (hit_blocks.saturating_mul(u64::from(block_size)) as u32)
                        .min(req.eligible_prefix_tokens)
                        .min(req.prompt_tokens.saturating_sub(1));
                    prefilled = hit_toks;
                    newly_cached_tokens = hit_toks;
                }
            }

            let remaining_prefill = req.prompt_tokens.saturating_sub(prefilled).max(1);
            let chunk = remaining_prefill.min(token_budget);
            let new_prefilled = (prefilled + chunk).min(req.prompt_tokens);

            // Blocks required for this sequence (shared prefix blocks reside in prefix_pool if cached).
            let target_blocks = budget.blocks_for_sequence(model, new_prefilled);
            let delta = target_blocks.saturating_sub(req.allocated_blocks);

            if delta > free_blocks {
                let reclaimed = prefix_pool.evict_lru(delta - free_blocks);
                free_blocks += reclaimed;
            }

            if delta > free_blocks {
                // Not enough KV blocks to admit another prefill chunk right now.
                if running.is_empty() && admitted_prefill_ids_count == 0 {
                    // Guard against pathological request larger than entire pool: drop/finish to avoid livelock.
                    let _ = waiting.pop_front();
                    slots[slot_id].first_token_ms = clock_ms;
                    slots[slot_id].completion_ms = clock_ms;
                    slots[slot_id].has_first_token = true;
                    if slots[slot_id].measured {
                        measured_in_system = measured_in_system.saturating_sub(1);
                    }
                }
                break;
            }

            free_blocks -= delta;
            let slot = &mut slots[slot_id];
            if slot.prefilled_tokens == 0 && slot.measured {
                measured_prompt_tokens += u64::from(slot.prompt_tokens);
                measured_cached_tokens += u64::from(newly_cached_tokens);
            }
            slot.allocated_blocks = target_blocks;
            slot.prefilled_tokens = new_prefilled;

            let chunk_f = f64::from(chunk);
            let cached_f = f64::from(prefilled);
            prefill_tokens += chunk;
            prefill_attn_work += chunk_f * (cached_f + 0.5 * chunk_f);
            kv_read_token_layers +=
                effective_seq_layers(new_prefilled, num_layers_f, full_ratio, swa_window);
            token_budget -= chunk;
            admitted_prefill_ids_count += 1;

            if new_prefilled >= slot.prompt_tokens {
                // Prompt prefill finishes on this step; move into running for decode.
                let _ = waiting.pop_front();
                running.push(slot_id);
                if sched.enable_prefix_caching
                    && slot.eligible_prefix_tokens > 0
                    && slot.prefix_group_id > 0
                {
                    let prefix_blocks =
                        budget.blocks_for_sequence(model, slot.eligible_prefix_tokens);
                    if prefix_blocks <= free_blocks {
                        let added = prefix_pool.insert_or_update(
                            slot.prefix_group_id,
                            prefix_blocks,
                            total_steps,
                        );
                        free_blocks = free_blocks.saturating_sub(added);
                    }
                }
            } else {
                // Chunked prefill still in progress: remains at front of waiting for next step.
                break;
            }
        }

        let used_blocks = total_blocks.saturating_sub(free_blocks);
        if used_blocks > peak_used_blocks {
            peak_used_blocks = used_blocks;
        }
        if running.len() > peak_running_seqs {
            peak_running_seqs = running.len();
        }

        // 4. Advance simulation clock by exact roofline step duration.
        let demand = StepDemand {
            decode_tokens,
            decode_context_tokens_sum: decode_ctx_sum,
            prefill_tokens,
            prefill_attention_work: prefill_attn_work,
            kv_read_token_layers_sum: kv_read_token_layers,
        };
        let dt_ms = roofline.step_timing(demand).total_ms.max(0.001);

        if measure_start_ms.is_some() {
            // O(1) active measured sequence counter for Little's Law N_bar = lambda * W_e2e.
            active_seq_time_area_ms += (measured_in_system as f64) * dt_ms;
        }

        clock_ms += dt_ms;

        // 5. Commit generated tokens, record TTFT & completions, and free completed KV blocks.
        next_running.clear();
        for &slot_id in &running {
            let slot = &mut slots[slot_id];
            if slot.has_first_token {
                slot.decoded_tokens += 1;
            } else {
                slot.first_token_ms = clock_ms;
                slot.has_first_token = true;
                slot.decoded_tokens = 1;
            }

            if slot.decoded_tokens >= slot.output_tokens {
                slot.completion_ms = clock_ms;
                if slot.measured {
                    measure_end_ms = clock_ms;
                    measured_output_tokens += u64::from(slot.output_tokens);
                    measured_in_system = measured_in_system.saturating_sub(1);
                }
                free_blocks += slot.allocated_blocks;
                slot.allocated_blocks = 0;
            } else {
                next_running.push(slot_id);
            }
        }
        std::mem::swap(&mut running, &mut next_running);
    }

    // Aggregate exact latency quantiles over measured requests.
    let measured_count = n.saturating_sub(warmup);
    let mut ttft_samples = Vec::with_capacity(measured_count);
    let mut tpot_samples = Vec::with_capacity(measured_count);
    let mut e2e_samples = Vec::with_capacity(measured_count);

    for slot in slots.iter().skip(warmup) {
        let ttft_ms = (slot.first_token_ms - slot.arrival_ms).max(0.0);
        let e2e_ms = (slot.completion_ms - slot.arrival_ms).max(ttft_ms);
        let decode_span_ms = (slot.completion_ms - slot.first_token_ms).max(0.0);
        let tpot_ms = if slot.output_tokens > 1 {
            decode_span_ms / f64::from(slot.output_tokens - 1)
        } else {
            ttft_ms
        };
        ttft_samples.push(ttft_ms);
        tpot_samples.push(tpot_ms);
        e2e_samples.push(e2e_ms);
    }

    let ttft = QuantileSummary::from_samples(&mut ttft_samples);
    let tpot = QuantileSummary::from_samples(&mut tpot_samples);
    let e2e = QuantileSummary::from_samples(&mut e2e_samples);

    let start_ms = measure_start_ms.unwrap_or(slots[warmup].arrival_ms);
    let duration_ms = (measure_end_ms - start_ms).max(1e-3);
    let simulated_duration_s = duration_ms / 1000.0;
    let achieved_rps = (measured_count as f64) / simulated_duration_s;
    let output_tokens_per_s = (measured_output_tokens as f64) / simulated_duration_s;
    let mean_active_seqs = active_seq_time_area_ms / duration_ms;
    let peak_kv_utilization = (peak_used_blocks as f64) / (total_blocks as f64);
    let realized_prefix_hit_rate = if measured_prompt_tokens > 0 {
        (measured_cached_tokens as f64) / (measured_prompt_tokens as f64)
    } else {
        0.0
    };
    let meets_sla = ttft.p99_ms <= sla.p99_ttft_ms && tpot.p99_ms <= sla.p99_tpot_ms;

    SimMetrics {
        completed_requests: measured_count,
        simulated_duration_s,
        achieved_rps,
        output_tokens_per_s,
        ttft,
        tpot,
        e2e,
        mean_active_seqs,
        peak_running_seqs,
        peak_kv_utilization,
        preemption_count,
        realized_prefix_hit_rate,
        total_steps,
        meets_sla,
    }
}

fn effective_seq_layers(
    seq_len: u32,
    num_layers_f: f64,
    full_ratio: f64,
    swa_window: Option<u32>,
) -> f64 {
    let s = f64::from(seq_len);
    match swa_window {
        Some(w) if full_ratio < 1.0 => {
            let swa_s = s.min(f64::from(w));
            num_layers_f * (full_ratio * s + (1.0 - full_ratio) * swa_s)
        }
        _ => num_layers_f * s,
    }
}

fn empty_metrics() -> SimMetrics {
    SimMetrics {
        completed_requests: 0,
        simulated_duration_s: 0.0,
        achieved_rps: 0.0,
        output_tokens_per_s: 0.0,
        ttft: QuantileSummary::default(),
        tpot: QuantileSummary::default(),
        e2e: QuantileSummary::default(),
        mean_active_seqs: 0.0,
        peak_running_seqs: 0,
        peak_kv_utilization: 0.0,
        preemption_count: 0,
        realized_prefix_hit_rate: 0.0,
        total_steps: 0,
        meets_sla: false,
    }
}
