//! Block-aligned local radix-tree prefix-overlap auditor and silent cache-breakage detector.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Bucket in the first-divergence token-offset histogram.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DivergenceBucket {
    /// Inclusive starting token index of this block bucket.
    pub token_offset_start: u32,
    /// Exclusive ending token index of this block bucket.
    pub token_offset_end: u32,
    /// Number of prompt pairs/requests diverging in this token offset range.
    pub request_count: usize,
}

/// Summary produced by auditing a corpus of prompts with a block-aligned prefix radix tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefixAuditReport {
    /// Block alignment granularity in tokens (default `16`, matching vLLM APC).
    pub block_size: u32,
    /// Total prompts analyzed.
    pub total_prompts: usize,
    /// Total aligned full blocks across all prompts.
    pub total_aligned_blocks: u64,
    /// Aligned blocks matching an already-cached block in the simulated LRU radix tree.
    pub cached_hit_blocks: u64,
    /// Theoretical maximum block-aligned prefix-cache hit rate (`0.0..=1.0`).
    pub theoretical_hit_rate: f64,
    /// Per-prompt fraction of aligned blocks that hit cache (for cold/warm stratification).
    pub per_prompt_hit_rates: Vec<f64>,
    /// Histogram of token offsets where prompts first diverge from previously seen prefixes.
    pub first_divergence_histogram: Vec<DivergenceBucket>,
    /// True if >50% of prompts diverge within the first block (`0..block_size`), suggesting
    /// an early dynamic timestamp/UUID breaking prefix caching.
    pub early_divergence_detected: bool,
}

/// Diagnostic emitted when live observed TTFT fails to reflect high theoretical prefix overlap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefixMismatchDiagnostic {
    /// Local corpus theoretical block-aligned hit rate (`0.0..=1.0`).
    pub theoretical_hit_rate: f64,
    /// Median TTFT on cold-prefix requests (ms).
    pub cold_p50_ttft_ms: f64,
    /// Median TTFT on warm-prefix requests (ms).
    pub warm_p50_ttft_ms: f64,
    /// Observed relative TTFT reduction `(cold - warm) / cold`.
    pub observed_ttft_reduction: f64,
    /// True when theoretical overlap is high (`>= 0.30`) yet observed reduction is low (`< 0.15`).
    pub mismatch_detected: bool,
    /// Actionable root-cause message.
    pub summary: String,
}

/// Deterministic lightweight tokenizer approximating BPE token IDs from raw text without
/// requiring external HF tokenizer binaries (splits on whitespace and punctuation boundaries).
#[must_use]
pub fn tokenize_approx(text: &str) -> Vec<u32> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    let flush = |buf: &mut String, out: &mut Vec<u32>| {
        if !buf.is_empty() {
            out.push(fnv1a_32(buf.as_bytes()));
            buf.clear();
        }
    };

    for ch in text.chars() {
        if ch.is_whitespace() {
            flush(&mut current, &mut tokens);
        } else if ch.is_ascii_punctuation() {
            flush(&mut current, &mut tokens);
            let mut b = [0_u8; 4];
            let encoded = ch.encode_utf8(&mut b);
            tokens.push(fnv1a_32(encoded.as_bytes()));
        } else {
            current.push(ch);
            // Break very long words/IDs (e.g., UUIDs, hex hashes) into 4-char subword chunks.
            if current.len() >= 8 {
                flush(&mut current, &mut tokens);
            }
        }
    }
    flush(&mut current, &mut tokens);
    tokens
}

/// Audits a corpus of raw prompt strings using [`tokenize_approx`].
#[must_use]
pub fn audit_text_prompts(
    prompts: &[String],
    block_size: u32,
    lru_block_capacity: usize,
) -> PrefixAuditReport {
    let tokenized: Vec<Vec<u32>> = prompts.iter().map(|p| tokenize_approx(p)).collect();
    audit_token_prompts(&tokenized, block_size, lru_block_capacity)
}

/// Audits a corpus of token-ID sequences with a block-aligned chained-hash radix cache
/// (`block_hash = hash(parent_block_hash, block_tokens)`), matching vLLM APC semantics.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn audit_token_prompts(
    prompts: &[Vec<u32>],
    block_size: u32,
    lru_block_capacity: usize,
) -> PrefixAuditReport {
    let blk = block_size.max(1) as usize;
    let capacity = lru_block_capacity.max(1);

    // Maps chained block hash -> last-access sequence number (for LRU eviction).
    let mut cache: HashMap<u64, u64> = HashMap::new();
    let mut access_clock = 0_u64;

    let mut total_aligned_blocks = 0_u64;
    let mut cached_hit_blocks = 0_u64;
    let mut per_prompt_hit_rates = Vec::with_capacity(prompts.len());
    let mut divergence_counts: HashMap<u32, usize> = HashMap::new();
    let mut early_divergences = 0_usize;

    for (prompt_idx, tokens) in prompts.iter().enumerate() {
        let num_full_blocks = tokens.len() / blk;
        total_aligned_blocks += num_full_blocks as u64;

        let mut parent_hash = 0xcbf2_9ce4_8422_2325_u64; // FNV-1a 64-bit offset basis
        let mut hits_for_prompt = 0_u64;
        let mut prefix_still_matching = true;
        let mut first_div_block: Option<u32> = None;

        for b_idx in 0..num_full_blocks {
            let slice = &tokens[b_idx * blk..(b_idx + 1) * blk];
            let block_hash = chain_block_hash(parent_hash, slice);
            access_clock += 1;

            if prefix_still_matching {
                if let Some(last_seen) = cache.get_mut(&block_hash) {
                    *last_seen = access_clock;
                    hits_for_prompt += 1;
                } else {
                    prefix_still_matching = false;
                    first_div_block = Some(b_idx as u32);
                    insert_lru(&mut cache, block_hash, access_clock, capacity);
                }
            } else {
                insert_lru(&mut cache, block_hash, access_clock, capacity);
            }
            parent_hash = block_hash;
        }

        cached_hit_blocks += hits_for_prompt;
        let prompt_rate = if num_full_blocks > 0 {
            (hits_for_prompt as f64) / (num_full_blocks as f64)
        } else {
            0.0
        };
        per_prompt_hit_rates.push(prompt_rate);

        // Skip prompt 0 for divergence histogram because the cache starts empty.
        if prompt_idx > 0 {
            if let Some(div_blk) = first_div_block {
                let offset = div_blk.saturating_mul(block_size.max(1));
                *divergence_counts.entry(offset).or_insert(0) += 1;
                if div_blk == 0 {
                    early_divergences += 1;
                }
            }
        }
    }

    let mut first_divergence_histogram: Vec<DivergenceBucket> = divergence_counts
        .into_iter()
        .map(|(start, count)| DivergenceBucket {
            token_offset_start: start,
            token_offset_end: start.saturating_add(block_size.max(1)),
            request_count: count,
        })
        .collect();
    first_divergence_histogram.sort_by_key(|b| b.token_offset_start);

    let theoretical_hit_rate = if total_aligned_blocks > 0 {
        (cached_hit_blocks as f64) / (total_aligned_blocks as f64)
    } else {
        0.0
    };

    let non_initial_prompts = prompts.len().saturating_sub(1);
    let early_divergence_detected =
        non_initial_prompts > 0 && (early_divergences as f64) / (non_initial_prompts as f64) > 0.50;

    PrefixAuditReport {
        block_size: block_size.max(1),
        total_prompts: prompts.len(),
        total_aligned_blocks,
        cached_hit_blocks,
        theoretical_hit_rate,
        per_prompt_hit_rates,
        first_divergence_histogram,
        early_divergence_detected,
    }
}

/// Compares theoretical corpus prefix overlap against observed cold vs. warm TTFT measurements.
#[must_use]
pub fn evaluate_prefix_mismatch(
    theoretical_hit_rate: f64,
    cold_p50_ttft_ms: f64,
    warm_p50_ttft_ms: f64,
) -> PrefixMismatchDiagnostic {
    let observed_ttft_reduction = if cold_p50_ttft_ms > 0.0 {
        (cold_p50_ttft_ms - warm_p50_ttft_ms) / cold_p50_ttft_ms
    } else {
        0.0
    };

    let mismatch_detected = theoretical_hit_rate >= 0.30 && observed_ttft_reduction < 0.15;
    let summary = if mismatch_detected {
        format!(
            "PREFIX-CACHE MISMATCH: corpus has {:.1}% block-aligned prefix overlap, but warm prompts showed only {:.1}% TTFT reduction (cold p50={:.1}ms vs warm p50={:.1}ms). Verify --enable-prefix-caching / RadixAttention is enabled and no server-side dynamic prefix is injected.",
            theoretical_hit_rate * 100.0,
            observed_ttft_reduction * 100.0,
            cold_p50_ttft_ms,
            warm_p50_ttft_ms
        )
    } else if theoretical_hit_rate >= 0.30 {
        format!(
            "Prefix caching verified: {:.1}% theoretical overlap yielded {:.1}% TTFT reduction (cold p50={:.1}ms -> warm p50={:.1}ms).",
            theoretical_hit_rate * 100.0,
            observed_ttft_reduction * 100.0,
            cold_p50_ttft_ms,
            warm_p50_ttft_ms
        )
    } else {
        format!(
            "Low corpus prefix overlap ({:.1}% aligned blocks); check first-divergence histogram for early dynamic tokens.",
            theoretical_hit_rate * 100.0
        )
    };

    PrefixMismatchDiagnostic {
        theoretical_hit_rate,
        cold_p50_ttft_ms,
        warm_p50_ttft_ms,
        observed_ttft_reduction,
        mismatch_detected,
        summary,
    }
}

fn insert_lru(cache: &mut HashMap<u64, u64>, key: u64, clock: u64, capacity: usize) {
    if cache.len() >= capacity && !cache.contains_key(&key) {
        if let Some((&oldest_key, _)) = cache.iter().min_by_key(|(_, &ts)| ts) {
            cache.remove(&oldest_key);
        }
    }
    cache.insert(key, clock);
}

fn chain_block_hash(parent_hash: u64, tokens: &[u32]) -> u64 {
    let mut h = parent_hash;
    for &tok in tokens {
        for b in tok.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5_u32;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}
