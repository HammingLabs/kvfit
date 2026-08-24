//! Sparse Mixture-of-Experts (MoE) topology and unique-expert batch occupancy modeling.

use serde::{Deserialize, Serialize};

/// Normalized sparse MoE layer configuration across Mixtral, Qwen3-MoE, DeepSeek-V2/V3, and Llama-4.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeConfig {
    /// Number of routed experts per MoE layer (`E`).
    pub num_routed_experts: u32,
    /// Active routed experts selected per token (`k`).
    pub num_experts_per_tok: u32,
    /// Always-active shared experts per MoE layer (e.g., `1` in DeepSeek-V3, `0` in Qwen3-MoE).
    pub num_shared_experts: u32,
    /// FFN intermediate dimension per expert (`moe_intermediate_size`).
    pub moe_intermediate_size: u32,
    /// Number of transformer layers using sparse MoE FFNs.
    pub num_moe_layers: u32,
    /// Number of transformer layers using dense FFNs (e.g., `first_k_dense_replace` = 3 in DeepSeek-V3).
    pub num_dense_layers: u32,
}

impl MoeConfig {
    /// Expected number of distinct routed experts touched by a step of `num_tokens` tokens
    /// under uniform independent top-`k` routing:
    ///
    /// `E_unique(T) = E * (1 - (1 - k / E)^T)`
    ///
    /// For `T = 1`, this equals `k` (decode single-request active weights); as `T` grows,
    /// it saturates smoothly toward `E` (all routed experts loaded from HBM).
    #[must_use]
    pub fn expected_unique_routed_experts(&self, num_tokens: u32) -> f64 {
        if num_tokens == 0 || self.num_routed_experts == 0 || self.num_experts_per_tok == 0 {
            return 0.0;
        }
        let e = f64::from(self.num_routed_experts);
        if self.num_experts_per_tok >= self.num_routed_experts {
            return e;
        }
        let k = f64::from(self.num_experts_per_tok);
        let miss_prob = 1.0 - (k / e);
        let t = i32::try_from(num_tokens).map_or(f64::from(num_tokens), f64::from);
        let occupancy = e * (1.0 - miss_prob.powf(t));
        occupancy.clamp(k.min(e), e)
    }

    /// Fraction of routed expert weights read from HBM in a step of `num_tokens` tokens (`[0.0, 1.0]`).
    #[must_use]
    pub fn routed_weight_read_fraction(&self, num_tokens: u32) -> f64 {
        if self.num_routed_experts == 0 {
            return 0.0;
        }
        self.expected_unique_routed_experts(num_tokens) / f64::from(self.num_routed_experts)
    }
}
