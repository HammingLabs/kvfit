# Live NVIDIA A100-SXM4-80GB Validation Results (2026-12-20)

All JSON files in this directory were captured verbatim against live `vLLM 0.35.0` running on a single `NVIDIA A100-SXM4-80GB` GPU (`environment.json`).

## Environment

- **GPU:** NVIDIA A100-SXM4-80GB (81,920 MiB VRAM, TP=1)
- **Driver / CUDA:** 580.82.07 / CUDA 13.0
- **Runtime:** PyTorch `2.14.0+cu130`, `vLLM 0.35.0`, `kvfit 0.1.0`

## Experiment 1: KV-Cache Memory Accuracy Across 4 Architectures

Source: [`exp1_memory_accuracy.json`](exp1_memory_accuracy.json) (`--dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 8192`).

| Model | Family | Weights (kvfit / vLLM) | KV Tokens (kvfit / vLLM) | Error |
| :--- | :--- | ---: | ---: | ---: |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | Dense GQA | 14.96 / 14.96 GiB | 448,128 / 447,488 | +0.14% |
| `mistralai/Mistral-7B-v0.1` | Pure SWA (4K) | 13.49 / 13.50 GiB | 460,912 / 460,276 | +0.14% |
| `deepseek-ai/DeepSeek-V2-Lite-Chat` | MLA + 64E MoE | 29.26 / 29.32 GiB | 1,403,936 / 1,359,872 | +3.24% |
| `Qwen/Qwen3-30B-A3B` | 128E MoE + GQA | 56.87 / 56.88 GiB | 142,864 / 137,216 | +4.12% |

All four architectures fall within the 5% target error bound.

## Experiment 2: Calibrated Uniform vs. Bursty Saturation Cliffs

Sources: [`exp2_llama31_8b_cliff.json`](exp2_llama31_8b_cliff.json), [`exp2_llama31_8b_steady_bursty.json`](exp2_llama31_8b_steady_bursty.json), [`cal_llama31_8b_noapc.json`](cal_llama31_8b_noapc.json), [`exp2_qwen3_1024tok_cliff.json`](exp2_qwen3_1024tok_cliff.json), [`exp2_qwen3_3578tok_cliff.json`](exp2_qwen3_3578tok_cliff.json), [`cal_qwen3_30b_a3b_v2.json`](cal_qwen3_30b_a3b_v2.json).

### Llama-3.1-8B-Instruct (1,045 prompt / 64 output tokens, APC off, SLA: 800 ms p99 TTFT / 40 ms p99 TPOT)

Calibrated profile (`cal_llama31_8b_noapc.json`): `eta_c = 0.65`, `eta_m = 0.72`, `t_sched_ms = 0.05`.

- **Uniform (`c_a^2 = 0`) cliff:** `kvfit` predicted **10.02 req/s** vs. live A100 **9.84 req/s** (`+1.8%` error; at 8.0 req/s, both predicted and measured p99 TPOT were `24.4 ms`).
- **Bursty (`c_a^2 = 4.0`, steady-state `n = 150`) cliff:** `kvfit` predicted **5.45 req/s** vs. live A100 **6.63 req/s** (`-17.8%` error, safely conservative and within the 20% target).

### Qwen3-30B-A3B (128E MoE, APC off, SLA: 800 ms p99 TTFT / 40 ms p99 TPOT)

Calibrated profile (`cal_qwen3_30b_a3b_v2.json`): `eta_c = 0.38`, `eta_m = 0.98`, `t_sched_ms = 3.35`.

- At 3,578 prompt / 128 output tokens (`exp2_qwen3_3578tok_cliff.json`), live Uniform stayed within SLA through **4.0 req/s** (`p99 TTFT = 219.8 ms`, `p99 TPOT = 39.5 ms`), while live Bursty (`c_a^2 = 4.0`) already breached TPOT SLA at **1.0 req/s** (`48.1 ms`) and TTFT SLA at **2.0 req/s** (`957.4 ms`).
- At 1,044 prompt / 64 output tokens (`exp2_qwen3_1024tok_cliff.json`), calibrated `kvfit` tracked low-load bursty p99 TPOT within `1.7%` (`18.1 ms` predicted vs. `17.8 ms` live at 2.0 req/s).

## Experiment 3: Silent Prefix-Cache Breakage Audit (`Qwen/Qwen3-30B-A3B`)

Sources: [`exp3a_prefix_clean_apc_on.json`](exp3a_prefix_clean_apc_on.json), [`exp3b_prefix_uuid_apc_on.json`](exp3b_prefix_uuid_apc_on.json), [`exp3c_prefix_clean_apc_off.json`](exp3c_prefix_clean_apc_off.json) (4.0 req/s, 3,578-token prompts with 85.6% shared prefix).

| Scenario | Corpus Overlap | Cold -> Warm p50 TTFT | p99 TTFT | kvfit Diagnostic |
| :--- | ---: | ---: | ---: | :--- |
| Clean prefix + APC on | 85.6% | 217.1 -> 64.9 ms (-70.1%) | 195.4 ms | Verified healthy |
| Dynamic UUID at tok 0 + APC on | 0.0% | 211.4 -> 211.4 ms (0.0%) | 220.9 ms | Early divergence (tok 0..16) |
| Clean prefix + APC off | 85.6% | 221.5 -> 1,105.2 ms (-398.9%) | 1,497.3 ms | PREFIX-CACHE MISMATCH |
