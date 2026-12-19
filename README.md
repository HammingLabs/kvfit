# kvfit

[![CI](https://github.com/HammingLabs/kvfit/actions/workflows/ci.yml/badge.svg)](https://github.com/HammingLabs/kvfit/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**vLLM & SGLang GPU capacity sizer, PagedAttention KV-cache calculator, and live bursty SSE load profiler.**

`kvfit` answers three operational questions before and after you rent GPUs for open-weight LLMs:

1. **Will this model actually fit — and how many physical KV-cache blocks remain?** Parses a Hugging Face `config.json` directly (zero weight downloads, zero GPU needed) with exact formulas for **GQA, MHA, MQA, DeepSeek MLA, Sparse MoE, and Hybrid/Pure Sliding Window Attention (SWA)**.
2. **Where does p99 TTFT collapse under bursty production traffic?** Runs a deterministic continuous-batching Discrete-Event Simulator (10,000 requests in `<10 ms` in Rust, or client-side in WebAssembly) comparing uniform arrivals (`c_a^2 = 0`) against bursty agentic/RAG arrivals (`c_a^2 = 4..16`) with chunked prefill and LIFO KV-cache preemption, then outputs copy-pasteable **`vllm serve`** and **`sglang.launch_server`** launch commands.
3. **Is Automatic Prefix Caching (APC) or RadixAttention actually working on my live server?** Profiles live OpenAI-compatible SSE endpoints with bursty traffic while auditing your prompt corpus through a local block-aligned radix tree to detect silent prefix-cache breakage.

---

## Contents

- [30-Second Quickstart](#30-second-quickstart)
- [Real Example Output](#real-example-output)
- [Why Standard VRAM Calculators and Uniform Benchmarks Fail](#why-standard-vram-calculators-and-uniform-benchmarks-fail)
- [Three-Step Production Workflow](#three-step-production-workflow)
- [Supported Model Architectures & Verified KV Math](#supported-model-architectures--verified-kv-math)
- [Built-in GPU Roofline Catalog](#built-in-gpu-roofline-catalog)
- [CLI Command Reference](#cli-command-reference)
- [Comparison with Existing LLM Serving Tools](#comparison-with-existing-llm-serving-tools)
- [Browser WebAssembly Calculator (`web/`)](#browser-webassembly-calculator-web)
- [Benchmarks & Verification](#benchmarks--verification)
- [FAQ](#faq)
- [License](#license)

---

## 30-Second Quickstart

### Install from Source (Rust 1.80+)

```bash
git clone https://github.com/HammingLabs/kvfit.git
cd kvfit
cargo install --path crates/kvfit-cli
```

### Size a Deployment Offline (No GPU, No Weight Downloads)

Point `kvfit size` at any Hugging Face model ID (it downloads **only `config.json`** and caches it in `~/.cache/kvfit/configs/`) or at a local `config.json` file:

```bash
# Public Hugging Face repository (fetches config.json only)
kvfit size Qwen/Qwen3-30B-A3B \
  --gpu H100-80GB-SXM \
  --prompt-tokens 4096 --output-tokens 512 \
  --rps 4.0 --burstiness 4.0 --prefix-hit 0.5

# Or run completely offline against a checked-in fixture
kvfit size fixtures/configs/qwen3-30b-a3b.json \
  --gpu H100-80GB-SXM \
  --prompt-tokens 4096 --output-tokens 512 \
  --rps 4.0 --burstiness 4.0 --prefix-hit 0.5
```

For gated repositories such as `meta-llama/Llama-3.3-70B-Instruct` or `google/gemma-3-27b-it`, export `HF_TOKEN` or pass a local `config.json`.

---

## Real Example Output

Below is the exact terminal output of `kvfit size` for **Qwen3-30B-A3B** (128-expert sparse MoE, 30.53B total / 3.35B active parameters) on a single **H100-80GB-SXM** serving 4,096-token prompts, 512-token outputs, 50% prefix reuse, and an 800 ms p99 TTFT SLA:

```text
kvfit v0.1.0 | qwen3-30b-a3b on 1x H100-80GB-SXM
calibration: uncalibrated priors (eta_c=0.55, eta_m=0.72, t_sched=0.35ms; run `kvfit calibrate` for endpoint fit)

MODEL & MEMORY BUDGET (per GPU rank)
  architecture:     GQA (48L, 48 full / 0 SWA, params=30.53B total / 3.35B active)
  weights/rank:      56.87 GiB   activations:  0.30 GiB   cuda_graphs: 0.62 GiB   runtime: 1.12 GiB
  available KV:      13.08 GiB   blocks: 8929 (block=16 tok, 96.0 KiB/tok/rank)   fits: yes

QUEUEING & DES TELEMETRY
  kingman G/G/1:    SATURATED (rho=2.67 >= 1.00; scale replicas or reduce load)
  DES target point: TTFT p50=104678.6ms p99=185363.6ms | TPOT p50=30.3ms p99=33.1ms | preemptions=252 | peak_kv=100% | SLA=FAIL

SATURATION CLIFF SWEEP (Uniform c_a^2=0 vs Bursty c_a^2=4.0)
      RPS | Unif p99 TTFT | Burst p99 TTFT | Preempt(B) | SLA(B)
     0.60 |        58.9ms |        133.3ms |          0 |   PASS
     1.23 |        67.6ms |       3331.8ms |         25 |   FAIL
     1.86 |        87.0ms |      15867.9ms |        138 |   FAIL
     2.49 |     41363.9ms |      63050.0ms |        162 |   FAIL
     3.11 |     87831.9ms |     105534.5ms |        175 |   FAIL
     3.74 |    118741.0ms |     133983.4ms |        186 |   FAIL
     4.37 |    141122.4ms |     154772.8ms |        188 |   FAIL
     5.00 |    157957.3ms |     170854.7ms |        202 |   FAIL
  cliff summary:    uniform_max=1.86 rps | bursty_max=0.60 rps | replicas(bursty)=7 (7 GPUs) vs uniform=3

RECOMMENDED vLLM COMMAND
vllm serve qwen3-30b-a3b \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 26 \
  --enable-chunked-prefill \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching

RECOMMENDED SGLANG COMMAND
python -m sglang.launch_server --model-path qwen3-30b-a3b \
  --tp 1 \
  --mem-fraction-static 0.90 \
  --context-length 8192 \
  --chunked-prefill-size 8192 \
  --max-running-requests 26 \
  --kv-cache-dtype fp8_e4m3

NOTES
  - Set --max-num-batched-tokens 8192 for long-prompt prefill throughput with chunked prefill enabled.
  - Recommended --kv-cache-dtype fp8 on H100-80GB-SXM to double KV block pool (BF16 static concurrency = 31).
  - Enabled prefix caching (workload prefix hit rate = 50%).
  - Bursty arrivals (c_a^2=4.0) require 7 replicas vs 3 under uniform benchmarking.
```

**How to read that sweep table:** At `1.23 RPS`, a constant-rate uniform benchmark reports `67.6 ms` p99 TTFT and looks healthy. Under bursty arrivals (`c_a^2 = 4.0`), that exact same server suffers **25 KV-cache preemptions** and p99 TTFT spikes to **3.3 seconds**. Sizing from uniform traffic would provision 3 GPUs instead of the 7 needed under bursty load (or show immediately why switching `--kv-cache-dtype fp8` doubles the KV block pool on H100).

---

## Why Standard VRAM Calculators and Uniform Benchmarks Fail

### 1. Architecture Divergence Breaks `params * bytes` Estimators

Modern open-weight models no longer share a single Transformer KV-cache shape:

- **DeepSeek MLA (`DeepSeek-V2`, `DeepSeek-V3`, `DeepSeek-R1`):** Multi-Head Latent Attention caches a compressed latent vector (`kv_lora_rank = 512`) plus a decoupled RoPE key (`qk_rope_head_dim = 64`) per layer instead of `2 * num_heads * head_dim`. Naive MHA formulas overestimate DeepSeek-V3 KV memory by **56.9x** (`32,768` vs `576` elements/token/layer). At the same time, standard Tensor Parallelism (`TP > 1` without DP-Attention) **replicates** that compressed latent on every TP rank rather than sharding it by `TP`. `kvfit` models both rules and emits an explicit MLA replication notice.
- **Explicit `head_dim` Decoupling (`Qwen3-32B`, `Qwen3-30B-A3B`, `Gemma-3`):** `Qwen3-32B` has `hidden_size = 5120` and `num_attention_heads = 64` (`5120 / 64 = 80`), yet sets explicit `head_dim = 128`. Calculators that derive `head_dim = hidden_size / num_attention_heads` undercount KV cache by **37.5%**.
- **Hybrid & Pure Sliding Window Attention (`Gemma-2`, `Gemma-3`, `Mistral`):** `Gemma-3-27B-IT` wraps its decoder inside a multimodal `text_config` and runs 52 sliding-window layers (`W = 1024`) alongside only 10 full-attention layers. Only the 10 full layers grow linearly past 1,024 tokens; treating all 62 layers as full attention over-allocates KV memory by **3.8x** at 8K context.
- **Sparse MoE Weight vs. Compute vs. Bandwidth Split (`Qwen3-30B-A3B`, `DeepSeek-V3`, `Mixtral`):** VRAM holds *all* routed experts (`N_total`), compute FLOPs scale with *active* experts (`N_active`), and decode HBM bandwidth scales nonlinearly with the expected number of distinct routed experts touched across a batch of `T` tokens:

```text
E_unique(T) = E * (1 - (1 - k / E)^T)
```

### 2. Bursty Traffic Triggers Nonlinear KV Preemption Cliffs

Agentic workflows, parallel tool-calling loops, and fan-out RAG pipelines do not arrive at constant spacing (`c_a^2 = 0`). They arrive in bursts (`c_a^2` between `4` and `16`) with heavy-tailed prompt lengths (`c_s^2 > 1`).

By Kingman's G/G/1 VUT approximation, mean queueing wait scales with `(c_a^2 + c_s^2) / 2 * (rho / (1 - rho))`. In LLM serving, the failure mode is even sharper than a standard queue: once burst concurrency fills 100% of the PagedAttention block pool, vLLM preempts the newest running sequence (LIFO), frees its KV blocks, and later **recomputes its entire prompt**—turning a memory spike into a compute spike right as the queue grows.

### 3. Silent Prefix-Cache Misconfiguration

Automatic Prefix Caching (`--enable-prefix-caching` in vLLM) and RadixAttention (SGLang) hash fixed-size blocks of tokens (typically 16 tokens) sequentially: `hash(parent_block_hash, block_tokens)`. Prepending a single dynamic request ID, timestamp, or unstable JSON key order near token 0–15 invalidates every downstream block hash, silently dropping cache hit rates from 80% to 0% and multiplying prefill cost by 5x. `kvfit bench` audits your prompt corpus locally with a block-aligned radix tree and compares theoretical overlap against observed cold-vs-warm TTFT on the live server.

---

## Three-Step Production Workflow

### Step 1: Size Offline Before Renting GPUs (`kvfit size`)

Compare GPUs, tensor-parallel degrees, weight/KV quantization, and burstiness locally in milliseconds:

```bash
# Example: DeepSeek-V3 (MLA + 256-expert MoE + native FP8) on 8x H200 SXM
kvfit size fixtures/configs/deepseek-v3.json \
  --gpu H200-141GB-SXM --tp 8 --kv-dtype fp8 \
  --prompt-tokens 4096 --output-tokens 512 \
  --rps 8.0 --burstiness 4.0 --prefix-hit 0.5
```

Every subcommand supports `--format json` with a versioned `schema_version = 1` payload for CI pipelines and capacity spreadsheets:

```bash
kvfit size fixtures/configs/qwen3-32b.json --gpu H100-80GB-SXM --kv-dtype fp8 --format json \
  | jq '{fits: .memory.fits, kv_blocks: .memory.total_kv_blocks, bursty_cliff_rps: .cliff.bursty_cliff_rps, gpus: .recommendation.total_gpus_bursty}'
```

### Step 2: Fit Your Live Hardware in Under 30 Seconds (`kvfit calibrate`)

Offline predictions explicitly print their uncalibrated roofline priors (`eta_c = 0.55`, `eta_m = 0.72`, `t_sched = 0.35 ms`). Once your server is running, run a 3-point live micro-probe (short `B=1` decode, long `B=1` prefill, concurrent `B=16` decode) to fit your exact GPU, driver, FlashAttention/FlashInfer kernel, and vLLM/SGLang build:

```bash
kvfit calibrate \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-32B \
  --gpu H100-80GB-SXM --tp 1 \
  --out qwen3-32b-h100.kvfit-cal.json

# Re-run sizing with your measured endpoint calibration
kvfit size Qwen/Qwen3-32B \
  --gpu H100-80GB-SXM --kv-dtype fp8 \
  --calibration qwen3-32b-h100.kvfit-cal.json \
  --rps 3.0 --burstiness 4.0
```

### Step 3: Profile Bursty Traffic & Audit Prefix Caching (`kvfit bench`)

Send bursty SSE traffic against any OpenAI-compatible endpoint (`/v1/chat/completions`) and automatically verify whether warm-prefix requests actually get faster TTFT:

```bash
kvfit bench \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-32B \
  --prompts fixtures/traces/rag_shared_prefix.jsonl \
  --rps 4.0 --arrival bursty --cv2 4.0 \
  --num-requests 60 --block-size 16
```

If your corpus has `>= 30%` block-aligned prefix overlap but warm prompts show `< 15%` median TTFT reduction over cold prompts, `kvfit bench` prints a `PREFIX-CACHE MISMATCH` diagnostic alongside the first-divergence token-offset histogram.

#### Test Locally Without a GPU (`kvfit mock-server`)

`kvfit` ships with a built-in OpenAI-compatible SSE mock server driven by `kvfit-core`'s roofline model and block-aligned LRU prefix cache, so you can test `bench` and `calibrate` workflows on a laptop:

```bash
# Terminal 1: start deterministic mock server (10x accelerated with prefix cache disabled)
kvfit mock-server fixtures/configs/qwen3-32b.json \
  --gpu H100-80GB-SXM --port 8000 --time-scale 0.1 --simulate-prefix-cache off

# Terminal 2: verify kvfit bench catches the disabled prefix cache
kvfit bench \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-32B \
  --prompts fixtures/traces/rag_shared_prefix.jsonl \
  --rps 10.0 --arrival uniform --num-requests 12
```

---

## Supported Model Architectures & Verified KV Math

All 7 reference architectures below are pinned in [`fixtures/configs/`](fixtures/configs/) with upstream Hugging Face commit SHAs and SHA-256 checksums in [`fixtures/README.md`](fixtures/README.md), and tested for exact analytical equality in CI:

| Model Fixture | Attention & Topology | Exact BF16 KV Footprint (Unsharded) | Parameters (Total / Active) | Edge Case Handled |
| :--- | :--- | ---: | ---: | :--- |
| `llama-3.1-8b-instruct.json` | GQA (`32L, 8 H_kv, d=128`) | `131,072 B/tok` (128 KiB) | `8.03B / 8.03B` | Standard dense GQA baseline |
| `llama-3.3-70b-instruct.json` | GQA (`80L, 8 H_kv, d=128`) | `327,680 B/tok` (320 KiB) | `70.55B / 70.55B` | Multi-GPU TP sharding + NVLink all-reduce |
| `qwen3-32b.json` | GQA (`64L, 8 H_kv, head_dim=128`) | `262,144 B/tok` (256 KiB) | `32.76B / 32.76B` | Explicit `head_dim=128` (`!= 5120 / 64`) |
| `qwen3-30b-a3b.json` | MoE (`128E, k=8`) + GQA (`4 H_kv`) | `98,304 B/tok` (96 KiB) | `30.53B / 3.35B` | MoE unique-expert HBM occupancy + TP=8 KV-head replication warning |
| `gemma-3-27b-it.json` | Hybrid 5:1 SWA (`10 full / 52 SWA, W=1024`) | `1.11 GiB @ S=8192` | `27.43B / 27.01B` | Multimodal `text_config`, tied embeddings, SigLIP vision weights, SWA cap |
| `deepseek-v3.json` | MLA (`d_c=512, d_r=64`) + MoE (`256E + 1S`) | `70,272 B/tok` (68.6 KiB) | `671.03B / 37.55B` | 56.9x KV compression vs MHA, native FP8 config, TP latent replication |
| `mistral-7b-v0.1.json` | Pure SWA (`32L, W=4096`) | `512 MiB` ceiling (`S >= 4096`) | `7.24B / 7.24B` | Pure sliding-window KV memory cap |

---

## Built-in GPU Roofline Catalog

`kvfit` embeds dense (non-sparse 2:4) Tensor Core specifications and interconnect bandwidths for 12 production GPUs (case-insensitive aliases such as `h100`, `4090`, `l40s`, `a100-80gb` are accepted):

| GPU ID | VRAM | HBM BW | Dense BF16 | Dense FP8 | Interconnect (Uni) | Native FP8 KV |
| :--- | ---: | ---: | ---: | ---: | :--- | :---: |
| `RTX-4090` | 24 GiB | 1.008 TB/s | 165.2 TFLOPS | 330.3 TFLOPS | PCIe 4.0 (32 GB/s) | Yes |
| `RTX-5090` | 32 GiB | 1.792 TB/s | 209.5 TFLOPS | 419.0 TFLOPS | PCIe 5.0 (64 GB/s) | Yes |
| `L4` | 24 GiB | 0.300 TB/s | 121.0 TFLOPS | 242.0 TFLOPS | PCIe 4.0 (32 GB/s) | Yes |
| `A10G` | 24 GiB | 0.600 TB/s | 125.0 TFLOPS | — | PCIe 4.0 (32 GB/s) | No |
| `L40S` | 48 GiB | 0.864 TB/s | 362.0 TFLOPS | 733.0 TFLOPS | PCIe 4.0 (32 GB/s) | Yes |
| `A100-40GB-PCIe` | 40 GiB | 1.555 TB/s | 312.0 TFLOPS | — | PCIe 4.0 (32 GB/s) | No |
| `A100-80GB-SXM` | 80 GiB | 2.039 TB/s | 312.0 TFLOPS | — | NVLink 3 (300 GB/s) | No |
| `H100-80GB-PCIe` | 80 GiB | 2.000 TB/s | 756.0 TFLOPS | 1513.0 TFLOPS | PCIe 5.0 (32 GB/s) | Yes |
| `H100-80GB-SXM` | 80 GiB | 3.350 TB/s | 989.5 TFLOPS | 1979.0 TFLOPS | NVLink 4 (450 GB/s) | Yes |
| `H200-141GB-SXM` | 141 GiB | 4.800 TB/s | 989.5 TFLOPS | 1979.0 TFLOPS | NVLink 4 (450 GB/s) | Yes |
| `B200-192GB-SXM` | 192 GiB | 8.000 TB/s | 2250.0 TFLOPS | 4500.0 TFLOPS | NVLink 5 (900 GB/s) | Yes |
| `MI300X-192GB` | 192 GiB | 5.300 TB/s | 1307.0 TFLOPS | 2614.0 TFLOPS | Infinity Fabric (448 GB/s) | Yes |

For custom or unreleased accelerators, pass `--gpu-spec custom-gpu.json` to `kvfit size`.

---

## CLI Command Reference

| Subcommand | Purpose | Key Flags |
| :--- | :--- | :--- |
| `kvfit size <MODEL>` | Offline memory budget, Kingman/DES burst cliff sweep, and `vllm`/`sglang` flag synthesis | `--gpu`, `--gpu-spec`, `--tp`, `--weight-dtype`, `--kv-dtype`, `--prompt-tokens`, `--output-tokens`, `--rps`, `--burstiness`, `--prefix-hit`, `--p99-ttft`, `--p99-tpot`, `--calibration`, `--format table\|json` |
| `kvfit calibrate` | 3-point live SSE micro-probe fitting `(eta_c, eta_m, t_sched_ms)` | `--url`, `--model`, `--gpu`, `--tp`, `--out`, `--time-scale`, `--format table\|json` |
| `kvfit bench` | Live bursty SSE load generator + local radix-tree prefix-cache auditor | `--url`, `--model`, `--prompts`, `--rps`, `--arrival uniform\|poisson\|bursty\|trace`, `--cv2`, `--num-requests`, `--max-tokens`, `--block-size`, `--format table\|json` |
| `kvfit mock-server <MODEL>` | Deterministic OpenAI-compatible SSE server backed by `kvfit-core` | `--gpu`, `--tp`, `--host`, `--port`, `--time-scale`, `--simulate-prefix-cache on\|off`, `--eta-c`, `--eta-m` |
| `kvfit inspect-config <PATH>` | Lightweight header validator for a local `config.json` | `--format table\|json` |

---

## Comparison with Existing LLM Serving Tools

| Capability | Static VRAM Calculators | `vllm bench serve` | NVIDIA `genai-perf` | `locust` / `k6` | `kvfit` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Exact MLA / MoE / Hybrid SWA KV math from `config.json` | Partial | No (live GPU only) | No (live GPU only) | No | **Yes** |
| Offline sizing without renting a GPU | Basic VRAM only | No | No | No | **Yes (`<100 ms`)** |
| Bursty arrival (`c_a^2`) + KV preemption cliff DES | No | Live Poisson/Gamma | Live concurrency | Custom script | **Yes (`<10 ms` / 10k reqs)** |
| Synthesizes `vllm serve` & `sglang` flags + replica count | No | No | No | No | **Yes** |
| 30-second live endpoint roofline calibration | No | No | No | No | **Yes** |
| Live SSE profiling + radix-tree prefix-cache mismatch audit | No | No | No | No | **Yes** |
| Client-side browser WebAssembly tool (`<250 KB` gz) | Basic JS | No | No | No | **Yes (~104 KB gz)** |

---

## Browser WebAssembly Calculator (`web/`)

`kvfit-core` contains zero async runtimes, network clients, filesystem calls, or OS entropy dependencies. It compiles directly to `wasm32-unknown-unknown` (`106,194 bytes` gzipped including all 7 bundled preset configs) and powers the zero-framework vanilla HTML/CSS/JS + inline SVG calculator in [`web/`](web/):

```bash
cargo install wasm-pack
wasm-pack build crates/kvfit-wasm --target web --release --out-dir ../../web/pkg
python3 -m http.server 8080 --directory web
```

Open `http://localhost:8080` to inspect interactive VRAM stacked bars, live Uniform vs. Bursty p99 TTFT saturation cliff SVGs, and copyable `vllm serve` / `sglang` commands directly in the browser.

---

## Benchmarks & Verification

- **Offline Fixture Matrix:** Run [`benchmarks/run_offline_matrix.sh`](benchmarks/run_offline_matrix.sh) to generate deterministic JSON sizing reports across all 7 architectures on macOS or Linux.
- **Live GPU Validation Protocol:** Run [`benchmarks/run_validation.sh`](benchmarks/run_validation.sh) on a RunPod RTX 4090 or H100-80GB SXM instance to compare predicted KV blocks and calibrated bursty cliff RPS directly against `vLLM` startup logs and live measurements. See [`benchmarks/README.md`](benchmarks/README.md).
- **Workspace Engineering Invariants:**
  - `#![forbid(unsafe_code)]` across `kvfit-core`, `kvfit-cli`, and `kvfit-wasm`.
  - Zero `.unwrap()`, `.expect()`, or `panic!()` in non-test library code.
  - Deterministic `ChaCha8Rng` PRNG guaranteeing bit-identical simulation outputs across macOS, Linux, and WebAssembly.
  - Property-based tests (`proptest`) verifying KV monotonicity, SWA ceiling bounds, MLA TP-replication invariance, Little's Law conservation (`<= 3%` error), burstiness dominance, and prefix-cache speedup monotonicity.

Run the complete local verification suite:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --release -p kvfit-core --test des_perf -- --nocapture
cargo build -p kvfit-wasm --target wasm32-unknown-unknown --profile wasm-release
```

---

## FAQ

### How does `kvfit` calculate exact KV-cache memory for vLLM and SGLang?
`kvfit` reads the exact transformer geometry from `config.json`, computes per-rank weight bytes, chunked-prefill activation buffers, decode CUDA graph reserves, and runtime overhead under `--gpu-memory-utilization`, then divides the remaining VRAM by the exact per-rank PagedAttention block size (`block_size * kv_bytes_per_token_per_rank`). For hybrid SWA models (like Gemma-3), only full-attention layers scale linearly beyond `sliding_window`.

### Why does DeepSeek-V3 / DeepSeek-R1 use 56.9x less KV cache than MHA, and why does `kvfit` warn at `TP=8`?
DeepSeek MLA caches a shared 512-dim compressed KV latent plus a 64-dim RoPE key (`576` elements/token/layer) instead of separate K/V projections for all 128 heads (`32,768` elements/token/layer). Under standard tensor parallelism (`TP=8` without Data-Parallel Attention), every GPU rank must hold the full 576-dim latent vector, so per-rank KV bytes do not divide by 8.

### Why is my vLLM prefix-cache hit rate near 0% even though `--enable-prefix-caching` is enabled?
Prefix caching hashes aligned blocks of 16 tokens chained from token 0. Inserting a per-request UUID, timestamp, user ID, or non-deterministic tool-schema key ordering in the first block changes the root hash and misses every subsequent block. Run `kvfit bench --prompts your_trace.jsonl` to inspect the first-divergence token-offset histogram and verify whether warm prompts achieve lower TTFT than cold prompts.

### Does `kvfit` support multi-node Pipeline Parallelism (PP) or disaggregated prefill/decode?
`v0.1.0` intentionally models single-node Tensor Parallelism (`TP = 1..8`) plus horizontal replica scaling (`replicas >= 1`) for co-located continuous batching with chunked prefill (the default vLLM V1 and SGLang path). Multi-node PP/EP fabric modeling and disaggregated prefill/decode are deferred past `v0.1.0`.

### Does `kvfit size` download model weights or require an NVIDIA GPU?
No. `kvfit size` fetches only the ~2 KB `config.json` file (or reads a local file) and runs natively on macOS, Linux, or in the browser via WebAssembly.

---

## Workspace Structure

```text
kvfit/
├── Cargo.toml                  # Workspace manifest (Rust 1.80+, resolver = "2")
├── crates/
│   ├── kvfit-core/             # Pure-Rust, WASM-safe analytical & DES engine
│   ├── kvfit-cli/              # Native `kvfit` CLI (size, bench, calibrate, mock-server)
│   └── kvfit-wasm/             # Thin wasm-bindgen JSON FFI wrapper
├── fixtures/
│   ├── configs/                # 7 pinned upstream Hugging Face config.json snapshots
│   └── traces/                 # Sample JSONL prompt corpus for prefix-cache audits
├── benchmarks/                 # Reproducible offline matrix & RunPod vLLM validation scripts
└── web/                        # Standalone vanilla HTML/CSS/JS + inline SVG calculator
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
