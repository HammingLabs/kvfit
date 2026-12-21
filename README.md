# kvfit

[![CI](https://github.com/HammingLabs/kvfit/actions/workflows/ci.yml/badge.svg)](https://github.com/HammingLabs/kvfit/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/kvfit-cli.svg)](https://crates.io/crates/kvfit-cli)
[![Release](https://img.shields.io/github/v/release/HammingLabs/kvfit)](https://github.com/HammingLabs/kvfit/releases)
[![WASM Calculator](https://img.shields.io/badge/Live_Demo-WASM_Calculator-22c55e)](https://hamminglabs.github.io/kvfit/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Size vLLM and SGLang GPU deployments before you rent hardware, simulate bursty p99 latency cliffs in milliseconds, and catch silent prefix-cache breakage on live servers.**

Most teams estimate GPU needs with rough VRAM math ("multiply parameters by 2 bytes and add 20%") and steady-rate load tests. That falls apart in production: a burst of requests fills the GPU's working memory, vLLM starts evicting active conversations to make room, and a server that looked fine at 80 ms suddenly stalls for 10+ seconds.

kvfit is a Rust CLI and browser WebAssembly tool that reads a model's 2 KB `config.json` (no weights downloaded, no GPU required), computes exact PagedAttention KV-cache memory, runs a bursty continuous-batching simulation in under 10 ms, outputs copy-pasteable vLLM and SGLang launch commands, and audits live OpenAI-compatible endpoints.

---

## Quickstart

Try it instantly in your browser (zero install, 106 KB WebAssembly): **[hamminglabs.github.io/kvfit](https://hamminglabs.github.io/kvfit/)**.

Or install directly from [crates.io](https://crates.io/crates/kvfit-cli) (Rust 1.80+) or download a prebuilt macOS/Linux binary from [GitHub Releases](https://github.com/HammingLabs/kvfit/releases):

```bash
cargo install kvfit-cli
```

Run an offline capacity check on any laptop — either against a local fixture or any Hugging Face repo ID (fetches only `config.json`, cached in `~/.cache/kvfit/configs/`; export `HF_TOKEN` for gated models):

```bash
kvfit size fixtures/configs/qwen3-30b-a3b.json \
  --gpu H100-80GB-SXM \
  --prompt-tokens 4096 --output-tokens 512 \
  --rps 4.0 --burstiness 4.0 --prefix-hit 0.5
```

### Real Output (Qwen3-30B-A3B on 1x H100-80GB SXM)

```text
kvfit v0.1.0 | qwen3-30b-a3b on 1x H100-80GB-SXM
calibration: uncalibrated priors (eta_c=0.55, eta_m=0.72, t_sched=0.35ms; run `kvfit calibrate` for endpoint fit)

MODEL & MEMORY BUDGET (per GPU rank)
  architecture:     GQA (48L, 48 full / 0 SWA, params=30.53B total / 3.35B active)
  weights/rank:      56.87 GiB   activations:  0.30 GiB   cuda_graphs: 0.62 GiB   runtime: 1.12 GiB
  available KV:      13.08 GiB   blocks: 8929 (block=16 tok, 96.0 KiB/tok/rank)   fits: yes

SATURATION CLIFF SWEEP (Uniform c_a^2=0 vs Bursty c_a^2=4.0)
      RPS | Unif p99 TTFT | Burst p99 TTFT | Preempt(B) | SLA(B)
     0.60 |        58.9ms |        133.3ms |          0 |   PASS
     1.23 |        67.6ms |       3331.8ms |         25 |   FAIL
     1.86 |        87.0ms |      15867.9ms |        138 |   FAIL
     2.49 |     41363.9ms |      63050.0ms |        162 |   FAIL
  cliff summary:    uniform_max=1.86 rps | bursty_max=0.60 rps | replicas(bursty)=7 (7 GPUs) vs uniform=3

RECOMMENDED vLLM COMMAND
vllm serve qwen3-30b-a3b \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --max-model-len 8192 \
  --max-num-batched-tokens 8192 --max-num-seqs 26 --enable-chunked-prefill \
  --kv-cache-dtype fp8 --enable-prefix-caching
```

At **1.23 req/s**, a smooth uniform benchmark reports **67.6 ms** time-to-first-token (TTFT) and looks healthy. Under bursty arrivals, the exact same server runs out of KV blocks, preempts 25 requests mid-flight, and p99 TTFT jumps to **3.3 seconds**.

---

## Live Validation on NVIDIA A100-80GB (vLLM 0.35.0)

Every claim below comes from verbatim runs on a real **NVIDIA A100-SXM4-80GB** (`vLLM 0.35.0`, PyTorch 2.14.0+cu130, CUDA 13.0) archived in [`benchmarks/results/2026-12-20-a100-80gb/`](benchmarks/results/2026-12-20-a100-80gb/README.md).

![Live NVIDIA A100-SXM4-80GB validation comparing KV-cache capacity error across four model families and calibrated kvfit versus live vLLM p99 TPOT](assets/a100-validation-chart.svg)

### 1. Offline KV-Cache Capacity vs. Live vLLM Startup (All 4 Families <= 5%)

| Model | Family | Weights | KV Tokens (kvfit / vLLM) | Error |
| :--- | :--- | ---: | ---: | ---: |
| Llama-3.1-8B | Dense GQA | 14.96 GiB | 448,128 / 447,488 | +0.14% |
| Mistral-7B | Pure SWA | 13.49 GiB | 460,912 / 460,276 | +0.14% |
| DeepSeek-V2-Lite | MLA + MoE | 29.26 GiB | 1,403,936 / 1,359,872 | +3.24% |
| Qwen3-30B-A3B | 128E MoE | 56.87 GiB | 142,864 / 137,216 | +4.12% |

### 2. Calibrated Saturation Cliffs & Prefix-Cache Audit

- **Calibrated latency cliffs (Llama-3.1-8B, 1,045 prompt / 64 output tokens, 40 ms TPOT SLA):** Uniform cliff predicted at **10.02 req/s** vs. live **9.84 req/s** (+1.8% error; at 8.0 req/s both predicted and live p99 TPOT were 24.4 ms). Steady-state Bursty (`c_a^2 = 4.0`, n=150) cliff predicted at **5.45 req/s** vs. live **6.63 req/s** (-17.8%, conservatively within 20%).
- **Live silent prefix-cache audit (Qwen3-30B-A3B, 85.6% shared prefix at 4.0 req/s):**

| Scenario | Overlap | Cold -> Warm p50 | p99 TTFT | Diagnostic |
| :--- | ---: | ---: | ---: | :--- |
| Clean prefix + APC on | 85.6% | 217 -> 65 ms (-70%) | 195 ms | Healthy |
| UUID at tok 0 + APC on | 0.0% | 211 -> 211 ms (0%) | 221 ms | Divergence (tok 0..16) |
| Clean prefix + APC off | 85.6% | 222 -> 1,105 ms | 1,497 ms | PREFIX-CACHE MISMATCH |

---

## How LLM Serving Works (Theory in Plain English)

Every out-of-memory crash and tail-latency spike in vLLM or SGLang comes down to three physical mechanics.

### 1. KV Cache: Why Simple VRAM Calculators Are Wrong by Up to 56.9x

When an LLM reads a prompt and writes a reply token by token, it remembers earlier tokens by storing Key and Value vectors at every layer — its **KV cache**. Model weights take a fixed slice of VRAM; whatever memory remains after weights, activation scratchpads, and CUDA graphs becomes your **PagedAttention block pool** (16-token blocks).

Older calculators assume every model stores KV cache the same way. Modern models differ dramatically:

![Exact KV-cache memory for one 8,192-token request across modern LLM architectures](assets/kv-cache-memory-comparison.svg)

- **DeepSeek MLA (DeepSeek-V2, V3, R1):** Compresses KV states into a shared 512-dim latent vector plus a 64-dim RoPE key per layer — **56.9x smaller** than standard Multi-Head Attention. Under standard Tensor Parallelism (TP=8 without Data-Parallel Attention), every GPU keeps a full copy of that latent vector rather than sharding it by 8.
- **Explicit head dimensions (Qwen3-32B, Qwen3-30B-A3B, Gemma-3):** Qwen3-32B has hidden size 5,120 and 64 heads (`5120 / 64 = 80`), yet explicitly sets `head_dim = 128`. Calculators that ignore `head_dim` undercount KV cache by 37.5%.
- **Sliding Window Attention (Mistral-7B, Gemma-3-27B):** Gemma-3-27B runs 52 sliding-window layers (capped at 1,024 tokens) and only 10 full-attention layers. Treating all 62 layers as full attention overestimates KV memory by 3.8x at 8K context.
- **Sparse MoE (Qwen3-30B-A3B, DeepSeek-V3):** VRAM holds *all* routed experts (`total_params`), compute scales with *active* experts (`active_params`), and decode HBM bandwidth scales with skewed Zipfian expert occupancy across a batch of `T` tokens: `E * (1 - (1 - k/E)^(T^0.58))`.

### 2. Burstiness & KV-Cache Preemption Cliffs

Reading a prompt (**prefill**) is usually limited by GPU compute speed (TFLOPS) and sets **TTFT**. Generating output tokens (**decode**) is limited by HBM memory bandwidth (TB/s) and sets **TPOT**. Engines like vLLM and SGLang mix both in every step using continuous batching and chunked prefill.

Think of a highway toll booth: cars arriving smoothly one every 500 ms (uniform benchmark, `c_a^2 = 0`) never back up until the booth is nearly 100% full. Real coding agents and RAG fan-outs arrive in clumps (`c_a^2 = 4` to `16`). By Kingman's queueing formula, waiting time grows linearly with `(c_a^2 + c_s^2) / 2` — and once a burst fills 100% of KV blocks, vLLM evicts the newest active request (LIFO) and later recomputes its entire prompt, triggering a steep nonlinear cliff:

![Uniform vs. Bursty p99 TTFT saturation cliff on Qwen3-30B-A3B and H100](assets/bursty-latency-cliff.svg)

### 3. Prefix Caching & Silent Breakage

Automatic Prefix Caching (vLLM) and RadixAttention (SGLang) reuse KV blocks across shared system prompts and RAG documents by chaining hashes across 16-token blocks. If your app prepends a dynamic request ID, timestamp, or randomly ordered JSON key anywhere in the first 16 tokens, every downstream block hash changes and hit rate silently drops to 0%:

![How one dynamic UUID at token 0 breaks prefix caching across every downstream block](assets/prefix-cache-breakage.svg)

---

## How kvfit Works at the Code Level

All analytical math and simulation logic lives in `kvfit-core` — pure Rust with `#![forbid(unsafe_code)]`, zero `.unwrap()`/`.expect()`/`panic!()` in library code, and zero network or filesystem dependencies. Both the native CLI and the ~104 KB gzipped WebAssembly calculator run the exact same code.

![Code architecture showing config.json flowing through kvfit-core to CLI and Browser WASM](assets/architecture-flow.svg)

Key entrypoints if you want to read the implementation:
- **Architecture & memory math:** [`model/mod.rs`](crates/kvfit-core/src/model/mod.rs), [`model/attention.rs`](crates/kvfit-core/src/model/attention.rs), [`memory/mod.rs`](crates/kvfit-core/src/memory/mod.rs), and [`hardware/mod.rs`](crates/kvfit-core/src/hardware/mod.rs)
- **Step latency, queueing & DES:** [`roofline/mod.rs`](crates/kvfit-core/src/roofline/mod.rs), [`queueing/mod.rs`](crates/kvfit-core/src/queueing/mod.rs), and [`sim/scheduler.rs`](crates/kvfit-core/src/sim/scheduler.rs)
- **Flag synthesis & prefix radix tree:** [`flags/mod.rs`](crates/kvfit-core/src/flags/mod.rs) and [`prefix/mod.rs`](crates/kvfit-core/src/prefix/mod.rs)
- **Live SSE driver & mock server:** [`kvfit-cli/src/commands/`](crates/kvfit-cli/src/commands/)

Inside `sim/scheduler.rs`, the simulator jumps directly between GPU steps and request arrivals using pre-allocated arenas and O(1) active-sequence tracking (simulating 10,000 continuous-batching requests in **under 10 ms** in release builds with deterministic `ChaCha8Rng` seeds):

![Compact horizontal diagram of the continuous-batching discrete-event scheduler loop](assets/des-scheduler-loop.svg)

---

## Practical Workflow

### 1. Size Offline (`kvfit size`)

Compare models, GPUs, and quantization locally, or pipe `--format json` (`schema_version = 1`) into CI:

```bash
# DeepSeek-V3 (MLA + 256-expert MoE + FP8) on 8x H200 SXM
kvfit size fixtures/configs/deepseek-v3.json \
  --gpu H200-141GB-SXM --tp 8 --kv-dtype fp8 \
  --prompt-tokens 4096 --output-tokens 512 --rps 8.0 --burstiness 4.0

# Extract key fields as JSON
kvfit size fixtures/configs/qwen3-32b.json \
  --gpu H100-80GB-SXM --kv-dtype fp8 --format json \
  | jq '{
      fits: .memory.fits,
      blocks: .memory.total_kv_blocks,
      cliff_rps: .cliff.bursty_cliff_rps
    }'
```

### 2. Calibrate on Your Real GPU in 30 Seconds (`kvfit calibrate`)

Offline runs use default roofline priors (`eta_c = 0.55`, `eta_m = 0.72`, `t_sched = 0.35 ms`). Once your server is live, run three quick probes to fit your exact GPU, CUDA driver, and vLLM/SGLang build:

```bash
kvfit calibrate \
  --url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B \
  --gpu H100-80GB-SXM --out cal.json

kvfit size Qwen/Qwen3-32B --gpu H100-80GB-SXM --kv-dtype fp8 --calibration cal.json
```

### 3. Profile Bursty Traffic & Audit Prefix Caching (`kvfit bench`)

Send bursty streaming requests and compare your corpus's theoretical block overlap against observed cold-vs-warm TTFT:

```bash
kvfit bench \
  --url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B \
  --prompts fixtures/traces/rag_shared_prefix.jsonl \
  --rps 4.0 --arrival bursty --cv2 4.0 --num-requests 60
```

You can also test `bench` and `calibrate` locally with no GPU using the built-in deterministic SSE mock server:

```bash
# Terminal 1: start accelerated mock server with prefix caching disabled
kvfit mock-server fixtures/configs/qwen3-32b.json \
  --gpu H100-80GB-SXM --port 8000 --time-scale 0.2 --simulate-prefix-cache off

# Terminal 2: watch kvfit bench detect the missing prefix cache
kvfit bench \
  --url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B \
  --prompts fixtures/traces/rag_shared_prefix.jsonl \
  --rps 8.0 --arrival uniform --num-requests 10
```

---

## CLI Commands & Comparison

| Subcommand | Role | Key Flags |
| :--- | :--- | :--- |
| `size` | Offline sizing & launch flags | `--gpu`, `--tp`, `--kv-dtype`, `--burstiness` |
| `calibrate` | 30s live roofline fit | `--url`, `--model`, `--gpu`, `--out` |
| `bench` | SSE load & prefix audit | `--url`, `--prompts`, `--arrival`, `--cv2` |
| `mock-server` | Local SSE test server | `--time-scale`, `--simulate-prefix-cache` |
| `inspect-config` | Validate local `config.json` | `--format table\|json` |

### How kvfit Compares

| Tool | Offline Sizing | Bursty Cliff | Flag Synthesis | Prefix Audit |
| :--- | :---: | :---: | :---: | :---: |
| Static VRAM calculators | VRAM only | No | No | No |
| `vllm bench serve` | No | Live only | No | No |
| NVIDIA `genai-perf` | No | Live only | No | No |
| Locust / k6 | No | Manual | No | No |
| **kvfit** | **Yes (<100 ms)** | **Yes (<10 ms)** | **Yes** | **Yes** |

---

## Verified Models & GPU Catalog

Seven pinned Hugging Face configs in [`fixtures/configs/`](fixtures/configs/) (with commit SHAs and SHA-256 hashes in [`fixtures/README.md`](fixtures/README.md)) are tested in CI for exact KV equality:

| Model | Attention | BF16 KV | Key Edge Case |
| :--- | :--- | ---: | :--- |
| Llama-3.1-8B | GQA (32L) | 128 KiB/tok | Dense GQA baseline |
| Llama-3.3-70B | GQA (80L) | 320 KiB/tok | Multi-GPU TP sharding |
| Qwen3-32B | GQA (64L) | 256 KiB/tok | Explicit `head_dim=128` |
| Qwen3-30B-A3B | MoE (128E, k=8) | 96 KiB/tok | TP=8 KV replication |
| Gemma-3-27B | 5:1 Hybrid SWA | 1.03 GiB @ 8K | `text_config` + SWA cap |
| DeepSeek-V3 | MLA + 256E MoE | 68.6 KiB/tok | 56.9x compression, TP replicated |
| Mistral-7B | Pure SWA (4K) | 512 MiB cap | Flat past 4K context |

Built-in 12-GPU catalog (dense non-sparse TFLOPS; custom specs via `--gpu-spec`):

| GPU | VRAM | HBM BW | BF16 / FP8 | Link | FP8 KV |
| :--- | ---: | ---: | ---: | :--- | :---: |
| RTX-4090 | 24 GiB | 1.01 TB/s | 165 / 330 TF | PCIe 4 | Yes |
| RTX-5090 | 32 GiB | 1.79 TB/s | 210 / 419 TF | PCIe 5 | Yes |
| L4 | 24 GiB | 0.30 TB/s | 121 / 242 TF | PCIe 4 | Yes |
| A10G | 24 GiB | 0.60 TB/s | 125 / — TF | PCIe 4 | No |
| L40S | 48 GiB | 0.86 TB/s | 362 / 733 TF | PCIe 4 | Yes |
| A100-40GB-PCIe | 40 GiB | 1.56 TB/s | 312 / — TF | PCIe 4 | No |
| A100-80GB-SXM | 80 GiB | 2.04 TB/s | 312 / — TF | NVLink 3 | No |
| H100-80GB-PCIe | 80 GiB | 2.00 TB/s | 756 / 1513 TF | PCIe 5 | Yes |
| H100-80GB-SXM | 80 GiB | 3.35 TB/s | 990 / 1979 TF | NVLink 4 | Yes |
| H200-141GB-SXM | 141 GiB | 4.80 TB/s | 990 / 1979 TF | NVLink 4 | Yes |
| B200-192GB-SXM | 192 GiB | 8.00 TB/s | 2250 / 4500 TF | NVLink 5 | Yes |
| MI300X-192GB | 192 GiB | 5.30 TB/s | 1307 / 2614 TF | Infinity | Yes |

---

## Browser WebAssembly Calculator & Verification

Build the standalone zero-framework calculator in [`web/`](web/) (`106,202 bytes` gzipped WASM binary including all 7 preset configs):

```bash
cargo install wasm-pack
wasm-pack build crates/kvfit-wasm --target web --release --out-dir ../../web/pkg
python3 -m http.server 8080 --directory web
```

Run the full test, `proptest`, release DES performance (`< 50 ms` for 10,000 requests), and WASM size verification gates locally:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --release -p kvfit-core --test des_perf -- --nocapture
cargo build -p kvfit-wasm --target wasm32-unknown-unknown --profile wasm-release
```

Reproducible offline fixture sweeps and live RunPod/vLLM validation scripts live in [`benchmarks/`](benchmarks/README.md).

---

## FAQ

**Does `kvfit size` download model weights or need an NVIDIA GPU?**  
No. It reads only the ~2 KB `config.json` file and runs natively on macOS, Linux, or in the browser via WebAssembly.

**Why does DeepSeek-V3 warn about latent replication at TP=8?**  
In standard Tensor Parallelism (without Data-Parallel Attention), every GPU rank keeps a full copy of the 576-element compressed MLA latent vector per token per layer, so per-rank KV memory does not divide by 8.

**Why is my vLLM prefix-cache hit rate 0% even with `--enable-prefix-caching` enabled?**  
Block hashing chains forward from token 0 in 16-token blocks. Any dynamic UUID, timestamp, or unstable JSON key order near the start of the prompt invalidates every downstream block. Move dynamic fields to the end and verify with `kvfit bench`.

**Does v0.1 support multi-node Pipeline Parallelism or disaggregated prefill/decode?**  
v0.1 models single-node Tensor Parallelism (TP 1–8) and horizontal replica scaling for co-located continuous batching with chunked prefill (the default vLLM V1 and SGLang serving path). Multi-node PP/EP and disaggregated prefill/decode are deferred past v0.1.

## License

Apache License, Version 2.0. See [LICENSE](LICENSE).
