# kvfit

[![CI](https://github.com/HammingLabs/kvfit/actions/workflows/ci.yml/badge.svg)](https://github.com/HammingLabs/kvfit/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Figure out how many GPUs your LLM needs, which vLLM or SGLang flags to pass, and why your p99 latency spikes under bursty traffic — before you rent hardware.**

Most teams size open-weight LLM deployments with rough VRAM spreadsheets ("multiply parameters by 2 bytes and add 20%") and steady-rate load tests. That works until real users hit the server: a burst of requests fills the GPU's working memory, vLLM starts evicting active conversations to make room, and a server that looked fine at 100 ms suddenly stalls for 10+ seconds.

kvfit is a standalone Rust CLI and browser WebAssembly tool that reads a model's 2 KB `config.json` file (no weights downloaded, no GPU required), computes its exact KV-cache memory footprint, simulates bursty continuous-batching traffic in under 10 milliseconds, generates ready-to-run vLLM and SGLang launch commands, and audits live OpenAI-compatible endpoints for broken prefix caching.

---

## Quick Navigation

- [Quickstart (30 Seconds)](#quickstart-30-seconds)
- [What kvfit Prints](#what-kvfit-prints)
- [How LLM Serving Works (Plain-English Theory)](#how-llm-serving-works-plain-english-theory)
  - [1. What Is KV Cache, and Why Do Calculators Get It Wrong?](#1-what-is-kv-cache-and-why-do-calculators-get-it-wrong)
  - [2. Why Smooth Load Tests Hide Real-World Latency Cliffs](#2-why-smooth-load-tests-hide-real-world-latency-cliffs)
  - [3. How Prefix Caching Works (and How One UUID Breaks It)](#3-how-prefix-caching-works-and-how-one-uuid-breaks-it)
- [How kvfit Works at the Code Level](#how-kvfit-works-at-the-code-level)
  - [Workspace & Module Data Flow](#workspace--module-data-flow)
  - [Inside the Continuous-Batching Simulator Loop](#inside-the-continuous-batching-simulator-loop)
- [Three-Step Workflow: Size, Calibrate, Verify](#three-step-workflow-size-calibrate-verify)
- [Supported Models & Built-in GPU Catalog](#supported-models--built-in-gpu-catalog)
- [CLI Reference](#cli-reference)
- [Tool Comparison](#tool-comparison)
- [Browser WebAssembly Calculator](#browser-webassembly-calculator)
- [FAQ](#faq)

---

## Quickstart (30 Seconds)

Install from source (requires Rust 1.80+):

```bash
git clone https://github.com/HammingLabs/kvfit.git
cd kvfit
cargo install --path crates/kvfit-cli
```

Run an offline capacity check on your laptop right away — either against a Hugging Face model ID (downloads only `config.json`, cached locally) or one of the pinned fixtures in this repo:

```bash
# Using a local checked-in config.json (works completely offline)
kvfit size fixtures/configs/qwen3-30b-a3b.json \
  --gpu H100-80GB-SXM \
  --prompt-tokens 4096 --output-tokens 512 \
  --rps 4.0 --burstiness 4.0 --prefix-hit 0.5

# Or directly from Hugging Face (fetches config.json only; set HF_TOKEN for gated repos)
kvfit size Qwen/Qwen3-30B-A3B \
  --gpu H100-80GB-SXM \
  --prompt-tokens 4096 --output-tokens 512 \
  --rps 4.0 --burstiness 4.0 --prefix-hit 0.5
```

---

## What kvfit Prints

Running the command above for **Qwen3-30B-A3B** (a 30.5B-parameter Mixture-of-Experts model that activates 3.35B parameters per token) on a single **H100 80GB SXM** produces this exact output:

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
```

Notice what happens at **1.23 requests per second**: a smooth uniform benchmark reports **67.6 ms** time-to-first-token (TTFT) and looks totally healthy. Under realistic bursty traffic, the exact same GPU runs out of KV blocks, preempts 25 requests mid-flight, and p99 TTFT jumps to **3.3 seconds**.

---

## How LLM Serving Works (Plain-English Theory)

If you are new to LLM inference engineering, every latency spike and out-of-memory crash in vLLM or SGLang comes down to three physical mechanics. Here is how they work without unnecessary math jargon.

### 1. What Is KV Cache, and Why Do Calculators Get It Wrong?

When an LLM reads a prompt and writes a reply one token at a time, it remembers previous tokens by storing two vectors — a **Key (K)** and a **Value (V)** — for every token at every layer. This working memory is called the **KV cache**.

- **Model weights** are fixed: once loaded into GPU VRAM, they stay the same size whether 1 person or 100 people are using the server.
- **KV cache** grows with every active user and every token in their conversation. Whatever GPU memory is left over after loading the weights, activation scratchpads, and CUDA graphs becomes your **PagedAttention block pool** (chopped into fixed 16-token blocks, similar to OS virtual memory pages).

Simple online calculators assume every model stores KV cache the same way. Modern models do not:

![Exact KV-cache memory per 8,192-token sequence across modern LLM architectures](assets/kv-cache-architectures.svg)

Four architectural rules matter in practice:

1. **DeepSeek Multi-Head Latent Attention (MLA):** Instead of storing separate Keys and Values for all 128 attention heads, DeepSeek-V2, DeepSeek-V3, and DeepSeek-R1 compress them into a single 512-number latent vector plus a 64-number position key per layer. That cuts KV memory by **56.9x** compared to standard Multi-Head Attention. However, under standard Tensor Parallelism (splitting the model across 8 GPUs), every GPU still keeps a full copy of that compressed vector unless Data-Parallel Attention is enabled.
2. **Explicit Head Dimensions:** Older calculators assume `head_dim = hidden_size / num_attention_heads`. Newer models like **Qwen3-32B** set `hidden_size = 5120` and 64 heads (which would imply 80), yet explicitly declare `head_dim = 128`. Ignoring the explicit field undercounts KV memory by 37.5%.
3. **Sliding Window Attention (SWA):** Models like **Mistral-7B** (pure SWA, window 4,096) and **Gemma-3-27B** (hybrid SWA: 52 sliding-window layers at window 1,024 + only 10 full-attention layers) forget older KV entries past their window on SWA layers. Ignoring SWA overestimates Gemma-3's KV cache by nearly 4x at 8K context.
4. **Sparse Mixture-of-Experts (MoE):** Models like **Qwen3-30B-A3B** and **DeepSeek-V3** have hundreds of "expert" sub-networks. All experts must sit in GPU VRAM (**total parameters**), each single token only computes with a handful of experts (**active parameters**), and when a batch of T tokens runs together, the GPU has to stream the union of distinct experts touched by that batch from memory: `E * (1 - (1 - k/E)^T)`.

### 2. Why Smooth Load Tests Hide Real-World Latency Cliffs

LLM serving has two very different phases on a GPU:

- **Prefill (reading the prompt):** Processes hundreds or thousands of prompt tokens in parallel. This is usually limited by **GPU compute speed** (TFLOPS) and determines **TTFT** (Time to First Token — how long the user waits before seeing the first word).
- **Decode (generating the answer):** Produces one new token per active user per step. Because the GPU has to read the model weights and KV cache from memory for just a few tokens, decode is limited by **HBM memory bandwidth** (TB/s) and determines **TPOT** (Time Per Output Token — how smoothly text streams).

Modern engines like vLLM and SGLang mix prefill and decode together in every GPU step using **continuous batching** and **chunked prefill** (Sarathi-Serve): long prompts are sliced into chunks (controlled by `--max-num-batched-tokens`) and piggybacked onto active decode steps so one giant prompt does not freeze everyone else's streaming output.

Now think of a highway toll booth:
- If cars arrive like clockwork — exactly one every 500 ms (a **uniform** benchmark, burstiness `c_a^2 = 0`) — a line never forms until the booth is nearly 100% busy.
- Real applications (coding agents, parallel tool calls, RAG fan-out) arrive in **clumps** (burstiness `c_a^2 = 4` to `16`). By **Kingman's queueing formula**, average waiting time grows directly with `(c_a^2 + c_s^2) / 2`.
- Worse: in an LLM server, when a burst fills 100% of the KV-cache blocks, vLLM has to **preempt** (evict) the newest active request, wipe its KV cache, and later **re-read its entire prompt from scratch**. That turns a brief memory spike into a sudden compute storm right when the queue is longest.

![Uniform vs. Bursty p99 TTFT saturation cliff on Qwen3-30B-A3B and H100](assets/uniform-vs-bursty-cliff.svg)

### 3. How Prefix Caching Works (and How One UUID Breaks It)

In agentic and RAG systems, 60% to 90% of every prompt is often identical: the same system instructions, tool definitions, or retrieved documents. **Automatic Prefix Caching** (in vLLM) and **RadixAttention** (in SGLang) save the KV cache of those shared blocks so the GPU does not have to recompute them.

To know whether two prompts share a prefix, the engine slices tokens into 16-token blocks and **chains their hashes together**: Block 1's hash depends on Block 0's hash, Block 2's hash depends on Block 1's hash, and so on.

![How one dynamic UUID at token 0 breaks prefix caching across every downstream block](assets/prefix-cache-breakage.svg)

If your application puts a request ID, current timestamp, or randomly ordered JSON keys anywhere in the first 16 tokens, **every single block hash changes** and your cache hit rate silently drops to 0%.

---

## How kvfit Works at the Code Level

kvfit is structured as a three-crate Rust workspace where **all math and simulation logic lives in a pure, dependency-light library** (`kvfit-core`) with zero async runtime, zero network calls, and zero filesystem I/O. That single engine compiles identically into both the native CLI binary and the browser WebAssembly module.

### Workspace & Module Data Flow

```mermaid
flowchart LR
    CFG["HF config.json\n(local file or URL)"] --> MODEL["model/\nNormalize MHA, GQA,\nMLA, MoE, SWA"]
    GPU["hardware/\n12-GPU Roofline Table\nor --gpu-spec JSON"] --> MEM["memory/\nPagedAttention Blocks\n& TP Sharding Rules"]
    MODEL --> MEM

    MEM --> ROOF["roofline/\nCompute + MoE HBM +\nTP All-Reduce Step Time"]
    CAL["Calibration Profile\n(priors or kvfit calibrate)"] --> ROOF

    ROOF --> QUEUE["queueing/\nKingman G/G/1 VUT &\nLittle's Law Baseline"]
    ROOF --> DES["sim/\nDeterministic ChaCha8\nContinuous-Batching DES"]
    MEM --> DES

    DES --> FLAGS["flags/\nSynthesize vllm serve &\nsglang.launch_server"]
    DES --> OUT["SizingReport JSON\n(CLI table or Browser SVG)"]
    QUEUE --> OUT
    FLAGS --> OUT
```

Here is what each module does in the codebase:

| Crate / Module | Responsibility | Key Files |
| :--- | :--- | :--- |
| **Model Parser** | Deserializes Hugging Face JSON variants, unwraps multimodal `text_config` blocks (Gemma-3), detects explicit `head_dim`, classifies MHA/GQA/MQA/MLA, splits full vs. SWA layers, and computes exact total/active/routed parameter counts. | [`crates/kvfit-core/src/model/mod.rs`](crates/kvfit-core/src/model/mod.rs), [`attention.rs`](crates/kvfit-core/src/model/attention.rs), [`moe.rs`](crates/kvfit-core/src/model/moe.rs) |
| **Hardware Catalog** | Stores verified dense BF16/FP8 TFLOPS, HBM bandwidth, NVLink/PCIe/Infinity Fabric interconnect speeds, FP8-KV hardware support flags, and default efficiency priors (`eta_c`, `eta_m`, `t_sched_ms`). | [`crates/kvfit-core/src/hardware/mod.rs`](crates/kvfit-core/src/hardware/mod.rs) |
| **Memory Budgeter** | Subtracts sharded weights, chunked-prefill activations, decode CUDA graphs, and runtime overhead from `gpu_memory_utilization * VRAM`, then computes exact physical KV blocks and emits TP/MLA/FP8 warnings. | [`crates/kvfit-core/src/memory/mod.rs`](crates/kvfit-core/src/memory/mod.rs) |
| **Roofline & Calibration** | Evaluates per-step duration as `max(t_compute, t_hbm) + t_allreduce + t_sched` (including quadratic long-context attention FLOPs and MoE unique-expert occupancy). Also fits `(eta_c, eta_m, t_sched_ms)` from 3 live probe points. | [`crates/kvfit-core/src/roofline/mod.rs`](crates/kvfit-core/src/roofline/mod.rs) |
| **Queueing Baseline** | Computes analytical utilization `rho`, Kingman waiting time, Little's Law active sequences, and explicitly separates stable vs. saturated regimes via a typed Rust enum (never returning `NaN` or `Inf`). | [`crates/kvfit-core/src/queueing/mod.rs`](crates/kvfit-core/src/queueing/mod.rs) |
| **Discrete-Event Simulator** | Runs an allocation-free continuous-batching event loop using deterministic `ChaCha8Rng` streams (Uniform, Poisson, Bursty Gamma via Marsaglia-Tsang, or empirical trace replay). Simulates 10,000 requests in under 10 ms. | [`crates/kvfit-core/src/sim/scheduler.rs`](crates/kvfit-core/src/sim/scheduler.rs), [`arrivals.rs`](crates/kvfit-core/src/sim/arrivals.rs), [`metrics.rs`](crates/kvfit-core/src/sim/metrics.rs) |
| **Flag Synthesizer** | Turns memory bounds and saturation cliff RPS into copy-pasteable `vllm serve` and `sglang.launch_server` commands plus minimum horizontal replica counts. | [`crates/kvfit-core/src/flags/mod.rs`](crates/kvfit-core/src/flags/mod.rs) |
| **Prefix Auditor** | Implements a chained FNV-1a 64-bit block-aligned radix cache (`block_size = 16`), computes theoretical hit rate and first-divergence token offsets, and compares cold vs. warm TTFT. | [`crates/kvfit-core/src/prefix/mod.rs`](crates/kvfit-core/src/prefix/mod.rs) |
| **CLI & Mock Server** | Async Tokio + Reqwest SSE load generator (`bench`), 3-point live probe (`calibrate`), config-only HF fetcher (`hf_fetch`), and a built-in deadline-paced OpenAI-compatible SSE server (`mock-server`). | [`crates/kvfit-cli/src/commands/`](crates/kvfit-cli/src/commands/) |
| **WebAssembly Wrapper** | Exposes a minimal JSON-in / JSON-out FFI surface (~104 KB gzipped with all 7 preset configs bundled) driving the zero-framework HTML/CSS/SVG calculator in `web/`. | [`crates/kvfit-wasm/src/lib.rs`](crates/kvfit-wasm/src/lib.rs), [`web/kvfit.js`](web/kvfit.js) |

### Inside the Continuous-Batching Simulator Loop

Rather than stepping forward millisecond-by-millisecond (which wastes CPU when idle), `kvfit-core`'s scheduler jumps directly between GPU iterations and request arrivals. All request arenas are pre-allocated once up front, and active-sequence accounting for Little's Law is tracked in O(1) time.

```mermaid
flowchart TD
    START(["Start / Next Event"]) --> IDLE{"Running & Waiting\nboth empty?"}
    IDLE -- Yes --> JUMP["Jump clock directly to\nnext request arrival"] --> ENQ
    IDLE -- No --> ENQ["1. Enqueue all requests with\narrival_time <= clock (FCFS)"]

    ENQ --> DEC["2. Running decode requests\n(1 token each, allocate KV blocks\non 16-token boundaries)"]
    DEC --> OOM{"Out of free\nKV blocks?"}
    OOM -- Yes --> EVICT["Evict LRU cached prefix blocks;\nif still full, LIFO preempt newest\nsequence -> back to waiting\n(recompute policy)"] --> DEC
    OOM -- No --> PREF["3. Admit chunked prefill from waiting\nwhile token_budget > 0 & seqs < max_num_seqs\n(skip cached prefix blocks if APC on)"]

    PREF --> STEP["4. Compute exact step duration dt\nvia RooflineModel (compute, HBM, all-reduce)\nand advance clock += dt"]
    STEP --> DONE["5. Record TTFT when prefill finishes;\nfree KV blocks on completed sequences"]
    DONE --> MORE{"More requests\nremaining?"}
    MORE -- Yes --> IDLE
    MORE -- No --> STATS(["Sort exact p50/p90/p95/p99\nTTFT, TPOT, E2E & check SLA"])
```

---

## Three-Step Workflow: Size, Calibrate, Verify

```mermaid
flowchart LR
    S1["1. Offline Sizing\nkvfit size\nNo GPU needed (<100ms)\nPick GPU, TP, flags & replicas"]
    --> S2["2. Live Calibration\nkvfit calibrate\n30s 3-point probe on your server\nFits real (eta_c, eta_m, t_sched)"]
    --> S3["3. Bursty Live Audit\nkvfit bench\nFires bursty SSE traffic +\naudits prefix-cache TTFT speedup"]
```

### Step 1 — Size Offline Before Spending on GPUs

Compare hardware options, quantization, and tensor parallelism right on your laptop:

```bash
# Example: DeepSeek-V3 (MLA + 256-expert MoE + native FP8) on 8x H200 SXM
kvfit size fixtures/configs/deepseek-v3.json \
  --gpu H200-141GB-SXM --tp 8 --kv-dtype fp8 \
  --prompt-tokens 4096 --output-tokens 512 \
  --rps 8.0 --burstiness 4.0 --prefix-hit 0.5
```

Every command supports `--format json` with a stable `schema_version = 1` output so you can pipe results into `jq` or CI scripts:

```bash
kvfit size fixtures/configs/qwen3-32b.json --gpu H100-80GB-SXM --kv-dtype fp8 --format json \
  | jq '{fits: .memory.fits, kv_blocks: .memory.total_kv_blocks, bursty_cliff_rps: .cliff.bursty_cliff_rps}'
```

### Step 2 — Calibrate Against Your Real Server in 30 Seconds

Offline sizing starts from conservative efficiency priors (`eta_c = 0.55`, `eta_m = 0.72`, `t_sched = 0.35 ms`) and prints that caveat explicitly. Once vLLM or SGLang is running, measure your actual hardware efficiency (driver, CUDA, FlashAttention/FlashInfer build) with three quick probes (short single decode, long single prefill, concurrent 16-request decode):

```bash
kvfit calibrate \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-32B \
  --gpu H100-80GB-SXM --tp 1 \
  --out qwen3-h100.kvfit-cal.json

# Re-run sizing with your measured hardware fit
kvfit size Qwen/Qwen3-32B \
  --gpu H100-80GB-SXM --kv-dtype fp8 \
  --calibration qwen3-h100.kvfit-cal.json \
  --rps 3.0 --burstiness 4.0
```

### Step 3 — Profile Bursty Traffic & Catch Broken Prefix Caching

Dispatch bursty streaming requests and verify that warm-prefix prompts actually run faster than cold ones:

```bash
kvfit bench \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-32B \
  --prompts fixtures/traces/rag_shared_prefix.jsonl \
  --rps 4.0 --arrival bursty --cv2 4.0 \
  --num-requests 60 --block-size 16
```

#### Try the Full Live Pipeline Locally Without a GPU

kvfit includes a built-in OpenAI-compatible SSE mock server driven directly by `kvfit-core`'s roofline model and LRU prefix cache:

```bash
# Terminal 1: launch accelerated mock server with prefix caching turned OFF
kvfit mock-server fixtures/configs/qwen3-32b.json \
  --gpu H100-80GB-SXM --port 8000 --time-scale 0.2 --simulate-prefix-cache off

# Terminal 2: watch kvfit bench automatically detect the missing prefix cache
kvfit bench \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-32B \
  --prompts fixtures/traces/rag_shared_prefix.jsonl \
  --rps 8.0 --arrival uniform --num-requests 10
```

---

## Supported Models & Built-in GPU Catalog

### Verified Reference Fixtures

Seven real Hugging Face `config.json` snapshots (pinned by commit SHA and SHA-256 in [`fixtures/README.md`](fixtures/README.md)) are tested in CI for exact byte-level KV equality:

| Model Fixture | Attention & Topology | BF16 KV Footprint (Unsharded) | Parameters (Total / Active) | What It Validates |
| :--- | :--- | ---: | ---: | :--- |
| `llama-3.1-8b-instruct.json` | GQA (32L, 8 KV heads, d=128) | 128 KiB / token | 8.03B / 8.03B | Standard dense GQA baseline |
| `llama-3.3-70b-instruct.json` | GQA (80L, 8 KV heads, d=128) | 320 KiB / token | 70.55B / 70.55B | Multi-GPU TP sharding & NVLink all-reduce |
| `qwen3-32b.json` | GQA (64L, 8 KV heads, d=128) | 256 KiB / token | 32.76B / 32.76B | Explicit `head_dim = 128` (`!= 5120 / 64`) |
| `qwen3-30b-a3b.json` | MoE (128E, k=8) + GQA (4 KV heads) | 96 KiB / token | 30.53B / 3.35B | MoE batch occupancy + TP=8 replication warning |
| `gemma-3-27b-it.json` | Hybrid 5:1 SWA (10 full / 52 SWA, W=1024) | 1.03 GiB @ 8K ctx | 27.43B / 27.01B | Multimodal `text_config`, vision weights, SWA cap |
| `deepseek-v3.json` | MLA (512 latent + 64 RoPE) + MoE (256E+1S) | 68.6 KiB / token | 671.03B / 37.55B | 56.9x compression vs MHA + TP latent replication |
| `mistral-7b-v0.1.json` | Pure SWA (32L, W=4096) | 512 MiB cap (S >= 4K) | 7.24B / 7.24B | Pure sliding-window KV memory ceiling |

### Built-in 12-GPU Roofline Table

All TFLOPS figures are **dense** (non-sparse 2:4) Tensor Core ratings. Case-insensitive shorthand names (`h100`, `4090`, `l40s`, `a100-80gb`) work out of the box, and custom hardware can be passed via `--gpu-spec custom.json`.

| GPU | VRAM | HBM Bandwidth | Dense BF16 | Dense FP8 | Intra-Node Link | Native FP8 KV |
| :--- | ---: | ---: | ---: | ---: | :--- | :---: |
| RTX-4090 | 24 GiB | 1.008 TB/s | 165.2 TFLOPS | 330.3 TFLOPS | PCIe 4.0 (32 GB/s) | Yes |
| RTX-5090 | 32 GiB | 1.792 TB/s | 209.5 TFLOPS | 419.0 TFLOPS | PCIe 5.0 (64 GB/s) | Yes |
| L4 | 24 GiB | 0.300 TB/s | 121.0 TFLOPS | 242.0 TFLOPS | PCIe 4.0 (32 GB/s) | Yes |
| A10G | 24 GiB | 0.600 TB/s | 125.0 TFLOPS | — | PCIe 4.0 (32 GB/s) | No |
| L40S | 48 GiB | 0.864 TB/s | 362.0 TFLOPS | 733.0 TFLOPS | PCIe 4.0 (32 GB/s) | Yes |
| A100-40GB-PCIe | 40 GiB | 1.555 TB/s | 312.0 TFLOPS | — | PCIe 4.0 (32 GB/s) | No |
| A100-80GB-SXM | 80 GiB | 2.039 TB/s | 312.0 TFLOPS | — | NVLink 3 (300 GB/s) | No |
| H100-80GB-PCIe | 80 GiB | 2.000 TB/s | 756.0 TFLOPS | 1513.0 TFLOPS | PCIe 5.0 (32 GB/s) | Yes |
| H100-80GB-SXM | 80 GiB | 3.350 TB/s | 989.5 TFLOPS | 1979.0 TFLOPS | NVLink 4 (450 GB/s) | Yes |
| H200-141GB-SXM | 141 GiB | 4.800 TB/s | 989.5 TFLOPS | 1979.0 TFLOPS | NVLink 4 (450 GB/s) | Yes |
| B200-192GB-SXM | 192 GiB | 8.000 TB/s | 2250.0 TFLOPS | 4500.0 TFLOPS | NVLink 5 (900 GB/s) | Yes |
| MI300X-192GB | 192 GiB | 5.300 TB/s | 1307.0 TFLOPS | 2614.0 TFLOPS | Infinity Fabric (448 GB/s) | Yes |

---

## CLI Reference

| Command | What It Does | Common Flags |
| :--- | :--- | :--- |
| `kvfit size <MODEL>` | Offline KV memory budget, Kingman/DES burst cliff sweep, and launch flag synthesis | `--gpu`, `--gpu-spec`, `--tp`, `--weight-dtype`, `--kv-dtype`, `--prompt-tokens`, `--output-tokens`, `--rps`, `--burstiness`, `--prefix-hit`, `--p99-ttft`, `--p99-tpot`, `--calibration`, `--format table\|json` |
| `kvfit calibrate` | 3-point live SSE micro-probe fitting `(eta_c, eta_m, t_sched_ms)` | `--url`, `--model`, `--gpu`, `--tp`, `--out`, `--time-scale`, `--format table\|json` |
| `kvfit bench` | Live bursty SSE load generator + local radix-tree prefix-cache audit | `--url`, `--model`, `--prompts`, `--rps`, `--arrival uniform\|poisson\|bursty\|trace`, `--cv2`, `--num-requests`, `--max-tokens`, `--block-size`, `--format table\|json` |
| `kvfit mock-server <MODEL>` | Deterministic OpenAI-compatible SSE server backed by `kvfit-core` | `--gpu`, `--tp`, `--host`, `--port`, `--time-scale`, `--simulate-prefix-cache on\|off`, `--eta-c`, `--eta-m` |
| `kvfit inspect-config <PATH>` | Lightweight validator for a local `config.json` | `--format table\|json` |

---

## Tool Comparison

| Capability | Static VRAM Calculators | vLLM `bench serve` | NVIDIA `genai-perf` | Locust / k6 | kvfit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Exact MLA, MoE & Hybrid SWA KV math | Partial | Live GPU only | Live GPU only | No | **Yes** |
| Offline sizing without renting GPUs | VRAM only | No | No | No | **Yes (<100 ms)** |
| Bursty arrival & KV preemption DES | No | Live Poisson/Gamma | Live concurrency | Custom script | **Yes (<10 ms / 10k reqs)** |
| Synthesizes vLLM & SGLang flags + replicas | No | No | No | No | **Yes** |
| 30-second live roofline calibration | No | No | No | No | **Yes** |
| Live SSE profiling + prefix-cache audit | No | No | No | No | **Yes** |
| Zero-framework browser WASM tool | Basic JS | No | No | No | **Yes (~104 KB gz)** |

---

## Browser WebAssembly Calculator

The `kvfit-wasm` crate compiles the exact same `kvfit-core` engine to `wasm32-unknown-unknown` (**106,194 bytes gzipped**, including all 7 preset model configs). The standalone calculator in [`web/`](web/) uses vanilla HTML, CSS, ES modules, and inline SVGs with zero JavaScript frameworks:

```bash
cargo install wasm-pack
wasm-pack build crates/kvfit-wasm --target web --release --out-dir ../../web/pkg
python3 -m http.server 8080 --directory web
```

---

## Engineering Guarantees & Benchmarks

- **Zero unsafe code:** `#![forbid(unsafe_code)]` across all three crates, and zero `.unwrap()`, `.expect()`, or `panic!()` in library code.
- **Bit-identical determinism:** All stochastic sampling uses explicitly seeded `ChaCha8Rng`, producing identical outputs on macOS, Linux, and WebAssembly.
- **Property-tested physics (`proptest`):** Automated tests verify KV monotonicity, SWA memory ceilings, MLA TP-replication invariance, Little's Law conservation (within 3% in steady state), burstiness dominance, and prefix-cache speedup monotonicity.
- **Reproducible benchmark scripts:** See [`benchmarks/README.md`](benchmarks/README.md) for [`benchmarks/run_offline_matrix.sh`](benchmarks/run_offline_matrix.sh) (offline fixture sweep) and [`benchmarks/run_validation.sh`](benchmarks/run_validation.sh) (live vLLM GPU validation protocol).

Verify everything locally:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --release -p kvfit-core --test des_perf -- --nocapture
cargo build -p kvfit-wasm --target wasm32-unknown-unknown --profile wasm-release
```

---

## FAQ

**How does kvfit estimate available KV-cache blocks without loading the model?**  
It parses the exact layer counts, attention dimensions, and MoE layout from `config.json`, computes per-rank weight bytes, chunked-prefill activation buffers, decode CUDA graph reserves, and runtime overhead inside `--gpu-memory-utilization`, and divides the remaining VRAM by the exact per-rank PagedAttention block size.

**Why does DeepSeek-V3 warn about latent replication at TP=8?**  
In standard Tensor Parallelism (without Data-Parallel Attention), every GPU rank keeps a full copy of the 576-element compressed MLA latent vector per token per layer, so per-rank KV memory does not shrink when you increase `--tensor-parallel-size`.

**Why is my vLLM prefix-cache hit rate 0% even with `--enable-prefix-caching` enabled?**  
Block hashing starts at token 0 and chains forward in 16-token chunks. Placing a per-request UUID, timestamp, or unstable JSON key order near the beginning of the prompt invalidates every downstream block. Move dynamic fields to the end of the prompt and verify with `kvfit bench`.

**Does kvfit model multi-node Pipeline Parallelism (PP) or disaggregated prefill/decode?**  
Version 0.1 models single-node Tensor Parallelism (TP 1–8) and horizontal replica scaling for co-located continuous batching with chunked prefill (the standard vLLM V1 and SGLang serving path). Multi-node PP/EP and disaggregated prefill/decode are out of scope for v0.1.

**Does `kvfit size` download model weights or require a GPU?**  
No. It reads only the ~2 KB `config.json` file and runs in milliseconds on macOS, Linux, or in a browser via WebAssembly.

---

## License

Apache License, Version 2.0. See [LICENSE](LICENSE).
