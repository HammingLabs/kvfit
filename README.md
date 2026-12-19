# kvfit

Queueing-theoretic capacity sizer, PagedAttention KV-cache budgeter, and live bursty SSE load profiler for `vLLM` and `SGLang`, implemented as a pure-Rust workspace (`kvfit-core`, `kvfit-cli`, `kvfit-wasm`).

Static VRAM calculators (`params * bytes + 20%`) misestimate DeepSeek MLA KV caches by up to 56.9x, ignore hybrid sliding-window attention capping, and omit PagedAttention block fragmentation. Uniform-arrival load tests (`c_a^2 = 0`) hide tail-latency collapse and KV-cache preemption thrashing that occur under bursty production traffic (`c_a^2 >= 4`). `kvfit` unifies exact `config.json` memory accounting, a sub-50 ms continuous-batching discrete-event simulator, serving flag synthesis, and live SSE burst profiling with prefix-cache auditing in a single binary and WebAssembly module.

## Quickstart

Build from source (Rust 1.80+):

```bash
cargo install --path crates/kvfit-cli
```

Size a model offline using only its Hugging Face `config.json` (zero weight downloads, zero GPU required):

```bash
kvfit size fixtures/configs/qwen3-32b.json \
  --gpu H100-80GB-SXM --kv-dtype fp8 \
  --prompt-tokens 4096 --output-tokens 512 \
  --rps 2.5 --burstiness 4.0 --prefix-hit 0.5
```

Or point directly at a Hugging Face repository ID (fetches only `config.json`, cached in `~/.cache/kvfit/configs/`, supports `HF_TOKEN` for gated models):

```bash
kvfit size Qwen/Qwen3-32B --gpu H100-80GB-SXM --kv-dtype fp8 --rps 2.5 --burstiness 4.0
```

## Exact Architecture Coverage (Verified Against Pinned `config.json` Fixtures)

| Fixture | Attention / Topology | Exact BF16 KV / Token (Unsharded) | Key Edge Case Modeled |
| :--- | :--- | ---: | :--- |
| `llama-3.1-8b-instruct.json` | GQA (`32L, 8 H_kv, d=128`) | `131,072 B` (128 KiB) | Standard GQA baseline |
| `llama-3.3-70b-instruct.json` | GQA (`80L, 8 H_kv, d=128`) | `327,680 B` (320 KiB) | Multi-GPU TP sharding & all-reduce |
| `qwen3-32b.json` | GQA (`64L, 8 H_kv, head_dim=128`) | `262,144 B` (256 KiB) | Explicit `head_dim=128 != 5120/64` |
| `qwen3-30b-a3b.json` | MoE (`128E/k=8`) + GQA (`4 H_kv`) | `98,304 B` (96 KiB) | Unique-expert HBM occupancy + TP=8 KV replication warning |
| `gemma-3-27b-it.json` | Hybrid 5:1 SWA (`10 full / 52 SWA, W=1024`) | `1.11 GiB @ S=8192` | `text_config` unwrapping + SWA capping + vision weights |
| `deepseek-v3.json` | MLA (`d_c=512, d_r=64`) + MoE (`256E+1S`) | `70,272 B` (68.6 KiB) | 56.9x compression vs MHA + TP latent replication |
| `mistral-7b-v0.1.json` | Pure SWA (`32L, W=4096`) | `512 MiB` ceiling (`S >= 4096`) | Pure sliding-window KV memory cap |

All exact formulas and fixture provenance (pinned commit SHAs + SHA-256 hashes) are tracked in [`fixtures/README.md`](fixtures/README.md) and verified by unit and `proptest` suites.

## CLI Subcommands

- `kvfit size`: Offline PagedAttention memory budget, Kingman G/G/1 VUT diagnostic, continuous-batching DES with chunked prefill and LIFO preemption, Uniform vs. Bursty RPS cliff sweep, and `vllm serve` / `sglang.launch_server` command synthesis (`--format table|json`).
- `kvfit bench`: Async Tokio SSE load driver (`uniform`, `poisson`, `bursty`, `trace`) paired with a local block-aligned radix-tree prefix auditor and cold-vs-warm TTFT stratification that flags silent prefix-cache breakage.
- `kvfit calibrate`: 3-point live micro-probe fitting endpoint-specific `(eta_c, eta_m, t_sched_ms)` to `.kvfit-cal.json` for `kvfit size --calibration`.
- `kvfit mock-server`: Built-in deterministic OpenAI-compatible SSE server driven by `kvfit-core` (`--time-scale`, `--simulate-prefix-cache on|off`) for GPU-free development and CI testing.

## Browser WebAssembly Calculator (`web/`)

`kvfit-core` compiles cleanly to `wasm32-unknown-unknown` with zero async runtimes, network clients, or OS entropy dependencies. Build the standalone vanilla HTML/CSS/JS + inline SVG calculator:

```bash
wasm-pack build crates/kvfit-wasm --target web --release --out-dir ../../web/pkg
```

## Benchmarks & Verification

See [`benchmarks/README.md`](benchmarks/README.md) for both the offline fixture matrix (`benchmarks/run_offline_matrix.sh`) and the live GPU `vLLM` validation protocol (`benchmarks/run_validation.sh`).

Run the complete local verification gate:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --release -p kvfit-core --test des_perf -- --nocapture
cargo build -p kvfit-wasm --target wasm32-unknown-unknown --profile wasm-release
```

## License

Apache License, Version 2.0. See [LICENSE](LICENSE).
