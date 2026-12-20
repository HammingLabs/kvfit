# Changelog

All notable changes to `kvfit` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-20

### Added
- **Workspace & Fixtures:** Cargo workspace (`kvfit-core`, `kvfit-cli`, `kvfit-wasm`) with `#![forbid(unsafe_code)]`, `clippy::pedantic`, Linux/macOS CI, and 7 pinned Hugging Face `config.json` fixtures with commit SHAs and SHA-256 digests.
- **Model, Hardware & KV-Cache Engine (`kvfit-core`):** Hugging Face `config.json` parser covering MHA, GQA, MQA, DeepSeek MLA, sparse MoE, pure/hybrid SWA, multimodal `text_config`, explicit `head_dim`, and `quantization_config`; 12-GPU roofline catalog + custom `--gpu-spec` JSON; exact PagedAttention block budgeter with TP sharding vs. MLA latent replication diagnostics and `proptest` invariants.
- **Roofline, Queueing, DES, Flags & Prefix Auditor (`kvfit-core`):** Per-step compute/HBM/all-reduce roofline model with Zipfian sublinear MoE expert occupancy (`T^0.58`) and 3-point calibration fitter; Kingman G/G/1 VUT and Little's Law diagnostics; deterministic `<10 ms` (10,000-request) continuous-batching DES with chunked prefill, LIFO preemption, and LRU prefix pool; `vllm serve` and `sglang.launch_server` launch-flag synthesizer; block-aligned radix-tree prefix-overlap auditor.
- **CLI & Local SSE Harness (`kvfit-cli`):** `kvfit size`, `kvfit bench`, `kvfit calibrate`, `kvfit inspect-config`, and built-in deadline-paced OpenAI-compatible `kvfit mock-server` with end-to-end localhost SSE tests verifying prefix-cache mismatch detection and calibration recovery.
- **Live NVIDIA A100-SXM4-80GB Validation (`benchmarks/results/2026-12-20-a100-80gb/`):** Verified against live `vLLM 0.35.0` across 4 model families (`+0.14%` to `+4.12%` KV-cache token capacity error), calibrated Uniform/Bursty saturation cliffs (`+1.8%` Uniform / `-17.8%` Bursty on Llama-3.1-8B), and live silent prefix-cache breakage detection on Qwen3-30B-A3B.
- **WebAssembly Calculator & Distribution (`kvfit-wasm`, `web/`, `.github/workflows/`):** Zero-framework browser calculator (`106 KB` gzipped WASM including all 7 presets) deployed via GitHub Pages, plus cross-compiled macOS/Linux binaries and SHA-256 checksums via GitHub Releases.
