# Changelog

All notable changes to `kvfit` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-19

### Added
- **Workspace & Fixtures (M0):** Cargo workspace (`kvfit-core`, `kvfit-cli`, `kvfit-wasm`) with `#![forbid(unsafe_code)]`, `clippy::pedantic`, Linux/macOS CI, and 7 pinned Hugging Face `config.json` fixtures with SHA-256 provenance.
- **Core Model, Hardware & Memory Engine (M1):** Hugging Face `config.json` parser normalizing MHA, GQA, MQA, DeepSeek MLA, sparse MoE, hybrid/pure SWA, multimodal `text_config`, explicit `head_dim`, and `quantization_config`; 12-GPU roofline catalog + custom JSON specs; PagedAttention block budgeter with TP sharding/replication diagnostics and `proptest` invariants.
- **Roofline, Queueing, DES, Flags & Prefix Auditor (M2):** Per-step compute/HBM/all-reduce roofline model with MoE unique-expert occupancy and 3-point calibration fitter; Kingman G/G/1 VUT and Little's Law diagnostics; deterministic `<10ms` (10,000-request) continuous-batching DES with chunked prefill, LIFO preemption, and LRU prefix pool; `vllm serve` and `sglang.launch_server` command synthesizer; block-aligned radix-tree prefix-overlap auditor.
- **CLI & GPU-Free Integration Suite (M3):** `kvfit size`, `kvfit bench`, `kvfit calibrate`, and built-in deadline-paced OpenAI-compatible `kvfit mock-server` with end-to-end localhost SSE tests verifying prefix-cache mismatch detection and calibration recovery.
- **WASM Calculator, Benchmark Harness & Release Pipeline (M4):** Full JSON-in/JSON-out `kvfit-wasm` bindings (`<250 KB` gzipped), standalone vanilla HTML/CSS/JS + inline SVG web calculator (`web/`), reproducible `benchmarks/` validation scripts, and cross-compiled release workflow (`.github/workflows/release.yml`).
