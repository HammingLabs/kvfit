# kvfit

Queueing-theoretic capacity sizer, PagedAttention KV-cache budgeter, and bursty SSE load profiler for `vLLM` and `SGLang`, implemented as a Rust workspace (`kvfit-core`, `kvfit-cli`, `kvfit-wasm`).

> Status: Active development toward `v0.1.0`. Workspace scaffold, CI verification gates, and pinned Hugging Face `config.json` fixtures are in place (M0).

## Workspace Layout

- `crates/kvfit-core` — Pure-Rust, `wasm32`-safe analytical memory, roofline, queueing, and discrete-event simulation engine.
- `crates/kvfit-cli` — Native `kvfit` CLI binary.
- `crates/kvfit-wasm` — Thin `wasm-bindgen` wrapper over `kvfit-core`.
- `fixtures/configs/` — Pinned upstream Hugging Face `config.json` snapshots spanning GQA, MoE, hybrid/pure SWA, and DeepSeek MLA architectures.

## Local Verification

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check -p kvfit-wasm --target wasm32-unknown-unknown
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
