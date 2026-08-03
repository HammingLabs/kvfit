# Contributing to `kvfit`

## Development Requirements

- Rust toolchain `1.80+` with `rustfmt`, `clippy`, and the `wasm32-unknown-unknown` target:
  ```bash
  rustup target add wasm32-unknown-unknown
  ```

## Quality Gates

Every pull request must pass the full verification suite cleanly with zero warnings:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check -p kvfit-wasm --target wasm32-unknown-unknown
```

## Engineering Conventions

- `kvfit-core` must remain pure Rust and `wasm32-unknown-unknown` compatible (no async runtime, network client, or filesystem I/O).
- Avoid `.unwrap()`, `.expect()`, and `panic!()` in non-test library code; return typed `KvfitError` variants instead.
- Use Conventional Commits (`feat(core): ...`, `fix(cli): ...`, `test(model): ...`).
- Back every quantitative claim or benchmark with a reproducible script and raw output artifact.
