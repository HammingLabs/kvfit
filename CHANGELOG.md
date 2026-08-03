# Changelog

All notable changes to `kvfit` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial Cargo workspace containing `kvfit-core`, `kvfit-cli`, and `kvfit-wasm` with `#![forbid(unsafe_code)]` and `clippy::pedantic`.
- GitHub Actions CI workflow verifying formatting, Clippy, workspace tests, and `wasm32-unknown-unknown` compilation on Linux and macOS.
- Pinned Hugging Face `config.json` fixtures and provenance table (`fixtures/README.md`) covering Llama-3.1-8B, Llama-3.3-70B, Qwen3-32B, Qwen3-30B-A3B, Gemma-3-27B-IT, DeepSeek-V3, and Mistral-7B-v0.1.
