# Benchmarks & Empirical Validation (`benchmarks/`)

This directory contains reproducible scripts for:

1. **Offline Analytical + DES Matrix (`run_offline_matrix.sh`):** Runs `kvfit size --format json` across all 7 checked-in Hugging Face `config.json` fixtures with fixed seeds (`seed=42`) to emit reproducible KV-cache byte tables and Uniform (`c_a^2 = 0`) vs. Bursty (`c_a^2 = 4.0`) saturation cliff JSON outputs on any macOS or Linux machine without a GPU.
2. **Live GPU Validation Protocol (`run_validation.sh`):** Designed for a budgeted 2–4 hour RunPod session (~$10 total across 1x RTX 4090 + 1x H100-80GB SXM) against live `vLLM` (and optional `SGLang` spot-check), collecting:
   - Exact `vLLM` startup `# GPU blocks` vs. `kvfit size` predictions (target: `<= 5%` relative error).
   - 30-second `kvfit calibrate` profile fit + Uniform vs. Bursty (`c_a^2 = 0, 1, 4, 9`) RPS sweeps (target: `<= 20%` cliff RPS error).
   - Injected dynamic-UUID prefix-cache breakage experiment verifying `kvfit bench` mismatch attribution.

## Archived Live GPU Runs

- **[`results/2026-12-20-a100-80gb/`](results/2026-12-20-a100-80gb/README.md):** Verbatim validation against live `vLLM 0.35.0` on `NVIDIA A100-SXM4-80GB` (Driver 580.82.07, CUDA 13.0, PyTorch 2.14.0+cu130) covering 4-architecture KV-cache accuracy (`+0.14%` to `+4.12%`), calibrated Uniform/Bursty latency cliffs (`+1.8%` Uniform / `-17.8%` Bursty), and live silent prefix-cache breakage detection.

## Reproducibility Policy

No hand-typed or synthetic GPU benchmark measurements are committed to this repository. Raw outputs from `run_validation.sh` are archived verbatim under `benchmarks/results/<YYYY-MM-DD>/` together with `nvidia-smi`, `vllm --version`, and `kvfit --version` metadata.
