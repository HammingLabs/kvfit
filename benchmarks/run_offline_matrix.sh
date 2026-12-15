#!/usr/bin/env bash
# Reproducible offline analytical + DES matrix across all 7 checked-in HF config fixtures.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/benchmarks/results/offline-$(date -u +%Y%m%d)"
mkdir -p "${OUT_DIR}"

KVFIT_BIN="${KVFIT_BIN:-${ROOT_DIR}/target/release/kvfit}"
if [[ ! -x "${KVFIT_BIN}" ]]; then
  echo "Building release kvfit binary..."
  cargo build --release -p kvfit-cli --manifest-path "${ROOT_DIR}/Cargo.toml"
fi

run_case() {
  local name="$1"
  local cfg="$2"
  local gpu="$3"
  local tp="$4"
  local kv="$5"
  local rps="$6"
  echo "Running offline sizing matrix case: ${name} (${gpu}, TP=${tp}, KV=${kv})"
  "${KVFIT_BIN}" size "${ROOT_DIR}/fixtures/configs/${cfg}" \
    --gpu "${gpu}" \
    --tp "${tp}" \
    --kv-dtype "${kv}" \
    --prompt-tokens 4096 \
    --output-tokens 512 \
    --rps "${rps}" \
    --burstiness 4.0 \
    --prefix-hit 0.5 \
    --seed 42 \
    --format json > "${OUT_DIR}/${name}.json"
}

run_case "llama31_8b_4090" "llama-3.1-8b-instruct.json" "RTX-4090" 1 "bf16" 2.0
run_case "mistral7b_4090_swa" "mistral-7b-v0.1.json" "RTX-4090" 1 "bf16" 2.0
run_case "qwen3_32b_h100_fp8kv" "qwen3-32b.json" "H100-80GB-SXM" 1 "fp8" 1.5
run_case "qwen3_30b_a3b_h100_moe" "qwen3-30b-a3b.json" "H100-80GB-SXM" 1 "bf16" 4.0
run_case "gemma3_27b_h100_hybrid_swa" "gemma-3-27b-it.json" "H100-80GB-SXM" 1 "bf16" 2.0
run_case "llama33_70b_4xh100" "llama-3.3-70b-instruct.json" "H100-80GB-SXM" 4 "bf16" 4.0
run_case "deepseek_v3_8xh200_mla" "deepseek-v3.json" "H200-141GB-SXM" 8 "fp8" 6.0

echo "Offline matrix written to ${OUT_DIR}"
