#!/usr/bin/env bash
# Hands-free live GPU validation protocol for RunPod (RTX 4090 / H100-80GB SXM).
#
# Usage:
#   MODEL=Qwen/Qwen3-32B GPU=H100-80GB-SXM TP=1 KV_DTYPE=fp8 ./benchmarks/run_validation.sh
#
# Prerequisites on the GPU pod:
#   - `vllm` installed and on PATH
#   - `kvfit` release binary installed and on PATH
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-32B}"
GPU="${GPU:-H100-80GB-SXM}"
TP="${TP:-1}"
KV_DTYPE="${KV_DTYPE:-fp8}"
PORT="${PORT:-8000}"
BASE_URL="http://127.0.0.1:${PORT}/v1"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date -u +%Y%m%d-%H%M%S)"
SAFE_MODEL="${MODEL//\//_}"
OUT_DIR="${ROOT_DIR}/benchmarks/results/${STAMP}_${SAFE_MODEL}_${GPU}"
mkdir -p "${OUT_DIR}"

echo "=== Recording environment metadata ==="
{
  echo "timestamp_utc=${STAMP}"
  echo "model=${MODEL}"
  echo "gpu=${GPU}"
  echo "tp=${TP}"
  echo "kv_dtype=${KV_DTYPE}"
  kvfit --version
  vllm --version || true
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
} | tee "${OUT_DIR}/env.txt"

echo "=== Step 1: Offline kvfit size baseline ==="
kvfit size "${MODEL}" \
  --gpu "${GPU}" --tp "${TP}" --kv-dtype "${KV_DTYPE}" \
  --prompt-tokens 4096 --output-tokens 512 \
  --rps 2.0 --burstiness 4.0 --prefix-hit 0.5 \
  --format json > "${OUT_DIR}/size_uncalibrated.json"

echo "=== Step 2: Launch vLLM and capture startup KV block log ==="
vllm serve "${MODEL}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TP}" \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  $( [[ "${KV_DTYPE}" == "fp8" ]] && echo "--kv-cache-dtype fp8" ) \
  > "${OUT_DIR}/vllm_server.log" 2>&1 &
VLLM_PID=$!
trap 'kill "${VLLM_PID}" 2>/dev/null || true' EXIT

for _ in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    break
  fi
  sleep 2
done

grep -E "Available KV cache memory|GPU blocks|Maximum concurrency" "${OUT_DIR}/vllm_server.log" \
  > "${OUT_DIR}/vllm_kv_startup.txt" || true

echo "=== Step 3: Live 30s calibration probe ==="
kvfit calibrate \
  --url "${BASE_URL}" --model "${MODEL}" --gpu "${GPU}" --tp "${TP}" \
  --out "${OUT_DIR}/calibration.json" --format json > "${OUT_DIR}/calibrate_stdout.json"

kvfit size "${MODEL}" \
  --gpu "${GPU}" --tp "${TP}" --kv-dtype "${KV_DTYPE}" \
  --calibration "${OUT_DIR}/calibration.json" \
  --prompt-tokens 4096 --output-tokens 512 \
  --rps 2.0 --burstiness 4.0 --prefix-hit 0.5 \
  --format json > "${OUT_DIR}/size_calibrated.json"

echo "=== Step 4: Uniform vs Bursty RPS cliff sweep ==="
for MODE in uniform bursty; do
  CV2=$( [[ "${MODE}" == "uniform" ]] && echo "0.0" || echo "4.0" )
  for RPS in 0.5 1.0 1.5 2.0 3.0 4.0; do
    kvfit bench \
      --url "${BASE_URL}" --model "${MODEL}" \
      --prompts "${ROOT_DIR}/fixtures/traces/rag_shared_prefix.jsonl" \
      --rps "${RPS}" --arrival "${MODE}" --cv2 "${CV2}" \
      --num-requests 60 --max-tokens 128 --seed 42 \
      --format json > "${OUT_DIR}/bench_${MODE}_rps_${RPS}.json"
  done
done

echo "Validation complete. Raw artifacts saved in ${OUT_DIR}"
