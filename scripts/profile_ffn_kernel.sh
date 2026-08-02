#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <prompt_tokens> <run_label>" >&2
  exit 2
fi

: "${LLAMA_BENCH:?Set LLAMA_BENCH to the llama-bench executable}"
: "${MODEL:?Set MODEL to a legally obtained local GGUF file}"
: "${NCU:?Set NCU to the Nsight Compute executable}"
: "${OUTPUT_DIR:=artifacts-private/ncu}"

prompt_tokens="$1"
run_label="$2"
mkdir -p "$OUTPUT_DIR"

sections=(
  --section SpeedOfLight
  --section MemoryWorkloadAnalysis
  --section ComputeWorkloadAnalysis
  --section WarpStateStats
  --section LaunchStats
)

sudo -E env GGML_CUDA_DISABLE_GRAPHS=1 \
  "$NCU" \
  --clock-control none \
  --replay-mode application \
  "${sections[@]}" \
  --kernel-name 'regex:mul_mat|gemm|mma' \
  --launch-skip 5 \
  --launch-count 1 \
  --force-overwrite \
  -o "$OUTPUT_DIR/B${prompt_tokens}_${run_label}" \
  "$LLAMA_BENCH" \
  -m "$MODEL" \
  -ngl 99 \
  -fa 1 \
  -b 512 \
  -ub 512 \
  -p "$prompt_tokens" \
  -n 0 \
  -r 1

