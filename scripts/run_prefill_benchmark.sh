#!/usr/bin/env bash
set -euo pipefail

: "${LLAMA_BENCH:?Set LLAMA_BENCH to the llama-bench executable}"
: "${MODEL:?Set MODEL to a legally obtained local GGUF file}"
: "${OUTPUT_DIR:=artifacts-private/prefill}"

mkdir -p "$OUTPUT_DIR"

for prompt_tokens in 384 512; do
  for run in 1 2 3 4 5; do
    output_file="$OUTPUT_DIR/B${prompt_tokens}_run${run}.log"
    "$LLAMA_BENCH" \
      -m "$MODEL" \
      -ngl 99 \
      -fa 1 \
      -b 512 \
      -ub 512 \
      -p "$prompt_tokens" \
      -n 0 \
      -r 1 | tee "$output_file"
  done
done

