#!/usr/bin/env bash
# Reproducible generation benchmark + optional perf counters for Ivy Bridge.
set -Eeuo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 /absolute/path/to/model.gguf [path/to/llama-bench]" >&2
    exit 2
fi

MODEL=$1
BENCH=${2:-./build-ivybridge/bin/llama-bench}
THREADS=2
TOKENS=128
REPETITIONS=5
STAMP=$(date +%Y%m%d-%H%M%S)
OUT_DIR="${PWD}/ivybridge-bench-${STAMP}"

[[ -f "$MODEL" ]] || { echo "Model not found: $MODEL" >&2; exit 2; }
[[ -x "$BENCH" ]] || { echo "llama-bench not executable: $BENCH" >&2; exit 2; }

mkdir -p "$OUT_DIR"
MODEL=$(realpath "$MODEL")
BENCH=$(realpath "$BENCH")

{
    echo "Date: $(date --iso-8601=seconds)"
    echo "Model: $MODEL"
    echo "llama-bench: $BENCH"
    echo "Threads: $THREADS"
    echo "Generation tokens: $TOKENS"
    echo "Repetitions: $REPETITIONS"
    echo
    lscpu
    echo
    free -h
    echo
    uname -a
    echo
    gcc --version | head -n 1 || true
    cmake --version | head -n 1 || true
} > "$OUT_DIR/system.txt"

echo "Running stable llama-bench generation baseline..."
"$BENCH" -m "$MODEL" -p 0 -n "$TOKENS" -t "$THREADS" -r "$REPETITIONS" -o jsonl \
    | tee "$OUT_DIR/llama-bench.jsonl"

if command -v perf >/dev/null 2>&1; then
    echo
    echo "Attempting perf counters (one measured repetition)..."
    if perf stat -o "$OUT_DIR/perf-stat.txt" \
        -e cycles,instructions,cache-references,cache-misses,branches,branch-misses \
        -- "$BENCH" -m "$MODEL" -p 0 -n "$TOKENS" -t "$THREADS" -r 1 -o jsonl \
        > "$OUT_DIR/perf-bench.jsonl" 2> "$OUT_DIR/perf-stderr.txt"; then
        cat "$OUT_DIR/perf-stat.txt"
    else
        echo "perf counters were unavailable or permission-restricted; see perf-stderr.txt"
    fi
else
    echo "perf is not installed; skipped hardware-counter collection."
fi

echo
echo "Results saved in: $OUT_DIR"
echo "Share system.txt, llama-bench.jsonl, and perf-stat.txt (if present)."
