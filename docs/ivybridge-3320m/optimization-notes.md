# Ivy Bridge (Core i5-3320M) optimization notes

## Target

- CPU: Intel Core i5-3320M (Ivy Bridge, 2 cores / 4 threads)
- ISA available: SSSE3, SSE4.1, SSE4.2, AVX, F16C
- ISA unavailable: AVX2, FMA, BMI2, AVX-512
- Memory constraint: 4 GB system RAM
- Primary objective: improve single-stream token generation without increasing memory use or compromising numerical correctness.

## Findings from the current CPU kernels

The x86 CPU backend already has explicit AVX implementations for the K-quant dot products. In particular, `ggml_vec_dot_q6_K_q8_K` in `ggml/src/ggml-cpu/arch/x86/quants.c` selects:

1. An AVX2 implementation when `__AVX2__` is defined.
2. An AVX implementation when `__AVX__` is defined.
3. A generic implementation only when neither is available.

On Ivy Bridge, the AVX implementation is the relevant path. It uses 128-bit integer SIMD operations for unpacking Q6_K values and calculating integer dot products, then AVX registers for floating-point accumulation. It does not use FMA. The Q4_K dot-product function also has a separate AVX implementation.

This explains why changing only compiler target flags may produce no measurable improvement: the hot path is already selected by explicit intrinsics and compile-time ISA branches. Compiler flags cannot turn Ivy Bridge into an AVX2/FMA CPU, and they do not automatically replace the existing hand-written AVX algorithm with a better one.

## Optimization rules

- Do not enable AVX2, FMA, BMI2, or AVX-512 for this target.
- Preserve the existing generic and AVX2 paths; any Ivy Bridge specialization must be isolated behind the appropriate compile-time feature checks.
- Do not change quantization formats or arithmetic semantics as a speed shortcut.
- Measure token generation separately from prompt processing.
- Compare 1, 2, and 4 threads, but use the same thread count for before/after kernel comparisons.
- Record compiler version, build flags, model file/hash, context size, batch settings, and benchmark repetitions.
- Reject changes that do not produce a repeatable improvement beyond run-to-run noise.
- Run correctness/backend tests for the affected quantization type before accepting a kernel change.

## Next experiment: isolate the hot path

For the user's exact GGUF, first record a stable `llama-bench` baseline with `-t 2`. Then profile one generation run with Linux `perf stat` (if available), collecting cycles, instructions, cache references/misses, branches, and branch misses. Compare the result with the same benchmark on the existing build.

The first source-level candidate is the AVX Q6_K x Q8_K dot-product path if the model actually uses Q6_K tensors. If the model uses Q4_K_M, profile the Q4_K x Q8_K path instead. A model's overall quantization label is not enough to assume every tensor uses the same block type.

## Status

This file records source inspection only. No kernel code has been modified or performance gain claimed. A kernel change should follow a reproducible baseline and profiling evidence, and must be tested on an Ivy Bridge machine.
