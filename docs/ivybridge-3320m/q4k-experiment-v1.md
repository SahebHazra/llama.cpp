# Ivy Bridge Q4_K kernel experiment v1

## Target

Opt-in replacement for `ggml_vec_dot_q4_K_q8_K` on AVX1 / SSE4.1 / SSSE3 / F16C CPUs without AVX2. The default path is unchanged unless `GGML_IVYBRIDGE_Q4K_V1` is defined.

## Design

- Decode the packed 6-bit scale/min metadata using 128-bit integer SIMD.
- Compute Q4_K × Q8_K integer dot products using `pmaddubs` followed by `pmaddwd`, applying each sub-block scale in the integer accumulation.
- Accumulate the minimum correction from Q8_K block sums.
- Keep the result in integer accumulators until the block's final float scaling.

## Correctness gate

`scripts/ivybridge-q4k-test.c` includes the exact header and compares it with an independent scalar reference. The harness checks randomized, all-maximum, and all-zero data over block counts 1, 2, 3, 7, 16, and 64.

Local sandbox verification performed for this experiment:
- Compiler flags: `-O3 -march=ivybridge -mno-avx2 -mno-fma -Wall -Wextra`.
- Result: 1,200 / 1,200 checks passed.
- Worst relative error: approximately `4.85e-6`.
- The standalone microbenchmark is only a harness sanity check; it is not evidence of a speedup on the user's i5-3320M.

## Build and test on the target

Build the standalone gate:

```bash
gcc -O3 -march=ivybridge -mno-avx2 -mno-fma -Wall -Wextra \
  -o /tmp/q4k-test scripts/ivybridge-q4k-test.c
/tmp/q4k-test
```

Build a separate opt-in llama.cpp tree with the macro applied to C compilation:

```bash
cmake -S . -B build-ivy-v1 -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_F16C=ON \
  -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BMI2=OFF -DGGML_AVX512=OFF \
  -DGGML_OPENMP=ON -DGGML_BLAS=OFF -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
  -DCMAKE_C_FLAGS="-march=ivybridge -mtune=ivybridge -DGGML_IVYBRIDGE_Q4K_V1" \
  -DCMAKE_CXX_FLAGS="-march=ivybridge -mtune=ivybridge"
cmake --build build-ivy-v1 --parallel 1
```

Run the project quantization tests and compare the baseline and v1 builds on the same GGUF, with identical `-t 2`, prompt, context, and repetition settings. Do not treat the standalone microbenchmark as a model-level speed result.

## Acceptance rule

Keep the specialization only if the target laptop shows a repeatable gain above run-to-run noise (suggested threshold: at least 3% token-generation throughput or 5% prompt-processing throughput) and all correctness tests pass. Otherwise disable the macro and record the negative result.
