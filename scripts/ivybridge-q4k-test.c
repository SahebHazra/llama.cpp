// Standalone correctness gate for ivybridge-q4k.h.
// Build from the repository root:
//   gcc -O3 -march=ivybridge -mno-avx2 -mno-fma -o /tmp/q4k-test scripts/ivybridge-q4k-test.c
//   /tmp/q4k-test
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include <time.h>
#define QK_K 256
#define GGML_RESTRICT restrict
#define UNUSED(x) (void)(x)
typedef struct { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; } block_q4_K;
typedef struct { float d; int8_t qs[QK_K]; int16_t bsums[QK_K/16]; } block_q8_K;
_Static_assert(sizeof(block_q4_K) == 144, "q4_K layout");
_Static_assert(sizeof(block_q8_K) == 292, "q8_K layout");
static inline float GGML_CPU_FP16_TO_FP32(uint16_t h) { return _cvtsh_ss(h); }
static inline uint16_t fp32_to_fp16(float f) { return (uint16_t)_cvtss_sh(f, 0); }
static inline int hsum_i32_4(const __m128i a) {
    const __m128i hi64  = _mm_unpackhi_epi64(a, a);
    const __m128i sum64 = _mm_add_epi32(hi64, a);
    const __m128i hi32  = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}
#define GGML_IVYBRIDGE_Q4K_V1 1
#include "../ggml/src/ggml-cpu/arch/x86/ivybridge-q4k.h"
static void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j+4] & 63; }
    else { *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4); *m = (q[j+4] >> 4) | ((q[j] >> 6) << 4); }
}
static double dot_ref(int nb, const block_q4_K * x, const block_q8_K * y) {
    double sum = 0.0;
    for (int i = 0; i < nb; ++i) {
        const double d    = (double)y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const double dmin = (double)y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);
        const uint8_t * q4 = x[i].qs; const int8_t * q8 = y[i].qs;
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, m; get_scale_min_k4(j, x[i].scales, &sc, &m);
            long isum = 0, bsum = 0;
            for (int l = 0; l < 32; ++l) {
                const int q = (j & 1) ? (q4[l] >> 4) : (q4[l] & 0xF);
                isum += q * q8[l]; bsum += q8[l];
            }
            sum += d * sc * isum - dmin * m * bsum;
            q8 += 32; if (j & 1) q4 += 32;
        }
    }
    return sum;
}
static uint32_t rs = 12345;
static uint32_t rnd(void){ rs^=rs<<13; rs^=rs>>17; rs^=rs<<5; return rs; }
static void fill(int nb, block_q4_K * x, block_q8_K * y, int mode) {
    for (int i = 0; i < nb; ++i) {
        for (int k = 0; k < 12; ++k)  x[i].scales[k] = mode==0 ? (uint8_t)rnd() : (mode==1 ? 0xFF : 0);
        for (int k = 0; k < 128; ++k) x[i].qs[k]     = mode==0 ? (uint8_t)rnd() : (mode==1 ? 0xFF : 0);
        x[i].d    = fp32_to_fp16(mode==0 ? (float)(rnd()%1000+1)/4096.0f : (mode==1 ? 0.5f  : 0.0f));
        x[i].dmin = fp32_to_fp16(mode==0 ? (float)(rnd()%1000+1)/4096.0f : (mode==1 ? 0.25f : 0.0f));
        y[i].d = mode==0 ? (float)(rnd()%1000+1)/8192.0f : (mode==1 ? 0.125f : 0.0f);
        for (int k = 0; k < QK_K; ++k) y[i].qs[k] = mode==0 ? (int8_t)((int)(rnd()%255)-127) : (mode==1 ? -127 : 0);
        for (int k = 0; k < QK_K/16; ++k) { int s=0; for (int l=0;l<16;++l) s+=y[i].qs[16*k+l]; y[i].bsums[k]=(int16_t)s; }
    }
}
static double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+1e-9*ts.tv_nsec; }
int main(void) {
    const int nbs[] = {1,2,3,7,16,64};
    double worst = 0.0; long checks = 0;
    for (int t = 0; t < 1200; ++t) {
        const int nb = nbs[t % 6];
        block_q4_K * x = malloc((size_t)nb*sizeof(block_q4_K));
        block_q8_K * y = malloc((size_t)nb*sizeof(block_q8_K));
        fill(nb, x, y, t % 3);
        float got = 0.0f;
        ggml_vec_dot_q4_K_q8_K_ivy(nb*QK_K,&got,4,x,144,y,292,1);
        const double ref = dot_ref(nb, x, y);
        const double denom = fabs(ref) > 1e-30 ? fabs(ref) : 1.0;
        const double rel = fabs((double)got - ref)/denom;
        if (rel > worst) worst = rel;
        if (rel > 2e-5) { printf("FAIL t=%d nb=%d mode=%d got=%.9g ref=%.9g rel=%.3g\n",t,nb,t%3,got,ref,rel); return 1; }
        ++checks; free(x); free(y);
    }
    printf("correctness: %ld checks passed, worst rel err = %.3g\n", checks, worst);
    const int nb = 4096, iters = 200;
    block_q4_K * x = malloc((size_t)nb*sizeof(block_q4_K));
    block_q8_K * y = malloc((size_t)nb*sizeof(block_q8_K));
    fill(nb, x, y, 0);
    volatile float sink = 0.0f; float out;
    for (int r = 0; r < 20; ++r){ ggml_vec_dot_q4_K_q8_K_ivy(nb*QK_K,&out,4,x,144,y,292,1); sink+=out; }
    double best = 1e9;
    for (int rep = 0; rep < 3; ++rep) {
        const double t0 = now_s();
        for (int r = 0; r < iters; ++r){ ggml_vec_dot_q4_K_q8_K_ivy(nb*QK_K,&out,4,x,144,y,292,1); sink+=out; }
        const double dt = now_s()-t0; if (dt < best) best = dt;
    }
    printf("ivy kernel : %7.2f ns/superblock | %6.2f GB/s streamed\n",
           1e9*best/((double)nb*iters), (double)nb*436.0*iters/best/1e9);
    double bref = 1e9;
    for (int rep = 0; rep < 2; ++rep) {
        const double t0 = now_s(); double acc = 0;
        for (int r = 0; r < 5; ++r) acc += dot_ref(nb, x, y);
        const double dt = now_s()-t0; if (dt < bref) bref = dt; sink += (float)acc;
    }
    printf("scalar ref : %7.2f ns/superblock (context)\n", 1e9*bref/((double)nb*5));
    free(x); free(y);
    return sink == 123456789.0f;
}
