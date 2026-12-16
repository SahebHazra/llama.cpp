// Ivy Bridge (AVX1 + F16C, no AVX2/FMA) Q4_K x Q8_K dot product -- experiment v1.
// Enable with -DGGML_IVYBRIDGE_Q4K_V1 (only active in AVX-only builds).
//
// Same math as the reference:
//   s = sum_i [ d*yd * sum_j sc[j]*dot(q4_j,q8_j) - dmin*yd * sum_j m[j]*bsum_j ]
// Integer range proof (no saturation, all partials fit):
//   maddubs pair        <= 2*15*127   = 3810    (int16)
//   madd(p16, scale16)  <= 2*3810*63  = 480060  (int32)
//   acc lane (16 madds) <= 16*480060  = 7.68e6 (int32)
//   min path lane       <= 4064*63    = 256032 (int32)
//
// Dependencies are provided by quants.c:
//   immintrin.h, assert.h, QK_K, block_q4_K, block_q8_K,
//   GGML_RESTRICT, UNUSED, GGML_CPU_FP16_TO_FP32, hsum_i32_4

#pragma once

#if defined(GGML_IVYBRIDGE_Q4K_V1) && defined(__AVX__) && !defined(__AVX2__)

#define IVY_Q4K_PAIR(J, SL, SH) do { \
    const __m128i raw0 = _mm_loadu_si128((const __m128i *)(qs + 32*(J))); \
    const __m128i raw1 = _mm_loadu_si128((const __m128i *)(qs + 32*(J) + 16)); \
    const __m128i lo0  = _mm_and_si128(raw0, m4b); \
    const __m128i lo1  = _mm_and_si128(raw1, m4b); \
    const __m128i hi0  = _mm_and_si128(_mm_srli_epi16(raw0, 4), m4b); \
    const __m128i hi1  = _mm_and_si128(_mm_srli_epi16(raw1, 4), m4b); \
    const __m128i y0 = _mm_loadu_si128((const __m128i *)(q8 + 64*(J))); \
    const __m128i y1 = _mm_loadu_si128((const __m128i *)(q8 + 64*(J) + 16)); \
    const __m128i y2 = _mm_loadu_si128((const __m128i *)(q8 + 64*(J) + 32)); \
    const __m128i y3 = _mm_loadu_si128((const __m128i *)(q8 + 64*(J) + 48)); \
    const __m128i sl = _mm_shuffle_epi8(scales16, _mm_set1_epi16((short)(SL))); \
    const __m128i sh = _mm_shuffle_epi8(scales16, _mm_set1_epi16((short)(SH))); \
    acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(lo0, y0), sl)); \
    acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(lo1, y1), sl)); \
    acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(hi0, y2), sh)); \
    acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(hi1, y3), sh)); \
} while (0)

static void ggml_vec_dot_q4_K_q8_K_ivy(int n, float * GGML_RESTRICT s, size_t bs,
        const void * GGML_RESTRICT vx, size_t bx,
        const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc); UNUSED(bx); UNUSED(by); UNUSED(bs);

    const int nb = n / QK_K;
    const block_q4_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const __m128i m63    = _mm_set1_epi8(63);
    const __m128i m15    = _mm_set1_epi8(15);
    const __m128i m3     = _mm_set1_epi8(3);
    const __m128i m4b    = _mm_set1_epi8(0x0F);
    const __m128i ones16 = _mm_set1_epi16(1);

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d    = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        // Decode 8 scales + 8 mins (6-bit) from 12 bytes with 128-bit SIMD.
        // The 16-byte load is in-bounds: scales[12] is followed by qs[128] in the block.
        const __m128i v16 = _mm_loadu_si128((const __m128i *)x[i].scales);
        const __m128i sc8 = v16;
        const __m128i t4  = _mm_srli_si128(v16, 8);

        const __m128i hi2  = _mm_and_si128(_mm_srli_epi16(sc8, 6), m3);
        const __m128i s_lo = _mm_and_si128(sc8, m63);
        const __m128i s_hi = _mm_or_si128(_mm_and_si128(t4, m15), _mm_slli_epi16(hi2, 4));
        const __m128i scales8 = _mm_unpacklo_epi32(s_lo, s_hi);

        const __m128i m_lo = _mm_and_si128(_mm_srli_si128(sc8, 4), m63);
        const __m128i m_hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(t4, 4), m15),
                                          _mm_slli_epi16(_mm_srli_si128(hi2, 4), 4));
        const __m128i mins8 = _mm_unpacklo_epi32(m_lo, m_hi);

        const __m128i scales16 = _mm_cvtepu8_epi16(scales8);
        const __m128i m32A = _mm_cvtepu8_epi32(mins8);
        const __m128i m32B = _mm_cvtepu8_epi32(_mm_srli_si128(mins8, 4));

        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        __m128i acc = _mm_setzero_si128();
        IVY_Q4K_PAIR(0, 0x0100, 0x0302);
        IVY_Q4K_PAIR(1, 0x0504, 0x0706);
        IVY_Q4K_PAIR(2, 0x0908, 0x0B0A);
        IVY_Q4K_PAIR(3, 0x0D0C, 0x0F0E);
        const int32_t idot = hsum_i32_4(acc);

        // min correction: sum_j m[j] * (bsums[2j] + bsums[2j+1])
        const __m128i bs0 = _mm_loadu_si128((const __m128i *)y[i].bsums);
        const __m128i bs1 = _mm_loadu_si128((const __m128i *)(y[i].bsums + 8));
        const __m128i ms  = _mm_add_epi32(
                _mm_mullo_epi32(_mm_madd_epi16(bs0, ones16), m32A),
                _mm_mullo_epi32(_mm_madd_epi16(bs1, ones16), m32B));
        const int32_t imin = hsum_i32_4(ms);

        sumf += d * (float)idot - dmin * (float)imin;
    }

    *s = sumf;
}

#undef IVY_Q4K_PAIR

#endif // GGML_IVYBRIDGE_Q4K_V1 && __AVX__ && !__AVX2__
