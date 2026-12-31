/*
 * Copyright (C) 2006-2009 Jon Kinsey <jonkinsey@gmail.com>
 * Copyright (C) 2007-2021 the AUTHORS
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "config.h"
#include "common.h"

#if defined(USE_SIMD_INSTRUCTIONS)

#define DEBUG_SSE 0

/* All the nets have as many outputs, see NUM_OUTPUTS in eval.h */
#define NUM_NN_OUTPUTS 5

#include "simd.h"
#include "neuralnet.h"
#include <string.h>

#if defined(USE_NEON)
#include <arm_neon.h>
#elif defined(USE_AVX)
#include <immintrin.h>
#elif defined(USE_SSE2)
#include <emmintrin.h>
#else
#include <xmmintrin.h>
#endif

#include <glib.h>
#include "sigmoid.h"

#if defined(HAVE_NEON)
#include <signal.h>
#include <setjmp.h>
#endif

float *
sse_malloc(size_t size)
{
#if defined(HAVE_POSIX_MEMALIGN)
    void *ptr = NULL;
    int ret;

    ret = posix_memalign(&ptr, ALIGN_SIZE, size);

    if (ret == 0)
        return (float *)ptr;

    /* mimic g_malloc() error message */
    g_error("%s: failed to allocate %"G_GSIZE_FORMAT" bytes", G_STRLOC, size);

    /* avoid warning: "control reaches end of non-void function" for
       compilers that don't understand that g_error() never returns. */
    return NULL;

#elif defined(HAVE__ALIGNED_MALLOC)
    return (float *) _aligned_malloc(size, ALIGN_SIZE);
#else
    return (float *) _mm_malloc(size, ALIGN_SIZE);
#endif
}

void
sse_free(float *ptr)
{
#if defined(HAVE_POSIX_MEMALIGN)
    free(ptr);
#elif defined(HAVE__ALIGNED_MALLOC)
    _aligned_free(ptr);
#else
    _mm_free(ptr);
#endif
}

#if defined(HAVE_NEON)
static jmp_buf env;

static void
my_handler(int status)
{
    longjmp(env, status);
}

int
CheckNEON(void)
{
    void (*oldsig)(int);

    oldsig = signal(SIGILL, my_handler);
    if (setjmp(env)) {
        signal(SIGILL, oldsig);
        return 0;
    } else {
#if defined(__ARM_FEATURE_SIMD32)
        /* v7 */
        __asm__ __volatile__ ("vmin.f32 q0, q0, q0");
#elif defined(__ARM_NEON)
        /* aarch64 */
        __asm__ __volatile__ ("fmin v0.4s, v0.4s, v0.4s");
#else
        #error "Unexpected ARM architecture"
#endif
        signal(SIGILL, oldsig);
        return 1;
    }
}
#endif

#if defined(USE_AVX) || defined(USE_SSE2) || defined(USE_NEON)
#include <stdint.h>

static const union {
    float f[VEC_SIZE];
    float_vector ps;
#if defined(USE_AVX)
} ones = { {
1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}};
#else
} ones = { {
1.0f, 1.0f, 1.0f, 1.0f}};
#endif

static const union {
    int32_t i32[VEC_SIZE];
    float_vector ps;
#if defined(USE_AVX)
} abs_mask = { {
0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF}};
#else
} abs_mask = { {
0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF}};
#endif

/* Short names for the few vector operations used below */

#if defined(USE_AVX)
#define VEC_SET1(x) _mm256_set1_ps(x)
#define VEC_LOAD(p) _mm256_load_ps(p)
#define VEC_STORE(p, v) _mm256_store_ps(p, v)
#define VEC_LOADU(p) _mm256_loadu_ps(p)
#define VEC_STOREU(p, v) _mm256_storeu_ps(p, v)
#define VEC_ADD(a, b) _mm256_add_ps(a, b)
#define VEC_SUB(a, b) _mm256_sub_ps(a, b)
#define VEC_MIN(a, b) _mm256_min_ps(a, b)
#define VEC_IF_GE(a, b, c) _mm256_and_ps(_mm256_cmp_ps(a, b, _CMP_GE_OQ), c)
#define VEC_TRUNC(a) _mm256_cvtepi32_ps(_mm256_cvttps_epi32(a))
#define VEC_FROM_BITS(a) _mm256_castsi256_ps(_mm256_cvtps_epi32(a))
#define VEC_MUL(a, b) _mm256_mul_ps(a, b)
#if defined(USE_FMA3)
#define VEC_MULTADD(a, b, c) _mm256_fmadd_ps(a, b, c)
#else
#define VEC_MULTADD(a, b, c) _mm256_add_ps(c, _mm256_mul_ps(a, b))
#endif
#elif defined(HAVE_SSE)
#define VEC_SET1(x) _mm_set1_ps(x)
#define VEC_LOAD(p) _mm_load_ps(p)
#define VEC_STORE(p, v) _mm_store_ps(p, v)
#define VEC_LOADU(p) _mm_loadu_ps(p)
#define VEC_STOREU(p, v) _mm_storeu_ps(p, v)
#define VEC_ADD(a, b) _mm_add_ps(a, b)
#define VEC_SUB(a, b) _mm_sub_ps(a, b)
#define VEC_MIN(a, b) _mm_min_ps(a, b)
#define VEC_IF_GE(a, b, c) _mm_and_ps(_mm_cmpge_ps(a, b), c)
#define VEC_TRUNC(a) _mm_cvtepi32_ps(_mm_cvttps_epi32(a))
#define VEC_FROM_BITS(a) _mm_castsi128_ps(_mm_cvtps_epi32(a))
#define VEC_MUL(a, b) _mm_mul_ps(a, b)
#define VEC_MULTADD(a, b, c) _mm_add_ps(c, _mm_mul_ps(a, b))
#else
#define VEC_SET1(x) vdupq_n_f32(x)
#define VEC_LOAD(p) vld1q_f32(p)
#define VEC_STORE(p, v) vst1q_f32(p, v)
#define VEC_LOADU(p) vld1q_f32(p)
#define VEC_STOREU(p, v) vst1q_f32(p, v)
#define VEC_ADD(a, b) vaddq_f32(a, b)
#define VEC_SUB(a, b) vsubq_f32(a, b)
#define VEC_MIN(a, b) vminq_f32(a, b)
#define VEC_IF_GE(a, b, c) vreinterpretq_f32_u32(vandq_u32(vcgeq_f32(a, b), vreinterpretq_u32_f32(c)))
#define VEC_TRUNC(a) vcvtq_f32_s32(vcvtq_s32_f32(a))
#define VEC_FROM_BITS(a) vreinterpretq_f32_s32(vcvtq_s32_f32(a))
#define VEC_MUL(a, b) vmulq_f32(a, b)
#define VEC_MULTADD(a, b, c) vaddq_f32(c, vmulq_f32(a, b))
#endif

/* The same function as sigmoid(), with all the elements calculated at once
 * instead of looking for each of them in the table e[].
 *
 * That function is 1 / (1 + exp(k/10) * (1 + x - k/10)), where k is the
 * integer part of 10*x. Write exp(k/10) as 2^n * 2^f, with n an integer and f
 * between 0 and 1. The first factor is made from its binary representation,
 * the second one is a polynomial (relative error below 4e-6).
 *
 * When x is 10 or more (this is common), sigmoid() has 19930.37 there instead
 * of exp(10). The nets have been trained with it, and it does matter. */

static inline float_vector
sigmoid_denominator_ps(float_vector xin)
{
    const float_vector x = VEC_MUL(VEC_MIN(xin, VEC_SET1(10.0f)), VEC_SET1(10.0f));
    const float_vector k = VEC_TRUNC(x);
    const float_vector z = VEC_MUL(k, VEC_SET1(0.144269504f));  /* log2(e) / 10 */
    const float_vector n = VEC_TRUNC(z);
    const float_vector f = VEC_SUB(z, n);
    const float_vector pow2n = VEC_FROM_BITS(VEC_MUL(VEC_ADD(n, VEC_SET1(127.0f)), VEC_SET1(8388608.0f)));
    float_vector p = VEC_MULTADD(VEC_SET1(0.013555744f), f, VEC_SET1(0.052032366f));

    p = VEC_MULTADD(p, f, VEC_SET1(0.241379772f));
    p = VEC_MULTADD(p, f, VEC_SET1(0.693032117f));
    p = VEC_MULTADD(p, f, ones.ps);

    p = VEC_MULTADD(VEC_MUL(p, pow2n), VEC_MULTADD(VEC_SUB(x, k), VEC_SET1(0.1f), ones.ps), ones.ps);

    return VEC_SUB(p, VEC_IF_GE(x, VEC_SET1(100.0f), VEC_SET1(22026.4658f - 19930.3704f)));
}

static inline float_vector
sigmoid_positive_ps(float_vector xin)
{
    const float_vector x1 = sigmoid_denominator_ps(xin);

#if defined(USE_AVX)
#ifdef __FAST_MATH__
    return _mm256_rcp_ps(x1);
#else
    return _mm256_div_ps(ones.ps, x1);
#endif
#elif defined(HAVE_SSE)
#ifdef __FAST_MATH__
    return _mm_rcp_ps(x1);
#else
    return _mm_div_ps(ones.ps, x1);
#endif
#else
    /* TODO: Check how many Newton-Raphson iterations are needed to match x86 rcp and div accuracy */
    float_vector rec = vrecpeq_f32(x1);

#ifndef __FAST_MATH__
    rec = vmulq_f32(vrecpsq_f32(x1, rec), rec);
#endif
    return vmulq_f32(vrecpsq_f32(x1, rec), rec);
#endif
}

static inline float_vector
sigmoid_ps(float_vector xin)
{
#if defined(USE_AVX)
    float_vector mask = _mm256_cmp_ps(xin, _mm256_setzero_ps(), _CMP_LT_OS);
    float_vector c;
    xin = _mm256_and_ps(xin, abs_mask.ps);      /* Abs. value by clearing signbit */
    c = sigmoid_positive_ps(xin);
    return _mm256_blendv_ps(c, _mm256_sub_ps(ones.ps, c), mask);
#elif defined(HAVE_SSE)
    float_vector mask = _mm_cmplt_ps(xin, _mm_setzero_ps());
    float_vector c;
    xin = _mm_and_ps(xin, abs_mask.ps); /* Abs. value by clearing signbit */
    c = sigmoid_positive_ps(xin);
    /* _mm_blendv_ps() is only available with SSE4.1 or later */
    return _mm_or_ps(_mm_andnot_ps(mask, c), _mm_and_ps(mask, _mm_sub_ps(ones.ps, c)));
#else
    int_vector mask = (int_vector)vcltq_f32(xin, vdupq_n_f32(0.0f));
    float_vector c;
    xin = (float_vector)vandq_s32((int_vector)xin, (int_vector)abs_mask.ps); /* Abs. value by clearing signbit */
    c = sigmoid_positive_ps(xin);
    return vbslq_f32((uint32x4_t)mask, vsubq_f32(ones.ps, c), c);
#endif
}

/* The activity of hidden nodes, from their sums. See NN_SQUARED_RELU. */

static inline float_vector
hidden_ps(const neuralnet * pnn, const float_vector sum)
{
    if (pnn->rBetaHidden == NN_SQUARED_RELU) {
        const float_vector x = VEC_IF_GE(sum, VEC_SET1(0.0f), sum);

        return VEC_MUL(x, x);
    }

    return sigmoid_ps(VEC_MUL(sum, VEC_SET1(-pnn->rBetaHidden)));
}

#endif                          // USE_SSE2 or USE_AVX

static inline unsigned int
LowestBit64(uint64_t m)
{
#if defined(HAVE___BUILTIN_CLZ)
    return (unsigned int) __builtin_ctzll(m);
#else
    unsigned int i = 0;

    for (; !(m & 1); m >>= 1)
        i++;

    return i;
#endif
}

/* List the inputs that are different from those in arBase[] in aiInput[] and
 * by how much in arDiff[]. Return how many there are. If arBase is NULL,
 * these are the inputs that are not zero (typically 1 in 5). */

static inline unsigned int
ActiveInputs(const float arInput[], const float arBase[], const unsigned int cInput, unsigned int aiInput[],
             float arDiff[])
{
    unsigned int i = 0;
    unsigned int c = 0;
    unsigned int k;

#if defined(USE_AVX512)
    for (; i + 16 <= cInput; i += 16) {
        const __m512 in = _mm512_loadu_ps(arInput + i);
        const __m512 base = arBase ? _mm512_loadu_ps(arBase + i) : _mm512_setzero_ps();
        const __mmask16 m = _mm512_cmp_ps_mask(in, base, _CMP_NEQ_UQ);
        const __m512i ai = _mm512_add_epi32(_mm512_set1_epi32((int) i),
                                            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));

        _mm512_storeu_si512(aiInput + c, _mm512_maskz_compress_epi32(m, ai));
        _mm512_storeu_ps(arDiff + c, _mm512_maskz_compress_ps(m, _mm512_sub_ps(in, base)));
        c += (unsigned int) __builtin_popcount(m);
    }

    for (; i < cInput; i++) {
        const float r = arInput[i] - (arBase ? arBase[i] : 0.0f);

        aiInput[c] = i;
        arDiff[c] = r;
        c += (r != 0.0f);
    }

    return c;
#endif

#if defined(HAVE___BUILTIN_CLZ) && (defined(USE_AVX) || defined(HAVE_SSE))
    while (i + VEC_SIZE <= cInput) {
        /* 64 inputs at a time */
        const unsigned int iFirst = i;
        uint64_t m = 0;

        for (; i < iFirst + 64 && i + VEC_SIZE <= cInput; i += VEC_SIZE) {
#if defined(USE_AVX)
            const __m256 base = arBase ? _mm256_loadu_ps(arBase + i) : _mm256_setzero_ps();
            const int n = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(arInput + i), base, _CMP_NEQ_UQ));
#else
            const __m128 base = arBase ? _mm_loadu_ps(arBase + i) : _mm_setzero_ps();
            const int n = _mm_movemask_ps(_mm_cmpneq_ps(_mm_load_ps(arInput + i), base));
#endif
            m |= (uint64_t) (unsigned int) n << (i - iFirst);
        }

        for (; m; m &= m - 1)
            aiInput[c++] = iFirst + (unsigned int) __builtin_ctzll(m);
    }
#endif

    for (; i < cInput; i++) {
        aiInput[c] = i;
        c += (arInput[i] != (arBase ? arBase[i] : 0.0f));
    }

    if (arBase)
        for (k = 0; k < c; k++)
            arDiff[k] = arInput[aiInput[k]] - arBase[aiInput[k]];
    else
        for (k = 0; k < c; k++)
            arDiff[k] = arInput[aiInput[k]];

    return c;
}

/* Calculate the activity of n * VEC_SIZE hidden nodes, starting with
 * number iHidden. Their running sums stay in registers over all the
 * inputs, instead of being loaded and stored again for each one.
 * They start from arFrom[] and are saved to arSave[] if it is not NULL.
 * n is a constant in all the calls, for the inner loops to be unrolled. */

static inline void
HiddenNodes(const neuralnet * restrict pnn, const unsigned int aiInput[], const float arDiff[],
            const unsigned int cActive, const float arFrom[], float arSave[], float ar[],
            const unsigned int iHidden, const unsigned int n)
{
    const float *const prWeight = pnn->arHiddenWeight + iHidden;
    float_vector sum[8];
    unsigned int i, j;

    for (j = 0; j < n; j++)
        sum[j] = VEC_LOADU(arFrom + iHidden + j * VEC_SIZE);

    for (i = 0; i < cActive; i++) {
        const float *const pr = prWeight + aiInput[i] * pnn->cHidden;
        const float_vector input = VEC_SET1(arDiff[i]);

        for (j = 0; j < n; j++)
            sum[j] = VEC_MULTADD(VEC_LOAD(pr + j * VEC_SIZE), input, sum[j]);
    }

    if (arSave)
        for (j = 0; j < n; j++)
            VEC_STOREU(arSave + iHidden + j * VEC_SIZE, sum[j]);

    for (j = 0; j < n; j++)
        VEC_STORE(ar + iHidden + j * VEC_SIZE, hidden_ps(pnn, sum[j]));
}

/* Add the elements of a vector */

static inline float
HorizontalSum(float_vector sum)
{
#if defined(USE_AVX)
    SSE_ALIGN(float r[8]);

    sum = _mm256_hadd_ps(sum, sum);
    sum = _mm256_hadd_ps(sum, sum);
    _mm256_store_ps(r, sum);

    return r[0] + r[4];
#elif defined(HAVE_SSE)
    float r;
    float_vector vec0 = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(2, 3, 0, 1));
    float_vector vec1 = _mm_add_ps(sum, vec0);

    vec0 = _mm_shuffle_ps(vec1, vec1, _MM_SHUFFLE(1, 1, 3, 3));
    _mm_store_ss(&r, _mm_add_ps(vec1, vec0));

    return r;
#else
    float r;
    float32x2_t vec1 = vpadd_f32(vget_high_f32(sum), vget_low_f32(sum));

    vec1 = vpadd_f32(vec1, vec1);
    vst1_lane_f32(&r, vec1, 0);

    return r;
#endif
}

/* Calculate the output nodes from the hidden ones, all of them in the same
 * pass: each addition has to wait for the previous one in the same sum, but
 * not for those in the others. */

static inline void
OutputNodes(const neuralnet * restrict pnn, const float ar[], const unsigned int cHidden, float arOutput[])
{
    float_vector sum[NUM_NN_OUTPUTS];
    unsigned int i, j;

    for (j = 0; j < NUM_NN_OUTPUTS; j++)
        sum[j] = VEC_SET1(0.0f);

    for (i = 0; i + VEC_SIZE <= cHidden; i += VEC_SIZE) {
        const float_vector hidden = VEC_LOAD(ar + i);

        for (j = 0; j < NUM_NN_OUTPUTS; j++)
            sum[j] = VEC_MULTADD(hidden, VEC_LOAD(pnn->arOutputWeight + j * cHidden + i), sum[j]);
    }

#if defined(USE_AVX)
    {
        /* Add the elements of the 5 vectors, and calculate the function for
         * all of them, without storing any before the end */
        const __m256 v = _mm256_hadd_ps(_mm256_hadd_ps(sum[0], sum[1]), _mm256_hadd_ps(sum[2], sum[3]));
        const __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(sum[4]), _mm256_extractf128_ps(sum[4], 1));
        const __m128 v44 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
        const __m128 x03 = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)),
                                      _mm_loadu_ps(pnn->arOutputThreshold));
        const __m128 x4 = _mm_add_ss(_mm_add_ss(v44, _mm_shuffle_ps(v44, v44, 1)),
                                     _mm_load_ss(pnn->arOutputThreshold + 4));
        const __m256 x = _mm256_mul_ps(_mm256_insertf128_ps(_mm256_castps128_ps256(x03), x4, 1),
                                       _mm256_set1_ps(-pnn->rBetaOutput));
        /* the division is exact, unlike for the hidden nodes */
        const __m256 r = _mm256_div_ps(ones.ps, sigmoid_denominator_ps(_mm256_and_ps(x, abs_mask.ps)));
        const __m256 y = _mm256_blendv_ps(r, _mm256_sub_ps(ones.ps, r), x);

        _mm_storeu_ps(arOutput, _mm256_castps256_ps128(y));
        _mm_store_ss(arOutput + 4, _mm256_extractf128_ps(y, 1));
    }
#else
    for (j = 0; j < NUM_NN_OUTPUTS; j++)
        arOutput[j] = sigmoid(-pnn->rBetaOutput * (HorizontalSum(sum[j]) + pnn->arOutputThreshold[j]));
#endif
}

/* Evaluate a net from the sums of the hidden nodes for another position (or
 * their thresholds) and the inputs that are different. Save the new sums to
 * arSave[] if it is not NULL. */

#if defined(USE_AVX512)

/* The same as sigmoid_ps(), with vectors of 16 */

static inline __m512
sigmoid_denominator_ps512(const __m512 xin)
{
    const __m512 x = _mm512_mul_ps(_mm512_min_ps(xin, _mm512_set1_ps(10.0f)), _mm512_set1_ps(10.0f));
    const __m512 k = _mm512_roundscale_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m512 z = _mm512_mul_ps(k, _mm512_set1_ps(0.144269504f));
    const __m512 f = _mm512_reduce_ps(z, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(0.013555744f), f, _mm512_set1_ps(0.052032366f));

    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.241379772f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.693032117f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    p = _mm512_scalef_ps(p, z);
    p = _mm512_fmadd_ps(p, _mm512_fmadd_ps(_mm512_sub_ps(x, k), _mm512_set1_ps(0.1f), _mm512_set1_ps(1.0f)),
                        _mm512_set1_ps(1.0f));

    return _mm512_mask_sub_ps(p, _mm512_cmp_ps_mask(x, _mm512_set1_ps(100.0f), _CMP_GE_OQ), p,
                              _mm512_set1_ps(22026.4658f - 19930.3704f));
}

static inline __m512
sigmoid_ps512(const __m512 x)
{
    const __m512 d = sigmoid_denominator_ps512(_mm512_abs_ps(x));
    __m512 r = _mm512_rcp14_ps(d);

    /* one iteration of Newton's method is as good as a division here */
    r = _mm512_fmadd_ps(r, _mm512_fnmadd_ps(d, r, _mm512_set1_ps(1.0f)), r);

    return _mm512_mask_sub_ps(r, _mm512_movepi32_mask(_mm512_castps_si512(x)), _mm512_set1_ps(1.0f), r);
}

/* The same as hidden_ps(), with vectors of 16 */

static inline __m512
hidden_ps512(const neuralnet * pnn, const __m512 sum)
{
    if (pnn->rBetaHidden == NN_SQUARED_RELU) {
        const __m512 x = _mm512_max_ps(sum, _mm512_setzero_ps());

        return _mm512_mul_ps(x, x);
    }

    return sigmoid_ps512(_mm512_mul_ps(sum, _mm512_set1_ps(-pnn->rBetaHidden)));
}

/* Calculate the output nodes from cHidden / 16 vectors of hidden ones */

static inline void
OutputNodes512(const neuralnet * restrict pnn, const __m512 hidden[], const unsigned int cHidden, float arOutput[])
{
    __m512 sum[NUM_NN_OUTPUTS];
    __m512 v0, v1, v2;
    __m256 v;
    unsigned int i, j;

    for (j = 0; j < NUM_NN_OUTPUTS; j++)
        sum[j] = _mm512_mul_ps(hidden[0], _mm512_loadu_ps(pnn->arOutputWeight + j * cHidden));

    for (i = 1; i < cHidden / 16; i++)
        for (j = 0; j < NUM_NN_OUTPUTS; j++)
            sum[j] = _mm512_fmadd_ps(hidden[i], _mm512_loadu_ps(pnn->arOutputWeight + j * cHidden + i * 16), sum[j]);

    /* Add the elements of each vector: from 5 of 16 to 1 of 8 that has the
     * 4 first sums in one half and the last one in the other */
    v0 = _mm512_add_ps(_mm512_unpacklo_ps(sum[0], sum[1]), _mm512_unpackhi_ps(sum[0], sum[1]));
    v1 = _mm512_add_ps(_mm512_unpacklo_ps(sum[2], sum[3]), _mm512_unpackhi_ps(sum[2], sum[3]));
    v2 = _mm512_add_ps(sum[4], _mm512_permute_ps(sum[4], 0xee));
    v0 = _mm512_add_ps(_mm512_shuffle_ps(v0, v1, 0x44), _mm512_shuffle_ps(v0, v1, 0xee));
    v2 = _mm512_add_ps(v2, _mm512_movehdup_ps(v2));
    /* v0: 4 sums in each quarter; v2: the last one, first in each quarter */
    v0 = _mm512_add_ps(_mm512_shuffle_f32x4(v0, v2, 0x44), _mm512_shuffle_f32x4(v0, v2, 0xee));
    v = _mm512_castps512_ps256(_mm512_add_ps(_mm512_shuffle_f32x4(v0, v0, 0x08), _mm512_shuffle_f32x4(v0, v0, 0x0d)));

    v = _mm256_mul_ps(_mm256_add_ps(v, _mm256_maskz_loadu_ps(0x1f, pnn->arOutputThreshold)),
                      _mm256_set1_ps(-pnn->rBetaOutput));
    {
        /* the division is exact, unlike for the hidden nodes */
        const __m256 r = _mm256_div_ps(ones.ps, sigmoid_denominator_ps(_mm256_and_ps(v, abs_mask.ps)));

        _mm256_mask_storeu_ps(arOutput, 0x1f, _mm256_mask_sub_ps(r, _mm256_movepi32_mask(_mm256_castps_si256(v)), ones.ps, r));
    }
}

/* All the hidden nodes of the main nets fit in 8 registers */

static void
EvaluateFrom128(const neuralnet * restrict pnn, const float arFrom[], const unsigned int aiInput[],
                const float arDiff[], const unsigned int cActive, float arSave[], float arOutput[])
{
    __m512 sum[8];
    unsigned int i, j;

    for (j = 0; j < 8; j++)
        sum[j] = _mm512_loadu_ps(arFrom + j * 16);

    for (i = 0; i < cActive; i++) {
        const float *const pr = pnn->arHiddenWeight + aiInput[i] * 128;
        const __m512 input = _mm512_set1_ps(arDiff[i]);

        for (j = 0; j < 8; j++)
            sum[j] = _mm512_fmadd_ps(input, _mm512_loadu_ps(pr + j * 16), sum[j]);
    }

    if (arSave)
        for (j = 0; j < 8; j++)
            _mm512_storeu_ps(arSave + j * 16, sum[j]);

    for (j = 0; j < 8; j++)
        sum[j] = hidden_ps512(pnn, sum[j]);

    OutputNodes512(pnn, sum, 128, arOutput);
}

#endif

extern void
NeuralNetEvaluateFrom(const neuralnet * restrict pnn, const float arFrom[], const unsigned int aiInput[],
                      const float arDiff[], const unsigned int cActive, float arSave[], float arOutput[])
{
    const unsigned int cHidden = pnn->cHidden;
    SSE_ALIGN(float ar[cHidden]);
    unsigned int i = 0;

#if defined(USE_AVX512)
    if (cHidden == 128) {
        EvaluateFrom128(pnn, arFrom, aiInput, arDiff, cActive, arSave, arOutput);
        return;
    }
#endif

    /* Calculate activity at hidden nodes */
    for (; i + 8 * VEC_SIZE <= cHidden; i += 8 * VEC_SIZE)
        HiddenNodes(pnn, aiInput, arDiff, cActive, arFrom, arSave, ar, i, 8);
    if (i + 4 * VEC_SIZE <= cHidden) {
        HiddenNodes(pnn, aiInput, arDiff, cActive, arFrom, arSave, ar, i, 4);
        i += 4 * VEC_SIZE;
    }
    if (i + 2 * VEC_SIZE <= cHidden) {
        HiddenNodes(pnn, aiInput, arDiff, cActive, arFrom, arSave, ar, i, 2);
        i += 2 * VEC_SIZE;
    }
    if (i + VEC_SIZE <= cHidden)
        HiddenNodes(pnn, aiInput, arDiff, cActive, arFrom, arSave, ar, i, 1);

    /* Calculate activity at output nodes */
    OutputNodes(pnn, ar, cHidden, arOutput);

#if defined(USE_AVX)
    _mm256_zeroupper();
#endif
}

/* For a net whose inputs are those of baseInputs(), make a table of what each
 * number of chequers on each point adds to the hidden nodes */

extern float *
NeuralNetPointSums(const neuralnet * pnn)
{
    const unsigned int cHidden = pnn->cHidden;
    float *const ar = sse_malloc(NN_POINTS * 16 * cHidden * sizeof(float));
    unsigned int iPoint, n, i, j;
    unsigned int iSecond = 25;

    g_assert(pnn->cInput == 200);

    memset(ar, 0, NN_POINTS * 16 * cHidden * sizeof(float));
#if defined(USE_AVX512)
    if (cHidden == 16)
        /* the points of the second side start at number 32 here */
        iSecond = 32;
#endif

    for (iPoint = 0; iPoint < 50; iPoint++)
        for (n = 1; n < 16; n++)
            for (i = 0; i < 4; i++) {
                const float *const prWeight = pnn->arHiddenWeight + (iPoint * 4 + i) * cHidden;
                float r;

                if (i == 3)
                    r = n > 3 ? (float) (n - 3) / 2.0f : 0.0f;
                else if (iPoint % 25 == 24)     /* the bar */
                    r = n > i ? 1.0f : 0.0f;
                else
                    r = (n < 3 ? n : 3) == i + 1 ? 1.0f : 0.0f;

                for (j = 0; j < cHidden; j++)
                    ar[((iPoint < 25 ? iPoint : iPoint - 25 + iSecond) * 16 + n) * cHidden + j] += r * prWeight[j];
            }

    return ar;
}

static inline void
PointHiddenNodes(const neuralnet * restrict pnn, const float arPointSums[], const float arFrom[],
                 const unsigned int aiOld[], const unsigned int aiNew[], const unsigned int c, float ar[],
                 const unsigned int iHidden, const unsigned int n)
{
    float_vector sum[4];
    unsigned int i, j;

    for (j = 0; j < n; j++)
        sum[j] = VEC_LOADU(arFrom + iHidden + j * VEC_SIZE);

    for (i = 0; i < c; i++) {
        const float *const prOld = arPointSums + aiOld[i] * pnn->cHidden + iHidden;
        const float *const prNew = arPointSums + aiNew[i] * pnn->cHidden + iHidden;

        for (j = 0; j < n; j++)
            sum[j] = VEC_ADD(sum[j], VEC_SUB(VEC_LOAD(prNew + j * VEC_SIZE), VEC_LOAD(prOld + j * VEC_SIZE)));
    }

    for (j = 0; j < n; j++)
        VEC_STORE(ar + iHidden + j * VEC_SIZE, hidden_ps(pnn, sum[j]));
}

/* Evaluate such a net from the sums for another position. The positions are
 * given by their keys, where the sides are swapped. */

extern void
NeuralNetEvaluatePoints(const neuralnet * restrict pnn, const float arPointSums[], const float arFrom[],
                        const unsigned int anKey0[7], const unsigned int anKey1[7], float arOutput[])
{
    const unsigned int cHidden = pnn->cHidden;
    SSE_ALIGN(float ar[cHidden]);
    unsigned int aiOld[50], aiNew[50];
    unsigned int c = 0;
    unsigned int i;
    uint64_t m = 0;

    /* bit 32 * side + 4 * k + i is for point 8 * i + k */
    for (i = 0; i < 6; i++) {
        unsigned int d = anKey0[i] ^ anKey1[i];

        d |= d >> 2;
        d |= d >> 1;
        m |= (uint64_t) (d & 0x11111111) << (i < 3 ? i : 32 + i - 3);
    }

    /* Most moves change up to 4 points. Always do that many, for the end of
     * the loops to be predictable. Bit 63 is for the point that is always
     * empty. */
    for (; c < 4 || m; c++, m &= m - 1) {
        const unsigned int b = LowestBit64(m | (uint64_t) 1 << 63);
        const unsigned int k = b & 28;
        const unsigned int iWord = (b >> 5) * 3 + (b & 3);
        const unsigned int iPoint = (b >> 5) * 25 + (b & 3) * 8 + k / 4;

        aiOld[c] = iPoint * 16 + ((anKey0[iWord] >> k) & 0xf);
        aiNew[c] = iPoint * 16 + ((anKey1[iWord] >> k) & 0xf);
    }

    if (anKey0[6] != anKey1[6]) {
        aiOld[c] = 24 * 16 + ((anKey0[6] >> 4) & 0xf);
        aiNew[c++] = 24 * 16 + ((anKey1[6] >> 4) & 0xf);
        aiOld[c] = 49 * 16 + (anKey0[6] & 0xf);
        aiNew[c++] = 49 * 16 + (anKey1[6] & 0xf);
    }

    for (i = 0; i + 4 * VEC_SIZE <= cHidden; i += 4 * VEC_SIZE)
        PointHiddenNodes(pnn, arPointSums, arFrom, aiOld, aiNew, c, ar, i, 4);
    if (i + 2 * VEC_SIZE <= cHidden) {
        PointHiddenNodes(pnn, arPointSums, arFrom, aiOld, aiNew, c, ar, i, 2);
        i += 2 * VEC_SIZE;
    }
    if (i + VEC_SIZE <= cHidden)
        PointHiddenNodes(pnn, arPointSums, arFrom, aiOld, aiNew, c, ar, i, 1);

    OutputNodes(pnn, ar, cHidden, arOutput);

#if defined(USE_AVX)
    _mm256_zeroupper();
#endif
}

#if defined(USE_AVX512)

/* Add nodes that do nothing to a net with 8 hidden ones, for it to have 16 */

extern void
NeuralNetPad512(neuralnet * pnn)
{
    const unsigned int cHidden = pnn->cHidden;
    float *const arHidden = sse_malloc(pnn->cInput * 16 * sizeof(float));
    float *const arOutput = sse_malloc(pnn->cOutput * 16 * sizeof(float));
    float *const arThreshold = sse_malloc(16 * sizeof(float));
    unsigned int i, j;

    g_assert(cHidden < 16);

    for (j = 0; j < 16; j++) {
        for (i = 0; i < pnn->cInput; i++)
            arHidden[i * 16 + j] = j < cHidden ? pnn->arHiddenWeight[i * cHidden + j] : 0.0f;
        for (i = 0; i < pnn->cOutput; i++)
            arOutput[i * 16 + j] = j < cHidden ? pnn->arOutputWeight[i * cHidden + j] : 0.0f;
        arThreshold[j] = j < cHidden ? pnn->arHiddenThreshold[j] : 0.0f;
    }

    sse_free(pnn->arHiddenWeight);
    sse_free(pnn->arOutputWeight);
    sse_free(pnn->arHiddenThreshold);
    pnn->arHiddenWeight = arHidden;
    pnn->arOutputWeight = arOutput;
    pnn->arHiddenThreshold = arThreshold;
    pnn->cHidden = 16;
}

/* Swap the rows and the columns of a 16x16 matrix */

static inline void
Transpose512(__m512 a[16])
{
    __m512 b[16];
    unsigned int i, j;

    for (i = 0; i < 16; i += 4) {
        const __m512 t0 = _mm512_unpacklo_ps(a[i], a[i + 1]), t1 = _mm512_unpackhi_ps(a[i], a[i + 1]);
        const __m512 t2 = _mm512_unpacklo_ps(a[i + 2], a[i + 3]), t3 = _mm512_unpackhi_ps(a[i + 2], a[i + 3]);

        b[i] = _mm512_shuffle_ps(t0, t2, 0x44);
        b[i + 1] = _mm512_shuffle_ps(t0, t2, 0xee);
        b[i + 2] = _mm512_shuffle_ps(t1, t3, 0x44);
        b[i + 3] = _mm512_shuffle_ps(t1, t3, 0xee);
    }

    for (j = 0; j < 4; j++) {
        const __m512 t0 = _mm512_shuffle_f32x4(b[j], b[j + 4], 0x88), t1 = _mm512_shuffle_f32x4(b[j], b[j + 4], 0xdd);
        const __m512 t2 = _mm512_shuffle_f32x4(b[j + 8], b[j + 12], 0x88);
        const __m512 t3 = _mm512_shuffle_f32x4(b[j + 8], b[j + 12], 0xdd);

        a[j] = _mm512_shuffle_f32x4(t0, t2, 0x88);
        a[j + 4] = _mm512_shuffle_f32x4(t1, t3, 0x88);
        a[j + 8] = _mm512_shuffle_f32x4(t0, t2, 0xdd);
        a[j + 12] = _mm512_shuffle_f32x4(t1, t3, 0xdd);
    }
}

/* The sums of the 16 hidden nodes of a pruning net for a position that has
 * auchNew[p] chequers on the points p where it is different from another
 * one, that has auchOld[p] there and the sums arFrom[]. These points are the
 * bits set in m. Points 32 to 56 are those of the second side. */

extern __m512
NeuralNetPointSums512(const float arPointSums[], const float arFrom[], const unsigned char auchOld[64],
                      const unsigned char auchNew[64], uint64_t m)
{
    __m512 sum = _mm512_load_ps(arFrom);
    unsigned int i;

    /* Most moves change up to 4 points: always do that many, for the end of
     * the loop to be predictable. Point 63 is always empty. */
    for (i = 0; i < 4 || m; i++, m &= m - 1) {
        const unsigned int p = (unsigned int) _tzcnt_u64(m | (uint64_t) 1 << 63);
        const float *const pr = arPointSums + p * 256;

        sum = _mm512_add_ps(sum, _mm512_sub_ps(_mm512_load_ps(pr + auchNew[p] * 16), _mm512_load_ps(pr + auchOld[p] * 16)));
    }

    return sum;
}

/* Evaluate such a net for c positions, up to 16 of them, from the sums of
 * their hidden nodes. Put each output for all of them in one vector. */

extern void
NeuralNetEvaluateSums512(const neuralnet * restrict pnn, __m512 aSum[16], const unsigned int c,
                         __m512 aOutput[NUM_NN_OUTPUTS])
{
    unsigned int i, j;

    for (i = 0; i < c; i++)
        aSum[i] = hidden_ps512(pnn, aSum[i]);
    for (; i < 16; i++)
        aSum[i] = _mm512_setzero_ps();

    Transpose512(aSum);

    for (j = 0; j < NUM_NN_OUTPUTS; j++) {
        const float *const pr = pnn->arOutputWeight + j * 16;
        /* 4 sums, since each addition has to wait for the previous one */
        __m512 s0 = _mm512_fmadd_ps(aSum[0], _mm512_set1_ps(pr[0]), _mm512_set1_ps(pnn->arOutputThreshold[j]));
        __m512 s1 = _mm512_mul_ps(aSum[1], _mm512_set1_ps(pr[1]));
        __m512 s2 = _mm512_mul_ps(aSum[2], _mm512_set1_ps(pr[2]));
        __m512 s3 = _mm512_mul_ps(aSum[3], _mm512_set1_ps(pr[3]));

        for (i = 4; i < 16; i += 4) {
            s0 = _mm512_fmadd_ps(aSum[i], _mm512_set1_ps(pr[i]), s0);
            s1 = _mm512_fmadd_ps(aSum[i + 1], _mm512_set1_ps(pr[i + 1]), s1);
            s2 = _mm512_fmadd_ps(aSum[i + 2], _mm512_set1_ps(pr[i + 2]), s2);
            s3 = _mm512_fmadd_ps(aSum[i + 3], _mm512_set1_ps(pr[i + 3]), s3);
        }
        s0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
        aOutput[j] = sigmoid_ps512(_mm512_mul_ps(s0, _mm512_set1_ps(-pnn->rBetaOutput)));
    }
}

#endif

/* List the inputs from number iFirst, a multiple of 8, that are different
 * between arInput[] and arBase[] */

extern unsigned int
NeuralNetDiffInputs(const float arInput[], const float arBase[], const unsigned int cInput,
                    const unsigned int iFirst, unsigned int aiInput[], float arDiff[])
{
    const unsigned int c = ActiveInputs(arInput, arBase, cInput, aiInput, arDiff);
    unsigned int i;

    for (i = 0; i < c; i++)
        aiInput[i] += iFirst;

    return c;
}

#define MAX_NN_INPUTS 256

extern int
NeuralNetEvaluateSSE(const neuralnet * restrict pnn, /*lint -e{818} */ float arInput[],
                     float arOutput[], NNState * pnState)
{
    unsigned int aiInput[MAX_NN_INPUTS + 16];
    float arDiff[MAX_NN_INPUTS + 16];
    const float *arFrom = pnn->arHiddenThreshold;
    const float *arBase = NULL;
    float *arSave = NULL;
    unsigned int cActive;

#if DEBUG_SSE
    g_assert(sse_aligned(arOutput));
    g_assert(sse_aligned(arInput));
#endif

    g_assert(pnn->cInput <= MAX_NN_INPUTS && pnn->cOutput == NUM_NN_OUTPUTS);

    /* The moves that are compared to one another have many inputs in common.
     * Save the sums for the first one, and add to them only the differences
     * for the next ones. */
    if (pnState && pnState->state == NNSTATE_INCREMENTAL) {
        arSave = pnState->savedBase;
        memcpy(pnState->savedIBase, arInput, pnn->cInput * sizeof(float));
        pnState->state = NNSTATE_DONE;
    } else if (pnState && pnState->state == NNSTATE_DONE) {
        arFrom = pnState->savedBase;
        arBase = pnState->savedIBase;
    }

    cActive = ActiveInputs(arInput, arBase, pnn->cInput, aiInput, arDiff);

    NeuralNetEvaluateFrom(pnn, arFrom, aiInput, arDiff, cActive, arSave, arOutput);

    return 0;
}

static inline unsigned int
LowestBit(unsigned int m)
{
#if defined(HAVE___BUILTIN_CLZ)
    return (unsigned int) __builtin_ctz(m);
#else
    unsigned int i = 0;

    for (; !(m & 1); m >>= 1)
        i++;

    return i;
#endif
}

/* Calculate the activity of n * VEC_SIZE hidden nodes, starting with number
 * iHidden, for the inputs that baseInputs() would make out of anBoard.
 *
 * For each point there are 4 of these. One of the first three, or a few of
 * them on the bar, is 1 if there are chequers. The last one is for those
 * above the third. Most points are empty and most inputs are 0. */

static inline void
BoardHiddenNodes(const neuralnet * restrict pnn, const unsigned int anBoard[2][25], const unsigned int aOccupied[2],
                 float ar[], const unsigned int iHidden, const unsigned int n)
{
    static const float arExtra[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f, 5.5f, 6.0f
    };
    const unsigned int cHidden = pnn->cHidden;
    float_vector sum[4];
    unsigned int side, i, j;

    for (j = 0; j < n; j++)
        sum[j] = VEC_LOAD(pnn->arHiddenThreshold + iHidden + j * VEC_SIZE);

    for (side = 0; side < 2; side++) {
        const float *const prSide = pnn->arHiddenWeight + iHidden + side * 100 * cHidden;
        const unsigned int cBar = anBoard[side][24];
        unsigned int m;

        for (m = aOccupied[side] & 0xffffff; m; m &= m - 1) {
            const unsigned int iPoint = LowestBit(m);
            const unsigned int nc = anBoard[side][iPoint];
            const float *const pr = prSide + iPoint * 4 * cHidden;
            const float *const prCount = pr + ((nc < 3 ? nc : 3) - 1) * cHidden;
            const float_vector extra = VEC_SET1(arExtra[nc]);

            for (j = 0; j < n; j++) {
                sum[j] = VEC_ADD(sum[j], VEC_LOAD(prCount + j * VEC_SIZE));
                sum[j] = VEC_MULTADD(VEC_LOAD(pr + 3 * cHidden + j * VEC_SIZE), extra, sum[j]);
            }
        }

        for (i = 0; i < 4 && i < cBar; i++) {
            const float *const pr = prSide + (24 * 4 + i) * cHidden;
            const float_vector input = VEC_SET1(i < 3 ? 1.0f : arExtra[cBar]);

            for (j = 0; j < n; j++)
                sum[j] = VEC_MULTADD(VEC_LOAD(pr + j * VEC_SIZE), input, sum[j]);
        }
    }

    for (j = 0; j < n; j++)
        VEC_STORE(ar + iHidden + j * VEC_SIZE, hidden_ps(pnn, sum[j]));
}

/* The same as baseInputs() and NeuralNetEvaluateSSE() for the pruning nets,
 * that have no other inputs, without going through these.
 * Bit i of aOccupied[side] is whether there are chequers on anBoard[side][i]. */

extern int
NeuralNetEvaluateBoardSSE(const neuralnet * restrict pnn, const unsigned int anBoard[2][25],
                          const unsigned int aOccupied[2], float arOutput[])
{
    const unsigned int cHidden = pnn->cHidden;
    SSE_ALIGN(float ar[cHidden]);
    unsigned int i = 0;

    g_assert(pnn->cInput == 200 && pnn->cOutput == NUM_NN_OUTPUTS);

    for (; i + 4 * VEC_SIZE <= cHidden; i += 4 * VEC_SIZE)
        BoardHiddenNodes(pnn, anBoard, aOccupied, ar, i, 4);
    if (i + 2 * VEC_SIZE <= cHidden) {
        BoardHiddenNodes(pnn, anBoard, aOccupied, ar, i, 2);
        i += 2 * VEC_SIZE;
    }
    if (i + VEC_SIZE <= cHidden)
        BoardHiddenNodes(pnn, anBoard, aOccupied, ar, i, 1);

    OutputNodes(pnn, ar, cHidden, arOutput);

#if defined(USE_AVX)
    _mm256_zeroupper();
#endif
    return 0;
}

#endif
