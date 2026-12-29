/*
 * Copyright (C) 2026 the AUTHORS
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 3 of the License, or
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

/* AVX-512 versions of the busiest parts of eval.c, that includes this file.
 * They calculate the same things as the functions they are named after. */

#ifndef EVAL512_H
#define EVAL512_H

#include <immintrin.h>
#include <stdint.h>

/* A position with one byte per point: anBoard[0] is in ab[0..24] and
 * anBoard[1] in ab[32..56] */

typedef struct {
    unsigned char ab[64] __attribute__ ((aligned(64)));
    pointmasks apm[2];
    unsigned int amTwo[2];      /* the points with exactly two chequers */
    int anBack[2];              /* the rearmost chequers, or -1 */
    int anTotal[2];             /* the numbers of chequers */
} position512;

static inline void
SetPosition512(position512 * pp, const __m512i b)
{
    const uint64_t occupied = _mm512_test_epi8_mask(b, b);
    const uint64_t made = _mm512_cmpgt_epu8_mask(b, _mm512_set1_epi8(1));
    const uint64_t two = _mm512_cmpeq_epu8_mask(b, _mm512_set1_epi8(2));
    const __m512i sad = _mm512_sad_epu8(b, _mm512_setzero_si512());
    const __m256i lo = _mm512_castsi512_si256(sad), hi = _mm512_extracti64x4_epi64(sad, 1);
    const __m256i sum = _mm256_add_epi64(_mm256_unpacklo_epi64(lo, hi), _mm256_unpackhi_epi64(lo, hi));
    const __m128i total = _mm_add_epi64(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));

    _mm512_store_si512(pp->ab, b);
    pp->apm[0].occupied = (unsigned int) occupied;
    pp->apm[1].occupied = (unsigned int) (occupied >> 32);
    pp->apm[0].made = (unsigned int) made;
    pp->apm[1].made = (unsigned int) (made >> 32);
    pp->amTwo[0] = (unsigned int) two;
    pp->amTwo[1] = (unsigned int) (two >> 32);
    pp->anBack[0] = 31 - (int) _lzcnt_u32((unsigned int) occupied);
    pp->anBack[1] = 31 - (int) _lzcnt_u32((unsigned int) (occupied >> 32));
    pp->anTotal[0] = _mm_cvtsi128_si32(total);
    pp->anTotal[1] = _mm_extract_epi32(total, 2);
}

/* like PositionFromKeySwapped() */

static inline void
KeyToPosition512(position512 * pp, const positionkey * pkey)
{
    /* 24 points in 3 words for each side, then the bar. That of anBoard[0]
     * is in the bits 4 to 7. */
    const __m256i key = _mm256_maskz_loadu_epi32(0x7f, pkey->data);
    const __m256i w = _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(key, _mm256_setr_epi32(0, 1, 2, 6, 3, 4, 5, 6)),
                                        _mm256_setr_epi32(0, 0, 0, 4, 0, 0, 0, 0));
    const __m512i v = _mm512_cvtepu8_epi16(w);

    SetPosition512(pp, _mm512_and_si512(_mm512_or_si512(v, _mm512_slli_epi16(v, 4)),
                                        _mm512_maskz_set1_epi8(0x01ffffff01ffffff, 0x0f)));
}

static inline void
BoardToPosition512(position512 * pp, const TanBoard anBoard)
{
    const __m128i a0 = _mm512_cvtepi32_epi8(_mm512_loadu_si512(anBoard[0]));
    const __m128i a1 = _mm512_maskz_cvtepi32_epi8(0x1ff, _mm512_maskz_loadu_epi32(0x1ff, anBoard[0] + 16));
    const __m128i b0 = _mm512_cvtepi32_epi8(_mm512_loadu_si512(anBoard[1]));
    const __m128i b1 = _mm512_maskz_cvtepi32_epi8(0x1ff, _mm512_maskz_loadu_epi32(0x1ff, anBoard[1] + 16));

    SetPosition512(pp, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set_m128i(a1, a0)), _mm256_set_m128i(b1, b0), 1));
}

static inline void
Position512ToBoard(const position512 * pp, TanBoard anBoard)
{
    unsigned int i;

    for (i = 0; i < 2; i++) {
        const __m256i b = _mm256_load_si256((const __m256i *) (const void *) (pp->ab + 32 * i));

        _mm512_storeu_si512(anBoard[i], _mm512_cvtepu8_epi32(_mm256_castsi256_si128(b)));
        _mm512_mask_storeu_epi32(anBoard[i] + 16, 0x1ff, _mm512_cvtepu8_epi32(_mm256_extracti128_si256(b, 1)));
    }
}

static inline int
IsCrashed512(const position512 * pp, const unsigned int side)
{
    const int n = pp->anTotal[side];
    const int n0 = pp->ab[side * 32], n1 = pp->ab[side * 32 + 1];

    /* n0 > 1 and n1 > 1 only matter for few chequers: check that first */
    if (likely(n > 6 + MAX(n0, 1) + n1))
        return FALSE;
    if (n <= 6)
        return TRUE;
    if (n0 > 1)
        return n <= 6 + n0 || (1 + n - (n0 + n1) <= 6 && n1 > 1);
    return n1 > 0 && n <= 6 + n1 - 1;
}

/* Like ClassifyPosition() in normal backgammon, if there is contact. Otherwise return CLASS_OVER. */

static inline positionclass
ClassifyContact512(const position512 * pp)
{
    if (unlikely(pp->anBack[0] + pp->anBack[1] <= 22 || pp->anBack[0] < 0 || pp->anBack[1] < 0))
        return CLASS_OVER;

    return unlikely(IsCrashed512(pp, 0) || IsCrashed512(pp, 1)) ? CLASS_CRASHED : CLASS_CONTACT;
}

/* SanityCheck() when there is contact, that is when anBack[0] + anBack[1] >= 24 */

static inline void
SanityCheckContact512(const position512 * pp, float arOutput[NUM_OUTPUTS])
{
    const __mmask8 m = (__mmask8) (0x01 | (pp->anTotal[0] < 15 ? 0 : 0x06) | (pp->anTotal[1] < 15 ? 0 : 0x18));
    const __m256 v = _mm256_maskz_loadu_ps(m, arOutput);
    const __m256 win = _mm256_broadcastss_ps(_mm256_castps256_ps128(v));
    /* 0: win, no limit; 1: win; 3: lose; then the backgammons by the gammons */
    const __m256 limit = _mm256_mask_sub_ps(win, 0x18, _mm256_set1_ps(1.0f), win);
    const __m256 g = _mm256_min_ps(v, limit);
    const __m256 bg = _mm256_mask_min_ps(g, 0x14, g, _mm256_permutevar8x32_ps(g, _mm256_setr_epi32(0, 1, 1, 3, 3, 5, 6, 7)));

    _mm256_mask_storeu_ps(arOutput, 0x1f,
                          _mm256_maskz_mov_ps((__mmask8) (0x01 | _mm256_cmp_ps_mask(bg, _mm256_set1_ps(1 / 10000.0f), _CMP_GE_OQ)), bg));
}

extern positionclass ClassifyRace512(const position512 * pp);
extern void SanityCheckRace512(const position512 * pp, float arOutput[NUM_OUTPUTS]);

/* ClassifyPosition() in normal backgammon */

static inline positionclass
ClassifyPosition512(const position512 * pp)
{
    const positionclass pc = ClassifyContact512(pp);

    return pc == CLASS_OVER ? ClassifyRace512(pp) : pc;
}

static inline void
SanityCheck512(const position512 * pp, float arOutput[NUM_OUTPUTS])
{
    if (likely(pp->anBack[0] + pp->anBack[1] >= 24))
        SanityCheckContact512(pp, arOutput);
    else
        SanityCheckRace512(pp, arOutput);
}

#endif
