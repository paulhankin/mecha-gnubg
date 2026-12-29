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

/* The inputs of the contact and crashed nets with AVX-512, see eval512.h.
 * This is a part of eval.c: it needs the tables that are there. */

#ifndef INPUTS512_H
#define INPUTS512_H

/* the same numbers as in anEscapes[] and anEscapes1[] */
static unsigned char auchEscapes[0x1000];
static unsigned char auchEscapes1[0x1000];

/* For each nOppBack, and starting from -1: weights of the points for I_BREAK_CONTACT and I_FREEPIP,
 * and the points where only the spare chequers count for I_TIMING */
static struct {
    signed char achBreak[32], achFree[32];
} aPipWeights[25] __attribute__ ((aligned(64)));
static unsigned int amSpare[25];

/* 1 / what the integers of HalfInputs512() and MenOff512() are divided by, in the contact and crashed nets */
static float aarScale[2][64] __attribute__ ((aligned(64)));

static void
ComputeTables512(void)
{
    static const float arDivisor[MORE_INPUTS] = {
        [I_OFF1] = 3.0f, [I_OFF2] = 3.0f, [I_OFF3] = 3.0f, [I_BREAK_CONTACT] = 167.0f,
        [I_BACK_CHEQUER] = 24.0f, [I_BACK_ANCHOR] = 24.0f, [I_FORWARD_ANCHOR] = 6.0f, [I_PIPLOSS] = 432.0f,
        [I_P1] = 36.0f, [I_P2] = 36.0f, [I_BACKESCAPES] = 36.0f, [I_ACONTAIN] = 36.0f, [I_ACONTAIN2] = 1296.0f,
        [I_CONTAIN] = 36.0f, [I_CONTAIN2] = 1296.0f, [I_MOBILITY] = 3600.0f, [I_MOMENT2] = 400.0f,
        [I_ENTER] = 294.0f, [I_ENTER2] = 36.0f, [I_TIMING] = 100.0f, [I_BACKBONE] = 1.0f, [I_BACKG] = 4.0f,
        [I_BACKG1] = 8.0f, [I_FREEPIP] = 100.0f, [I_BACKRESCAPES] = 36.0f
    };
    int i, nOppBack;

    for (i = 0; i < 2 * MORE_INPUTS; i++) {
        const int k = i % MORE_INPUTS;

        aarScale[0][i] = 1.0f / arDivisor[k];
        aarScale[1][i] = (k == I_OFF1 || k == I_OFF2 || k == I_OFF3) ? 1.0f / 5.0f : aarScale[0][i];
    }

    for (i = 0; i < 0x1000; i++) {
        auchEscapes[i] = (unsigned char) anEscapes[i];
        auchEscapes1[i] = (unsigned char) anEscapes1[i];
    }

    for (nOppBack = -1; nOppBack < 24; nOppBack++) {
        for (i = 0; i < 25; i++) {
            aPipWeights[nOppBack + 1].achBreak[i] = (signed char) (i > nOppBack ? i + 1 - nOppBack : 0);
            aPipWeights[nOppBack + 1].achFree[i] = (signed char) (i < nOppBack ? i + 1 : 0);
        }
        amSpare[nOppBack + 1] = ~((2u << MAX(nOppBack, 11)) - 1) & 0xffffff;
    }
}

/* The points of a side, seen from the other one */

static inline unsigned int
ReversePoints(unsigned int m)
{
    m = __builtin_bswap32(m);
    m = ((m >> 4) & 0x0f0f0f0f) | ((m & 0x0f0f0f0f) << 4);
    m = ((m >> 2) & 0x33333333) | ((m & 0x33333333) << 2);
    m = ((m >> 1) & 0x55555555) | ((m & 0x55555555) << 1);

    return m >> 8;
}

/* HittingShots() with one element of a vector for each roll: 15 that are not
 * doubles in one, 6 doubles in another. The numbers that are made into
 * I_PIPLOSS, I_P1 and I_P2 are put in an[]. fBar is whether there is a
 * chequer on the bar; there may not be more. */

static inline void
HittingShots512(const unsigned int blotsOpp, const unsigned int madeOpp, const unsigned int made,
                const unsigned int hitters, const unsigned int blots, const int fBar, int an[3])
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i dice = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    /* 21, 31, 32, 41... */
    const __m512i d0 = _mm512_setr_epi32(1, 1, 2, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 4, 5, 0);
    const __m512i d1 = _mm512_setr_epi32(2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 6, 0);
    const __m512i d = _mm512_setr_epi32(1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __mmask16 mRolls = 0x7fff, mDoubles = 0x3f;
    const __m512i vHitters = _mm512_set1_epi32((int) hitters);
    const __m512i vBlots = _mm512_set1_epi32((int) blots);
    /* what is hit on the way, seen from the chequer that hits */
    const __m512i vBlotsOpp = _mm512_set1_epi32((int) blotsOpp);
    const __m512i vBlocked = _mm512_set1_epi32((int) ReversePoints(madeOpp & 0xffffff));
    /* those that may have a combination shot */
    const __m512i vCombination = fBar ? _mm512_set1_epi32(1 << 24) : vHitters;
    /* direct shots */
    const __m512i hit = _mm512_maskz_and_epi32(0x7e, vHitters, _mm512_sllv_epi32(vBlots, dice));
    __m512i c, p, c2, p2, k, h, way, blocked, step;
    __mmask16 m;
    int j, np, n1, n2;

#define HIGHEST(v) _mm512_sub_epi32(_mm512_set1_epi32(31), _mm512_lzcnt_epi32(v))
#define PICK(i, v) _mm512_permutexvar_epi32(i, v)
#define PASSES(k, way) \
    _mm512_test_epi32_mask(_mm512_srlv_epi32(vBlotsOpp, fBar ? one : _mm512_sub_epi32(_mm512_set1_epi32(23), k)), way)

    if (!fBar) {
        const __mmask16 mAny = _mm512_test_epi32_mask(hit, hit);
        const __m512i kd = HIGHEST(hit);
        const __m512i pips = _mm512_maskz_add_epi32(mAny, _mm512_sub_epi32(kd, dice), one);
        const __m512i two = _mm512_maskz_mov_epi32(_mm512_test_epi32_mask(hit, _mm512_sub_epi32(hit, one)), one);
        const __m512i chequers = _mm512_mask_add_epi32(two, mAny, two, one);
        /* whether there are two on the point */
        const __m512i pair = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int) made), kd), one);
        const __m512i k0 = PICK(d0, kd), k1 = PICK(d1, kd);
        /* the same chequer can't hit two blots with direct shots */
        const __mmask16 m1 = _mm512_cmpge_epi32_mask(k1, zero)
            & (_mm512_cmpneq_epi32_mask(k0, k1) | _mm512_test_epi32_mask(PICK(d1, pair), one));

        c = _mm512_maskz_mov_epi32(_mm512_cmpge_epi32_mask(k0, zero), one);
        c = _mm512_mask_add_epi32(c, m1, c, one);
        p = _mm512_max_epi32(PICK(d0, pips), PICK(d1, pips));
        /* two of them if there are several direct shots */
        c2 = PICK(d, chequers);
        p2 = PICK(d, pips);
    } else {
        /* another chequer can hit with one die if the one on the bar enters
         * with the other */
        const __m512i vMadeOpp = _mm512_set1_epi32((int) madeOpp);
        const __m512i kd = HIGHEST(_mm512_and_si512(hit, _mm512_set1_epi32(0xfffffe)));
        const __m512i pips = _mm512_add_epi32(_mm512_sub_epi32(kd, dice), one);
        const __mmask16 mBar = _mm512_test_epi32_mask(hit, _mm512_set1_epi32(1 << 24));
        const __m512i pipsBar = _mm512_maskz_sub_epi32(mBar, _mm512_set1_epi32(25), dice);
        /* whether it enters with each number, then whether there is another chequer that hits */
        const __m512i enters = _mm512_andnot_si512(_mm512_srlv_epi32(vMadeOpp, _mm512_sub_epi32(dice, one)), one);
        const __mmask16 mOther0 = _mm512_cmpge_epi32_mask(PICK(d0, kd), zero) & _mm512_test_epi32_mask(PICK(d1, enters), one);
        const __mmask16 mOther1 = _mm512_cmpge_epi32_mask(PICK(d1, kd), zero) & _mm512_test_epi32_mask(PICK(d0, enters), one)
            & (__mmask16) ~mOther0;
        const __mmask16 mOther2 = _mm512_cmpge_epi32_mask(PICK(d, kd), zero)
            & _mm512_testn_epi32_mask(_mm512_srlv_epi32(vMadeOpp, _mm512_sub_epi32(_mm512_add_epi32(d, d), one)), one);
        const __m512i cBar = _mm512_maskz_mov_epi32(mBar, one);

        c = _mm512_add_epi32(PICK(d0, cBar), PICK(d1, cBar));
        c = _mm512_mask_add_epi32(c, mOther0 | mOther1, c, one);
        p = _mm512_max_epi32(PICK(d0, pipsBar), PICK(d1, pipsBar));
        p = _mm512_max_epi32(p, _mm512_maskz_permutexvar_epi32(mOther0, d0, pips));
        p = _mm512_max_epi32(p, _mm512_maskz_permutexvar_epi32(mOther1, d1, pips));
        c2 = PICK(d, cBar);
        c2 = _mm512_mask_add_epi32(c2, mOther2, c2, one);
        p2 = _mm512_max_epi32(PICK(d, pipsBar), _mm512_maskz_permutexvar_epi32(mOther2, d, pips));
    }

    /* Combination shots, unless they are blocked */

    step = _mm512_add_epi32(d0, d1);
    blocked = _mm512_and_si512(_mm512_srlv_epi32(vBlocked, d0), _mm512_srlv_epi32(vBlocked, d1));
    way = _mm512_or_si512(_mm512_sllv_epi32(one, d0), _mm512_sllv_epi32(one, d1));
    h = _mm512_and_si512(vCombination, _mm512_sllv_epi32(_mm512_andnot_si512(blocked, vBlots), step));
    m = _mm512_test_epi32_mask(h, h);
    k = HIGHEST(h);
    c = _mm512_mask_max_epi32(c, m, c, one);
    p = _mm512_max_epi32(p, _mm512_maskz_add_epi32(m, _mm512_sub_epi32(k, step), one));
    /* another blot that is hit on the way counts too */
    c = _mm512_mask_add_epi32(c, m & PASSES(k, way), c, one);

    blocked = way = zero;
    step = d;
    for (j = 0; j < 3; j++) {
        blocked = _mm512_or_si512(blocked, _mm512_srlv_epi32(vBlocked, step));
        way = _mm512_or_si512(way, _mm512_sllv_epi32(one, step));
        step = _mm512_add_epi32(step, d);
        h = _mm512_and_si512(vCombination, _mm512_sllv_epi32(_mm512_andnot_si512(blocked, vBlots), step));
        m = _mm512_mask_test_epi32_mask(mDoubles, h, h);
        k = HIGHEST(h);
        c2 = _mm512_mask_max_epi32(c2, m, c2, one);
        p2 = _mm512_max_epi32(p2, _mm512_maskz_add_epi32(m, _mm512_sub_epi32(k, step), one));
        c2 = _mm512_mask_add_epi32(c2, m & PASSES(k, way), c2, one);
    }

#undef HIGHEST
#undef PICK
#undef PASSES

    np = _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_maskz_slli_epi32(mRolls, p, 1), _mm512_maskz_mov_epi32(mDoubles, p2)));
    n1 = 2 * _mm_popcnt_u32(_mm512_mask_cmpgt_epi32_mask(mRolls, c, zero))
        + _mm_popcnt_u32(_mm512_mask_cmpgt_epi32_mask(mDoubles, c2, zero));
    n2 = 2 * _mm_popcnt_u32(_mm512_mask_cmpgt_epi32_mask(mRolls, c, one))
        + _mm_popcnt_u32(_mm512_mask_cmpgt_epi32_mask(mDoubles, c2, one));

    an[0] = np;
    an[1] = n1;
    an[2] = n2;
}

/* The inputs of CalculateHalfInputs() as integers, to be divided by what is
 * in MoreInputs512(). Return I_BACKBONE, that is not made like this. */

static inline float
HalfInputs512(const position512 * pp, const unsigned int side, int an[MORE_INPUTS])
{
    const unsigned char *const ab = pp->ab + 32 * side;
    const __m256i b = _mm256_load_si256((const __m256i *) (const void *) ab);
    const unsigned int occupied = pp->apm[side].occupied, made = pp->apm[side].made;
    const unsigned int madeOpp = pp->apm[!side].made;
    const int nOppBack = 23 - pp->anBack[!side];
    const __m256i point = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                                           22, 23, 24, 0, 0, 0, 0, 0, 0, 0);
    int no, t, nTotal, nAverage;
    int i, n;
    unsigned int m;

    {
        /* add the chequers multiplied by several weights */
        const __m256i one = _mm256_set1_epi8(1);
        /* one is spare if there is only one, and all but two otherwise */
        const __m256i spare = _mm256_mask_mov_epi8(_mm256_subs_epu8(b, _mm256_set1_epi8(2)), _mm256_cmpeq_epi8_mask(b, one), one);
        const __m256i timing = _mm256_maskz_mov_epi8(0x01ffffc0, _mm256_mask_mov_epi8(b, amSpare[nOppBack + 1], spare));
        const __m512i zero = _mm512_setzero_si512();
        const __m512i b2 = _mm512_broadcast_i64x4(b);
        const __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(one), point, 1);
        const __m512i s0 = _mm512_dpbusd_epi32(zero, b2, _mm512_load_si512(&aPipWeights[nOppBack + 1]));
        const __m512i s1 = _mm512_dpbusd_epi32(zero, b2, w);
        const __m512i s2 = _mm512_dpbusd_epi32(zero, _mm512_broadcast_i64x4(timing), w);
        /* 3 vectors with 2 sums of 8 elements each */
        const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(s0, s1), _mm512_unpackhi_epi32(s0, s1));
        const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(s2, zero), _mm512_unpackhi_epi32(s2, zero));
        const __m512i u = _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
        const __m512i r = _mm512_add_epi32(u, _mm512_shuffle_i64x2(u, u, 0xb1));
        const __m128i r0 = _mm512_castsi512_si128(r), r1 = _mm512_extracti32x4_epi32(r, 2);

        an[I_BREAK_CONTACT] = _mm_cvtsi128_si32(r0);
        an[I_FREEPIP] = _mm_cvtsi128_si32(r1);
        nTotal = _mm_extract_epi32(r0, 1);
        nAverage = (_mm_extract_epi32(r1, 1) + nTotal - 1) / nTotal;
        no = _mm_extract_epi32(r0, 2);
        t = _mm_extract_epi32(r1, 2);
    }

    /* I_TIMING: use the spare chequers to fill our home board */

    for (i = 5; i >= 0; i--) {
        int k = (int) ab[i] - 2;

        k = (k >= 0) | (no + k >= 0) ? k : 0;
        t += i * k;
        no += k;
    }
    an[I_TIMING] = t;

    an[I_BACK_CHEQUER] = pp->anBack[side];
    an[I_BACK_ANCHOR] = 31 - (int) _lzcnt_u32(made & 0xffffff);

    {
        const unsigned int home = made & 0xfc0000, outfield = made & 0x03f000;

        n = outfield ? 24 - (31 - (int) _lzcnt_u32(outfield)) : 12;
        an[I_FORWARD_ANCHOR] = home ? 24 - (int) _tzcnt_u32(home) : n;
    }

    /* Hitting shots */

    {
        const unsigned int blotsOpp = pp->apm[!side].occupied & ~madeOpp;
        /* on the points we'd consider hitting on, then seen from our side */
        const unsigned int hit = blotsOpp & (_mm_popcnt_u32(made & 0x3f) > 2 ? 0xffffff : 0x3fffff);
        const unsigned int blots = ReversePoints(hit);
        /* don't break inner points to hit */
        const unsigned int hitters = occupied & ~(pp->amTwo[side] & 0x3f);

        if (!blots || !hitters)
            an[I_PIPLOSS] = an[I_P1] = an[I_P2] = 0;
        else if (ab[24] == 0)
            HittingShots512(blotsOpp, madeOpp, made, hitters, blots, FALSE, an + I_PIPLOSS);
        else if (ab[24] == 1)
            HittingShots512(blotsOpp, madeOpp, made, hitters, blots, TRUE, an + I_PIPLOSS);
        else {
            /* count only direct shots from the bar: bit d - 1 is for those with a d */
            unsigned int mBar = hit & 0x3f;
            int np = 0;

            n = (int) _mm_popcnt_u32(mBar);
            an[I_P1] = 36 - (6 - n) * (6 - n);
            an[I_P2] = n * (n - 1);
            /* the lowest number that hits is the one that counts */
            for (i = 0; mBar; mBar &= mBar - 1, i++)
                np += (24 - (int) _tzcnt_u32(mBar)) * (1 + 2 * (5 - i));
            an[I_PIPLOSS] = np;
        }
    }

    /* Escapes */

    {
        const unsigned int iBack = EscapesIndex(made, 23 - nOppBack);
        int anMin[26];
        int e = 36;

        an[I_BACKESCAPES] = auchEscapes[iBack];
        an[I_BACKRESCAPES] = auchEscapes1[iBack];

        /* anMin[k] is the least for our points 24 - k and more */
        for (i = 9; i >= 1; i--) {
            const int ei = auchEscapes[(made >> i) & 0xfff];

            e = MIN(e, ei);
            anMin[i] = e;
        }
        anMin[0] = MIN(e, auchEscapes[made & 0xfff]);
        n = 36 - (nOppBack >= 9 ? 36 : anMin[nOppBack + 1]);
        an[I_ACONTAIN] = n;
        an[I_ACONTAIN2] = n * n;
        an[I_CONTAIN] = 36 - e;
        an[I_CONTAIN2] = (36 - e) * (36 - e);
    }

    for (n = 0, m = occupied & ~0x3fu; m; m &= m - 1) {
        i = (int) _tzcnt_u32(m);
        n += (i - 5) * (int) ab[i] * auchEscapes[EscapesIndex(madeOpp, i)];
    }
    an[I_MOBILITY] = n;

    {
        /* I_MOMENT2 */
        const __m256i d = _mm256_subs_epu8(point, _mm256_set1_epi8((char) nAverage));
        const __m512i d16 = _mm512_cvtepu8_epi16(d);
        const __m512i k = _mm512_dpwssd_epi32(_mm512_setzero_si512(), _mm512_cvtepu8_epi16(b), _mm512_mullo_epi16(d16, d16));
        const __m256i c = _mm256_sad_epu8(_mm256_maskz_mov_epi8(_mm256_test_epi8_mask(d, d), b), _mm256_setzero_si256());
        const __m128i c2 = _mm_add_epi64(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1));
        const int nAbove = _mm_cvtsi128_si32(c2) + _mm_extract_epi32(c2, 2);
        const int div = nAbove ? nAbove : 1;

        an[I_MOMENT2] = (_mm512_reduce_add_epi32(k) + div - 1) / div;
    }

    an[I_ENTER] = ab[24] ? anEnterLoss[ab[24] > 1][madeOpp & 0x3f] : 0;
    n = 6 - _mm_popcnt_u32(madeOpp & 0x3f);
    an[I_ENTER2] = 36 - n * n;

    {
        uint64_t back;
        const int c = _mm_popcnt_u32(made & 0xfc0000);

        /* the chequers on the points 18 to 24 */
        memcpy(&back, ab + 18, sizeof(back));
        n = (int) ((back * 0x0101010101010101u) >> 56);
        an[I_BACKG] = c > 1 ? n - 3 : 0;
        an[I_BACKG1] = c == 1 ? n : 0;
    }

    an[I_BACKBONE] = 0;
    m = made & 0xfffffe;
    if (likely(m & (m - 1))) {
        /* the points that we have made, bit 30 is the one before the rearmost */
        const unsigned int a = (m << _lzcnt_u32(m)) & 0x7fffffff;
        /* 11 for the first 6, then 6, 5, 4, 3 and 2 */
        const int w = 11 * _mm_popcnt_u32(a & 0x7e000000) + 4 * _mm_popcnt_u32(a & 0x01c00000)
            + 2 * _mm_popcnt_u32(a & 0x01300000) + _mm_popcnt_u32(a & 0x00a00000);

        return 1.0f - (float) w / ((float) _mm_popcnt_u32(a) * 11.0f);
    }

    return 0.0f;
}

static inline void
MenOff512(const int nOff, const positionclass pc, int an[3])
{
    if (pc == CLASS_CONTACT) {
        an[0] = MIN(nOff, 3);
        an[1] = nOff > 5 ? 3 : MAX(nOff - 3, 0);
        an[2] = MAX(nOff - 6, 0);
    } else {
        an[0] = MIN(nOff, 5);
        an[1] = nOff > 10 ? 5 : MAX(nOff - 5, 0);
        an[2] = MAX(nOff - 10, 0);
    }
}

/* ContactMoreInputs() and CrashedMoreInputs() */

static void
MoreInputs512(const position512 * pp, const positionclass pc, float b[2 * MORE_INPUTS])
{
    int an[64] __attribute__ ((aligned(64)));
    const float *const arScale = aarScale[pc != CLASS_CONTACT];
    /* the sides are switched for the contact net, see ContactMoreInputs() */
    const unsigned int iOff = pc != CLASS_CONTACT;
    float r0, r1;
    int i;

    MenOff512(15 - pp->anTotal[iOff], pc, an + I_OFF1);
    r0 = HalfInputs512(pp, 1, an);
    MenOff512(15 - pp->anTotal[!iOff], pc, an + MORE_INPUTS + I_OFF1);
    r1 = HalfInputs512(pp, 0, an + MORE_INPUTS);

    for (i = 0; i < 2 * MORE_INPUTS; i += 16) {
        const __mmask16 m = (__mmask16) (2 * MORE_INPUTS - i >= 16 ? 0xffff : (1 << (2 * MORE_INPUTS - i)) - 1);
        __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(an + i)), _mm512_load_ps(arScale + i));

        v = _mm512_mask_mov_ps(v, (__mmask16) ((1ull << I_BACKBONE) >> i), _mm512_set1_ps(r0));
        v = _mm512_mask_mov_ps(v, (__mmask16) ((1ull << (MORE_INPUTS + I_BACKBONE)) >> i), _mm512_set1_ps(r1));
        _mm512_mask_storeu_ps(b + i, m, v);
    }
}

#endif
