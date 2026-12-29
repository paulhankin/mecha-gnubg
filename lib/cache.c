/*
 * Copyright (C) 1997-2000 Gary Wong <gtw@gnu.org>
 * Copyright (C) 2002-2022 the AUTHORS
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

#if defined(__linux__) && !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE 1       /* for madvise() */
#endif

#include "config.h"
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "cache.h"
#include "positionid.h"

#if defined(USE_MULTITHREAD) && CACHE_STATS
#include "multithread.h"
#define STATS_INC(x) MT_SafeInc(x)
#else
#define STATS_INC(x) ++*(x)
#endif

/* Threads read and write the entries without any lock. It does not matter
 * which one comes first, but each word has to be read or written once. */

#if defined(__GNUC__) && defined(__ATOMIC_RELAXED) && (defined(__LP64__) || defined(_WIN64))
#define LOAD(p) __atomic_load_n(p, __ATOMIC_RELAXED)
#define STORE(p, x) __atomic_store_n(p, x, __ATOMIC_RELAXED)
#else
#define LOAD(p) (*(const volatile uint64_t *) (p))
#define STORE(p, x) (*(volatile uint64_t *) (p) = (x))
#endif

#define ROTL64(x, n) (((x) << (n)) | ((x) >> (64 - (n))))

/* The rotations are for words exchanged with one another to be noticed */

static inline uint64_t
Combine(const uint64_t anData[3])
{
    return anData[0] ^ ROTL64(anData[1], 21) ^ ROTL64(anData[2], 42);
}

/* Returns whether *p is the evaluation wanted. anData is what was read, to be
 * used rather than *p, which other threads may change. */

static inline int
ReadEntry(const cacheEntry * p, const uint64_t nCheck, uint64_t anData[3])
{
    const uint64_t n = LOAD(&p->nCheck);

    anData[0] = LOAD(&p->anData[0]);
    anData[1] = LOAD(&p->anData[1]);
    anData[2] = LOAD(&p->anData[2]);

    return (n ^ Combine(anData)) == nCheck;
}

static inline void
WriteEntry(cacheEntry * p, const uint64_t nCheck, const uint64_t anData[3])
{
    STORE(&p->nCheck, nCheck ^ Combine(anData));
    STORE(&p->anData[0], anData[0]);
    STORE(&p->anData[1], anData[1]);
    STORE(&p->anData[2], anData[2]);
}

static inline void
CopyEntry(cacheEntry * pTo, const cacheEntry * pFrom)
{
    STORE(&pTo->nCheck, LOAD(&pFrom->nCheck));
    STORE(&pTo->anData[0], LOAD(&pFrom->anData[0]));
    STORE(&pTo->anData[1], LOAD(&pFrom->anData[1]));
    STORE(&pTo->anData[2], LOAD(&pFrom->anData[2]));
}

static int
CacheGetSize(unsigned int s)
{
    unsigned int size;

    if (s == 0)
        return 0;

    if (s > 1u << 31)
        return -1;

    /* A cache size of 1 would allocate zero cache nodes */
    if (s == 1)
        s = 2;

    size = s;
    /* adjust size to smallest power of 2 GE to s */
    while ((s & (s - 1)) != 0)
        s &= (s - 1);

    size = (s < size) ? 2 * s : s;

    /* CacheResize() returns the cache size as an int. */
    if (size > (unsigned int) INT_MAX)
        return -1;

    return (int) size;
}

int
CacheCreate(evalCache * pc, unsigned int s)
{
    int size = CacheGetSize(s);

    if (size < 0)
        return -1;

#if CACHE_STATS
    pc->cLookup = 0;
    pc->cHit = 0;
    pc->nAdds = 0;
#endif

    pc->size = (unsigned int) size;
    if (pc->size == 0) {
        pc->hashMask = 0;
        pc->entries = NULL;
        pc->p = NULL;
        return 0;
    }

    pc->hashMask = (pc->size >> 1) - 1;

    /* Avoid "comparison is always false due to limited range of data type"
     * warning on 64bits architectures.
     * Adapt (or remove the condition) if the involved types are changed.
     */
#if (SIZE_MAX / 64 < UINT_MAX)
    /* Ensure the allocation size fits in size_t */
    if ((size_t) (pc->size / 2) >= SIZE_MAX / sizeof(*pc->entries))
        return -1;
#endif

    /* one more than needed, to align them */
    pc->p = malloc(((size_t) (pc->size / 2) + 1) * sizeof(*pc->entries));
    if (pc->p == NULL)
        return -1;

    pc->entries = (cacheNode *) (((uintptr_t) pc->p + sizeof(*pc->entries) - 1) & ~(uintptr_t) (sizeof(*pc->entries) - 1));

#if defined(MADV_HUGEPAGE)
    {
        /* the entries are read in any order: with large pages, fewer of them
         * need to have their address looked for. Only whole pages count. */
        const uintptr_t nPage = (uintptr_t) sysconf(_SC_PAGESIZE);
        const uintptr_t nFirst = ((uintptr_t) pc->p + nPage - 1) & ~(nPage - 1);
        const uintptr_t nLast = (uintptr_t) (pc->entries + pc->size / 2) & ~(nPage - 1);

        if (nLast > nFirst)
            madvise((void *) nFirst, nLast - nFirst, MADV_HUGEPAGE);
    }
#endif

    CacheFlush(pc);
    return 0;
}

#if defined(__SIZEOF_INT128__)

/* Two rounds of 64x64 -> 128 bits multiplications, that mix 128 bits at once
 * (like wyhash, https://github.com/wangyi-fudan/wyhash). The constants are
 * its own. */

extern cacheHash
CacheGetHash(const cacheNodeDetail * restrict e)
{
    const uint64_t s0 = 0xa0761d6478bd642fu, s1 = 0xe7037ed1a0b428dbu;
    const uint64_t s2 = 0x8ebc6af09c88c6e3u, s3 = 0x589965cc75374cc3u;
    const unsigned int *const an = e->key.data;
    const uint64_t k0 = an[0] | (uint64_t) an[1] << 32, k1 = an[2] | (uint64_t) an[3] << 32;
    const uint64_t k2 = an[4] | (uint64_t) an[5] << 32, k3 = an[6] | (uint64_t) (unsigned int) e->nEvalContext << 32;
    __extension__ typedef unsigned __int128 uint128;
    const uint128 a = (uint128) (k0 ^ s0) * (k1 ^ s1);
    const uint128 b = (uint128) (k2 ^ s2) * (k3 ^ s3);
    const uint64_t x = (uint64_t) a + ROTL64((uint64_t) (b >> 64), 23);
    const uint64_t y = (uint64_t) (a >> 64) ^ (uint64_t) b;
    const uint128 c = (uint128) (x ^ s2) * (y ^ s0);
    const uint128 d = (uint128) (x ^ s1) * (y ^ s3);
    cacheHash h;

    h.nCheck = (uint64_t) c ^ (uint64_t) (c >> 64);
    h.nNode = (uint64_t) d ^ (uint64_t) (d >> 64);
    /* 0 is for empty entries */
    h.nCheck += h.nCheck == 0;

    return h;
}

#else

/* MurmurHash3 (the 128 bits version for 64 bits processors)
 * https://code.google.com/p/smhasher/wiki/MurmurHash */

static inline uint64_t
FinalMix(uint64_t n)
{
    n ^= n >> 33;
    n *= 0xff51afd7ed558ccdu;
    n ^= n >> 33;
    n *= 0xc4ceb9fe1a85ec53u;
    n ^= n >> 33;

    return n;
}

extern cacheHash
CacheGetHash(const cacheNodeDetail * restrict e)
{
    const uint64_t c1 = 0x87c37b91114253d5u;
    const uint64_t c2 = 0x4cf5ad432745937fu;
    const unsigned int *const an = e->key.data;
    const uint64_t k[4] = {
        an[0] | (uint64_t) an[1] << 32, an[2] | (uint64_t) an[3] << 32,
        an[4] | (uint64_t) an[5] << 32, an[6] | (uint64_t) (unsigned int) e->nEvalContext << 32
    };
    uint64_t h1 = 0, h2 = 0;
    cacheHash h;
    int i;

    for (i = 0; i < 4; i += 2) {
        uint64_t k1 = k[i] * c1;
        uint64_t k2 = k[i + 1] * c2;

        h1 ^= ROTL64(k1, 31) * c2;
        h1 = (ROTL64(h1, 27) + h2) * 5 + 0x52dce729;
        h2 ^= ROTL64(k2, 33) * c1;
        h2 = (ROTL64(h2, 31) + h1) * 5 + 0x38495ab5;
    }

    h1 ^= sizeof(k);
    h2 ^= sizeof(k);
    h1 += h2;
    h2 += h1;
    h1 = FinalMix(h1);
    h2 = FinalMix(h2);
    h1 += h2;
    h2 += h1;

    /* 0 is for empty entries */
    h.nCheck = h1 ? h1 : 1;
    h.nNode = h2;

    return h;
}

#endif

int
CacheLookup(evalCache * restrict pc, const cacheHash h, float *restrict arOut, float *restrict arCubeful)
{
    cacheNode *const pn = &pc->entries[h.nNode & pc->hashMask];
    uint64_t anData[3];
    float ar[6];

#if CACHE_STATS
    STATS_INC(&pc->cLookup);
#endif

    if (!ReadEntry(&pn->primary, h.nCheck, anData)) {
        if (!ReadEntry(&pn->secondary, h.nCheck, anData))
            return 0;           /* Cache miss */

        /* Found in second slot, promote "hot" entry */
        CopyEntry(&pn->secondary, &pn->primary);
        WriteEntry(&pn->primary, h.nCheck, anData);
    }

    /* Cache hit */
    memcpy(ar, anData, sizeof(ar));
    memcpy(arOut, ar, sizeof(float) * 5 /*NUM_OUTPUTS */ );
    if (arCubeful)
        *arCubeful = ar[5];     /* Cubeful equity stored in slot 5 */

#if CACHE_STATS
    STATS_INC(&pc->cHit);
#endif

    return 1;
}

void
CacheAdd(evalCache * restrict pc, const cacheNodeDetail * restrict e, const cacheHash h)
{
    cacheNode *const pn = &pc->entries[h.nNode & pc->hashMask];
    uint64_t anData[3];

    memcpy(anData, e->ar, sizeof(anData));

    CopyEntry(&pn->secondary, &pn->primary);
    WriteEntry(&pn->primary, h.nCheck, anData);

#if CACHE_STATS
    STATS_INC(&pc->nAdds);
#endif
}

void
CacheDestroy(const evalCache * pc)
{
    free(pc->p);
}

void
CacheFlush(const evalCache * pc)
{
    if (pc->entries)
        memset(pc->entries, 0, (pc->size / 2) * sizeof(*pc->entries));
}

int
CacheResize(evalCache * pc, unsigned int cNew)
{
    evalCache newCache = { 0 };
    int size = CacheGetSize(cNew);

    if (size < 0)
        return -1;

    if ((unsigned int) size == pc->size)
        return size;

    if (CacheCreate(&newCache, cNew) != 0)
        return -1;

    CacheDestroy(pc);
    *pc = newCache;

    return (int) pc->size;
}

#if CACHE_STATS
void
CacheStats(const evalCache * pc, unsigned int *pcLookup, unsigned int *pcHit, unsigned int *pcUsed)
{
    if (pcLookup)
        *pcLookup = pc->cLookup;

    if (pcHit)
        *pcHit = pc->cHit;

    if (pcUsed)
        *pcUsed = pc->nAdds;
}
#endif
