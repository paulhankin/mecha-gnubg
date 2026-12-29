/*
 * Copyright (C) 1997-2000 Gary Wong <gtw@gnu.org>
 * Copyright (C) 2002-2018 the AUTHORS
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

#ifndef CACHE_H
#define CACHE_H

#include "config.h"

#ifdef HAVE_STDINT_H
#include <stdint.h>
#else
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#endif

#include "gnubg-types.h"

/* Set to calculate simple cache stats */
#define CACHE_STATS 0

/* What the cache is asked for and given */
typedef struct {
    positionkey key;	/* size = 28 */
    int nEvalContext;
    float ar[6];
} cacheNodeDetail;

/* What it keeps of it: the evaluation itself, and 64 bits out of a 128 bits
 * hash of the key and context instead of these. Other bits of the hash
 * choose the node, so that a wrong match has a probability around 1e-19.
 *
 * nCheck is these 64 bits combined with the data. If several threads write to
 * an entry, or one reads it while another writes to it, and it ends up with
 * parts of different evaluations, it won't match anything. No lock is needed. */
typedef struct {
    uint64_t nCheck;
    uint64_t anData[3];
} cacheEntry;

/* 64 bytes and aligned as such: a single access to the memory */
typedef struct {
    cacheEntry primary;
    cacheEntry secondary;
} cacheNode;

typedef struct {
    uint64_t nCheck;
    uint64_t nNode;
} cacheHash;

/* name used in eval.c */
typedef cacheNodeDetail evalcache;

typedef struct {
    cacheNode *entries;         /* aligned, in the memory allocated at p */
    void *p;

    unsigned int size;
    uint32_t hashMask;

#if CACHE_STATS
    unsigned int nAdds;
    unsigned int cLookup;
    unsigned int cHit;
#endif
} evalCache;

/* Cache size will be adjusted to a power of 2 */
int CacheCreate(evalCache * pc, unsigned int size);
int CacheResize(evalCache * pc, unsigned int cNew);

/* The hash of the key and context of *e */
#if defined(HAVE_FUNC_ATTRIBUTE_PURE)
cacheHash CacheGetHash(const cacheNodeDetail * e) __attribute((pure));
#else
cacheHash CacheGetHash(const cacheNodeDetail * e);
#endif

/* Look for the evaluation whose hash is h. Returns whether it is found. */
int CacheLookup(evalCache * pc, cacheHash h, float *arOut, float *arCubeful);

/* Add the evaluation e->ar, whose hash is h */
void CacheAdd(evalCache * pc, const cacheNodeDetail * e, cacheHash h);

/* The cache is much larger than the processor's, so that most lookups have to
 * wait for the main memory. When several of them are known in advance, start
 * them all with this and the waits will overlap. */
static inline void
CachePrefetch(const evalCache * pc, cacheHash h)
{
#if defined(__GNUC__)
    __builtin_prefetch(&pc->entries[h.nNode & pc->hashMask], 1);
#else
    (void) pc;
    (void) h;
#endif
}

void CacheFlush(const evalCache * pc);
void CacheDestroy(const evalCache * pc);

#if CACHE_STATS
void CacheStats(const evalCache * pc, unsigned int *pcLookup, unsigned int *pcHit, unsigned int *pcUsed);
#endif

#endif
