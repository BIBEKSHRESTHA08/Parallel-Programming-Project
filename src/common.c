#define _POSIX_C_SOURCE 200112L
#include "common.h"
#include <stdio.h>
#include <stdlib.h>

limb_t *alloc_limbs(size_t n)
{
    void *p = NULL;
    size_t bytes = (n ? n : 1) * sizeof(limb_t);
    if (posix_memalign(&p, 64, bytes) != 0) {
        fprintf(stderr, "alloc_limbs: cannot allocate %zu bytes\n", bytes);
        exit(1);
    }
    return (limb_t *)p;
}

/* Parallel fill = NUMA first touch. Data depend only on (pattern, seed, i). */
void fill_operands(limb_t *a, limb_t *b, size_t n, enum pattern pat, uint64_t seed)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        uint64_t ra = mix64(seed ^ (2 * i)), rb = mix64(seed ^ (2 * i + 1));
        if (pat == PAT_CHAIN)      { a[i] = ~(limb_t)0; b[i] = (i == 0); }
        else if (pat == PAT_MIXED) { a[i] = ra; b[i] = (rb & 7) ? ~ra : rb; }
        else                       { a[i] = ra; b[i] = rb; }
    }
}

size_t first_mismatch(const limb_t *x, const limb_t *y, size_t n)
{
    for (size_t i = 0; i < n; i++) if (x[i] != y[i]) return i;
    return n;
}

/* Parallel: first index where x != y (or n), then zero x. Same static split as
 * the adders, so every core only touches its own part (no cache pollution). */
size_t check_and_clear(limb_t *x, const limb_t *y, size_t n)
{
    size_t bad = n;
    #pragma omp parallel for schedule(static) reduction(min:bad)
    for (size_t i = 0; i < n; i++) {
        if (x[i] != y[i] && i < bad) bad = i;
        x[i] = 0;
    }
    return bad;
}

/* Evict the caches: stream through a 1 GiB buffer (larger than the 512 MiB L3). */
void flush_caches(void)
{
    static limb_t *buf = NULL;
    const size_t m = (size_t)1 << 27;
    if (!buf) {
        buf = alloc_limbs(m);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < m; i++) buf[i] = i;
    }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < m; i++) buf[i] += 1;
}
