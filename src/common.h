/* common.h - shared types and helpers. Operands are little-endian arrays of
 * 64-bit limbs: x[0] is the least significant limb. */
#ifndef COMMON_H
#define COMMON_H
#include <stdint.h>
#include <stddef.h>

typedef uint64_t limb_t;

limb_t *alloc_limbs(size_t n);   /* 64-byte aligned, exits on failure */

/* PAT_RANDOM: random a, b
 * PAT_CHAIN : a = all ones, b = 1 -> carry ripples through every limb
 * PAT_MIXED : b[i] = ~a[i] 7 of 8 times -> long carry chains */
enum pattern { PAT_RANDOM = 0, PAT_CHAIN = 1, PAT_MIXED = 2 };
void fill_operands(limb_t *a, limb_t *b, size_t n, enum pattern pat, uint64_t seed);

static inline uint64_t mix64(uint64_t x)   /* splitmix64 */
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

size_t first_mismatch(const limb_t *x, const limb_t *y, size_t n);
size_t check_and_clear(limb_t *x, const limb_t *y, size_t n);
void flush_caches(void);
#endif
