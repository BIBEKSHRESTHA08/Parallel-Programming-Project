#ifndef ADDERS_H
#define ADDERS_H
#include "common.h"
/* All adders: r = a + b over n limbs, return the carry out. r must not overlap a, b. */

/* Sequential ripple carry with carry in cin. */
limb_t add_seq(limb_t *r, const limb_t *a, const limb_t *b, size_t n, limb_t cin);

/* Block-parallel ripple carry:
 *  1. each thread adds its block with carry in 0, records (carry out, sum all ones)
 *  2. one thread resolves block carries in order (serial, O(threads))
 *  3. threads with carry in 1 add it, stopping as soon as it is absorbed */
limb_t add_omp_ripple(limb_t *r, const limb_t *a, const limb_t *b, size_t n);

/* Carry lookahead as a parallel prefix over (g, p):
 *  1. each thread reduces its block to one (G, P) summary
 *  2. exclusive scan of the summaries: serial, Kogge-Stone or Brent-Kung
 *  3. each thread adds its block with the carry in from step 2 */
enum scan_kind { SCAN_SERIAL = 0, SCAN_KS = 1, SCAN_BK = 2 };
limb_t add_omp_cla(limb_t *r, const limb_t *a, const limb_t *b, size_t n, enum scan_kind scan);

/* (g, p) o (g', p') = (g | (p & g'), p & p'); hi = more significant block */
typedef struct { uint8_t g, p; } gp_t;
static inline gp_t gp_combine(gp_t hi, gp_t lo)
{
    gp_t out = { (uint8_t)(hi.g | (hi.p & lo.g)), (uint8_t)(hi.p & lo.p) };
    return out;
}
/* Inclusive scans run by a team of T threads (all must call). x[t] = x[t] o ... o x[0] */
void scan_ks_team(gp_t *x, gp_t *tmp, int T, int t);
void scan_bk_team(gp_t *x, int T, int t);
#endif
