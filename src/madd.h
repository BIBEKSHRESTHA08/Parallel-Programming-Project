/* madd.h - multi-operand addition r = x[0] + ... + x[k-1] (Phase 4)
 * All operands and the result have W = n + 1 limbs; operands have x[j][W-1] = 0,
 * so the exact sum always fits (k < 2^64). */
#ifndef MADD_H
#define MADD_H
#include "common.h"

/* fill k operands (parallel first touch); maxpat = all ones (worst case) */
void madd_fill(limb_t *const *x, int k, size_t W, int maxpat, uint64_t seed);

/* sequential reference: chunked 128-bit column sums, one carry pass */
void madd_seq_column(limb_t *r, limb_t *const *x, int k, size_t W);
/* k-1 repeated two-operand additions with add_omp_ripple; tmp has W limbs */
void madd_omp_repeated(limb_t *r, limb_t *const *x, int k, size_t W, limb_t *tmp);
/* bitwise carry-save Wallace tree (3:2 compressors), level by level, then one add.
 * pool: npool >= madd_tree_pool(k) buffers of W limbs */
int  madd_tree_pool(int k);
void madd_omp_tree(limb_t *r, limb_t *const *x, int k, size_t W, limb_t **pool, int npool);
/* word-level carry-save: parallel column sums -> (L, H), then one add; L, H have W limbs */
void madd_omp_word(limb_t *r, limb_t *const *x, int k, size_t W, limb_t *L, limb_t *H);
/* cache-blocked Wallace tree (Step 5); S, C have W limbs */
void madd_omp_tree_blk(limb_t *r, limb_t *const *x, int k, size_t W, limb_t *S, limb_t *C);
#endif
