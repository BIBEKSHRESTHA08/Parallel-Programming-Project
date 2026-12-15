/* test_madd: every multi-operand method vs madd_seq_column, and madd_seq_column vs
 * an independent repeated add_seq. k = 1..100, 7 sizes, 2 patterns, 1/3/8 threads. */
#include "common.h"
#include "adders.h"
#include "madd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

int main(void)
{
    const int ks[] = { 1, 2, 3, 4, 5, 6, 7, 8, 16, 33, 100 };
    const size_t ns[] = { 1, 2, 3, 7, 100, 1001, 4099 };
    const int Ts[] = { 1, 3, 8 };
    const char *nm[] = { "seq_vs_repeated_add_seq", "omp_repeated", "omp_tree", "omp_word", "omp_tree_blk" };
    int fails = 0; long cases = 0;
    omp_set_dynamic(0);
    for (int ti = 0; ti < 3; ti++) {
        omp_set_num_threads(Ts[ti]);
        for (int ki = 0; ki < 11; ki++) for (int ni = 0; ni < 7; ni++) for (int pat = 0; pat < 2; pat++) {
            int k = ks[ki];
            size_t W = ns[ni] + 1;
            limb_t **x = malloc(k * sizeof *x);
            for (int j = 0; j < k; j++) x[j] = alloc_limbs(W);
            madd_fill(x, k, W, pat, 1000 + ki * 31 + ni);
            limb_t *ref = alloc_limbs(W), *r = alloc_limbs(W), *t1 = alloc_limbs(W), *t2 = alloc_limbs(W);
            int np = madd_tree_pool(k);
            limb_t **pool = malloc(np * sizeof *pool);
            for (int i = 0; i < np; i++) pool[i] = alloc_limbs(W);

            madd_seq_column(ref, x, k, W);
            for (int m = 0; m < 5; m++) {
                memset(r, 0xAB, W * sizeof(limb_t));
                if (m == 0) {                         /* independent: repeated add_seq */
                    memcpy(t1, x[0], W * sizeof(limb_t));
                    for (int j = 1; j < k; j++) { add_seq(t2, t1, x[j], W, 0); memcpy(t1, t2, W * sizeof(limb_t)); }
                    memcpy(r, t1, W * sizeof(limb_t));
                } else if (m == 1) madd_omp_repeated(r, x, k, W, t1);
                else if (m == 2)   madd_omp_tree(r, x, k, W, pool, np);
                else if (m == 3)   madd_omp_word(r, x, k, W, t1, t2);
                else               madd_omp_tree_blk(r, x, k, W, t1, t2);
                cases++;
                if (first_mismatch(r, ref, W) != W) {
                    printf("FAIL %s T=%d k=%d n=%zu pat=%d\n", nm[m], Ts[ti], k, W - 1, pat);
                    fails++;
                }
            }
            for (int i = 0; i < np; i++) free(pool[i]);
            for (int j = 0; j < k; j++) free(x[j]);
            free(pool); free(x); free(ref); free(r); free(t1); free(t2);
        }
    }
    printf("multi-operand: %ld cases, %d failures\n%s\n", cases, fails,
           fails ? "SOME MADD TESTS FAILED" : "ALL MADD TESTS PASSED");
    return fails ? 1 : 0;
}
