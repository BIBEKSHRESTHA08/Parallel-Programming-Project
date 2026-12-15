/* bench_madd -m madd_seq|madd_repeated|madd_tree|madd_word -b LOG2BITS -k K
 *            [-p random|max] [-r TRIALS] [-H]
 * Adds K operands of 2^LOG2BITS bits. CSV pattern field = <pattern>_k<K>.
 * gbit_s   = input bits per second (K * bits / time)
 * eff_GBps = minimum traffic (K inputs + 1 output, 8 B per limb each) / time
 * Every trial is checked against madd_seq_column. */
#include "common.h"
#include "adders.h"
#include "madd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static limb_t *zalloc(size_t W)               /* allocate + parallel first touch */
{
    limb_t *p = alloc_limbs(W);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < W; i++) p[i] = 0;
    return p;
}

int main(int argc, char **argv)
{
    const char *method = NULL;
    int log2bits = -1, k = 0, trials = 5, header = 0, maxpat = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) method = argv[++i];
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) log2bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) trials = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-H")) header = 1;
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) maxpat = !strcmp(argv[++i], "max");
        else { fprintf(stderr, "bad argument %s\n", argv[i]); return 1; }
    }
    int m = !method ? -1 : !strcmp(method, "madd_seq") ? 0 : !strcmp(method, "madd_repeated") ? 1
          : !strcmp(method, "madd_tree") ? 2 : !strcmp(method, "madd_word") ? 3 : !strcmp(method, "madd_tree_blk") ? 4 : -1;
    if (m < 0 || log2bits < 6 || log2bits > 36 || k < 1 || trials < 1) {
        fprintf(stderr, "usage: bench_madd -m madd_seq|madd_repeated|madd_tree|madd_word "
                        "-b LOG2BITS -k K [-p random|max] [-r N] [-H]\n");
        return 1;
    }

    size_t n = (size_t)1 << (log2bits - 6), W = n + 1;
    limb_t **x = malloc(k * sizeof *x);
    for (int j = 0; j < k; j++) x[j] = alloc_limbs(W);
    madd_fill(x, k, W, maxpat, 12345);
    limb_t *r = zalloc(W), *ref = zalloc(W), *t1 = NULL, *t2 = NULL, **pool = NULL;
    int np = 0;
    if (m == 1 || m == 3 || m == 4) t1 = zalloc(W);
    if (m == 3 || m == 4) t2 = zalloc(W);
    if (m == 2) {
        np = madd_tree_pool(k);
        pool = malloc(np * sizeof *pool);
        for (int i = 0; i < np; i++) pool[i] = zalloc(W);
    }
    madd_seq_column(ref, x, k, W);

    if (header) printf("method,pattern,log2bits,threads,trial,time_s,gbit_s,eff_GBps,verified\n");
    for (int t = -1; t < trials; t++) {            /* t = -1 is the warm-up */
        double t0 = omp_get_wtime();
        switch (m) {
        case 0: madd_seq_column(r, x, k, W); break;
        case 1: madd_omp_repeated(r, x, k, W, t1); break;
        case 2: madd_omp_tree(r, x, k, W, pool, np); break;
        case 4: madd_omp_tree_blk(r, x, k, W, t1, t2); break;
        default: madd_omp_word(r, x, k, W, t1, t2); break;
        }
        double dt = omp_get_wtime() - t0;
        size_t bad = check_and_clear(r, ref, W);
        if (bad != W) { fprintf(stderr, "ERROR: %s wrong at limb %zu\n", method, bad); return 2; }
        if (t < 0) continue;
        printf("%s,%s_k%d,%d,%d,%d,%.9f,%.4f,%.4f,colseq\n", method, maxpat ? "max" : "random", k,
               log2bits, omp_get_max_threads(), t, dt,
               (double)k * n * 64.0 / dt / 1e9, (double)(k + 1) * n * 8.0 / dt / 1e9);
    }
    for (int j = 0; j < k; j++) free(x[j]);
    for (int i = 0; i < np; i++) free(pool[i]);
    free(x); free(pool); free(r); free(ref); free(t1); free(t2);
    return 0;
}
