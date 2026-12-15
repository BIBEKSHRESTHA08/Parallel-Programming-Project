/* bench_add -m seq|gmp -b LOG2BITS [-p random|chain|mixed] [-r TRIALS] [-s SEED] [-H]
 * CSV: method,pattern,log2bits,threads,trial,time_s,gbit_s,eff_GBps,verified
 * eff_GBps = minimum traffic (24 bytes/limb: read a, b; write r) / time */
#include "common.h"
#include "adders.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#ifdef USE_GMP
#include <gmp.h>
#endif

static const char *pat_name[] = { "random", "chain", "mixed" };

static limb_t run(const char *m, limb_t *r, const limb_t *a, const limb_t *b, size_t n)
{
    if (!strcmp(m, "seq")) return add_seq(r, a, b, n, 0);
    if (!strcmp(m, "omp_ripple")) return add_omp_ripple(r, a, b, n);
    if (!strcmp(m, "cla_serial")) return add_omp_cla(r, a, b, n, SCAN_SERIAL);
    if (!strcmp(m, "cla_ks"))     return add_omp_cla(r, a, b, n, SCAN_KS);
    if (!strcmp(m, "cla_bk"))     return add_omp_cla(r, a, b, n, SCAN_BK);
#ifdef USE_GMP
    if (!strcmp(m, "gmp"))
        return (limb_t)mpn_add_n((mp_ptr)r, (mp_srcptr)a, (mp_srcptr)b, (mp_size_t)n);
#endif
    fprintf(stderr, "unknown or unavailable method '%s'\n", m);
    exit(1);
}

int main(int argc, char **argv)
{
    const char *method = NULL;
    int log2bits = -1, trials = 5, header = 0, cold = 0;
    enum pattern pat = PAT_RANDOM;
    uint64_t seed = 12345;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) method = argv[++i];
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) log2bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) trials = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "-H")) header = 1;
        else if (!strcmp(argv[i], "-C")) cold = 1;
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) {
            const char *p = argv[++i];
            pat = !strcmp(p, "chain") ? PAT_CHAIN : !strcmp(p, "mixed") ? PAT_MIXED : PAT_RANDOM;
        } else { fprintf(stderr, "bad argument %s\n", argv[i]); return 1; }
    }
    if (!method || log2bits < 6 || log2bits > 40 || trials < 1) {
        fprintf(stderr, "usage: bench_add -m METHOD -b LOG2BITS [-p PAT] [-r N] [-H]\n");
        return 1;
    }

    size_t n = (size_t)1 << (log2bits - 6);
    limb_t *a = alloc_limbs(n), *b = alloc_limbs(n), *r = alloc_limbs(n), *ref = alloc_limbs(n);
    fill_operands(a, b, n, pat, seed);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) { r[i] = 0; ref[i] = 0; }

    limb_t ref_carry = add_seq(ref, a, b, n, 0);
    const char *ver = "seq";
#ifdef USE_GMP
    {   /* check the reference itself against GMP */
        limb_t *g = alloc_limbs(n);
        limb_t gc = (limb_t)mpn_add_n((mp_ptr)g, (mp_srcptr)a, (mp_srcptr)b, (mp_size_t)n);
        if (gc != ref_carry || first_mismatch(g, ref, n) != n) {
            fprintf(stderr, "ERROR: add_seq disagrees with GMP\n");
            return 2;
        }
        free(g);
        ver = "seq+gmp";
    }
#endif
    if (header) printf("method,pattern,log2bits,threads,trial,time_s,gbit_s,eff_GBps,verified\n");

    run(method, r, a, b, n);                       /* warm-up */
    for (int k = 0; k < trials; k++) {
        if (cold) flush_caches();
        double t0 = omp_get_wtime();
        limb_t c = run(method, r, a, b, n);
        double dt = omp_get_wtime() - t0;
        size_t bad = check_and_clear(r, ref, n);
        if (c != ref_carry || bad != n) {
            fprintf(stderr, "ERROR: %s wrong at limb %zu\n", method, bad);
            return 2;
        }
        printf("%s,%s,%d,%d,%d,%.9f,%.4f,%.4f,%s\n", method, pat_name[pat], log2bits,
               omp_get_max_threads(), k, dt, n * 64.0 / dt / 1e9, n * 24.0 / dt / 1e9, ver);
    }
    free(a); free(b); free(r); free(ref);
    return 0;
}
