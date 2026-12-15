/* bw_ceiling -b LOG2BITS [-v add|add_nt|copy] [-C] [-r TRIALS] [-H]
 *   add    : r[i] = a[i] + b[i]           method vadd    (normal stores, write-allocate)
 *   add_nt : same with non-temporal (streaming) stores   method vadd_nt (no write-allocate)
 *   copy   : r[i] = a[i]                  method copy    (STREAM-copy style)
 *   -C     : flush the caches before every timed trial (cold cache)
 * Same CSV format as bench_add. eff_GBps column uses 24 B/limb as before. */
#include "common.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <emmintrin.h>

int main(int argc, char **argv)
{
    int log2bits = -1, trials = 5, header = 0, cold = 0, v = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-b") && i + 1 < argc) log2bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) trials = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-H")) header = 1;
        else if (!strcmp(argv[i], "-C")) cold = 1;
        else if (!strcmp(argv[i], "-v") && i + 1 < argc) {
            const char *s = argv[++i];
            v = !strcmp(s, "add_nt") ? 1 : !strcmp(s, "copy") ? 2 : 0;
        } else { fprintf(stderr, "usage: bw_ceiling -b LOG2BITS [-v add|add_nt|copy] [-C] [-r N] [-H]\n"); return 1; }
    }
    if (log2bits < 7 || log2bits > 40) { fprintf(stderr, "bad -b (need >= 7)\n"); return 1; }
    const char *names[] = { "vadd", "vadd_nt", "copy" };

    size_t n = (size_t)1 << (log2bits - 6);
    limb_t *a = alloc_limbs(n), *b = alloc_limbs(n), *r = alloc_limbs(n);
    fill_operands(a, b, n, PAT_RANDOM, 12345);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) r[i] = 0;

    if (header) printf("method,pattern,log2bits,threads,trial,time_s,gbit_s,eff_GBps,verified\n");
    for (int k = -1; k < trials; k++) {
        if (cold) flush_caches();
        double t0 = omp_get_wtime();
        if (v == 0) {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; i++) r[i] = a[i] + b[i];
        } else if (v == 1) {
            size_t np = n / 2;                         /* n is even for log2bits >= 7 */
            #pragma omp parallel
            {
                #pragma omp for schedule(static)
                for (size_t p = 0; p < np; p++) {
                    __m128i x = _mm_load_si128((const __m128i *)(a + 2 * p));
                    __m128i y = _mm_load_si128((const __m128i *)(b + 2 * p));
                    _mm_stream_si128((__m128i *)(r + 2 * p), _mm_add_epi64(x, y));
                }
                _mm_sfence();
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; i++) r[i] = a[i];
        }
        double dt = omp_get_wtime() - t0;

        size_t bad = n;
        #pragma omp parallel for schedule(static) reduction(min:bad)
        for (size_t i = 0; i < n; i++) {
            limb_t want = (v == 2) ? a[i] : a[i] + b[i];
            if (r[i] != want && i < bad) bad = i;
            r[i] = 0;
        }
        if (bad != n) { fprintf(stderr, "ERROR %s at %zu\n", names[v], bad); return 2; }
        if (k >= 0)
            printf("%s,random,%d,%d,%d,%.9f,%.4f,%.4f,check\n", names[v], log2bits,
                   omp_get_max_threads(), k, dt, n * 64.0 / dt / 1e9, n * 24.0 / dt / 1e9);
    }
    free(a); free(b); free(r);
    return 0;
}
