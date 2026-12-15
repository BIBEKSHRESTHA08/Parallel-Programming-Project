/* test_omp: 1) KS and BK team scans vs a serial scan, T = 1..33
 *           2) every OpenMP adder vs add_seq: T = 1..12, many sizes (also
 *              fewer limbs than threads), 3 patterns, 3 seeds */
#include "common.h"
#include "adders.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static int failures = 0;

static void test_scans(void)
{
    for (int T = 1; T <= 33; T++)
        for (int rep = 0; rep < 200; rep++) {
            gp_t in[64], ks[64], bk[64], tmp[64], ser[64];
            for (int i = 0; i < T; i++) {
                uint64_t z = mix64((uint64_t)(T * 1000 + rep * 64 + i));
                in[i].g = z & 1;
                in[i].p = in[i].g ? 0 : (z >> 1) & 1;
                ks[i] = bk[i] = ser[i] = in[i];
            }
            for (int i = 1; i < T; i++) ser[i] = gp_combine(ser[i], ser[i - 1]);
            int got = 0;
            #pragma omp parallel num_threads(T)
            {
                if (omp_get_num_threads() == T) {
                    int t = omp_get_thread_num();
                    scan_ks_team(ks, tmp, T, t);
                    scan_bk_team(bk, T, t);
                    if (t == 0) got = 1;
                }
            }
            if (!got) { printf("SKIP scan T=%d (team smaller)\n", T); break; }
            for (int i = 0; i < T; i++)
                if (ks[i].g != ser[i].g || ks[i].p != ser[i].p ||
                    bk[i].g != ser[i].g || bk[i].p != ser[i].p) {
                    printf("FAIL scan T=%d rep=%d i=%d\n", T, rep, i);
                    failures++;
                    return;
                }
        }
    printf("PASS team scans (Kogge-Stone, Brent-Kung), T = 1..33\n");
}

static void test_adders(void)
{
    const size_t sizes[] = { 1, 2, 3, 5, 7, 8, 13, 64, 100, 1000, 4096, 10007, 65536 };
    const char *names[] = { "omp_ripple", "cla_serial", "cla_ks", "cla_bk" };
    long cases = 0;
    omp_set_dynamic(0);
    for (int T = 1; T <= 12; T++) {
        omp_set_num_threads(T);
        for (size_t si = 0; si < sizeof sizes / sizeof sizes[0]; si++)
            for (int pat = 0; pat < 3; pat++)
                for (uint64_t seed = 1; seed <= 3; seed++) {
                    size_t n = sizes[si];
                    limb_t *a = alloc_limbs(n), *b = alloc_limbs(n);
                    limb_t *ref = alloc_limbs(n), *r = alloc_limbs(n);
                    fill_operands(a, b, n, (enum pattern)pat, seed);
                    limb_t rc = add_seq(ref, a, b, n, 0);
                    for (int m = 0; m < 4; m++) {
                        memset(r, 0xAB, n * sizeof(limb_t));
                        limb_t c = (m == 0) ? add_omp_ripple(r, a, b, n)
                                 : add_omp_cla(r, a, b, n, (enum scan_kind)(m - 1));
                        cases++;
                        if (c != rc || first_mismatch(r, ref, n) != n) {
                            printf("FAIL %s T=%d n=%zu pat=%d seed=%llu\n",
                                   names[m], T, n, pat, (unsigned long long)seed);
                            failures++;
                        }
                    }
                    free(a); free(b); free(ref); free(r);
                }
    }
    printf("adders: %ld cases, %d failures\n", cases, failures);
}

int main(void)
{
    test_scans();
    test_adders();
    printf(failures ? "SOME TESTS FAILED\n" : "ALL OPENMP TESTS PASSED\n");
    return failures ? 1 : 0;
}
