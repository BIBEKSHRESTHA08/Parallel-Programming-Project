#include "adders.h"
#if defined(__x86_64__)
#include <x86intrin.h>
#endif

/* Sequential ripple carry, using the x86 ADC instruction. */
limb_t add_seq(limb_t *r, const limb_t *a, const limb_t *b, size_t n, limb_t cin)
{
#if defined(__x86_64__)
    unsigned char c = (unsigned char)cin;
    for (size_t i = 0; i < n; i++) {
        unsigned long long s;
        c = _addcarry_u64(c, a[i], b[i], &s);
        r[i] = s;
    }
    return c;
#else
    limb_t c = cin;
    for (size_t i = 0; i < n; i++) {
        limb_t s = a[i] + b[i], c1 = s < a[i], t = s + c;
        r[i] = t; c = c1 | (t < s);
    }
    return c;
#endif
}

/* ======================= Phase 2: OpenMP adders ======================= */
#include <stdlib.h>
#include <omp.h>

/* one 64-bit add with carry: returns carry out, writes the sum */
static inline unsigned char addc(unsigned char c, limb_t x, limb_t y, limb_t *s)
{
#if defined(__x86_64__)
    unsigned long long t;
    c = _addcarry_u64(c, x, y, &t);
    *s = t;
    return c;
#else
    limb_t u = x + y, v = u + c;
    *s = v;
    return (unsigned char)((u < x) | (v < u));
#endif
}

/* block [lo, hi) for thread t of T: same contiguous split as schedule(static) */
static inline void block_range(size_t n, int T, int t, size_t *lo, size_t *hi)
{
    *lo = (n * (size_t)t) / (size_t)T;
    *hi = (n * (size_t)(t + 1)) / (size_t)T;
}

limb_t add_omp_ripple(limb_t *r, const limb_t *a, const limb_t *b, size_t n)
{
    int T = omp_get_max_threads();
    limb_t *cout = malloc((size_t)T * sizeof(limb_t));
    limb_t *ones = malloc((size_t)T * sizeof(limb_t));
    limb_t *cin  = malloc((size_t)T * sizeof(limb_t));
    limb_t final_carry = 0;

    #pragma omp parallel num_threads(T)
    {
        int nt = omp_get_num_threads(), t = omp_get_thread_num();
        size_t lo, hi;
        block_range(n, nt, t, &lo, &hi);

        /* step 1: local add with carry in 0; is the sum all ones? */
        limb_t all = ~(limb_t)0;
        unsigned char c = 0;
        for (size_t i = lo; i < hi; i++) {
            limb_t s;
            c = addc(c, a[i], b[i], &s);
            r[i] = s;
            all &= s;
        }
        cout[t] = c;
        ones[t] = (all == ~(limb_t)0);   /* an empty block passes the carry */
        #pragma omp barrier

        /* step 2: resolve block carries in order (the serial part) */
        #pragma omp single
        {
            limb_t cc = 0;
            for (int k = 0; k < nt; k++) {
                cin[k] = cc;
                cc = cout[k] | (ones[k] & cc);
            }
            final_carry = cc;
        }   /* implicit barrier */

        /* step 3: add the carry in, stop when it is absorbed */
        if (cin[t]) {
            for (size_t i = lo; i < hi; i++) {
                r[i] += 1;
                if (r[i] != 0) break;
            }
        }
    }
    free(cout); free(ones); free(cin);
    return final_carry;
}

/* Kogge-Stone: log2(T) rounds, every thread active in every round */
void scan_ks_team(gp_t *x, gp_t *tmp, int T, int t)
{
    for (int d = 1; d < T; d <<= 1) {
        tmp[t] = (t >= d) ? gp_combine(x[t], x[t - d]) : x[t];
        #pragma omp barrier
        x[t] = tmp[t];
        #pragma omp barrier
    }
}

/* Brent-Kung: up-sweep + down-sweep, ~2 log2(T) rounds, O(T) work, any T */
void scan_bk_team(gp_t *x, int T, int t)
{
    int d;
    for (d = 1; d < T; d <<= 1) {
        if (((t + 1) % (2 * d)) == 0)
            x[t] = gp_combine(x[t], x[t - d]);
        #pragma omp barrier
    }
    for (d >>= 1; d >= 1; d >>= 1) {
        if (((t + 1) % (2 * d)) == 0 && t + d < T)
            x[t + d] = gp_combine(x[t + d], x[t]);
        #pragma omp barrier
    }
}

limb_t add_omp_cla(limb_t *r, const limb_t *a, const limb_t *b, size_t n, enum scan_kind scan)
{
    int T = omp_get_max_threads();
    gp_t *x   = malloc((size_t)T * sizeof(gp_t));
    gp_t *tmp = malloc((size_t)T * sizeof(gp_t));
    limb_t final_carry = 0;

    #pragma omp parallel num_threads(T)
    {
        int nt = omp_get_num_threads(), t = omp_get_thread_num();
        size_t lo, hi;
        block_range(n, nt, t, &lo, &hi);

        /* step 1: block summary, low limb to high limb.
         * per limb: g = carry out of a+b, p = (a+b == all ones) */
        gp_t acc = { 0, 1 };                       /* identity */
        for (size_t i = lo; i < hi; i++) {
            limb_t s = a[i] + b[i];
            gp_t li = { (uint8_t)(s < a[i]), (uint8_t)(s == ~(limb_t)0) };
            acc = gp_combine(li, acc);
        }
        x[t] = acc;
        #pragma omp barrier

        /* step 2: inclusive scan of block summaries */
        if (scan == SCAN_KS)      scan_ks_team(x, tmp, nt, t);
        else if (scan == SCAN_BK) scan_bk_team(x, nt, t);
        else {
            #pragma omp single
            for (int k = 1; k < nt; k++) x[k] = gp_combine(x[k], x[k - 1]);
        }
        limb_t c_in = (t == 0) ? 0 : x[t - 1].g;   /* exclusive: blocks 0..t-1 */

        /* step 3: add the block with its carry in */
        add_seq(r + lo, a + lo, b + lo, hi - lo, c_in);

        #pragma omp single nowait
        final_carry = x[nt - 1].g;
    }
    free(x); free(tmp);
    return final_carry;
}
