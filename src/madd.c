/* madd.c - multi-operand addition (Phase 4) */
#include "madd.h"
#include "adders.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define CH 512                      /* limbs per chunk for column sums (fits in L1) */

static inline void brange(size_t n, int T, int t, size_t *lo, size_t *hi)
{
    *lo = (n * (size_t)t) / (size_t)T;
    *hi = (n * (size_t)(t + 1)) / (size_t)T;
}

static void pcopy(limb_t *d, const limb_t *s, size_t W)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < W; i++) d[i] = s[i];
}

void madd_fill(limb_t *const *x, int k, size_t W, int maxpat, uint64_t seed)
{
    for (int j = 0; j < k; j++) {
        limb_t *xj = x[j];
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < W; i++)
            xj[i] = (i == W - 1) ? 0 : maxpat ? ~(limb_t)0
                  : mix64(seed ^ ((uint64_t)j << 40) ^ (uint64_t)i);
    }
}

/* ---- sequential reference ---- */
void madd_seq_column(limb_t *r, limb_t *const *x, int k, size_t W)
{
    limb_t lo[CH], hi[CH];
    unsigned __int128 carry = 0;
    for (size_t base = 0; base < W; base += CH) {
        size_t len = (W - base < CH) ? W - base : CH;
        memset(lo, 0, len * sizeof(limb_t));
        memset(hi, 0, len * sizeof(limb_t));
        for (int j = 0; j < k; j++) {
            const limb_t *xj = x[j] + base;
            for (size_t i = 0; i < len; i++) { limb_t v = xj[i]; lo[i] += v; hi[i] += (lo[i] < v); }
        }
        for (size_t i = 0; i < len; i++) {
            unsigned __int128 s = carry + lo[i] + ((unsigned __int128)hi[i] << 64);
            r[base + i] = (limb_t)s;
            carry = s >> 64;
        }
    }
}

/* ---- k-1 repeated additions ---- */
void madd_omp_repeated(limb_t *r, limb_t *const *x, int k, size_t W, limb_t *tmp)
{
    if (k == 1) { pcopy(r, x[0], W); return; }
    /* k-1 adds alternate between two buffers; start so that the last one lands in r */
    limb_t *dst = ((k - 1) % 2 == 1) ? r : tmp;
    limb_t *oth = (dst == r) ? tmp : r;
    add_omp_ripple(dst, x[0], x[1], W);
    for (int j = 2; j < k; j++) {
        add_omp_ripple(oth, dst, x[j], W);
        limb_t *t = dst; dst = oth; oth = t;
    }
}

/* ---- bitwise 3:2 compressor over whole arrays: s = a^b^c, cy = maj(a,b,c) << 1.
 *      s may alias a and cy may alias b (in place). Each thread first reads the
 *      majority of the limb just below its block (before anyone writes), then works. */
static void csa3(limb_t *s, limb_t *cy, const limb_t *a, const limb_t *b, const limb_t *c,
                 size_t W, limb_t *mp)
{
    #pragma omp parallel
    {
        int nt = omp_get_num_threads(), t = omp_get_thread_num();
        size_t lo, hi;
        brange(W, nt, t, &lo, &hi);
        mp[t] = (lo > 0) ? ((a[lo-1] & b[lo-1]) | (a[lo-1] & c[lo-1]) | (b[lo-1] & c[lo-1])) : 0;
        #pragma omp barrier
        limb_t prev = mp[t];
        for (size_t i = lo; i < hi; i++) {
            limb_t x = a[i], y = b[i], z = c[i];
            limb_t m = (x & y) | (x & z) | (y & z);
            s[i] = x ^ y ^ z;
            cy[i] = (m << 1) | (prev >> 63);
            prev = m;
        }
    }
}

int madd_tree_pool(int k) { return 2 * (k / 3) + 2; }

void madd_omp_tree(limb_t *r, limb_t *const *x, int k, size_t W, limb_t **pool, int npool)
{
    if (k == 1) { pcopy(r, x[0], W); return; }
    if (k == 2) { add_omp_ripple(r, x[0], x[1], W); return; }
    limb_t **cur = malloc(k * sizeof *cur), **nxt = malloc(k * sizeof *nxt);
    char *own = calloc(k, 1), *nown = calloc(k, 1);
    limb_t **fl = malloc(npool * sizeof *fl);
    limb_t *mp = malloc((size_t)omp_get_max_threads() * sizeof(limb_t));
    int nf = 0, m = k;
    for (int i = npool - 1; i >= 0; i--) fl[nf++] = pool[i];
    for (int j = 0; j < k; j++) { cur[j] = x[j]; own[j] = 0; }

    while (m > 2) {                                   /* one Wallace level */
        int mm = 0, g = m / 3;
        for (int t = 0; t < g; t++) {
            limb_t *a = cur[3*t], *b = cur[3*t+1], *c = cur[3*t+2];
            if ((!own[3*t] || !own[3*t+1]) && nf < 2) { fprintf(stderr, "tree pool too small\n"); exit(4); }
            limb_t *s  = own[3*t]   ? a : fl[--nf];
            limb_t *cy = own[3*t+1] ? b : fl[--nf];
            csa3(s, cy, a, b, c, W, mp);
            if (own[3*t+2]) fl[nf++] = c;             /* third buffer is free again */
            nxt[mm] = s;  nown[mm++] = 1;
            nxt[mm] = cy; nown[mm++] = 1;
        }
        for (int t = 3 * g; t < m; t++) { nxt[mm] = cur[t]; nown[mm++] = own[t]; }
        limb_t **tp = cur; cur = nxt; nxt = tp;
        char *to = own; own = nown; nown = to;
        m = mm;
    }
    add_omp_ripple(r, cur[0], cur[1], W);             /* the single carry-propagate add */
    free(cur); free(nxt); free(own); free(nown); free(fl); free(mp);
}

/* ---- word-level carry-save: column i total = Hc[i]*2^64 + L[i], no carries between
 *      columns; store H[i+1] = Hc[i] (H[0] = 0), then r = L + H with one add ---- */
void madd_omp_word(limb_t *r, limb_t *const *x, int k, size_t W, limb_t *L, limb_t *H)
{
    #pragma omp parallel
    {
        limb_t lo[CH], hi[CH];
        #pragma omp for schedule(static)
        for (size_t base = 0; base < W; base += CH) {
            size_t len = (W - base < CH) ? W - base : CH;
            memset(lo, 0, len * sizeof(limb_t));
            memset(hi, 0, len * sizeof(limb_t));
            for (int j = 0; j < k; j++) {
                const limb_t *xj = x[j] + base;
                for (size_t i = 0; i < len; i++) { limb_t v = xj[i]; lo[i] += v; hi[i] += (lo[i] < v); }
            }
            for (size_t i = 0; i < len; i++) {
                L[base + i] = lo[i];
                if (base + i + 1 < W) H[base + i + 1] = hi[i];
            }
        }
    }
    H[0] = 0;
    add_omp_ripple(r, L, H, W);
}

/* ---- Step 5: cache-blocked Wallace tree ----
 * Each chunk of limbs runs through the WHOLE tree in a per-thread buffer (cache).
 * A chunk starts `halo` limbs early: each level can be wrong in one more low limb
 * (missing carry bit from below), so after L levels only the first L limbs are
 * wrong and they are discarded. Output rows S, C (W limbs), then one add. */
static int tree_levels(int k)
{
    int L = 0, m = k;
    while (m > 2) { m = 2 * (m / 3) + m % 3; L++; }
    return L;
}

static void csa3_row(limb_t *s, limb_t *cy, const limb_t *a, const limb_t *b,
                     const limb_t *c, size_t len)
{
    limb_t prev = 0;
    for (size_t i = 0; i < len; i++) {
        limb_t x = a[i], y = b[i], z = c[i];
        limb_t m = (x & y) | (x & z) | (y & z);
        s[i] = x ^ y ^ z;
        cy[i] = (m << 1) | (prev >> 63);
        prev = m;
    }
}

void madd_omp_tree_blk(limb_t *r, limb_t *const *x, int k, size_t W, limb_t *S, limb_t *C)
{
    if (k == 1) { pcopy(r, x[0], W); return; }
    if (k == 2) { add_omp_ripple(r, x[0], x[1], W); return; }
    const size_t halo = (size_t)tree_levels(k) + 1;
    size_t chb = 32768 / (size_t)k;                  /* ~256 KiB of rows per thread */
    if (chb < 64) chb = 64;
    if (chb > 4096) chb = 4096;
    #pragma omp parallel
    {
        limb_t *buf = malloc((size_t)k * (chb + halo) * sizeof(limb_t));
        limb_t **row = malloc((size_t)k * sizeof *row);
        #pragma omp for schedule(static)
        for (size_t base = 0; base < W; base += chb) {
            size_t hi = (base + chb < W) ? base + chb : W;
            size_t start = (base >= halo) ? base - halo : 0;
            size_t len = hi - start, off = base - start;
            for (int j = 0; j < k; j++) {
                row[j] = buf + (size_t)j * (chb + halo);
                memcpy(row[j], x[j] + start, len * sizeof(limb_t));
            }
            int m = k;
            while (m > 2) {                           /* one Wallace level, in place */
                int mm = 0, g = m / 3;
                for (int t = 0; t < g; t++) {
                    limb_t *a = row[3*t], *b = row[3*t+1], *c = row[3*t+2];
                    csa3_row(a, b, a, b, c, len);
                    row[mm++] = a;
                    row[mm++] = b;
                }
                for (int t = 3 * g; t < m; t++) row[mm++] = row[t];
                m = mm;
            }
            memcpy(S + base, row[0] + off, (hi - base) * sizeof(limb_t));
            memcpy(C + base, row[1] + off, (hi - base) * sizeof(limb_t));
        }
        free(buf); free(row);
    }
    add_omp_ripple(r, S, C, W);
}
