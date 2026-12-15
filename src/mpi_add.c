/* mpi_add.c - distributed large-integer addition (Step 7)
 *   mpirun -np P ./bin/mpi_add -T                         correctness tests
 *   mpirun -np P ./bin/mpi_add -m mpi_scan|mpi_relay|mpi_chain_omp|mpi_chain -b LOG2BITS [-p random|chain] [-r N] [-H]
 * Rank r owns a contiguous block of limbs (rank 0 = least significant). The data is
 * generated in place, i.e. the operands are already distributed (no scatter timed).
 * Inside a rank OpenMP is used (OMP_NUM_THREADS).
 *   mpi_scan : local add_omp_ripple with carry in 0 -> block (g, p) -> MPI_Exscan with a
 *              non-commutative (g, p) operator -> each rank adds its carry in (fix-up)
 *   mpi_relay: same speculative local add as mpi_scan, but the carry is passed rank to
 *              rank with MPI_Send/Recv (O(P) messages) instead of MPI_Exscan (O(log P))
 *   mpi_chain_omp: no speculation - rank r waits for the carry of rank r-1, THEN adds its
 *              block with OpenMP (same threads as mpi_scan) and passes the carry on
 *   mpi_chain: like mpi_chain_omp but add_seq (1 thread) inside each rank
 * So: chain -> chain_omp isolates threads, chain_omp -> relay isolates speculation,
 *     relay -> scan isolates O(P) vs O(log P) communication.
 * Every mpi_scan trial is checked against mpi_chain on every rank; -T also gathers the
 * result to rank 0 and checks it against add_seq on the whole number.
 * CSV: threads = ranks x OpenMP threads, pattern = <pattern>_r<ranks>. */
#include "common.h"
#include "adders.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static int rank, P;
static MPI_Op GP_OP;

static void fill_block(limb_t *a, limb_t *b, size_t lo, size_t len, int chain, uint64_t seed)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < len; i++) {
        size_t g = lo + i;
        if (chain) { a[i] = ~(limb_t)0; b[i] = (g == 0); }
        else       { a[i] = mix64(seed ^ (2 * g)); b[i] = mix64(seed ^ (2 * g + 1)); }
    }
}

/* (g, p) packed in an int: bit 0 = g, bit 1 = p. MPI applies inout = in op inout,
 * where `in` comes from the lower ranks (less significant). */
static void gp_op(void *in, void *inout, int *len, MPI_Datatype *dt)
{
    (void)dt;
    int *x = (int *)in, *y = (int *)inout;
    for (int i = 0; i < *len; i++) {
        int lg = x[i] & 1, lp = (x[i] >> 1) & 1, hg = y[i] & 1, hp = (y[i] >> 1) & 1;
        y[i] = (hg | (hp & lg)) | ((hp & lp) << 1);
    }
}

static int all_ones(const limb_t *r, size_t len)      /* early exit: O(1) for random data */
{
    for (size_t i = 0; i < len; i++) if (r[i] != ~(limb_t)0) return 0;
    return 1;
}

/* returns the global carry out (valid on the last rank) */
static limb_t do_scan(limb_t *r, const limb_t *a, const limb_t *b, size_t len)
{
    limb_t c = (len > 0) ? add_omp_ripple(r, a, b, len) : 0;
    int p = all_ones(r, len);
    int mine = (int)c | (p << 1), pre = 2;             /* 2 = identity (g=0, p=1) */
    MPI_Exscan(&mine, &pre, 1, MPI_INT, GP_OP, MPI_COMM_WORLD);
    if (rank == 0) pre = 2;
    int cin = pre & 1;
    if (cin) for (size_t i = 0; i < len; i++) { r[i] += 1; if (r[i] != 0) break; }
    return (limb_t)(c | (p & cin));
}

static limb_t do_chain(limb_t *r, const limb_t *a, const limb_t *b, size_t len)
{
    uint64_t cin = 0;
    if (rank > 0) MPI_Recv(&cin, 1, MPI_UINT64_T, rank - 1, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    uint64_t c = add_seq(r, a, b, len, cin);
    if (rank < P - 1) MPI_Send(&c, 1, MPI_UINT64_T, rank + 1, 7, MPI_COMM_WORLD);
    return c;
}

/* carry in for a block whose sum is r: add cin, stop as soon as it is absorbed */
static void add_carry_in(limb_t *r, size_t len, int cin)
{
    if (cin) for (size_t i = 0; i < len; i++) { r[i] += 1; if (r[i] != 0) break; }
}

/* no speculation: wait for the carry, then add with OpenMP, then pass the carry on */
static limb_t do_chain_omp(limb_t *r, const limb_t *a, const limb_t *b, size_t len)
{
    uint64_t cin = 0;
    if (rank > 0) MPI_Recv(&cin, 1, MPI_UINT64_T, rank - 1, 8, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    limb_t c = (len > 0) ? add_omp_ripple(r, a, b, len) : 0;
    int p = all_ones(r, len);
    uint64_t cout = c | (p & (int)cin);
    add_carry_in(r, len, (int)cin);
    if (rank < P - 1) MPI_Send(&cout, 1, MPI_UINT64_T, rank + 1, 8, MPI_COMM_WORLD);
    return cout;
}

/* speculation + O(P) relay: add first (carry in 0), then pass only the carry rank to rank */
static limb_t do_relay(limb_t *r, const limb_t *a, const limb_t *b, size_t len)
{
    limb_t c = (len > 0) ? add_omp_ripple(r, a, b, len) : 0;
    int p = all_ones(r, len);
    uint64_t cin = 0;
    if (rank > 0) MPI_Recv(&cin, 1, MPI_UINT64_T, rank - 1, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    uint64_t cout = c | (p & (int)cin);
    if (rank < P - 1) MPI_Send(&cout, 1, MPI_UINT64_T, rank + 1, 9, MPI_COMM_WORLD);
    add_carry_in(r, len, (int)cin);                    /* fix-up after passing the carry on */
    return cout;
}

static void block_of(size_t n, size_t *lo, size_t *len)
{
    size_t l = n * (size_t)rank / (size_t)P, h = n * (size_t)(rank + 1) / (size_t)P;
    *lo = l; *len = h - l;
}

static int run_tests(void)
{
    size_t sizes[] = { 1, 2, 3, (size_t)P - 1, (size_t)P, (size_t)P + 1, 1000, 4099, 100003 };
    int fails = 0, cases = 0;
    for (int si = 0; si < 9; si++) for (int chain = 0; chain < 2; chain++) {
        size_t n = sizes[si];
        if (n == 0) continue;
        size_t lo, len;
        block_of(n, &lo, &len);
        limb_t *a = alloc_limbs(len), *b = alloc_limbs(len), *r = alloc_limbs(len), *q = alloc_limbs(len);
        limb_t *r2 = alloc_limbs(len), *r3 = alloc_limbs(len);
        fill_block(a, b, lo, len, chain, 77 + si);
        limb_t cs = do_scan(r, a, b, len);
        limb_t cc = do_chain(q, a, b, len);
        limb_t co = do_chain_omp(r2, a, b, len);
        limb_t cr = do_relay(r3, a, b, len);
        /* gather a, b, r to rank 0 and check against add_seq on the whole number */
        int *cnt = malloc(P * sizeof(int)), *dsp = malloc(P * sizeof(int));
        for (int k = 0; k < P; k++) {
            size_t l = n * (size_t)k / (size_t)P, h = n * (size_t)(k + 1) / (size_t)P;
            cnt[k] = (int)(h - l); dsp[k] = (int)l;
        }
        limb_t *A = NULL, *B = NULL, *R = NULL;
        if (rank == 0) { A = alloc_limbs(n); B = alloc_limbs(n); R = alloc_limbs(n); }
        MPI_Gatherv(a, (int)len, MPI_UINT64_T, A, cnt, dsp, MPI_UINT64_T, 0, MPI_COMM_WORLD);
        MPI_Gatherv(b, (int)len, MPI_UINT64_T, B, cnt, dsp, MPI_UINT64_T, 0, MPI_COMM_WORLD);
        MPI_Gatherv(r, (int)len, MPI_UINT64_T, R, cnt, dsp, MPI_UINT64_T, 0, MPI_COMM_WORLD);
        limb_t lastc[4] = { cs, cc, co, cr };
        MPI_Bcast(lastc, 4, MPI_UINT64_T, P - 1, MPI_COMM_WORLD);
        int bad = (first_mismatch(r, q, len) != len) || (first_mismatch(r2, q, len) != len)
                  || (first_mismatch(r3, q, len) != len);
        int anybad = 0;
        MPI_Allreduce(&bad, &anybad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (rank == 0) {
            limb_t *ref = alloc_limbs(n);
            limb_t rc = add_seq(ref, A, B, n, 0);
            cases++;
            if (anybad || first_mismatch(R, ref, n) != n || lastc[0] != rc || lastc[1] != rc
                            || lastc[2] != rc || lastc[3] != rc) {
                printf("FAIL n=%zu chain=%d P=%d\n", n, chain, P);
                fails++;
            }
            free(ref); free(A); free(B); free(R);
        }
        free(cnt); free(dsp); free(a); free(b); free(r); free(q); free(r2); free(r3);
    }
    MPI_Bcast(&fails, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("MPI tests (P=%d, %d OpenMP threads): %d cases, %d failures\n%s\n", P,
               omp_get_max_threads(), cases, fails, fails ? "SOME MPI TESTS FAILED" : "ALL MPI TESTS PASSED");
    return fails ? 1 : 0;
}

int main(int argc, char **argv)
{
    int prov;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &prov);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    MPI_Op_create(gp_op, 0, &GP_OP);                  /* 0 = not commutative */

    const char *method = NULL;
    int log2bits = -1, trials = 5, header = 0, test = 0, chain = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) method = argv[++i];
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) log2bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) trials = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-H")) header = 1;
        else if (!strcmp(argv[i], "-T")) test = 1;
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) chain = !strcmp(argv[++i], "chain");
    }
    int rc = 0;
    if (test) { rc = run_tests(); MPI_Finalize(); return rc; }
    int m = !method ? -1 : !strcmp(method, "mpi_scan") ? 0 : !strcmp(method, "mpi_chain") ? 1
          : !strcmp(method, "mpi_chain_omp") ? 2 : !strcmp(method, "mpi_relay") ? 3 : -1;
    if (m < 0 || log2bits < 6 || log2bits > 40) {
        if (rank == 0) fprintf(stderr, "usage: mpi_add -T | -m mpi_scan|mpi_relay|mpi_chain_omp|mpi_chain -b LOG2BITS [-p random|chain] [-r N] [-H]\n");
        MPI_Finalize(); return 1;
    }

    size_t n = (size_t)1 << (log2bits - 6), lo, len;
    block_of(n, &lo, &len);
    limb_t *a = alloc_limbs(len), *b = alloc_limbs(len), *r = alloc_limbs(len), *ref = alloc_limbs(len);
    fill_block(a, b, lo, len, chain, 12345);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < len; i++) { r[i] = 0; ref[i] = 0; }
    limb_t refc = do_chain(ref, a, b, len);           /* reference result, not timed */

    if (header && rank == 0) printf("method,pattern,log2bits,threads,trial,time_s,gbit_s,eff_GBps,verified\n");
    for (int t = -1; t < trials; t++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        limb_t c = (m == 0) ? do_scan(r, a, b, len) : (m == 1) ? do_chain(r, a, b, len)
                 : (m == 2) ? do_chain_omp(r, a, b, len) : do_relay(r, a, b, len);
        MPI_Barrier(MPI_COMM_WORLD);
        double dt = MPI_Wtime() - t0;
        int bad = (check_and_clear(r, ref, len) != len) || (rank == P - 1 && c != refc);
        int anybad = 0;
        MPI_Allreduce(&bad, &anybad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (anybad) { if (rank == 0) fprintf(stderr, "ERROR: %s wrong\n", method); MPI_Abort(MPI_COMM_WORLD, 2); }
        if (t >= 0 && rank == 0)
            printf("%s,%s_r%d,%d,%d,%d,%.9f,%.4f,%.4f,chain\n", method, chain ? "chain" : "random", P,
                   log2bits, P * omp_get_max_threads(), t, dt, n * 64.0 / dt / 1e9, n * 24.0 / dt / 1e9);
    }
    free(a); free(b); free(r); free(ref);
    MPI_Op_free(&GP_OP);
    MPI_Finalize();
    return 0;
}
