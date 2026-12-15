/* bench_gpu.cu - CUDA large-integer adders (Phase 3)
 *   bench_gpu -T                      correctness tests (many sizes, patterns)
 *   bench_gpu -m METHOD -b LOG2BITS [-p random|chain|mixed] [-r TRIALS] [-H]
 *   METHOD: gpu_vadd | gpu_ripple | gpu_cla | gpu_cub
 * Two CSV lines per trial: <method> (kernels only) and <method>_e2e
 * (copy a, b to GPU + kernels + copy r back). threads column = number of SMs.
 * eff_GBps = 24 bytes per limb / time (for e2e this is also the PCIe traffic). */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <omp.h>
extern "C" {
#include "common.h"
#include "adders.h"
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(3); } } while (0)

typedef unsigned long long u64;
#define TPB  256                 /* threads per block      */
#define IPT  4                   /* limbs per thread       */
#define TILE (TPB * IPT)         /* limbs per block        */
#define T2   1024                /* threads of the block-summary scan */

/* ---- the (g, p) operator; hi = more significant ---- */
struct dgp { unsigned char g, p; };
__host__ __device__ __forceinline__ dgp gpc(dgp hi, dgp lo)
{ dgp o; o.g = hi.g | (hi.p & lo.g); o.p = hi.p & lo.p; return o; }
__host__ __device__ __forceinline__ dgp ident() { dgp v; v.g = 0; v.p = 1; return v; }
__device__ __forceinline__ int pk(dgp v) { return v.g | (v.p << 1); }
__device__ __forceinline__ dgp upk(int x) { dgp v; v.g = x & 1; v.p = (x >> 1) & 1; return v; }

/* Kogge-Stone inclusive scan inside one warp with shuffles (lane 0 = least significant) */
__device__ __forceinline__ dgp warp_scan(dgp v)
{
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        dgp o = upk(__shfl_up_sync(0xffffffffu, pk(v), d));
        if (lane >= d) v = gpc(v, o);
    }
    return v;
}

/* Exclusive scan across the threads of a block; *total = whole-block result */
template <int BS>
__device__ dgp block_scan(dgp v, dgp *total)
{
    constexpr int NWB = BS / 32;
    __shared__ int wt[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    dgp inc = warp_scan(v);
    if (lane == 31) wt[wid] = pk(inc);
    __syncthreads();
    if (wid == 0) {                                  /* scan of warp totals */
        dgp w = (lane < NWB) ? upk(wt[lane]) : ident();
        w = warp_scan(w);
        wt[lane] = pk(w);
    }
    __syncthreads();
    dgp wpre = (wid == 0) ? ident() : upk(wt[wid - 1]);
    int prev = __shfl_up_sync(0xffffffffu, pk(inc), 1);
    dgp ex = (lane == 0) ? ident() : upk(prev);
    *total = upk(wt[NWB - 1]);
    return gpc(ex, wpre);
}

/* vector load/store of a thread's 4 limbs (scalar at the ragged end) */
__device__ __forceinline__ void load4(const u64 *x, size_t i, size_t n, u64 v[IPT])
{
    if (i + IPT <= n) {
        ulonglong2 p0 = *reinterpret_cast<const ulonglong2 *>(x + i);
        ulonglong2 p1 = *reinterpret_cast<const ulonglong2 *>(x + i + 2);
        v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
    } else {
        for (int k = 0; k < IPT; k++) v[k] = (i + k < n) ? x[i + k] : 0;
    }
}
__device__ __forceinline__ void store4(u64 *x, size_t i, size_t n, const u64 v[IPT])
{
    if (i + IPT <= n) {
        *reinterpret_cast<ulonglong2 *>(x + i)     = make_ulonglong2(v[0], v[1]);
        *reinterpret_cast<ulonglong2 *>(x + i + 2) = make_ulonglong2(v[2], v[3]);
    } else {
        for (int k = 0; k < IPT; k++) if (i + k < n) x[i + k] = v[k];
    }
}

/* ---- carry-free ceiling ---- */
__global__ void k_vadd(const u64 *a, const u64 *b, u64 *r, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = a[i] + b[i];
}

/* ---- scan of block summaries: one block of T2 threads, each owns a chunk.
 *      In place: bsum[j] becomes the exclusive prefix (carry info of blocks < j). */
__global__ void k_scan_bsum(unsigned char *bsum, size_t m, unsigned char *carry_out)
{
    size_t lo = m * threadIdx.x / T2, hi = m * (threadIdx.x + 1) / T2;
    dgp acc = ident();
    for (size_t j = lo; j < hi; j++) acc = gpc(upk(bsum[j]), acc);
    dgp tot, pre = block_scan<T2>(acc, &tot);
    for (size_t j = lo; j < hi; j++) {
        dgp x = upk(bsum[j]);
        bsum[j] = (unsigned char)pk(pre);
        pre = gpc(x, pre);
    }
    if (threadIdx.x == 0) *carry_out = tot.g;
}

/* ---- carry lookahead: reduce -> scan -> add (reads a, b twice) ---- */
__device__ __forceinline__ dgp sum4(const u64 *va, const u64 *vb, size_t i, size_t n)
{
    dgp acc = ident();
    for (int k = 0; k < IPT; k++) if (i + k < n) {
        u64 s = va[k] + vb[k];
        dgp l; l.g = s < va[k]; l.p = (s == ~0ULL);
        acc = gpc(l, acc);
    }
    return acc;
}
__global__ void k_cla_reduce(const u64 *a, const u64 *b, size_t n, unsigned char *bsum)
{
    size_t i = (size_t)blockIdx.x * TILE + threadIdx.x * IPT;
    u64 va[IPT], vb[IPT];
    load4(a, i, n, va); load4(b, i, n, vb);
    dgp tot;
    block_scan<TPB>(sum4(va, vb, i, n), &tot);
    if (threadIdx.x == 0) bsum[blockIdx.x] = (unsigned char)pk(tot);
}
__global__ void k_cla_add(const u64 *a, const u64 *b, u64 *r, size_t n, const unsigned char *bsum)
{
    size_t i = (size_t)blockIdx.x * TILE + threadIdx.x * IPT;
    u64 va[IPT], vb[IPT], out[IPT];
    load4(a, i, n, va); load4(b, i, n, vb);
    dgp tot, ex = block_scan<TPB>(sum4(va, vb, i, n), &tot);
    unsigned c = gpc(ex, upk(bsum[blockIdx.x])).g;      /* carry into this thread */
    for (int k = 0; k < IPT; k++) if (i + k < n) {
        u64 s = va[k] + vb[k], s2 = s + c;
        c = (s < va[k]) | (s2 < s);
        out[k] = s2;
    }
    store4(r, i, n, out);
}

/* ---- block ripple (speculative): add with carry in 0, then fix up (reads a, b once) ---- */
__global__ void k_rip_local(const u64 *a, const u64 *b, u64 *r, size_t n,
                            unsigned char *tsum, unsigned char *bsum)
{
    size_t i = (size_t)blockIdx.x * TILE + threadIdx.x * IPT;
    u64 va[IPT], vb[IPT], out[IPT];
    load4(a, i, n, va); load4(b, i, n, vb);
    unsigned c = 0; unsigned char all = 1;
    for (int k = 0; k < IPT; k++) if (i + k < n) {
        u64 s = va[k] + vb[k], s2 = s + c;
        c = (s < va[k]) | (s2 < s);
        out[k] = s2;
        all &= (s2 == ~0ULL);
    }
    store4(r, i, n, out);
    dgp t; t.g = c; t.p = all;                 /* empty thread -> (0, 1) identity */
    tsum[(size_t)blockIdx.x * TPB + threadIdx.x] = (unsigned char)pk(t);
    dgp tot;
    block_scan<TPB>(t, &tot);
    if (threadIdx.x == 0) bsum[blockIdx.x] = (unsigned char)pk(tot);
}
__global__ void k_rip_fix(u64 *r, size_t n, const unsigned char *tsum, const unsigned char *bsum)
{
    dgp tot, ex = block_scan<TPB>(upk(tsum[(size_t)blockIdx.x * TPB + threadIdx.x]), &tot);
    if (gpc(ex, upk(bsum[blockIdx.x])).g) {
        size_t i = (size_t)blockIdx.x * TILE + threadIdx.x * IPT;
        for (int k = 0; k < IPT; k++) if (i + k < n) {
            u64 v = r[i + k] + 1;
            r[i + k] = v;
            if (v != 0) break;
        }
    }
}

/* ---- CUB: exclusive scan of per-limb (g, p), then apply ---- */
struct GpOp {              /* CUB calls op(lower prefix, next higher item) */
    __host__ __device__ dgp operator()(const dgp &lo, const dgp &hi) const { return gpc(hi, lo); }
};
struct LimbGp {
    const u64 *a, *b;
    __host__ __device__ dgp operator()(long long i) const
    { u64 s = a[i] + b[i]; dgp v; v.g = s < a[i]; v.p = (s == ~0ULL); return v; }
};
__global__ void k_apply(const u64 *a, const u64 *b, u64 *r, const dgp *c, size_t n, unsigned char *cout)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u64 s = a[i] + b[i], s2 = s + c[i].g;
    r[i] = s2;
    if (i == n - 1) *cout = (s < a[i]) | (s2 < s);
}

/* ---- host side ---- */

/* ---- Step 4: shared-memory block scans over the TPB thread summaries ----
 * ALG 0: Kogge-Stone in shared memory (log2(TPB) rounds, every thread works every round)
 * ALG 1: Brent-Kung in shared memory (up-sweep + down-sweep, ~2 log2(TPB) rounds, O(TPB) work)
 * Same contract as block_scan: returns the exclusive prefix, *total = block total. */
template <int ALG>
__device__ dgp block_scan_smem(dgp v, dgp *total)
{
    __shared__ unsigned char s[TPB];
    int t = threadIdx.x;
    s[t] = (unsigned char)pk(v);
    __syncthreads();
    if (ALG == 0) {
        for (int d = 1; d < TPB; d <<= 1) {
            unsigned char x = s[t];
            if (t >= d) x = (unsigned char)pk(gpc(upk(s[t]), upk(s[t - d])));
            __syncthreads();
            s[t] = x;
            __syncthreads();
        }
    } else {
        for (int d = 1; d < TPB; d <<= 1) {
            if (((t + 1) % (2 * d)) == 0) s[t] = (unsigned char)pk(gpc(upk(s[t]), upk(s[t - d])));
            __syncthreads();
        }
        for (int d = TPB / 2; d >= 1; d >>= 1) {
            if (((t + 1) % (2 * d)) == 0 && t + d < TPB)
                s[t + d] = (unsigned char)pk(gpc(upk(s[t + d]), upk(s[t])));
            __syncthreads();
        }
    }
    dgp ex = (t == 0) ? ident() : upk(s[t - 1]);
    *total = upk(s[TPB - 1]);
    return ex;
}
template <int ALG>
__global__ void k_cla_reduce_s(const u64 *a, const u64 *b, size_t n, unsigned char *bsum)
{
    size_t i = (size_t)blockIdx.x * TILE + threadIdx.x * IPT;
    u64 va[IPT], vb[IPT];
    load4(a, i, n, va); load4(b, i, n, vb);
    dgp tot;
    block_scan_smem<ALG>(sum4(va, vb, i, n), &tot);
    if (threadIdx.x == 0) bsum[blockIdx.x] = (unsigned char)pk(tot);
}
template <int ALG>
__global__ void k_cla_add_s(const u64 *a, const u64 *b, u64 *r, size_t n, const unsigned char *bsum)
{
    size_t i = (size_t)blockIdx.x * TILE + threadIdx.x * IPT;
    u64 va[IPT], vb[IPT], out[IPT];
    load4(a, i, n, va); load4(b, i, n, vb);
    dgp tot, ex = block_scan_smem<ALG>(sum4(va, vb, i, n), &tot);
    unsigned c = gpc(ex, upk(bsum[blockIdx.x])).g;
    for (int k = 0; k < IPT; k++) if (i + k < n) {
        u64 s = va[k] + vb[k], s2 = s + c;
        c = (s < va[k]) | (s2 < s);
        out[k] = s2;
    }
    store4(r, i, n, out);
}

enum { M_VADD, M_RIP, M_CLA, M_CUB, M_CLA_KSS, M_CLA_BK };
static const char *mname[] = { "gpu_vadd", "gpu_ripple", "gpu_cla", "gpu_cub", "gpu_cla_kss", "gpu_cla_bk" };

struct Dev {
    size_t n, nb;
    u64 *a, *b, *r;
    unsigned char *bsum, *tsum, *cout;
    dgp *carr; void *tmp; size_t tmpb;
};

static void dev_alloc(Dev &d, size_t n, int need_cub)
{
    d.n = n; d.nb = (n + TILE - 1) / TILE;
    CK(cudaMalloc(&d.a, n * 8)); CK(cudaMalloc(&d.b, n * 8)); CK(cudaMalloc(&d.r, n * 8));
    CK(cudaMalloc(&d.bsum, d.nb)); CK(cudaMalloc(&d.tsum, d.nb * TPB)); CK(cudaMalloc(&d.cout, 1));
    d.carr = NULL; d.tmp = NULL; d.tmpb = 0;
    if (need_cub) {
        CK(cudaMalloc(&d.carr, n * sizeof(dgp)));
        auto it = thrust::make_transform_iterator(thrust::counting_iterator<long long>(0), LimbGp{d.a, d.b});
        CK(cub::DeviceScan::ExclusiveScan(NULL, d.tmpb, it, d.carr, GpOp(), ident(), (int)n));
        CK(cudaMalloc(&d.tmp, d.tmpb));
    }
}
static void dev_free(Dev &d)
{
    cudaFree(d.a); cudaFree(d.b); cudaFree(d.r); cudaFree(d.bsum); cudaFree(d.tsum);
    cudaFree(d.cout); if (d.carr) cudaFree(d.carr); if (d.tmp) cudaFree(d.tmp);
}

static void run(int m, Dev &d)
{
    size_t n = d.n, nb = d.nb;
    switch (m) {
    case M_VADD:
        k_vadd<<<(unsigned)((n + 255) / 256), 256>>>(d.a, d.b, d.r, n); break;
    case M_RIP:
        k_rip_local<<<(unsigned)nb, TPB>>>(d.a, d.b, d.r, n, d.tsum, d.bsum);
        k_scan_bsum<<<1, T2>>>(d.bsum, nb, d.cout);
        k_rip_fix<<<(unsigned)nb, TPB>>>(d.r, n, d.tsum, d.bsum); break;
    case M_CLA:
        k_cla_reduce<<<(unsigned)nb, TPB>>>(d.a, d.b, n, d.bsum);
        k_scan_bsum<<<1, T2>>>(d.bsum, nb, d.cout);
        k_cla_add<<<(unsigned)nb, TPB>>>(d.a, d.b, d.r, n, d.bsum); break;
    case M_CUB: {
        auto it = thrust::make_transform_iterator(thrust::counting_iterator<long long>(0), LimbGp{d.a, d.b});
        CK(cub::DeviceScan::ExclusiveScan(d.tmp, d.tmpb, it, d.carr, GpOp(), ident(), (int)n));
        k_apply<<<(unsigned)((n + 255) / 256), 256>>>(d.a, d.b, d.r, d.carr, n, d.cout); break; }
    case M_CLA_KSS:
        k_cla_reduce_s<0><<<(unsigned)nb, TPB>>>(d.a, d.b, n, d.bsum);
        k_scan_bsum<<<1, T2>>>(d.bsum, nb, d.cout);
        k_cla_add_s<0><<<(unsigned)nb, TPB>>>(d.a, d.b, d.r, n, d.bsum); break;
    case M_CLA_BK:
        k_cla_reduce_s<1><<<(unsigned)nb, TPB>>>(d.a, d.b, n, d.bsum);
        k_scan_bsum<<<1, T2>>>(d.bsum, nb, d.cout);
        k_cla_add_s<1><<<(unsigned)nb, TPB>>>(d.a, d.b, d.r, n, d.bsum); break;
    }
    CK(cudaGetLastError());
}

static int run_tests(void)
{
    const size_t sizes[] = { 1, 2, 3, 4, 5, 255, 256, 1023, 1024, 1025, 2047, 4096, 100003,
                             1u << 20, (1u << 20) + 7, 3000017, (1u << 22) + 5 };
    int fails = 0, cases = 0;
    for (size_t si = 0; si < sizeof sizes / sizeof sizes[0]; si++) {
        size_t n = sizes[si];
        limb_t *a = alloc_limbs(n), *b = alloc_limbs(n), *r = alloc_limbs(n), *ref = alloc_limbs(n);
        Dev d; dev_alloc(d, n, 1);
        for (int pat = 0; pat < 3; pat++) {
            fill_operands(a, b, n, (enum pattern)pat, 7 + si);
            limb_t rc = add_seq(ref, a, b, n, 0);
            CK(cudaMemcpy(d.a, a, n * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d.b, b, n * 8, cudaMemcpyHostToDevice));
            for (int m = M_RIP; m <= M_CLA_BK; m++) {
                CK(cudaMemset(d.r, 0xAB, n * 8));
                run(m, d);
                CK(cudaDeviceSynchronize());
                unsigned char c = 9;
                CK(cudaMemcpy(r, d.r, n * 8, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&c, d.cout, 1, cudaMemcpyDeviceToHost));
                cases++;
                if (c != rc || first_mismatch(r, ref, n) != n) {
                    printf("FAIL %s n=%zu pat=%d (carry %d vs %d)\n", mname[m], n, pat, c, (int)rc);
                    fails++;
                }
            }
        }
        dev_free(d); free(a); free(b); free(r); free(ref);
    }
    printf("GPU tests: %d cases, %d failures\n%s\n", cases, fails,
           fails ? "SOME GPU TESTS FAILED" : "ALL GPU TESTS PASSED");
    return fails ? 1 : 0;
}

#ifndef NO_MAIN
int main(int argc, char **argv)
{
    const char *method = NULL;
    int log2bits = -1, trials = 5, header = 0, test = 0;
    enum pattern pat = PAT_RANDOM;
    const char *pname = "random";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) method = argv[++i];
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) log2bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) trials = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-H")) header = 1;
        else if (!strcmp(argv[i], "-T")) test = 1;
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) {
            pname = argv[++i];
            pat = !strcmp(pname, "chain") ? PAT_CHAIN : !strcmp(pname, "mixed") ? PAT_MIXED : PAT_RANDOM;
        } else { fprintf(stderr, "bad argument %s\n", argv[i]); return 1; }
    }

    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    int memclk = 0, busw = 0;
    cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&busw, cudaDevAttrGlobalMemoryBusWidth, 0);
    fprintf(stderr, "GPU: %s | %d SMs | %.1f GB | peak DRAM ~%.0f GB/s\n", pr.name,
            pr.multiProcessorCount, pr.totalGlobalMem / 1e9, 2.0 * memclk * 1e3 * (busw / 8) / 1e9);
    if (test) return run_tests();

    int m = -1;
    for (int k = 0; k < 6; k++) if (method && !strcmp(method, mname[k])) m = k;
    if (m < 0 || log2bits < 6 || log2bits > 36 || trials < 1) {
        fprintf(stderr, "usage: bench_gpu -T | -m gpu_vadd|gpu_ripple|gpu_cla|gpu_cub -b LOG2BITS [-p PAT] [-r N] [-H]\n");
        return 1;
    }

    size_t n = (size_t)1 << (log2bits - 6);
    limb_t *a, *b, *r;                                   /* pinned host memory for fast copies */
    CK(cudaMallocHost(&a, n * 8)); CK(cudaMallocHost(&b, n * 8)); CK(cudaMallocHost(&r, n * 8));
    limb_t *ref = alloc_limbs(n);
    fill_operands(a, b, n, pat, 12345);
    limb_t rc = add_seq(ref, a, b, n, 0);
    Dev d; dev_alloc(d, n, m == M_CUB);

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
    if (header) printf("method,pattern,log2bits,threads,trial,time_s,gbit_s,eff_GBps,verified\n");

    for (int k = -1; k < trials; k++) {                  /* k = -1 is the warm-up */
        CK(cudaMemset(d.r, 0, n * 8));
        CK(cudaDeviceSynchronize());
        cudaEventRecord(e0);
        CK(cudaMemcpy(d.a, a, n * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.b, b, n * 8, cudaMemcpyHostToDevice));
        cudaEventRecord(e1);
        run(m, d);
        cudaEventRecord(e2);
        CK(cudaMemcpy(r, d.r, n * 8, cudaMemcpyDeviceToHost));
        cudaEventRecord(e3);
        CK(cudaEventSynchronize(e3));
        float tk, te;
        cudaEventElapsedTime(&tk, e1, e2);
        cudaEventElapsedTime(&te, e0, e3);

        size_t bad;
        if (m == M_VADD) {
            bad = n;
            #pragma omp parallel for schedule(static) reduction(min:bad)
            for (size_t i = 0; i < n; i++) { if (r[i] != a[i] + b[i] && i < bad) bad = i; r[i] = 0; }
        } else {
            unsigned char c = 9;
            CK(cudaMemcpy(&c, d.cout, 1, cudaMemcpyDeviceToHost));
            bad = check_and_clear(r, ref, n);
            if (c != rc) bad = n + 1;
        }
        if (bad != n) { fprintf(stderr, "ERROR: %s wrong (index %zu)\n", mname[m], bad); return 2; }
        if (k < 0) continue;
        double tks = tk / 1e3, tes = te / 1e3;
        printf("%s,%s,%d,%d,%d,%.9f,%.4f,%.4f,seq\n", mname[m], pname, log2bits,
               pr.multiProcessorCount, k, tks, n * 64.0 / tks / 1e9, n * 24.0 / tks / 1e9);
        printf("%s_e2e,%s,%d,%d,%d,%.9f,%.4f,%.4f,seq\n", mname[m], pname, log2bits,
               pr.multiProcessorCount, k, tes, n * 64.0 / tes / 1e9, n * 24.0 / tes / 1e9);
    }
    dev_free(d); cudaFreeHost(a); cudaFreeHost(b); cudaFreeHost(r); free(ref);
    return 0;
}
#endif
