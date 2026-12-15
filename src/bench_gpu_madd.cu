/* bench_gpu_madd.cu - multi-operand addition on the GPU (Phase 4b)
 *   bench_gpu_madd -T                 correctness tests
 *   bench_gpu_madd -m gpu_madd_repeated|gpu_madd_word -b LOG2BITS -k K [-p random|max] [-r N] [-H]
 * gpu_madd_repeated : k-1 additions with the gpu_ripple adder (ping-pong buffers)
 * gpu_madd_word     : word-level carry save: one kernel sums every column (128-bit, no
 *                     carries between columns) -> (L, H), then one gpu_ripple add L + H
 * Two CSV lines per trial: <method> (kernels only) and <method>_e2e (copy k operands to
 * the GPU + kernels + copy result back). Every trial checked vs madd_seq_column. */
#define NO_MAIN
#include "bench_gpu.cu"
extern "C" {
#include "madd.h"
}

__global__ void k_colsum(const u64 *const *xs, int k, size_t W, u64 *L, u64 *H)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= W) return;
    u64 lo = 0, hi = 0;
    for (int j = 0; j < k; j++) { u64 v = xs[j][i]; lo += v; hi += (lo < v); }
    L[i] = lo;
    if (i + 1 < W) H[i + 1] = hi;
    if (i == 0) H[0] = 0;
}

struct MDev { int k; size_t W; u64 **dx; u64 **dxp; Dev d; };

static void madd_dev_alloc(MDev &m, int k, size_t W)
{
    m.k = k; m.W = W;
    m.dx = (u64 **)malloc(k * sizeof(u64 *));
    for (int j = 0; j < k; j++) CK(cudaMalloc(&m.dx[j], W * 8));
    CK(cudaMalloc(&m.dxp, k * sizeof(u64 *)));
    CK(cudaMemcpy(m.dxp, m.dx, k * sizeof(u64 *), cudaMemcpyHostToDevice));
    dev_alloc(m.d, W, 0);
}
static void madd_dev_free(MDev &m)
{
    for (int j = 0; j < m.k; j++) cudaFree(m.dx[j]);
    cudaFree(m.dxp); free(m.dx); dev_free(m.d);
}

/* method 0 = repeated, 1 = word; returns the device buffer holding the result */
static u64 *run_madd(int method, MDev &m)
{
    Dev e = m.d;
    size_t W = m.W;
    if (method == 0) {
        if (m.k == 1) { CK(cudaMemcpy(m.d.r, m.dx[0], W * 8, cudaMemcpyDeviceToDevice)); return m.d.r; }
        u64 *cur = m.d.r, *oth = m.d.a;
        e.a = m.dx[0]; e.b = m.dx[1]; e.r = cur;
        run(M_RIP, e);
        for (int j = 2; j < m.k; j++) {
            e.a = cur; e.b = m.dx[j]; e.r = oth;
            run(M_RIP, e);
            u64 *t = cur; cur = oth; oth = t;
        }
        return cur;
    }
    u64 *L = m.d.a, *H = m.d.b;
    k_colsum<<<(unsigned)((W + 255) / 256), 256>>>(m.dxp, m.k, W, L, H);
    CK(cudaGetLastError());
    e.a = L; e.b = H; e.r = m.d.r;
    run(M_RIP, e);
    return m.d.r;
}

static int madd_tests(void)
{
    const int ks[] = { 1, 2, 3, 5, 16, 33 };
    const size_t ns[] = { 1, 2, 3, 1023, 1024, 1025, 100003, (1u << 20) + 3 };
    const char *nm[] = { "gpu_madd_repeated", "gpu_madd_word" };
    int fails = 0, cases = 0;
    for (int ki = 0; ki < 6; ki++) for (int ni = 0; ni < 8; ni++) for (int pat = 0; pat < 2; pat++) {
        int k = ks[ki];
        size_t W = ns[ni] + 1;
        limb_t **x = (limb_t **)malloc(k * sizeof(limb_t *));
        for (int j = 0; j < k; j++) x[j] = alloc_limbs(W);
        madd_fill(x, k, W, pat, 500 + ki * 17 + ni);
        limb_t *ref = alloc_limbs(W), *r = alloc_limbs(W);
        madd_seq_column(ref, x, k, W);
        MDev m; madd_dev_alloc(m, k, W);
        for (int j = 0; j < k; j++) CK(cudaMemcpy(m.dx[j], x[j], W * 8, cudaMemcpyHostToDevice));
        for (int meth = 0; meth < 2; meth++) {
            CK(cudaMemset(m.d.r, 0xAB, W * 8)); CK(cudaMemset(m.d.a, 0xAB, W * 8));
            u64 *res = run_madd(meth, m);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(r, res, W * 8, cudaMemcpyDeviceToHost));
            cases++;
            if (first_mismatch(r, ref, W) != W) {
                printf("FAIL %s k=%d n=%zu pat=%d\n", nm[meth], k, W - 1, pat);
                fails++;
            }
        }
        madd_dev_free(m);
        for (int j = 0; j < k; j++) free(x[j]);
        free(x); free(ref); free(r);
    }
    printf("GPU multi-operand tests: %d cases, %d failures\n%s\n", cases, fails,
           fails ? "SOME GPU MADD TESTS FAILED" : "ALL GPU MADD TESTS PASSED");
    return fails ? 1 : 0;
}

int main(int argc, char **argv)
{
    const char *method = NULL;
    int log2bits = -1, k = 0, trials = 5, header = 0, test = 0, maxpat = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) method = argv[++i];
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) log2bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) trials = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-H")) header = 1;
        else if (!strcmp(argv[i], "-T")) test = 1;
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) maxpat = !strcmp(argv[++i], "max");
        else { fprintf(stderr, "bad argument %s\n", argv[i]); return 1; }
    }
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    fprintf(stderr, "GPU: %s | %d SMs | %.1f GB\n", pr.name, pr.multiProcessorCount, pr.totalGlobalMem / 1e9);
    if (test) return madd_tests();

    int meth = !method ? -1 : !strcmp(method, "gpu_madd_repeated") ? 0 : !strcmp(method, "gpu_madd_word") ? 1 : -1;
    if (meth < 0 || log2bits < 6 || log2bits > 34 || k < 1 || trials < 1) {
        fprintf(stderr, "usage: bench_gpu_madd -T | -m gpu_madd_repeated|gpu_madd_word -b LOG2BITS -k K [-p random|max] [-r N] [-H]\n");
        return 1;
    }
    size_t n = (size_t)1 << (log2bits - 6), W = n + 1;
    limb_t **x = (limb_t **)malloc(k * sizeof(limb_t *));
    for (int j = 0; j < k; j++) CK(cudaMallocHost(&x[j], W * 8));
    limb_t *r; CK(cudaMallocHost(&r, W * 8));
    limb_t *ref = alloc_limbs(W);
    madd_fill(x, k, W, maxpat, 12345);
    madd_seq_column(ref, x, k, W);
    MDev m; madd_dev_alloc(m, k, W);

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
    if (header) printf("method,pattern,log2bits,threads,trial,time_s,gbit_s,eff_GBps,verified\n");
    for (int t = -1; t < trials; t++) {
        CK(cudaMemset(m.d.r, 0, W * 8)); CK(cudaMemset(m.d.a, 0, W * 8));
        CK(cudaDeviceSynchronize());
        cudaEventRecord(e0);
        for (int j = 0; j < k; j++) CK(cudaMemcpy(m.dx[j], x[j], W * 8, cudaMemcpyHostToDevice));
        cudaEventRecord(e1);
        u64 *res = run_madd(meth, m);
        cudaEventRecord(e2);
        CK(cudaMemcpy(r, res, W * 8, cudaMemcpyDeviceToHost));
        cudaEventRecord(e3);
        CK(cudaEventSynchronize(e3));
        float tk, te;
        cudaEventElapsedTime(&tk, e1, e2);
        cudaEventElapsedTime(&te, e0, e3);
        size_t bad = check_and_clear(r, ref, W);
        if (bad != W) { fprintf(stderr, "ERROR: %s wrong at limb %zu\n", method, bad); return 2; }
        if (t < 0) continue;
        double tks = tk / 1e3, tes = te / 1e3;
        const char *pn = maxpat ? "max" : "random";
        printf("%s,%s_k%d,%d,%d,%d,%.9f,%.4f,%.4f,colseq\n", method, pn, k, log2bits, pr.multiProcessorCount,
               t, tks, (double)k * n * 64.0 / tks / 1e9, (double)(k + 1) * n * 8.0 / tks / 1e9);
        printf("%s_e2e,%s_k%d,%d,%d,%d,%.9f,%.4f,%.4f,colseq\n", method, pn, k, log2bits, pr.multiProcessorCount,
               t, tes, (double)k * n * 64.0 / tes / 1e9, (double)(k + 1) * n * 8.0 / tes / 1e9);
    }
    madd_dev_free(m);
    for (int j = 0; j < k; j++) cudaFreeHost(x[j]);
    free(x); cudaFreeHost(r); free(ref);
    return 0;
}
