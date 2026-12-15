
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

