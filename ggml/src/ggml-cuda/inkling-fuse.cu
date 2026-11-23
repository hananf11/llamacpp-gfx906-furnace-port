// Inkling 2 decode fusions (furnace port). Each replaces a chain of tiny element-wise kernels with one launch.
//
// clip: llama_model_inkling2::graph::clip()
//   [MUL(x, s)] -> SQR -> SUM_ROWS -> SQRT -> SCALE(1, eps) -> FILL(t) -> DIV -> CLAMP(0, 1) -> MUL(cur, factor)
//   out = cur * clamp(t / (sqrt(sum(cur^2)) + eps), 0, 1), cur = x (* s)
#include "inkling-fuse.cuh"

template <int block>
static __global__ void k_inkling_clip(const float * __restrict__ x, const float * __restrict__ s, float * __restrict__ dst,
        const int ne0, const int64_t nrows_s, const float eps_mul, const float eps_add, const float t, const float lo, const float hi) {
    const int64_t row = blockIdx.x;
    const float * xr = x + row*ne0;
    const float * sr = s ? s + (row % nrows_s)*ne0 : nullptr;
    float * dr = dst + row*ne0;

    float v[(1024 + block - 1)/block];
    float acc = 0.0f;
    int n = 0;
    for (int i = threadIdx.x; i < ne0; i += block, ++n) {
        float a = xr[i];
        if (sr) {
            a *= sr[i];
        }
        v[n] = a;
        acc += a*a;
    }
    acc = warp_reduce_sum<block>(acc);

    const float norm   = sqrtf(acc)*eps_mul + eps_add;
    const float factor = fminf(fmaxf(t/norm, lo), hi);

    n = 0;
    for (int i = threadIdx.x; i < ne0; i += block, ++n) {
        dr[i] = v[n]*factor;
    }
}

void ggml_cuda_inkling_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * s, ggml_tensor * dst,
        float eps_mul, float eps_add, float t, float lo, float hi) {
    const int     ne0   = (int) x->ne[0];
    const int64_t nrows = ggml_nrows(x);
    const int64_t nrs   = s ? ggml_nrows(s) : 1;
    GGML_ASSERT(ne0 <= 1024);
    const float * sd = s ? (const float *) s->data : nullptr;
    k_inkling_clip<WARP_SIZE><<<nrows, WARP_SIZE, 0, ctx.stream()>>>((const float *) x->data, sd, (float *) dst->data,
        ne0, nrs, eps_mul, eps_add, t, lo, hi);
}

// situ: out = beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb); g, u strided views (rows contiguous), out contiguous
static __global__ void k_inkling_situ(const char * __restrict__ g, const char * __restrict__ u, float * __restrict__ dst,
        const int ne0, const int ne1, const int64_t gnb1, const int64_t gnb2, const int64_t unb1, const int64_t unb2,
        const float ib, const float b, const float ilb, const float lb, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t r  = i / ne0;
    const int64_t i1 = r % ne1;
    const int64_t i2 = r / ne1;
    const float gv = ((const float *) (g + i1*gnb1 + i2*gnb2))[i0];
    const float uv = ((const float *) (u + i1*unb1 + i2*unb2))[i0];
    const float act = b*tanhf(gv*ib) * (1.0f/(1.0f + expf(-gv)));
    const float up  = lb > 0.0f ? lb*tanhf(uv*ilb) : uv;
    dst[i] = act*up;
}

void ggml_cuda_inkling_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * g, const ggml_tensor * u, ggml_tensor * dst,
        float ib, float b, float ilb, float lb) {
    const int64_t n = ggml_nelements(dst);
    const int block = 256;
    k_inkling_situ<<<(n + block - 1)/block, block, 0, ctx.stream()>>>((const char *) g->data, (const char *) u->data, (float *) dst->data,
        (int) dst->ne[0], (int) dst->ne[1], g->nb[1], g->nb[2], u->nb[1], u->nb[2], ib, b, ilb, lb, n);
}
