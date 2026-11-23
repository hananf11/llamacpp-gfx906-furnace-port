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
