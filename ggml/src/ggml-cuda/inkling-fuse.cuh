#pragma once
#include "common.cuh"

// out = x(*s) * clamp(t / (sqrt(sum((x*s)^2))*eps_mul + eps_add), lo, hi) per row; x, s, dst contiguous F32; s rows broadcast
void ggml_cuda_inkling_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * s, ggml_tensor * dst,
        float eps_mul, float eps_add, float t, float lo, float hi);

// out = b*tanh(g*ib)*sigmoid(g) * (lb > 0 ? lb*tanh(u*ilb) : u); g, u F32 views with contiguous rows (ne3 == 1)
void ggml_cuda_inkling_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * g, const ggml_tensor * u, ggml_tensor * dst,
        float ib, float b, float ilb, float lb);

#define INKLING_MIX_MAX_R 8
#define INKLING_MIX_MAX_Q 4
struct inkling_mix_args {
    const float * src[INKLING_MIX_MAX_R]; // state rows, in concat order
    int64_t       ss[INKLING_MIX_MAX_R];  // token stride of each source, in floats
    int           R, nq, ne0;
    const float * query;                  // [ne0, nq]
    int64_t       qs1;                    // row stride of query, in floats
    float       * dst;                    // [ne0, nq, n_tokens]
    int64_t       ds1, ds2;
    float         kq, eps;
};
void ggml_cuda_inkling_mix(ggml_backend_cuda_context & ctx, const inkling_mix_args & a, int n_tokens);

// out = p + sgn*tanh(a)*x, all contiguous F32 of the same shape
void ggml_cuda_inkling_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * x, const ggml_tensor * p,
        ggml_tensor * dst, float sgn);

// out[kv,t,h] (F16) = tab[pos[kv,t], h, t] - sink[0,h,t] + mask[kv,t]; tab F32 [B,H,T] contiguous, sink F32 [1,H,T], pos I32, mask F16
void ggml_cuda_inkling_relmask(ggml_backend_cuda_context & ctx, const ggml_tensor * tab, const ggml_tensor * sink, const ggml_tensor * pos,
        const ggml_tensor * mask, ggml_tensor * dst);

// out = (cur + ssm_conv(x, w))*scale + bias; x [K-1+T, C, B] (rows contiguous), w [K, C], cur [C, T, B] (rows contiguous), out contiguous
void ggml_cuda_inkling_conv_tail(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * cur,
        int64_t cnb1, int64_t cnb2, ggml_tensor * dst, float scale, float bias);

// dynamic-tap conv: x [K-1+T, C, B], w [K, C], cur [C, T, B] (strides cnb1/cnb2), dyn [K, n_heads, T*B] contiguous rows, cph = C/n_heads
void ggml_cuda_inkling_conv_dyn(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * cur,
        int64_t cnb1, int64_t cnb2, const ggml_tensor * dyn, int cph, ggml_tensor * dst, float scale);

// dst[o, t] = <w[o, :n], rms_norm(a_t)> + <w[o, n:], rms_norm(m_t)>; a, m F32 [n, T] (rows contiguous), w F32 [2n, N], dst [N, T]
void ggml_cuda_inkling_ctrl_down(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * m, const ggml_tensor * w,
        ggml_tensor * dst, float eps);
