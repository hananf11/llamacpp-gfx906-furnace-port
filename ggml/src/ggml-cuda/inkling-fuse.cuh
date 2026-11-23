#pragma once
#include "common.cuh"

// out = x(*s) * clamp(t / (sqrt(sum((x*s)^2))*eps_mul + eps_add), lo, hi) per row; x, s, dst contiguous F32; s rows broadcast
void ggml_cuda_inkling_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * s, ggml_tensor * dst,
        float eps_mul, float eps_add, float t, float lo, float hi);

// out = b*tanh(g*ib)*sigmoid(g) * (lb > 0 ? lb*tanh(u*ilb) : u); g, u F32 views with contiguous rows (ne3 == 1)
void ggml_cuda_inkling_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * g, const ggml_tensor * u, ggml_tensor * dst,
        float ib, float b, float ilb, float lb);
