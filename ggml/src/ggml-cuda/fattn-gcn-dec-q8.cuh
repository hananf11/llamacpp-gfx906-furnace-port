#pragma once

#include "common.cuh"

// gfx906 single-token flash attention for head size 256, 6 Q heads per K/V head (Qwen3.5/3.8-27B class: 24 Q heads, 4 K/V heads), q8_0 K/V, a shared F16 mask row and optional sinks.
// Returns false (and does nothing) when the op is not that case; GGML_CUDA_NO_GCN_FA_DEC_Q8=1 turns it off.
bool ggml_cuda_gcn_fa_dec_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
