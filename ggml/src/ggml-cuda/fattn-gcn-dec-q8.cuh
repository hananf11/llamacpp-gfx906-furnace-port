#pragma once

#include "common.cuh"

// gfx906 single-token flash attention for head size 256, 6 or 8 Q heads per K/V head (6: Qwen3.5/3.8-27B class, 24 Q / 4 K-V heads; 8: Tiel-35B-A3B class, 16 Q / 2 K-V heads),
// q8_0 K/V, a shared F16 mask row and optional sinks.
// Returns false (and does nothing) when the op is not that case; GGML_CUDA_NO_GCN_FA_DEC_Q8=1 turns the whole path off,
// GGML_CUDA_NO_GCN_FA_DEC_Q8_G8=1 turns off only the 8:1 variant (for A/B).
bool ggml_cuda_gcn_fa_dec_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
