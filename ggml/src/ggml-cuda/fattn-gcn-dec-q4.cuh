#pragma once

#include "common.cuh"

// gfx906 single-token flash attention for head size 128, 3 Q heads per K/V head, q4_0 K/V, an F16 mask (one row, shared or one per Q head) and optional sinks.
// Returns false (and does nothing) when the op is not that case; GGML_CUDA_NO_GCN_FA_DEC_Q4=1 turns it off.
bool ggml_cuda_gcn_fa_dec_q4(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
