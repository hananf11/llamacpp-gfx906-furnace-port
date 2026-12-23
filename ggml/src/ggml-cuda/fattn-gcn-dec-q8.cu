// Single-token flash attention ("flash decoding") for gfx906 (Radeon VII, MI50, MI60; GCN5, wave64), q8_0 K, q8_0 or q4_0 V, head size 256, 6 or 8 Q heads per K/V head (G is a template argument).
//
// Same structure as fattn-gcn-dec-q4.cu (itself after the q8_0 head-size-128 kernel of HerRei/gfx906-decode-kernels, MIT): grid (chunks, K/V heads), each workgroup takes
// `tiles` x NT keys for all G Q heads of one K/V head so K and V are read once; a second kernel merges the chunks and adds the sinks. What is different here:
//   * D = 256: a q8_0 row is 8 blocks = 272 bytes (68 words per lane for K), G = 6 (Qwen3.8-27B) or 8 (Tiel-35B-A3B) heads;
//   * V: 16 lanes per row, a lane takes 16 values (half a block), so the per-lane work matches the head-size-128 kernel;
//   * the V accumulators are float (16 x G per lane, 96 at G=6): a half accumulator can overflow over 100k+ keys;
//   * the mask is one row shared by all heads (this model builds one), sinks are optional.
//
//   1. Q of the 6 heads is quantized to int8 per 32 values into LDS (softmax scale folded in).
//   2. Per tile each lane reads one key's 272-byte row and computes its 6 scores with dp4a (q8_0 x int8); the next tile's rows load during steps 3 and 4.
//   3. Online softmax: tile max and sum per head (wave shuffles + LDS), running max and sum, accumulators rescaled.
//   4. V: 16 lanes per row, 4 rows of loads in flight.
//   5. Each chunk writes its partial output and (max, sum); a second kernel combines them and adds the sinks.
#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-gcn-dec-q8.cuh"
#include <algorithm>

#define Q8D_D   256
#define Q8D_G   6                   // default G (the template argument is what counts)
#define Q8D_NB  (Q8D_D/32)          // q8_0 blocks per row
#define Q8D_ROW (Q8D_NB*34)         // bytes per q8_0 row = 272

typedef uint32_t q8d_u32x4 __attribute__((ext_vector_type(4), aligned(4)));

#define Q8D_VROW_Q8  (Q8D_NB*34)        // bytes per q8_0 V row = 272
#define Q8D_VROW_Q4  (Q8D_NB*18)        // bytes per q4_0 V row = 144

template <int NT, int G, bool VQ4>   // threads per workgroup = keys per tile; G = Q heads per K/V head (6 or 8); VQ4 = V is q4_0 (K is always q8_0)
static __global__ void __launch_bounds__(NT, 1) q8d_split(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const half * __restrict__ mask,
        float * __restrict__ part, float2 * __restrict__ meta, const float scale, const int n_kv, const int n_head,
        const int nb02, const int nb11, const int nb12, const int nb21, const int nb22, const int tiles) {
#if defined(GCN)
    constexpr int D = Q8D_D, NB = Q8D_NB, NW = NT/64;
    const int chunk = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int head0 = kvh*G;
    const int tid   = threadIdx.x;
    const int lane  = tid & 63;
    const int wave  = tid >> 6;
    const int k0    = chunk*tiles*NT;            // first key of this workgroup's chunk

    __shared__ int    q_i[G][D/4];       // Q as int8 x4, scale folded in
    __shared__ float  q_d[G][NB];
    __shared__ int8_t q_b[G][D];
    __shared__ float  p_s[G][NT];
    __shared__ float  red[G][NW];
    __shared__ float  acc_s[NW][G][D];

    // 1. quantize Q once per workgroup (each 32-value block sits in 32 consecutive lanes)
    for (int i = tid; i < G*D; i += NT) {
        const int g = i / D, dd = i % D;
        const float v = ((const float *) (Q + (size_t) (head0 + g)*nb02))[dd]*scale;
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        const float d = amax/127.0f;
        q_b[g][dd] = (int8_t) (d > 0.0f ? __float2int_rn(v/d) : 0);
        if ((dd & 31) == 0) q_d[g][dd >> 5] = d;
    }
    __syncthreads();
    for (int i = tid; i < G*D/4; i += NT) {
        const int g = i / (D/4), j = i % (D/4);
        q_i[g][j] = *(const int *) &q_b[g][4*j];
    }
    __syncthreads();

    // V mapping: 16 values of a row per lane (half a block), 16 lanes per row, RG rows at a time
    //   q8_0: lane reads the fp16 scale at 34*vb and 16 int8 values at 34*vb + 2 + 16*hb (a 20-byte window, 5 words)
    //   q4_0: lane reads the fp16 scale at 18*vb and 16 nibbles at 18*vb + 2 + 8*hb (a 10-byte window, 3 words)
    constexpr int RG  = NT/16;
    constexpr int RPL = NT/RG;
    constexpr int VB  = 4;                   // rows whose loads are in flight together
    const int l16 = tid & 15, rg = tid >> 4;
    const int vb = l16 >> 1, hb = l16 & 1;
    const int qbyte = VQ4 ? 18*vb + 2 + 8*hb : 34*vb + 2 + 16*hb;
    const int qal   = qbyte & ~3;
    const bool qsh  = (qbyte & 3) != 0;

    float m_run[G], l_run[G];
    float acc[G][16];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_run[g] = -INFINITY; l_run[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[g][i] = 0.0f;
    }

    // K of one tile: the mask and the row, loaded together
    uint32_t w[Q8D_ROW/4];
    half mh = __float2half(0.0f);
    bool in_range = false;
    auto load_k = [&](const int t) {
        const int k  = k0 + t*NT + tid;
        in_range     = k < n_kv;
        const int kc = in_range ? k : n_kv - 1;
        mh = mask[kc];
        const uint32_t * row = (const uint32_t *) (K + (size_t) kc*nb11 + (size_t) kvh*nb12);   // 4-byte aligned
#pragma unroll
        for (int i = 0; i < Q8D_ROW/16; ++i) {
            const q8d_u32x4 v4 = *(const q8d_u32x4 *) (row + 4*i);
            w[4*i] = v4.x; w[4*i + 1] = v4.y; w[4*i + 2] = v4.z; w[4*i + 3] = v4.w;
        }
    };
    load_k(0);

    for (int t = 0; t < tiles; ++t) {
        const int kt = k0 + t*NT;            // first key of the tile (uniform)
        if (kt >= n_kv) {
            break;
        }
        // 2. scores of this lane's key
        float s[G];
        const float mf = __half2float(mh);
        const bool valid = in_range && mf > -INFINITY && mf > -65000.0f;
        if (valid) {
            float sc[G] = {};
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const int  wi  = (34*b) / 4;
                const bool off = (34*b) % 4 != 0;
                const uint16_t dh = off ? (uint16_t) (w[wi] >> 16) : (uint16_t) (w[wi] & 0xFFFF);
                const float dkb = __half2float(*(const half *) &dh);
                int si[G] = {};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int qk = off ? (int) w[wi + 1 + j] : (int) __builtin_amdgcn_alignbyte(w[wi + 1 + j], w[wi + j], 2);
#pragma unroll
                    for (int g = 0; g < G; ++g) si[g] = ggml_cuda_dp4a(qk, q_i[g][8*b + j], si[g]);
                }
#pragma unroll
                for (int g = 0; g < G; ++g) sc[g] += dkb*q_d[g][b]*(float) si[g];
            }
#pragma unroll
            for (int g = 0; g < G; ++g) s[g] = sc[g] + mf;
        } else {
#pragma unroll
            for (int g = 0; g < G; ++g) s[g] = -INFINITY;
        }
        // the next tile's K is in flight while this tile does its softmax and V
        if (t + 1 < tiles && kt + NT < n_kv) {
            load_k(t + 1);
        }

        // 3. online softmax over the tiles
        float mt[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float v = s[g];
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
            if (lane == 0) red[g][wave] = v;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float v = red[g][0];
#pragma unroll
            for (int w2 = 1; w2 < NW; ++w2) v = fmaxf(v, red[g][w2]);
            mt[g] = v;
        }
        __syncthreads();
        float corr[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float m_new = fmaxf(m_run[g], mt[g]);
            corr[g] = m_run[g] == -INFINITY ? 0.0f : expf(m_run[g] - m_new);
            m_run[g] = m_new;
            const float p = valid && m_new > -INFINITY ? expf(s[g] - m_new) : 0.0f;
            p_s[g][tid] = p;
            float v = p;
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
            if (lane == 0) red[g][wave] = v;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float v = 0.0f;
#pragma unroll
            for (int w2 = 0; w2 < NW; ++w2) v += red[g][w2];
            l_run[g] = l_run[g]*corr[g] + v;
#pragma unroll
            for (int i = 0; i < 16; ++i) acc[g][i] *= corr[g];
        }

        // 4. V of this tile
        const int k_end = min(NT, n_kv - kt);
        const char * vbase = V + (size_t) kt*nb21 + (size_t) kvh*nb22;
#pragma unroll
        for (int u0 = 0; u0 < RPL; u0 += VB) {
            uint32_t ww[VB][5];
            float    dv[VB];
#pragma unroll
            for (int u = 0; u < VB; ++u) {
                const int kk = min(rg + (u0 + u)*RG, k_end - 1);
                const char * vr = vbase + (size_t) kk*nb21;
                const q8d_u32x4 w4 = *(const q8d_u32x4 *) (vr + qal);
                ww[u][0] = w4.x; ww[u][1] = w4.y; ww[u][2] = w4.z; ww[u][3] = w4.w;
                ww[u][4] = (!VQ4 && qsh) ? *(const uint32_t *) (vr + qal + 16) : 0u;   // only the q8_0 lanes 2 bytes off a word need the fifth word (and it may lie past the row)
                dv[u] = __half2float(*(const half *) (vr + (VQ4 ? 18 : 34)*vb));
            }
#pragma unroll
            for (int u = 0; u < VB; ++u) {
                const int kk = rg + (u0 + u)*RG;
                if (kk >= k_end) break;
                float pg[G];
                bool any = false;
#pragma unroll
                for (int g = 0; g < G; ++g) { pg[g] = p_s[g][kk]; any |= pg[g] != 0.0f; }
                if (!any) continue;
                if (VQ4) {
                    // q4_0: byte j of the window holds values 2j (low nibble) and 2j+1 (high nibble) of the lane's 16; value = d*(nibble - 8)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {           // 2 words = 8 bytes = 16 values
                        const uint32_t q = qsh ? __builtin_amdgcn_alignbyte(ww[u][j + 1], ww[u][j], 2) : ww[u][j];
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int b = 4*j + c;          // byte within the window
                            const float vlo = dv[u]*((float) ( (q >> (4*c))     & 0xF) - 8.0f);
                            const float vhi = dv[u]*((float) (((q >> (4*c + 4)) & 0xF)) - 8.0f);
#pragma unroll
                            for (int g = 0; g < G; ++g) {
                                acc[g][8*hb + 2*b]     = fmaf(pg[g], vlo, acc[g][8*hb + 2*b]);
                                acc[g][8*hb + 2*b + 1] = fmaf(pg[g], vhi, acc[g][8*hb + 2*b + 1]);
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t q = qsh ? __builtin_amdgcn_alignbyte(ww[u][j + 1], ww[u][j], 2) : ww[u][j];
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float x = dv[u]*(float) (int8_t) (q >> (8*c));
#pragma unroll
                            for (int g = 0; g < G; ++g) acc[g][4*j + c] = fmaf(pg[g], x, acc[g][4*j + c]);
                        }
                    }
                }
            }
        }
        __syncthreads();                         // p_s and red are reused by the next tile
    }

    // 5. sum the row groups (lane bits 4 and 5 within a wave, then the waves in LDS) and write this chunk's partial result
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = acc[g][i];
            v += __shfl_xor(v, 16, 64);
            v += __shfl_xor(v, 32, 64);
            if (lane < 16) acc_s[wave][g][32*vb + 16*hb + i] = v;
        }
    __syncthreads();
    for (int i = tid; i < G*D; i += NT) {
        const int g = i / D, d = i % D;
        float v = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < NW; ++w2) v += acc_s[w2][g][d];
        part[((size_t) chunk*n_head + head0 + g)*D + d] = v;
    }
    if (tid < G) {
        meta[(size_t) chunk*n_head + head0 + tid] = make_float2(m_run[tid], l_run[tid]);
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, part, meta, scale, n_kv, n_head, nb02, nb11, nb12, nb21, nb22, tiles);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

// combine the splits of every head; dst[head*D + d] (one token, one sequence)
static __global__ void __launch_bounds__(Q8D_D, 1) q8d_combine(
        const float * __restrict__ part, const float2 * __restrict__ meta, const float * __restrict__ sinks,
        float * __restrict__ dst, const int n_split, const int n_head) {
    const int h = blockIdx.x, d = threadIdx.x;
    float M = sinks ? sinks[h] : -INFINITY;
    for (int s = 0; s < n_split; ++s) M = fmaxf(M, meta[(size_t) s*n_head + h].x);
    float L = sinks ? expf(sinks[h] - M) : 0.0f, O = 0.0f;
    if (M > -INFINITY) {
        for (int s = 0; s < n_split; ++s) {
            const float2 ml = meta[(size_t) s*n_head + h];
            if (ml.x == -INFINITY) continue;
            const float w = expf(ml.x - M);
            L += w*ml.y;
            O += w*part[((size_t) s*n_head + h)*Q8D_D + d];
        }
    }
    dst[(size_t) h*Q8D_D + d] = L > 0.0f ? O/L : 0.0f;
}

bool ggml_cuda_gcn_fa_dec_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool on    = getenv("GGML_CUDA_NO_GCN_FA_DEC_Q8")    == nullptr;
    static const bool on_g8 = getenv("GGML_CUDA_NO_GCN_FA_DEC_Q8_G8") == nullptr;   // A/B switch for the 8:1 variant
    static const bool on_v4 = getenv("GGML_CUDA_NO_GCN_FA_DEC_Q8_VQ4") == nullptr;  // A/B switch for the q4_0-V variant
    static const int  nt = [] { const char * e = getenv("GGML_CUDA_GCN_FA_DEC_Q8_NT"); return e ? atoi(e) : 256; }();
    if (!on) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_GCN(cc)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3], * sinks = dst->src[4];
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    const bool vq4 = V->type == GGML_TYPE_Q4_0;   // K is always q8_0; V may be q8_0 (original) or q4_0 (Qwen4's KV: K q8_0 / V q4_0)
    const bool ok = Q->type == GGML_TYPE_F32 && Q->ne[0] == Q8D_D && Q->ne[1] == 1 && Q->ne[3] == 1 && Q->nb[0] == sizeof(float) &&
        K->type == GGML_TYPE_Q8_0 && (V->type == GGML_TYPE_Q8_0 || V->type == GGML_TYPE_Q4_0) && K->ne[0] == Q8D_D && V->ne[0] == Q8D_D &&
        K->ne[2] > 0 && (Q->ne[2] == 6*K->ne[2] || Q->ne[2] == 8*K->ne[2]) && V->ne[2] == K->ne[2] && K->ne[3] == 1 && V->ne[3] == 1 &&
        K->nb[0] == sizeof(block_q8_0) && V->nb[0] == (vq4 ? sizeof(block_q4_0) : sizeof(block_q8_0)) &&
        K->nb[1] % 4 == 0 && K->nb[2] % 4 == 0 && V->nb[1] % 4 == 0 && V->nb[2] % 4 == 0 &&
        mask && mask->type == GGML_TYPE_F16 && mask->ne[2] == 1 && mask->ne[3] == 1 && mask->ne[0] >= K->ne[1] &&
        max_bias == 0.0f && softcap == 0.0f && (!sinks || sinks->type == GGML_TYPE_F32) && !dst->src[5] && !ggml_flash_attn_ext_has_indexed_bias(dst) &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && (nt == 128 || nt == 256);
    if (!ok) {
        return false;
    }
    const int n_kv   = K->ne[1];
    const int n_head = Q->ne[2];
    const int gqa    = n_head/K->ne[2];
    if (gqa == 8 && !on_g8) {
        return false;
    }
    if (vq4 && !on_v4) {
        return false;
    }
    // below this the generic vector kernel is as fast
    static const int min_kv = [] { const char * e = getenv("GGML_CUDA_GCN_FA_DEC_Q8_MIN_KV"); return e ? atoi(e) : 2048; }();
    if (n_kv < min_kv) {
        return false;
    }
    static const int tiles_env = [] { const char * e = getenv("GGML_CUDA_GCN_FA_DEC_Q8_TILES"); return e ? atoi(e) : 0; }();
    const int n_tiles = (n_kv + nt - 1)/nt;
    const int tiles   = tiles_env > 0 ? tiles_env : std::max(1, (int) lrintf(sqrtf((float) n_tiles)*0.5f));
    const int n_split = (n_tiles + tiles - 1)/tiles;
    ggml_cuda_pool_alloc<float>  part(ctx.pool(), (size_t) n_split*n_head*Q8D_D);
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), (size_t) n_split*n_head);
    cudaStream_t stream = ctx.stream();
    const dim3 grid(n_split, K->ne[2], 1);
#define Q8D_LAUNCH(NT_, G_) do { if (vq4) q8d_split<NT_, G_, true><<<grid, NT_, 0, stream>>>((const char *) Q->data, (const char *) K->data, \
        (const char *) V->data, (const half *) mask->data, part.ptr, meta.ptr, scale, n_kv, n_head, (int) Q->nb[2], (int) K->nb[1], \
        (int) K->nb[2], (int) V->nb[1], (int) V->nb[2], tiles); \
        else q8d_split<NT_, G_, false><<<grid, NT_, 0, stream>>>((const char *) Q->data, (const char *) K->data, \
        (const char *) V->data, (const half *) mask->data, part.ptr, meta.ptr, scale, n_kv, n_head, (int) Q->nb[2], (int) K->nb[1], \
        (int) K->nb[2], (int) V->nb[1], (int) V->nb[2], tiles); } while (0)
    switch (128*gqa + (nt == 128 ? 0 : 1)) {
        case 128*6 + 0: Q8D_LAUNCH(128, 6); break;
        case 128*6 + 1: Q8D_LAUNCH(256, 6); break;
        case 128*8 + 0: Q8D_LAUNCH(128, 8); break;
        default:        Q8D_LAUNCH(256, 8); break;
    }
#undef Q8D_LAUNCH
    q8d_combine<<<n_head, Q8D_D, 0, stream>>>(part.ptr, meta.ptr, sinks ? (const float *) sinks->data : nullptr,
            (float *) dst->data, n_split, n_head);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
