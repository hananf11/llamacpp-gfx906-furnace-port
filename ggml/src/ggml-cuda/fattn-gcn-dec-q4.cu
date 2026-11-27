// Single-token flash attention ("flash decoding") for gfx906 (Radeon VII, MI50, MI60; GCN5, wave64), q4_0 K and V.
//
// Structure after the q8_0 kernel of HerRei/gfx906-decode-kernels (MIT, https://github.com/HerRei/gfx906-decode-kernels, flash-decoding/fattn-gcn-dec.cu):
// grid (chunks, K/V heads); each workgroup takes `tiles` x NT keys for all 3 Q heads of one K/V head, so K and V are read once; a second kernel merges the
// chunks and adds the sinks. Differences here: K/V are q4_0 (nibbles, scale 2 bytes, 18 bytes per 32 values, 72 bytes per row), the mask is per Q head
// (Inkling 2 builds one mask per head), the V accumulators are float (a half accumulator can overflow over 100k+ keys), and there is no in-kernel bias.
//
//   1. Q of the 3 heads is quantized to int8 per 32 values into LDS (softmax scale folded in), with the per-block sum of the int8 values.
//   2. Per tile, each lane reads one key's 72-byte row and computes its 3 scores with dp4a: sum(q*(n-8)) = sum(q*n) - 8*sum(q) per block,
//      the low nibbles of a 4-byte group pair with q words i, the high nibbles with q words i+4. The next tile's rows load during steps 3 and 4.
//   3. Online softmax: tile max and sum per head (wave shuffles + LDS), running max and sum, accumulators rescaled.
//   4. V: 8 lanes per row, a lane takes 8 bytes of one block (16 values: 8 low-nibble and 8 high-nibble), 4 rows of loads in flight.
//   5. Each chunk writes its partial output and (max, sum); a second kernel combines them and adds the sinks.
#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-gcn-dec-q4.cuh"
#include <algorithm>

#define Q4D_D   128
#define Q4D_G   3
#define Q4D_NB  (Q4D_D/32)          // q4_0 blocks per row
#define Q4D_ROW (Q4D_NB*18)         // bytes per q4_0 row = 72

typedef uint32_t q4d_u32x4 __attribute__((ext_vector_type(4), aligned(4)));

template <int NT>   // threads per workgroup = keys per tile
static __global__ void __launch_bounds__(NT, 1) q4d_split(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const half * __restrict__ mask,
        float * __restrict__ part, float2 * __restrict__ meta, const float scale, const int n_kv, const int n_head,
        const int nb02, const int nb11, const int nb12, const int nb21, const int nb22, const int64_t ms2, const int tiles) {
#if defined(GCN)
    constexpr int G = Q4D_G, D = Q4D_D, NB = Q4D_NB, NW = NT/64;
    const int chunk = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int head0 = kvh*G;
    const int tid   = threadIdx.x;
    const int lane  = tid & 63;
    const int wave  = tid >> 6;
    const int k0    = chunk*tiles*NT;            // first key of this workgroup's chunk

    __shared__ int    q_i[G][D/4];       // Q as int8 x4, scale folded in
    __shared__ float  q_d[G][NB];
    __shared__ int    q_s[G][NB];        // sum of the int8 values of a block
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
    if (tid < G*NB) {
        const int g = tid / NB, b = tid % NB;
        int s = 0;
        for (int j = 0; j < 32; ++j) s += q_b[g][32*b + j];
        q_s[g][b] = s;
    }
    __syncthreads();

    // V mapping: a lane takes 8 bytes of one q4_0 block of a row, 8 lanes per row, RG rows at a time
    constexpr int RG  = NT/8;
    constexpr int RPL = NT/RG;
    constexpr int VB  = 4;                   // rows whose loads are in flight together
    const int l8 = tid & 7, rg = tid >> 3;
    const int vb = l8 >> 1, hb = l8 & 1;
    const int vbyte = 18*vb + 2 + 8*hb;      // first data byte of this lane in the row
    const int vqal  = vbyte & ~3;
    const int vsh   = vbyte & 3;             // 0 or 2

    float m_run[G], l_run[G];
    float a_lo[G][8], a_hi[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_run[g] = -INFINITY; l_run[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { a_lo[g][i] = 0.0f; a_hi[g][i] = 0.0f; }
    }

    // K of one tile: the masks and the row, loaded together
    uint32_t w[Q4D_ROW/4];
    half mh[G];
    bool in_range = false;
    auto load_k = [&](const int t) {
        const int k  = k0 + t*NT + tid;
        in_range     = k < n_kv;
        const int kc = in_range ? k : n_kv - 1;
#pragma unroll
        for (int g = 0; g < G; ++g) mh[g] = mask[(int64_t) (head0 + g)*ms2 + kc];
        const uint32_t * row = (const uint32_t *) (K + (size_t) kc*nb11 + (size_t) kvh*nb12);   // 4-byte aligned
#pragma unroll
        for (int i = 0; i < Q4D_ROW/16; ++i) {
            const q4d_u32x4 v4 = *(const q4d_u32x4 *) (row + 4*i);
            w[4*i] = v4.x; w[4*i + 1] = v4.y; w[4*i + 2] = v4.z; w[4*i + 3] = v4.w;
        }
        w[16] = row[16]; w[17] = row[17];
    };
    load_k(0);

    for (int t = 0; t < tiles; ++t) {
        const int kt = k0 + t*NT;            // first key of the tile (uniform)
        if (kt >= n_kv) {
            break;
        }
        // 2. scores of this lane's key
        float s[G];
        float sc[G] = {};
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int sbyte = 18*b;                      // the scale
            const uint32_t sw = w[sbyte >> 2];
            const uint16_t dh = (sbyte & 2) ? (uint16_t) (sw >> 16) : (uint16_t) (sw & 0xFFFF);
            const float dkb = __half2float(*(const half *) &dh);
            const int ds = sbyte + 2;                    // the 16 data bytes: word-aligned for odd blocks, 2 bytes off for even ones
            const int wi = ds >> 2;
            const bool off = (ds & 3) != 0;
            int si[G] = {};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t x  = off ? __builtin_amdgcn_alignbyte(w[wi + i + 1], w[wi + i], 2) : w[wi + i];
                const int lo = (int) (x & 0x0F0F0F0Fu);
                const int hi = (int) ((x >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    si[g] = ggml_cuda_dp4a(lo, q_i[g][8*b + i],     si[g]);
                    si[g] = ggml_cuda_dp4a(hi, q_i[g][8*b + 4 + i], si[g]);
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) sc[g] += dkb*q_d[g][b]*(float) (si[g] - 8*q_s[g][b]);
        }
        bool valid[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float mf = __half2float(mh[g]);
            valid[g] = in_range && mf > -INFINITY && mf > -65000.0f;
            s[g] = valid[g] ? sc[g] + mf : -INFINITY;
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
            const float p = valid[g] && m_new > -INFINITY ? expf(s[g] - m_new) : 0.0f;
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
            for (int i = 0; i < 8; ++i) { a_lo[g][i] *= corr[g]; a_hi[g][i] *= corr[g]; }
        }

        // 4. V of this tile
        const int k_end = min(NT, n_kv - kt);
        const char * vbase = V + (size_t) kt*nb21 + (size_t) kvh*nb22;
#pragma unroll
        for (int u0 = 0; u0 < RPL; u0 += VB) {
            uint32_t ww[VB][3];
            float    dv[VB];
#pragma unroll
            for (int u = 0; u < VB; ++u) {
                const int kk = min(rg + (u0 + u)*RG, k_end - 1);
                const char * vr = vbase + (size_t) kk*nb21;
                ww[u][0] = *(const uint32_t *) (vr + vqal);
                ww[u][1] = *(const uint32_t *) (vr + vqal + 4);
                ww[u][2] = vsh ? *(const uint32_t *) (vr + vqal + 8) : 0u;      // only the lanes 2 bytes off a word reach a third word
                dv[u] = __half2float(*(const half *) (vr + 18*vb));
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
                const uint32_t x0 = vsh ? __builtin_amdgcn_alignbyte(ww[u][1], ww[u][0], 2) : ww[u][0];
                const uint32_t x1 = vsh ? __builtin_amdgcn_alignbyte(ww[u][2], ww[u][1], 2) : ww[u][1];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t xb = ((j < 4 ? x0 : x1) >> (8*(j & 3))) & 0xFFu;
                    const float lo = dv[u]*(float) ((int) (xb & 0xFu) - 8);
                    const float hi = dv[u]*(float) ((int) (xb >> 4) - 8);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        a_lo[g][j] = fmaf(pg[g], lo, a_lo[g][j]);
                        a_hi[g][j] = fmaf(pg[g], hi, a_hi[g][j]);
                    }
                }
            }
        }
        __syncthreads();                         // p_s and red are reused by the next tile
    }

    // 5. sum the row groups (shuffles within a wave, then the waves in LDS) and write this chunk's partial result
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = i < 8 ? a_lo[g][i] : a_hi[g][i - 8];
            v += __shfl_xor(v, 8, 64);
            v += __shfl_xor(v, 16, 64);
            v += __shfl_xor(v, 32, 64);
            // low-nibble values are elements 8*hb + j of block vb, high-nibble ones 16 + 8*hb + j
            if (lane < 8) acc_s[wave][g][32*vb + 8*hb + (i < 8 ? i : 16 + i - 8)] = v;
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
    GGML_UNUSED_VARS(Q, K, V, mask, part, meta, scale, n_kv, n_head, nb02, nb11, nb12, nb21, nb22, ms2, tiles);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

// combine the splits of every head; dst[head*D + d] (one token, one sequence)
static __global__ void __launch_bounds__(Q4D_D, 1) q4d_combine(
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
            O += w*part[((size_t) s*n_head + h)*Q4D_D + d];
        }
    }
    dst[(size_t) h*Q4D_D + d] = L > 0.0f ? O/L : 0.0f;
}

bool ggml_cuda_gcn_fa_dec_q4(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool on = getenv("GGML_CUDA_NO_GCN_FA_DEC_Q4") == nullptr;
    static const int  nt = [] { const char * e = getenv("GGML_CUDA_GCN_FA_DEC_Q4_NT"); return e ? atoi(e) : 256; }();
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
    const bool ok = Q->type == GGML_TYPE_F32 && Q->ne[0] == Q4D_D && Q->ne[1] == 1 && Q->ne[3] == 1 && Q->nb[0] == sizeof(float) &&
        K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0 && K->ne[0] == Q4D_D && V->ne[0] == Q4D_D &&
        K->ne[2] > 0 && Q->ne[2] == Q4D_G*K->ne[2] && V->ne[2] == K->ne[2] && K->ne[3] == 1 && V->ne[3] == 1 &&
        K->nb[0] == sizeof(block_q4_0) && V->nb[0] == sizeof(block_q4_0) &&
        K->nb[1] % 4 == 0 && K->nb[2] % 4 == 0 && V->nb[1] % 4 == 0 && V->nb[2] % 4 == 0 &&
        mask && mask->type == GGML_TYPE_F16 && (mask->ne[2] == 1 || mask->ne[2] == Q->ne[2]) && mask->ne[3] == 1 && mask->ne[0] >= K->ne[1] &&
        (mask->ne[2] == 1 || mask->nb[2] % 2 == 0) &&
        max_bias == 0.0f && softcap == 0.0f && (!sinks || sinks->type == GGML_TYPE_F32) && !dst->src[5] && !ggml_flash_attn_ext_has_indexed_bias(dst) &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && (nt == 128 || nt == 256 || nt == 512);
    if (!ok) {
        return false;
    }
    const int n_kv   = K->ne[1];
    const int n_head = Q->ne[2];
    // below this the generic vector kernel is as fast (q4_0 vector kernel: 46 us at 4k keys)
    static const int min_kv = [] { const char * e = getenv("GGML_CUDA_GCN_FA_DEC_Q4_MIN_KV"); return e ? atoi(e) : 4096; }();
    if (n_kv < min_kv) {
        return false;
    }
    static const int tiles_env = [] { const char * e = getenv("GGML_CUDA_GCN_FA_DEC_Q4_TILES"); return e ? atoi(e) : 0; }();
    const int n_tiles = (n_kv + nt - 1)/nt;
    const int tiles   = tiles_env > 0 ? tiles_env : std::max(1, (int) lrintf(sqrtf((float) n_tiles)*0.5f));
    const int n_split = (n_tiles + tiles - 1)/tiles;
    ggml_cuda_pool_alloc<float>  part(ctx.pool(), (size_t) n_split*n_head*Q4D_D);
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), (size_t) n_split*n_head);
    cudaStream_t stream = ctx.stream();
    const dim3 grid(n_split, K->ne[2], 1);
    const int64_t ms2 = mask->ne[2] == 1 ? 0 : (int64_t) (mask->nb[2]/sizeof(half));
#define Q4D_LAUNCH(NT_) q4d_split<NT_><<<grid, NT_, 0, stream>>>((const char *) Q->data, (const char *) K->data, \
        (const char *) V->data, (const half *) mask->data, part.ptr, meta.ptr, scale, n_kv, n_head, (int) Q->nb[2], (int) K->nb[1], \
        (int) K->nb[2], (int) V->nb[1], (int) V->nb[2], ms2, tiles)
    if (nt == 128) { Q4D_LAUNCH(128); } else if (nt == 512) { Q4D_LAUNCH(512); } else { Q4D_LAUNCH(256); }
#undef Q4D_LAUNCH
    q4d_combine<<<n_head, Q4D_D, 0, stream>>>(part.ptr, meta.ptr, sinks ? (const float *) sinks->data : nullptr,
            (float *) dst->data, n_split, n_head);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
