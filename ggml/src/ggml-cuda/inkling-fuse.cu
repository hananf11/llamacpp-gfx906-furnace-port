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

// depth mix: rows r of states = rms_norm(src[r]); scores[q][r] = kq*dot(states_r, query_q); p = softmax_r; out[q] = sum_r p[q][r]*states_r
// pass 1: grid (chunks, tokens), partial sums of x^2 and x.query per row; pass 2: grid (chunks, tokens), each block redoes the
// tiny softmax from the partials and writes its chunk of the output
#define INKLING_MIX_THREADS 128
#define INKLING_MIX_NA (INKLING_MIX_MAX_R*(1 + INKLING_MIX_MAX_Q))

static __global__ void k_inkling_mix_partial(const inkling_mix_args a, float * __restrict__ part) {
    const int c = blockIdx.x, t = blockIdx.y, nch = gridDim.x;
    const int e = c*INKLING_MIX_THREADS + threadIdx.x;
    float acc[INKLING_MIX_NA];
#pragma unroll
    for (int k = 0; k < INKLING_MIX_NA; ++k) {
        acc[k] = 0.0f;
    }
    if (e < a.ne0) {
        float qv[INKLING_MIX_MAX_Q];
#pragma unroll
        for (int q = 0; q < INKLING_MIX_MAX_Q; ++q) {
            qv[q] = q < a.nq ? a.query[q*a.qs1 + e] : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < INKLING_MIX_MAX_R; ++r) {
            if (r < a.R) {
                const float x = a.src[r][t*a.ss[r] + e];
                acc[r] = x*x;
#pragma unroll
                for (int q = 0; q < INKLING_MIX_MAX_Q; ++q) {
                    acc[INKLING_MIX_MAX_R*(1 + q) + r] = x*qv[q];
                }
            }
        }
    }
    __shared__ float red[INKLING_MIX_THREADS/WARP_SIZE][INKLING_MIX_NA];
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
#pragma unroll
    for (int k = 0; k < INKLING_MIX_NA; ++k) {
        const float v = warp_reduce_sum(acc[k]);
        if (lane == 0) {
            red[warp][k] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < INKLING_MIX_NA) {
        float v = 0.0f;
        for (int w = 0; w < INKLING_MIX_THREADS/WARP_SIZE; ++w) {
            v += red[w][threadIdx.x];
        }
        part[((size_t) t*nch + c)*INKLING_MIX_NA + threadIdx.x] = v;
    }
}

static __global__ void k_inkling_mix_out(const inkling_mix_args a, const float * __restrict__ part) {
    const int c = blockIdx.x, t = blockIdx.y, nch = gridDim.x;
    __shared__ float tot[INKLING_MIX_NA];
    __shared__ float w[INKLING_MIX_MAX_Q][INKLING_MIX_MAX_R];
    if (threadIdx.x < INKLING_MIX_NA) {
        float v = 0.0f;
        for (int k = 0; k < nch; ++k) {
            v += part[((size_t) t*nch + k)*INKLING_MIX_NA + threadIdx.x];
        }
        tot[threadIdx.x] = v;
    }
    __syncthreads();
    if (threadIdx.x < a.nq) {
        const int q = threadIdx.x;
        float sc[INKLING_MIX_MAX_R], sd[INKLING_MIX_MAX_R];
        float mx = -INFINITY;
        for (int r = 0; r < a.R; ++r) {
            sc[r] = rsqrtf(tot[r]/a.ne0 + a.eps);
            sd[r] = tot[INKLING_MIX_MAX_R*(1 + q) + r]*sc[r]*a.kq;
            mx = fmaxf(mx, sd[r]);
        }
        float sum = 0.0f;
        for (int r = 0; r < a.R; ++r) {
            sd[r] = expf(sd[r] - mx);
            sum += sd[r];
        }
        for (int r = 0; r < a.R; ++r) {
            w[q][r] = sd[r]/sum*sc[r];
        }
    }
    __syncthreads();
    const int e = c*INKLING_MIX_THREADS + threadIdx.x;
    if (e >= a.ne0) {
        return;
    }
    float o[INKLING_MIX_MAX_Q] = {0.0f};
#pragma unroll
    for (int r = 0; r < INKLING_MIX_MAX_R; ++r) {
        if (r < a.R) {
            const float x = a.src[r][t*a.ss[r] + e];
#pragma unroll
            for (int q = 0; q < INKLING_MIX_MAX_Q; ++q) {
                o[q] += w[q < a.nq ? q : 0][r]*x;
            }
        }
    }
    for (int q = 0; q < a.nq; ++q) {
        a.dst[t*a.ds2 + q*a.ds1 + e] = o[q];
    }
}

void ggml_cuda_inkling_mix(ggml_backend_cuda_context & ctx, const inkling_mix_args & a, int n_tokens) {
    const int nch = (a.ne0 + INKLING_MIX_THREADS - 1)/INKLING_MIX_THREADS;
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) n_tokens*nch*INKLING_MIX_NA);
    const dim3 grid(nch, n_tokens);
    k_inkling_mix_partial<<<grid, INKLING_MIX_THREADS, 0, ctx.stream()>>>(a, part.get());
    k_inkling_mix_out<<<grid, INKLING_MIX_THREADS, 0, ctx.stream()>>>(a, part.get());
}

// gate tail of control(): out = p + sgn*tanh(a)*x  (forget: p = x = cur, sgn = -1; gain: p = partial, x = message, sgn = +1)
static __global__ void k_inkling_gate(const float * __restrict__ a, const float * __restrict__ x, const float * __restrict__ p,
        float * __restrict__ dst, const float sgn, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = p[i] + sgn*tanhf(a[i])*x[i];
    }
}

void ggml_cuda_inkling_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * x, const ggml_tensor * p,
        ggml_tensor * dst, float sgn) {
    const int64_t n = ggml_nelements(dst);
    k_inkling_gate<<<(n + 255)/256, 256, 0, ctx.stream()>>>((const float *) a->data, (const float *) x->data, (const float *) p->data,
        (float *) dst->data, sgn, n);
}

// relative-position bias into the per-head F16 mask (llm_graph_context::build_attn_rel, unchunked path):
//   out[kv, t, h] = tab[pos[kv, t], h, t] - sink[h, t] + mask[kv, t]
static __global__ void k_inkling_relmask(const float * __restrict__ tab, const float * __restrict__ sink, const int32_t * __restrict__ pos,
        const half * __restrict__ mask, half * __restrict__ dst, const int n_kv, const int n_t, const int H, const int B,
        const int64_t pos_s1, const int64_t mask_s1, const int64_t sink_s1, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int kv = i % n_kv;
    const int t  = (i / n_kv) % n_t;
    const int h  = i / ((int64_t) n_kv*n_t);
    const int p  = pos[kv + t*pos_s1];
    const float v = tab[p + (int64_t) B*(h + (int64_t) H*t)] - sink[h + t*sink_s1] + __half2float(mask[kv + t*mask_s1]);
    dst[i] = __float2half(v);
}

void ggml_cuda_inkling_relmask(ggml_backend_cuda_context & ctx, const ggml_tensor * tab, const ggml_tensor * sink, const ggml_tensor * pos,
        const ggml_tensor * mask, ggml_tensor * dst) {
    const int n_kv = (int) dst->ne[0], n_t = (int) dst->ne[1], H = (int) dst->ne[2], B = (int) tab->ne[0];
    const int64_t n = ggml_nelements(dst);
    k_inkling_relmask<<<(n + 255)/256, 256, 0, ctx.stream()>>>((const float *) tab->data, (const float *) sink->data,
        (const int32_t *) pos->data, (const half *) mask->data, (half *) dst->data, n_kv, n_t, H, B,
        pos->nb[1]/sizeof(int32_t), mask->nb[1]/sizeof(half), sink->nb[2]/sizeof(float), n);
}

// conv tail: out[c, t, b] = (cur[c, t, b] + sum_k x[t + k, c, b]*w[k, c]) * scale + bias  (SSM_CONV -> ADD(cur, .) -> SCALE)
static __global__ void k_inkling_conv_tail(const char * __restrict__ x, const float * __restrict__ w, const char * __restrict__ cur,
        float * __restrict__ dst, const int C, const int T, const int K, const int64_t xnb1, const int64_t xnb2, const int64_t wnb1,
        const int64_t cnb1, const int64_t cnb2, const float scale, const float bias) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) {
        return;
    }
    const float * xr = (const float *) (x + c*xnb1 + b*xnb2);
    const float * wr = (const float *) ((const char *) w + c*wnb1);
    for (int t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += xr[t + k]*wr[k];
        }
        const float cv = ((const float *) (cur + t*cnb1 + b*cnb2))[c];
        dst[((int64_t) b*T + t)*C + c] = (cv + sum)*scale + bias;
    }
}

void ggml_cuda_inkling_conv_tail(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * cur,
        int64_t cnb1, int64_t cnb2, ggml_tensor * dst, float scale, float bias) {
    const int C = (int) dst->ne[0], T = (int) dst->ne[1], B = (int) dst->ne[2], K = (int) w->ne[0];
    const dim3 grid((C + 255)/256, B);
    k_inkling_conv_tail<<<grid, 256, 0, ctx.stream()>>>((const char *) x->data, (const float *) w->data, (const char *) cur->data,
        (float *) dst->data, C, T, K, x->nb[1], x->nb[2], w->nb[1], cnb1, cnb2, scale, bias);
}

// dynamic convolve(): out[c,t,b] = (cur[c,t,b] + sum_k x[t+k,c,b]*w[k,c] + sum_lag dyn[lag, h(c), t] * x[t + K-1-lag, c, b]) * scale
static __global__ void k_inkling_conv_dyn(const char * __restrict__ x, const float * __restrict__ w, const char * __restrict__ cur,
        const float * __restrict__ dyn, float * __restrict__ dst, const int C, const int T, const int K, const int cph,
        const int64_t xnb1, const int64_t xnb2, const int64_t wnb1, const int64_t cnb1, const int64_t cnb2,
        const int64_t dnb1, const int64_t dnb2, const float scale) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) {
        return;
    }
    const float * xr = (const float *) (x + c*xnb1 + b*xnb2);
    const float * wr = (const float *) ((const char *) w + c*wnb1);
    const int h = c / cph;
    for (int t = 0; t < T; ++t) {
        const int tt = b*T + t;
        const float * dr = (const float *) ((const char *) dyn + h*dnb1 + tt*dnb2);
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += xr[t + k]*wr[k];
        }
        for (int lag = 0; lag < K; ++lag) {
            sum += xr[t + K - 1 - lag]*dr[lag];
        }
        const float cv = ((const float *) (cur + t*cnb1 + b*cnb2))[c];
        dst[(int64_t) tt*C + c] = (cv + sum)*scale;
    }
}

void ggml_cuda_inkling_conv_dyn(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * cur,
        int64_t cnb1, int64_t cnb2, const ggml_tensor * dyn, int cph, ggml_tensor * dst, float scale) {
    const int C = (int) x->ne[1], B = (int) x->ne[2], K = (int) w->ne[0], T = (int) x->ne[0] - K + 1;
    const dim3 grid((C + 255)/256, B);
    k_inkling_conv_dyn<<<grid, 256, 0, ctx.stream()>>>((const char *) x->data, (const float *) w->data, (const char *) cur->data,
        (const float *) dyn->data, (float *) dst->data, C, T, K, cph, x->nb[1], x->nb[2], w->nb[1], cnb1, cnb2,
        dyn->nb[1], dyn->nb[2], scale);
}

// controller input: h[o, t] = <W[o, :n], rms_norm(a_t)> + <W[o, n:], rms_norm(m_t)>  (RMS_NORM RMS_NORM CONCAT MUL_MAT)
// one block per (output, token): the two row norms and the two dot products in one pass, combined at the end
#define INKLING_CTRLDOWN_THREADS 256
static __global__ void __launch_bounds__(INKLING_CTRLDOWN_THREADS) k_inkling_ctrl_down(
        const char * __restrict__ a, const int64_t anb1, const char * __restrict__ m, const int64_t mnb1,
        const char * __restrict__ w, const int64_t wnb1, float * __restrict__ dst, const int64_t dnb1,
        const int ne0, const float eps) {
    const int o = blockIdx.x, t = blockIdx.y;
    const float * as = (const float *) (a + t*anb1);
    const float * ms = (const float *) (m + t*mnb1);
    const float * wr = (const float *) (w + o*wnb1);
    float sa = 0.0f, sm = 0.0f, da = 0.0f, dm = 0.0f;
    for (int i = threadIdx.x; i < ne0; i += INKLING_CTRLDOWN_THREADS) {
        const float x = as[i], y = ms[i];
        sa += x*x;
        sm += y*y;
        da += x*wr[i];
        dm += y*wr[ne0 + i];
    }
    sa = warp_reduce_sum(sa); sm = warp_reduce_sum(sm); da = warp_reduce_sum(da); dm = warp_reduce_sum(dm);
    __shared__ float red[INKLING_CTRLDOWN_THREADS/WARP_SIZE][4];
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) {
        red[warp][0] = sa; red[warp][1] = sm; red[warp][2] = da; red[warp][3] = dm;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        for (int k = 0; k < INKLING_CTRLDOWN_THREADS/WARP_SIZE; ++k) {
            r0 += red[k][0]; r1 += red[k][1]; r2 += red[k][2]; r3 += red[k][3];
        }
        const float ra = rsqrtf(r0/ne0 + eps), rm = rsqrtf(r1/ne0 + eps);
        ((float *) ((char *) dst + t*dnb1))[o] = r2*ra + r3*rm;
    }
}

void ggml_cuda_inkling_ctrl_down(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * m, const ggml_tensor * w,
        ggml_tensor * dst, float eps) {
    const dim3 grid((unsigned) w->ne[1], (unsigned) a->ne[1]);
    k_inkling_ctrl_down<<<grid, INKLING_CTRLDOWN_THREADS, 0, ctx.stream()>>>((const char *) a->data, a->nb[1], (const char *) m->data, m->nb[1],
        (const char *) w->data, w->nb[1], (float *) dst->data, dst->nb[1], (int) a->ne[0], eps);
}
