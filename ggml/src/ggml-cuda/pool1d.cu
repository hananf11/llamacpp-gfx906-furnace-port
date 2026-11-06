#include "pool1d.cuh"

static __global__ void pool1d_nchw_kernel(
        const int iw, const int ow,
        const int kw, const int sw, const int pw,
        const int parallel_elements,
        const float * src, float * dst, const enum ggml_op_pool op) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= parallel_elements) {
        return;
    }

    const int nc = idx / ow;
    const int cur_ow = idx % ow;

    const float * i_ptr = src + nc * iw;
    float * o_ptr = dst + nc * ow;

    const int start = cur_ow * sw - pw;
    const int b = max(0, start);
    const int e = min(iw, start + kw);

    float res;
    switch (op) {
        case GGML_OP_POOL_AVG: res = 0.0f;     break;
        case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
        default: return;
    }

    int count = 0;
    for (int i = b; i < e; i++) {
#if __CUDA_ARCH__ >= 350
        float cur = __ldg(i_ptr + i);
#else
        float cur = i_ptr[i];
#endif
        switch (op) {
            case GGML_OP_POOL_AVG: res += cur;                break;
            case GGML_OP_POOL_MAX: res = max(res, cur);       break;
            default: break;
        }
        count++;
    }

    if (op == GGML_OP_POOL_AVG) {
        res = (count > 0) ? (res / count) : 0.0f;
    }

    o_ptr[cur_ow] = res;
}

// Full-row pool (one output per row: ow == 1, kw == iw, sw == iw, pw == 0), e.g. the max|x| of every [expert, token]
// row in build_amax_src1_f16. The generic kernel above gives each row to ONE thread that walks it serially (0.6 ms per
// call at 3072 rows x 2048 on the MI50); here one wave per row reads coalesced and reduces across lanes.
template <bool IS_MAX>
static __global__ void __launch_bounds__(256) pool1d_row_kernel(const int iw, const int nrows, const float * src, float * dst) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int row  = blockIdx.x * (256 / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    if (row >= nrows) {
        return;
    }
    const float * p = src + (size_t) row * iw;
    float acc = IS_MAX ? -FLT_MAX : 0.0f;
    for (int i = lane; i < iw; i += WARP_SIZE) {
        acc = IS_MAX ? fmaxf(acc, p[i]) : acc + p[i];
    }
    acc = IS_MAX ? warp_reduce_max<WARP_SIZE>(acc) : warp_reduce_sum<WARP_SIZE>(acc);
    if (lane == 0) {
        dst[row] = IS_MAX ? acc : acc / (float) iw;
    }
}

static void pool1d_nchw_kernel_f32_f32_cuda(
        const int iw, const int ow,
        const int kw, const int sw, const int pw,
        const int parallel_elements,
        const float * src, float * dst, const enum ggml_op_pool op,
        cudaStream_t stream) {
    const int num_blocks = (parallel_elements + CUDA_POOL1D_BLOCK_SIZE - 1) / CUDA_POOL1D_BLOCK_SIZE;
    dim3 block_nums(num_blocks);
    pool1d_nchw_kernel<<<block_nums, CUDA_POOL1D_BLOCK_SIZE, 0, stream>>>(iw, ow, kw, sw, pw, parallel_elements, src, dst, op);
}

void ggml_cuda_op_pool1d(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const int32_t * opts = (const int32_t *)dst->op_params;
    enum ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int s0 = opts[2];
    const int p0 = opts[3];

    const int64_t IW = src0->ne[0];
    const int64_t OW = dst->ne[0];
    const int64_t nr = ggml_nrows(src0);

    if (OW == 1 && k0 == IW && s0 == IW && p0 == 0 && (op == GGML_OP_POOL_MAX || op == GGML_OP_POOL_AVG) &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        const int rows_per_block = 256 / WARP_SIZE;
        const dim3 grid((int) ((nr + rows_per_block - 1) / rows_per_block));
        if (op == GGML_OP_POOL_MAX) {
            pool1d_row_kernel<true><<<grid, 256, 0, stream>>>((int) IW, (int) nr, src0_d, dst_d);
        } else {
            pool1d_row_kernel<false><<<grid, 256, 0, stream>>>((int) IW, (int) nr, src0_d, dst_d);
        }
        return;
    }

    const int parallel_elements = (int)(nr * OW);

    pool1d_nchw_kernel_f32_f32_cuda(IW, OW, k0, s0, p0, parallel_elements, src0_d, dst_d, op, stream);
}
