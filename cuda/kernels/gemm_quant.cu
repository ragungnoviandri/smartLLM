#include "../include/cuda_bridge.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define TILE_DIM 16

__global__ void ss_gemm_f32_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k
) {
    __shared__ float tile_a[TILE_DIM][TILE_DIM];
    __shared__ float tile_b[TILE_DIM][TILE_DIM];

    int row = blockIdx.y * TILE_DIM + threadIdx.y;
    int col = blockIdx.x * TILE_DIM + threadIdx.x;
    float acc = 0.0f;

    int num_tiles = (k + TILE_DIM - 1) / TILE_DIM;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE_DIM + threadIdx.x;
        int b_row = t * TILE_DIM + threadIdx.y;

        tile_a[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] = (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;
        __syncthreads();

        for (int i = 0; i < TILE_DIM; ++i) {
            acc += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = acc;
    }
}

extern "C" int ss_gemm_f32(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    SsStream stream
) {
    if (!d_a || !d_b || !d_c || m <= 0 || n <= 0 || k <= 0) {
        return SS_ERR_INVALID_ARG;
    }
    dim3 block(TILE_DIM, TILE_DIM);
    dim3 grid((n + TILE_DIM - 1) / TILE_DIM, (m + TILE_DIM - 1) / TILE_DIM);
    ss_gemm_f32_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        d_a, d_b, d_c, m, n, k
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}

extern "C" int ss_memcpy_d2h(void* dst_host, const void* src_vram, size_t bytes, SsStream stream) {
    if (!dst_host || !src_vram || bytes == 0) {
        return SS_ERR_INVALID_ARG;
    }
    cudaError_t err = cudaMemcpyAsync(
        dst_host, src_vram, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)
    );
    if (err != cudaSuccess) {
        return SS_ERR_CUDA;
    }
    err = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}

extern "C" int ss_cuda_device_count(int* out_count) {
    if (!out_count) {
        return SS_ERR_INVALID_ARG;
    }
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        *out_count = 0;
        return SS_ERR_CUDA;
    }
    *out_count = count;
    return SS_OK;
}

__global__ void ss_matvec_bf16_kernel(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int out_dim,
    int in_dim
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= out_dim) {
        return;
    }

    const uint16_t* row = w + static_cast<size_t>(warp_id) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    for (int c = lane; c < in_dim; c += 32) {
        float wf = __uint_as_float(static_cast<uint32_t>(row[c]) << 16);
        acc += wf * x[c];
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        out[warp_id] = acc;
    }
}

__global__ void ss_matvec_f16_kernel(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int out_dim,
    int in_dim
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= out_dim) {
        return;
    }

    const uint16_t* row = w + static_cast<size_t>(warp_id) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    for (int c = lane; c < in_dim; c += 32) {
        __half h = *reinterpret_cast<const __half*>(&row[c]);
        acc += __half2float(h) * x[c];
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        out[warp_id] = acc;
    }
}

extern "C" int ss_matvec_bf16(
    const uint16_t* d_w,
    const float* d_x,
    float* d_out,
    int out_dim,
    int in_dim,
    SsStream stream
) {
    if (!d_w || !d_x || !d_out || out_dim <= 0 || in_dim <= 0) {
        return SS_ERR_INVALID_ARG;
    }
    const int warps_per_block = 8;
    const int threads = warps_per_block * 32;
    const int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
    ss_matvec_bf16_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        d_w, d_x, d_out, out_dim, in_dim
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}

extern "C" int ss_matvec_f16(
    const uint16_t* d_w,
    const float* d_x,
    float* d_out,
    int out_dim,
    int in_dim,
    SsStream stream
) {
    if (!d_w || !d_x || !d_out || out_dim <= 0 || in_dim <= 0) {
        return SS_ERR_INVALID_ARG;
    }
    const int warps_per_block = 8;
    const int threads = warps_per_block * 32;
    const int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
    ss_matvec_f16_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        d_w, d_x, d_out, out_dim, in_dim
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}
