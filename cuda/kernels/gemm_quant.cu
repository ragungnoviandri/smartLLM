#include "../include/cuda_bridge.h"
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
