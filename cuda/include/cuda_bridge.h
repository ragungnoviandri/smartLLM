#ifndef SMARTLLM_CUDA_BRIDGE_H
#define SMARTLLM_CUDA_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* SsStream;
typedef void* SsEvent;

/* Return codes */
#define SS_OK 0
#define SS_NOT_READY 1
#define SS_ERR_INVALID_ARG -1
#define SS_ERR_CUDA -2

/* Memory allocation (startup only — never called in token generation hot path) */
int ss_alloc_vram(size_t bytes, void** out_ptr);
int ss_free_vram(void* ptr);
int ss_alloc_pinned(size_t bytes, void** out_ptr);
int ss_free_pinned(void* ptr);

/* Dual-stream & event synchronization */
int ss_stream_create(SsStream* out_stream);
int ss_stream_destroy(SsStream stream);
int ss_event_create(SsEvent* out_event);
int ss_event_destroy(SsEvent event);
int ss_event_record(SsEvent event, SsStream stream);
int ss_event_query(SsEvent event);
int ss_stream_wait_event(SsStream stream, SsEvent event);

/* Async Host-to-Device DMA transfer */
int ss_memcpy_h2d_async(void* dst_vram, const void* src_host, size_t bytes, SsStream stream);
int ss_memcpy_d2h(void* dst_host, const void* src_vram, size_t bytes, SsStream stream);
int ss_cuda_device_count(int* out_count);

/* Reference FP32 GEMM kernel (C[m x n] = A[m x k] * B[k x n]) */
int ss_gemm_f32(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    SsStream stream
);

/* Warp-parallel BF16 matrix-vector multiply: d_out[out_dim] = W_bf16[out_dim x in_dim] * d_x[in_dim] */
int ss_matvec_bf16(
    const uint16_t* d_w,
    const float* d_x,
    float* d_out,
    int out_dim,
    int in_dim,
    SsStream stream
);

/* Warp-parallel FP16 matrix-vector multiply: d_out[out_dim] = W_f16[out_dim x in_dim] * d_x[in_dim] */
int ss_matvec_f16(
    const uint16_t* d_w,
    const float* d_x,
    float* d_out,
    int out_dim,
    int in_dim,
    SsStream stream
);

#ifdef __cplusplus
}
#endif

#endif /* SMARTLLM_CUDA_BRIDGE_H */
