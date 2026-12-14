#include "../include/cuda_bridge.h"
#include <cuda_runtime.h>

extern "C" {

int ss_alloc_vram(size_t bytes, void** out_ptr) {
    if (!out_ptr || bytes == 0) return SS_ERR_INVALID_ARG;
    cudaError_t err = cudaMalloc(out_ptr, bytes);
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}

int ss_free_vram(void* ptr) {
    if (!ptr) return SS_OK;
    cudaError_t err = cudaFree(ptr);
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}

int ss_alloc_pinned(size_t bytes, void** out_ptr) {
    if (!out_ptr || bytes == 0) return SS_ERR_INVALID_ARG;
    cudaError_t err = cudaHostAlloc(out_ptr, bytes, cudaHostAllocDefault);
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}

int ss_free_pinned(void* ptr) {
    if (!ptr) return SS_OK;
    cudaError_t err = cudaFreeHost(ptr);
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}

int ss_stream_create(SsStream* out_stream) {
    if (!out_stream) return SS_ERR_INVALID_ARG;
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) return SS_ERR_CUDA;
    *out_stream = static_cast<SsStream>(s);
    return SS_OK;
}

int ss_stream_destroy(SsStream stream) {
    if (!stream) return SS_OK;
    cudaError_t err = cudaStreamDestroy(static_cast<cudaStream_t>(stream));
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}

int ss_event_create(SsEvent* out_event) {
    if (!out_event) return SS_ERR_INVALID_ARG;
    cudaEvent_t e = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    if (err != cudaSuccess) return SS_ERR_CUDA;
    *out_event = static_cast<SsEvent>(e);
    return SS_OK;
}

int ss_event_destroy(SsEvent event) {
    if (!event) return SS_OK;
    cudaError_t err = cudaEventDestroy(static_cast<cudaEvent_t>(event));
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}

int ss_event_record(SsEvent event, SsStream stream) {
    if (!event) return SS_ERR_INVALID_ARG;
    cudaError_t err = cudaEventRecord(
        static_cast<cudaEvent_t>(event),
        static_cast<cudaStream_t>(stream)
    );
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}

int ss_event_query(SsEvent event) {
    if (!event) return SS_ERR_INVALID_ARG;
    cudaError_t err = cudaEventQuery(static_cast<cudaEvent_t>(event));
    if (err == cudaSuccess) return SS_OK;
    if (err == cudaErrorNotReady) return SS_NOT_READY;
    return SS_ERR_CUDA;
}

int ss_stream_wait_event(SsStream stream, SsEvent event) {
    if (!event) return SS_ERR_INVALID_ARG;
    cudaError_t err = cudaStreamWaitEvent(
        static_cast<cudaStream_t>(stream),
        static_cast<cudaEvent_t>(event),
        0
    );
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}

int ss_memcpy_h2d_async(void* dst_vram, const void* src_host, size_t bytes, SsStream stream) {
    if (!dst_vram || !src_host || bytes == 0) return SS_ERR_INVALID_ARG;
    cudaError_t err = cudaMemcpyAsync(
        dst_vram,
        src_host,
        bytes,
        cudaMemcpyHostToDevice,
        static_cast<cudaStream_t>(stream)
    );
    return (err == cudaSuccess) ? SS_OK : SS_ERR_CUDA;
}

} /* extern "C" */
