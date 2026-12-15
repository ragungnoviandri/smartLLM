#[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
use std::alloc::{alloc_zeroed, dealloc, Layout};
#[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
use std::ptr;
use std::ptr::NonNull;
#[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
use std::sync::Arc;

use crate::memory::{MemoryError, MIN_ALIGNMENT_BYTES};

/// Execution status of a CUDA event (`cudaEventQuery`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventStatus {
    /// Kernel or transfer has completed (`cudaSuccess`); slot is safe to evict.
    Ready,
    /// Kernel or transfer is still executing on GPU (`cudaErrorNotReady`); DO NOT evict.
    InFlight,
}

/// Opaque handle to a GPU execution stream (`transfer_stream` or `compute_stream`).
#[derive(Debug, Clone)]
pub struct StreamHandle {
    #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
    raw: *mut std::ffi::c_void,
    #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
    _name: &'static str,
}

// SAFETY: CUDA stream handles are thread-safe to pass across threads when synchronized by callers.
unsafe impl Send for StreamHandle {}
unsafe impl Sync for StreamHandle {}

/// Opaque handle to a GPU synchronization event (`transfer_done` or `compute_done`).
#[derive(Debug, Clone)]
pub struct EventHandle {
    #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
    raw: *mut std::ffi::c_void,
    #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
    in_flight: Arc<AtomicBool>,
}

// SAFETY: Event handles are thread-safe to query/record across threads.
unsafe impl Send for EventHandle {}
unsafe impl Sync for EventHandle {}

impl EventHandle {
    /// Marks this event as in-flight in `cpu-mock` mode (used to test Safe Eviction Guard).
    #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
    pub fn mock_set_in_flight(&self, in_flight: bool) {
        self.in_flight.store(in_flight, Ordering::Release);
    }
}

/// Pre-allocated VRAM region (128-byte aligned). Never allocated inside the token generation loop.
pub struct VramBuffer {
    ptr: NonNull<u8>,
    len: usize,
    #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
    layout: Layout,
}

// SAFETY: Access to sub-regions of `VramBuffer` is synchronized by `VramCache` and CUDA events.
unsafe impl Send for VramBuffer {}
unsafe impl Sync for VramBuffer {}

impl VramBuffer {
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for VramBuffer {
    fn drop(&mut self) {
        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        unsafe {
            let _ = sys::ss_free_vram(self.ptr.as_ptr() as *mut std::ffi::c_void);
        }
        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

#[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
mod sys {
    use std::ffi::{c_int, c_void};

    pub const SS_OK: c_int = 0;
    pub const SS_NOT_READY: c_int = 1;

    extern "C" {
        pub fn ss_alloc_vram(bytes: usize, out_ptr: *mut *mut c_void) -> c_int;
        pub fn ss_free_vram(ptr: *mut c_void) -> c_int;
        pub fn ss_stream_create(out_stream: *mut *mut c_void) -> c_int;
        pub fn ss_event_create(out_event: *mut *mut c_void) -> c_int;
        pub fn ss_event_record(event: *mut c_void, stream: *mut c_void) -> c_int;
        pub fn ss_event_query(event: *mut c_void) -> c_int;
        pub fn ss_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> c_int;
        pub fn ss_memcpy_h2d_async(
            dst_vram: *mut c_void,
            src_host: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> c_int;
        pub fn ss_memcpy_d2h(
            dst_host: *mut c_void,
            src_vram: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> c_int;
        pub fn ss_cuda_device_count(out_count: *mut c_int) -> c_int;
        pub fn ss_gemm_f32(
            d_a: *const f32,
            d_b: *const f32,
            d_c: *mut f32,
            m: c_int,
            n: c_int,
            k: c_int,
            stream: *mut c_void,
        ) -> c_int;
        pub fn ss_matvec_bf16(
            d_w: *const u16,
            d_x: *const f32,
            d_out: *mut f32,
            out_dim: c_int,
            in_dim: c_int,
            stream: *mut c_void,
        ) -> c_int;
        pub fn ss_matvec_f16(
            d_w: *const u16,
            d_x: *const f32,
            d_out: *mut f32,
            out_dim: c_int,
            in_dim: c_int,
            stream: *mut c_void,
        ) -> c_int;
    }
}

/// Safe Rust wrapper over the C++/CUDA bridge (`cuda_bridge`) with `cpu-mock` fallback.
#[derive(Debug, Default, Clone, Copy)]
pub struct GpuBackend;

impl GpuBackend {
    pub fn new() -> Self {
        Self
    }

    pub fn is_mock() -> bool {
        !cfg!(all(feature = "cuda", not(feature = "cpu-mock")))
    }

    /// Returns the number of CUDA-capable GPUs detected at runtime (0 in `cpu-mock` builds).
    pub fn cuda_device_count() -> usize {
        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        {
            let mut count: std::ffi::c_int = 0;
            let rc = unsafe { sys::ss_cuda_device_count(&mut count) };
            if rc == sys::SS_OK && count > 0 {
                count as usize
            } else {
                0
            }
        }
        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        {
            0
        }
    }

    /// Allocates a 128-byte aligned VRAM buffer at startup.
    pub fn alloc_vram(&self, bytes: usize) -> Result<VramBuffer, MemoryError> {
        if bytes == 0 || !bytes.is_multiple_of(MIN_ALIGNMENT_BYTES) {
            return Err(MemoryError::InvalidPoolConfig(format!(
                "VRAM allocation ({bytes} bytes) must be a non-zero multiple of {MIN_ALIGNMENT_BYTES}"
            )));
        }

        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        {
            let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
            let rc = unsafe { sys::ss_alloc_vram(bytes, &mut raw) };
            if rc != sys::SS_OK || raw.is_null() {
                return Err(MemoryError::InvalidPoolConfig(format!(
                    "ss_alloc_vram failed (code={rc}) for {bytes} bytes"
                )));
            }
            let ptr = NonNull::new(raw as *mut u8).expect("checked non-null");
            Ok(VramBuffer { ptr, len: bytes })
        }

        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        {
            let layout = Layout::from_size_align(bytes, MIN_ALIGNMENT_BYTES).map_err(|e| {
                MemoryError::InvalidPoolConfig(format!("aligned VRAM mock layout error: {e}"))
            })?;
            let raw = unsafe { alloc_zeroed(layout) };
            let ptr = NonNull::new(raw).ok_or_else(|| {
                MemoryError::InvalidPoolConfig(format!("OOM allocating {bytes} mock VRAM bytes"))
            })?;
            Ok(VramBuffer {
                ptr,
                len: bytes,
                layout,
            })
        }
    }

    pub fn create_stream(&self, name: &'static str) -> Result<StreamHandle, MemoryError> {
        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        {
            let _ = name;
            let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
            let rc = unsafe { sys::ss_stream_create(&mut raw) };
            if rc != sys::SS_OK || raw.is_null() {
                return Err(MemoryError::InvalidPoolConfig(format!(
                    "ss_stream_create failed (code={rc})"
                )));
            }
            Ok(StreamHandle { raw })
        }

        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        Ok(StreamHandle { _name: name })
    }

    pub fn create_event(&self) -> Result<EventHandle, MemoryError> {
        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        {
            let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
            let rc = unsafe { sys::ss_event_create(&mut raw) };
            if rc != sys::SS_OK || raw.is_null() {
                return Err(MemoryError::InvalidPoolConfig(format!(
                    "ss_event_create failed (code={rc})"
                )));
            }
            Ok(EventHandle { raw })
        }

        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        Ok(EventHandle {
            in_flight: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn record_event(
        &self,
        event: &EventHandle,
        stream: &StreamHandle,
    ) -> Result<(), MemoryError> {
        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        {
            let rc = unsafe { sys::ss_event_record(event.raw, stream.raw) };
            if rc != sys::SS_OK {
                return Err(MemoryError::InvalidPoolConfig(format!(
                    "ss_event_record failed (code={rc})"
                )));
            }
            Ok(())
        }

        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        {
            let _ = (event, stream);
            Ok(())
        }
    }

    pub fn query_event(&self, event: &EventHandle) -> Result<EventStatus, MemoryError> {
        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        {
            let rc = unsafe { sys::ss_event_query(event.raw) };
            match rc {
                sys::SS_OK => Ok(EventStatus::Ready),
                sys::SS_NOT_READY => Ok(EventStatus::InFlight),
                _ => Err(MemoryError::InvalidPoolConfig(format!(
                    "ss_event_query failed (code={rc})"
                ))),
            }
        }

        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        {
            if event.in_flight.load(Ordering::Acquire) {
                Ok(EventStatus::InFlight)
            } else {
                Ok(EventStatus::Ready)
            }
        }
    }

    pub fn stream_wait_event(
        &self,
        stream: &StreamHandle,
        event: &EventHandle,
    ) -> Result<(), MemoryError> {
        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        {
            let rc = unsafe { sys::ss_stream_wait_event(stream.raw, event.raw) };
            if rc != sys::SS_OK {
                return Err(MemoryError::InvalidPoolConfig(format!(
                    "ss_stream_wait_event failed (code={rc})"
                )));
            }
            Ok(())
        }

        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        {
            let _ = (stream, event);
            Ok(())
        }
    }

    /// Issues an asynchronous Host-to-Device copy on `transfer_stream`.
    ///
    /// # Safety
    /// `dst_vram` must point to at least `bytes` writable VRAM bytes and `src_host` must point
    /// to at least `bytes` readable host bytes.
    pub unsafe fn memcpy_h2d_async(
        &self,
        dst_vram: *mut u8,
        src_host: *const u8,
        bytes: usize,
        stream: &StreamHandle,
    ) -> Result<(), MemoryError> {
        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        {
            let rc = sys::ss_memcpy_h2d_async(
                dst_vram as *mut std::ffi::c_void,
                src_host as *const std::ffi::c_void,
                bytes,
                stream.raw,
            );
            if rc != sys::SS_OK {
                return Err(MemoryError::InvalidPoolConfig(format!(
                    "ss_memcpy_h2d_async failed (code={rc})"
                )));
            }
            Ok(())
        }

        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        {
            let _ = stream;
            ptr::copy_nonoverlapping(src_host, dst_vram, bytes);
            Ok(())
        }
    }

    /// Copies `bytes` from VRAM (`src_vram`) back to host memory (`dst_host`) and synchronizes `stream`.
    ///
    /// # Safety
    /// Both pointers must be valid for at least `bytes`.
    pub unsafe fn memcpy_d2h(
        &self,
        dst_host: *mut u8,
        src_vram: *const u8,
        bytes: usize,
        stream: &StreamHandle,
    ) -> Result<(), MemoryError> {
        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        {
            let rc = sys::ss_memcpy_d2h(
                dst_host as *mut std::ffi::c_void,
                src_vram as *const std::ffi::c_void,
                bytes,
                stream.raw,
            );
            if rc != sys::SS_OK {
                return Err(MemoryError::InvalidPoolConfig(format!(
                    "ss_memcpy_d2h failed (code={rc})"
                )));
            }
            Ok(())
        }

        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        {
            let _ = stream;
            ptr::copy_nonoverlapping(src_vram, dst_host, bytes);
            Ok(())
        }
    }

    /// Warp-parallel BF16 matrix-vector multiply on GPU (`d_out[out_dim] = W[out_dim x in_dim] * d_x`).
    ///
    /// # Safety
    /// Device pointers must be valid for the specified dimensions.
    pub unsafe fn matvec_bf16(
        &self,
        d_w: *const u16,
        d_x: *const f32,
        d_out: *mut f32,
        out_dim: usize,
        in_dim: usize,
        stream: &StreamHandle,
    ) -> Result<(), MemoryError> {
        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        {
            let rc = sys::ss_matvec_bf16(
                d_w,
                d_x,
                d_out,
                out_dim as i32,
                in_dim as i32,
                stream.raw,
            );
            if rc != sys::SS_OK {
                return Err(MemoryError::InvalidPoolConfig(format!(
                    "ss_matvec_bf16 failed (code={rc})"
                )));
            }
            Ok(())
        }

        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        {
            let _ = (d_w, d_x, d_out, out_dim, in_dim, stream);
            Err(MemoryError::InvalidPoolConfig(
                "CUDA matvec_bf16 tidak tersedia di build cpu-mock".to_string(),
            ))
        }
    }

    /// Warp-parallel FP16 matrix-vector multiply on GPU (`d_out[out_dim] = W[out_dim x in_dim] * d_x`).
    ///
    /// # Safety
    /// Device pointers must be valid for the specified dimensions.
    pub unsafe fn matvec_f16(
        &self,
        d_w: *const u16,
        d_x: *const f32,
        d_out: *mut f32,
        out_dim: usize,
        in_dim: usize,
        stream: &StreamHandle,
    ) -> Result<(), MemoryError> {
        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        {
            let rc = sys::ss_matvec_f16(
                d_w,
                d_x,
                d_out,
                out_dim as i32,
                in_dim as i32,
                stream.raw,
            );
            if rc != sys::SS_OK {
                return Err(MemoryError::InvalidPoolConfig(format!(
                    "ss_matvec_f16 failed (code={rc})"
                )));
            }
            Ok(())
        }

        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        {
            let _ = (d_w, d_x, d_out, out_dim, in_dim, stream);
            Err(MemoryError::InvalidPoolConfig(
                "CUDA matvec_f16 tidak tersedia di build cpu-mock".to_string(),
            ))
        }
    }

    /// Executes reference FP32 matrix multiplication `C[m x n] = A[m x k] * B[k x n]`.
    ///
    /// # Safety
    /// `d_a`, `d_b`, and `d_c` must point to valid buffers of at least `m*k`, `k*n`, and `m*n`
    /// `f32` elements respectively.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f32(
        &self,
        d_a: *const f32,
        d_b: *const f32,
        d_c: *mut f32,
        m: usize,
        n: usize,
        k: usize,
        stream: &StreamHandle,
    ) -> Result<(), MemoryError> {
        if m == 0 || n == 0 || k == 0 {
            return Err(MemoryError::InvalidPoolConfig(
                "GEMM dimensions must be > 0".to_string(),
            ));
        }

        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        {
            let rc = sys::ss_gemm_f32(d_a, d_b, d_c, m as i32, n as i32, k as i32, stream.raw);
            if rc != sys::SS_OK {
                return Err(MemoryError::InvalidPoolConfig(format!(
                    "ss_gemm_f32 failed (code={rc})"
                )));
            }
            Ok(())
        }

        #[cfg(not(all(feature = "cuda", not(feature = "cpu-mock"))))]
        {
            let _ = stream;
            let a = std::slice::from_raw_parts(d_a, m * k);
            let b = std::slice::from_raw_parts(d_b, k * n);
            let c = std::slice::from_raw_parts_mut(d_c, m * n);
            for row in 0..m {
                for col in 0..n {
                    let mut acc = 0.0_f32;
                    for p in 0..k {
                        acc += a[row * k + p] * b[p * n + col];
                    }
                    c[row * n + col] = acc;
                }
            }
            Ok(())
        }
    }
}
