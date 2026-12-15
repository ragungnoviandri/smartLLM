/// Converts IEEE 754 BF16 (`u16`) to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts IEEE 754 FP16 (`u16`) to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal FP16
            let val = (frac as f32) * 2.0_f32.powi(-24);
            if sign != 0 {
                -val
            } else {
                val
            }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        let new_exp = (exp + (127 - 15)) << 23;
        f32::from_bits(sign | new_exp | (frac << 13))
    }
}

/// Fused RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0_f32;
    for &v in x {
        ss += v * v;
    }
    let inv_rms = 1.0_f32 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/// Rotary Position Embedding (NeoX half-split layout used by Llama, SmolLM2, Qwen2.5/Qwen3).
pub fn rope_inplace(
    vec: &mut [f32],
    pos: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) {
    let half = head_dim / 2;
    let pos_f = pos as f32;
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0_f32 / rope_theta.powf((2 * i) as f32 / (head_dim as f32));
            let angle = pos_f * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * cos_a - x1 * sin_a;
            vec[base + i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/// Interleaved Rotary Position Embedding (adjacent pairs `(x[2i], x[2i+1])` used by DeepSeek-V2 MLA).
pub fn rope_interleaved_inplace(
    vec: &mut [f32],
    pos: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) {
    let half = head_dim / 2;
    let pos_f = pos as f32;
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0_f32 / rope_theta.powf((2 * i) as f32 / (head_dim as f32));
            let angle = pos_f * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = vec[base + 2 * i];
            let x1 = vec[base + 2 * i + 1];
            vec[base + 2 * i] = x0 * cos_a - x1 * sin_a;
            vec[base + 2 * i + 1] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/// Fused SwiGLU activation: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu(out: &mut [f32], gate: &[f32], up: &[f32]) {
    for i in 0..out.len() {
        let g = gate[i];
        let silu = g / (1.0_f32 + (-g).exp());
        out[i] = silu * up[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, len: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let limit16 = len & !15;
    while i < limit16 {
        let a0 = _mm256_loadu_ps(a.add(i));
        let b0 = _mm256_loadu_ps(b.add(i));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        let a1 = _mm256_loadu_ps(a.add(i + 8));
        let b1 = _mm256_loadu_ps(b.add(i + 8));
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        i += 16;
    }
    let sum256 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(sum256);
    let lo = _mm256_castps256_ps128(sum256);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut acc = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < len {
        acc += *a.add(i) * *b.add(i);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(out: *mut f32, x: *const f32, scale: f32, len: usize) {
    use std::arch::x86_64::*;
    let s = _mm256_set1_ps(scale);
    let mut i = 0usize;
    let limit8 = len & !7;
    while i < limit8 {
        let o = _mm256_loadu_ps(out.add(i));
        let xv = _mm256_loadu_ps(x.add(i));
        _mm256_storeu_ps(out.add(i), _mm256_fmadd_ps(s, xv, o));
        i += 8;
    }
    while i < len {
        *out.add(i) += scale * *x.add(i);
        i += 1;
    }
}

/// Fast SIMD dot product `dot(a, b)` using AVX2+FMA when available.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: `len <= a.len()` and `len <= b.len()`.
        return unsafe { dot_f32_avx2(a.as_ptr(), b.as_ptr(), len) };
    }
    let mut acc = 0.0_f32;
    for i in 0..len {
        acc += a[i] * b[i];
    }
    acc
}

/// Fast SIMD accumulate `out[i] += scale * x[i]` using AVX2+FMA when available.
#[inline]
pub fn axpy_f32(out: &mut [f32], x: &[f32], scale: f32) {
    let len = out.len().min(x.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: `len <= out.len()` and `len <= x.len()`.
        unsafe { axpy_f32_avx2(out.as_mut_ptr(), x.as_ptr(), scale, len) };
        return;
    }
    for i in 0..len {
        out[i] += scale * x[i];
    }
}

/// Numerically stable in-place softmax.
pub fn softmax_inplace(vals: &mut [f32]) {
    if vals.is_empty() {
        return;
    }
    let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for v in vals.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    let inv = 1.0_f32 / sum.max(1e-12);
    for v in vals.iter_mut() {
        *v *= inv;
    }
}

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Persistent thread pool for zero-overhead row-parallel matvec dispatch across up to 24 CPU cores.
struct CpuWorkerPool {
    num_workers: usize,
    dispatch_lock: Mutex<()>,
    shared: Arc<PoolShared>,
}

struct PoolShared {
    state: Mutex<PoolJobState>,
    cv: Condvar,
    remaining: AtomicUsize,
}

struct PoolJobState {
    generation: u64,
    out_ptr: usize,
    out_dim: usize,
    fn_ptr: usize,
    ctx_ptr: usize,
}

type ErasedRowFn = unsafe fn(ctx_ptr: usize, out_ptr: *mut f32, start_row: usize, end_row: usize);

impl CpuWorkerPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<CpuWorkerPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let num_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 24);
            let num_workers = num_threads.saturating_sub(1);
            let shared = Arc::new(PoolShared {
                state: Mutex::new(PoolJobState {
                    generation: 0,
                    out_ptr: 0,
                    out_dim: 0,
                    fn_ptr: 0,
                    ctx_ptr: 0,
                }),
                cv: Condvar::new(),
                remaining: AtomicUsize::new(0),
            });

            for worker_idx in 0..num_workers {
                let s = Arc::clone(&shared);
                let total_threads = num_threads;
                let _ = std::thread::Builder::new()
                    .name(format!("smartllm-cpu-{worker_idx}"))
                    .spawn(move || {
                        let mut seen_gen = 0u64;
                        loop {
                            let (out_ptr, out_dim, fn_ptr, ctx_ptr) = {
                                let mut guard = s.state.lock().unwrap();
                                while guard.generation == seen_gen {
                                    guard = s.cv.wait(guard).unwrap();
                                }
                                seen_gen = guard.generation;
                                (guard.out_ptr, guard.out_dim, guard.fn_ptr, guard.ctx_ptr)
                            };

                            let chunk = out_dim.div_ceil(total_threads);
                            let start = (worker_idx + 1) * chunk;
                            if start < out_dim {
                                let end = (start + chunk).min(out_dim);
                                // SAFETY: `parallel_matvec_rows` blocks until `remaining == 0`,
                                // guaranteeing `out_ptr` and `ctx_ptr` outlive this worker slice,
                                // and each worker operates on a disjoint `[start..end)` range.
                                unsafe {
                                    let f: ErasedRowFn = std::mem::transmute(fn_ptr);
                                    f(ctx_ptr, out_ptr as *mut f32, start, end);
                                }
                            }
                            s.remaining.fetch_sub(1, Ordering::Release);
                        }
                    });
            }

            Self {
                num_workers,
                dispatch_lock: Mutex::new(()),
                shared,
            }
        })
    }

    fn execute<F>(&self, out: &mut [f32], out_dim: usize, row_fn: &F)
    where
        F: Fn(usize) -> f32 + Sync,
    {
        let _dispatch_guard = self.dispatch_lock.lock().unwrap();
        unsafe fn trampoline<F: Fn(usize) -> f32 + Sync>(
            ctx_ptr: usize,
            out_ptr: *mut f32,
            start_row: usize,
            end_row: usize,
        ) {
            let f = &*(ctx_ptr as *const F);
            for r in start_row..end_row {
                *out_ptr.add(r) = f(r);
            }
        }

        let total_threads = self.num_workers + 1;
        let chunk = out_dim.div_ceil(total_threads);

        if self.num_workers > 0 {
            self.shared
                .remaining
                .store(self.num_workers, Ordering::Release);
            {
                let mut guard = self.shared.state.lock().unwrap();
                guard.out_ptr = out.as_mut_ptr() as usize;
                guard.out_dim = out_dim;
                guard.fn_ptr = trampoline::<F> as *const () as usize;
                guard.ctx_ptr = (row_fn as *const F) as usize;
                guard.generation = guard.generation.wrapping_add(1);
            }
            self.shared.cv.notify_all();
        }

        // Main thread executes chunk 0 immediately.
        let main_end = chunk.min(out_dim);
        for (r, slot) in out.iter_mut().enumerate().take(main_end) {
            *slot = row_fn(r);
        }

        // Wait for all worker threads to finish their disjoint slices.
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
    }
}

/// Runs a row-parallel matrix-vector kernel across up to 24 persistent CPU worker threads.
/// Falls back to inline execution for small matrices to avoid dispatch overhead.
fn parallel_matvec_rows<F>(out: &mut [f32], out_dim: usize, row_fn: F)
where
    F: Fn(usize) -> f32 + Sync,
{
    let safe_out_dim = out_dim.min(out.len());
    if safe_out_dim < 256 {
        for (r, slot) in out.iter_mut().enumerate().take(safe_out_dim) {
            *slot = row_fn(r);
        }
        return;
    }

    CpuWorkerPool::global().execute(out, safe_out_dim, &row_fn);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_avx2(weight_row_bytes: *const u8, x: *const f32, in_dim: usize) -> f32 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut c = 0usize;
    let limit16 = in_dim & !15;

    while c < limit16 {
        let b0 = _mm_loadu_si128(weight_row_bytes.add(c * 2) as *const __m128i);
        let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b0)));
        let x0 = _mm256_loadu_ps(x.add(c));
        acc0 = _mm256_fmadd_ps(f0, x0, acc0);

        let b1 = _mm_loadu_si128(weight_row_bytes.add((c + 8) * 2) as *const __m128i);
        let f1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b1)));
        let x1 = _mm256_loadu_ps(x.add(c + 8));
        acc1 = _mm256_fmadd_ps(f1, x1, acc1);

        c += 16;
    }

    let sum256 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(sum256);
    let lo = _mm256_castps256_ps128(sum256);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut acc = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

    while c < in_dim {
        let off = c * 2;
        let bits = u16::from_le_bytes([*weight_row_bytes.add(off), *weight_row_bytes.add(off + 1)]);
        acc += bf16_to_f32(bits) * *x.add(c);
        c += 1;
    }
    acc
}

/// Matrix-vector multiply over row-major BF16 bytes: `out[r] = dot(W[r, :], x)`.
/// Uses AVX2+FMA SIMD + 24-core persistent thread pool on x86_64.
pub fn matvec_bf16(out: &mut [f32], weight_bytes: &[u8], x: &[f32], out_dim: usize, in_dim: usize) {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    parallel_matvec_rows(out, out_dim, |r| {
        let row_byte_start = r * in_dim * 2;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `row_byte_start + in_dim * 2 <= weight_bytes.len()` and `x.len() >= in_dim`.
            return unsafe {
                dot_bf16_avx2(weight_bytes.as_ptr().add(row_byte_start), x.as_ptr(), in_dim)
            };
        }

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;
        let mut c = 0;
        let limit = in_dim & !3;
        while c < limit {
            let off = row_byte_start + c * 2;
            let b0 = u16::from_le_bytes([weight_bytes[off], weight_bytes[off + 1]]);
            let b1 = u16::from_le_bytes([weight_bytes[off + 2], weight_bytes[off + 3]]);
            let b2 = u16::from_le_bytes([weight_bytes[off + 4], weight_bytes[off + 5]]);
            let b3 = u16::from_le_bytes([weight_bytes[off + 6], weight_bytes[off + 7]]);
            acc0 += bf16_to_f32(b0) * x[c];
            acc1 += bf16_to_f32(b1) * x[c + 1];
            acc2 += bf16_to_f32(b2) * x[c + 2];
            acc3 += bf16_to_f32(b3) * x[c + 3];
            c += 4;
        }
        let mut acc = (acc0 + acc1) + (acc2 + acc3);
        while c < in_dim {
            let off = row_byte_start + c * 2;
            let bits = u16::from_le_bytes([weight_bytes[off], weight_bytes[off + 1]]);
            acc += bf16_to_f32(bits) * x[c];
            c += 1;
        }
        acc
    });
}

/// Matrix-vector multiply over row-major FP16 bytes.
pub fn matvec_f16(out: &mut [f32], weight_bytes: &[u8], x: &[f32], out_dim: usize, in_dim: usize) {
    parallel_matvec_rows(out, out_dim, |r| {
        let row_byte_start = r * in_dim * 2;
        let mut acc = 0.0_f32;
        for c in 0..in_dim {
            let off = row_byte_start + c * 2;
            let bits = u16::from_le_bytes([weight_bytes[off], weight_bytes[off + 1]]);
            acc += f16_to_f32(bits) * x[c];
        }
        acc
    });
}

/// Matrix-vector multiply over row-major FP32 bytes.
pub fn matvec_f32(out: &mut [f32], weight_bytes: &[u8], x: &[f32], out_dim: usize, in_dim: usize) {
    parallel_matvec_rows(out, out_dim, |r| {
        let row_byte_start = r * in_dim * 4;
        let mut acc = 0.0_f32;
        for c in 0..in_dim {
            let off = row_byte_start + c * 4;
            let w = f32::from_le_bytes([
                weight_bytes[off],
                weight_bytes[off + 1],
                weight_bytes[off + 2],
                weight_bytes[off + 3],
            ]);
            acc += w * x[c];
        }
        acc
    });
}

/// Packed W4A16 (symmetric 4-bit weights + per-group FP32 scale) reducing PCIe/RAM transfer ~75%.
#[derive(Debug, Clone)]
pub struct W4A16Matrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub group_size: usize,
    /// Two signed 4-bit values `[-8, 7]` (stored as `q + 8` in `[0, 15]`) packed per byte.
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
}

impl W4A16Matrix {
    /// Quantizes a row-major `f32` matrix `[out_dim x in_dim]` into W4A16.
    pub fn quantize(weights: &[f32], out_dim: usize, in_dim: usize, group_size: usize) -> Self {
        assert_eq!(weights.len(), out_dim * in_dim);
        let groups_per_row = in_dim.div_ceil(group_size);
        let mut packed = Vec::with_capacity((out_dim * in_dim).div_ceil(2));
        let mut scales = Vec::with_capacity(out_dim * groups_per_row);

        for r in 0..out_dim {
            let row = &weights[r * in_dim..(r + 1) * in_dim];
            for g in 0..groups_per_row {
                let start = g * group_size;
                let end = (start + group_size).min(in_dim);
                let max_abs = row[start..end]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0_f32, f32::max);
                let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
                scales.push(scale);
            }
        }

        let mut i = 0;
        while i < weights.len() {
            let r0 = i / in_dim;
            let c0 = i % in_dim;
            let s0 = scales[r0 * groups_per_row + c0 / group_size];
            let q0 = ((weights[i] / s0).round().clamp(-8.0, 7.0) as i8 + 8) as u8;

            let q1 = if i + 1 < weights.len() {
                let r1 = (i + 1) / in_dim;
                let c1 = (i + 1) % in_dim;
                let s1 = scales[r1 * groups_per_row + c1 / group_size];
                ((weights[i + 1] / s1).round().clamp(-8.0, 7.0) as i8 + 8) as u8
            } else {
                8
            };
            packed.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            i += 2;
        }

        Self {
            out_dim,
            in_dim,
            group_size,
            packed,
            scales,
        }
    }

    /// Computes `out = W_dequant * x` directly from packed 4-bit weights (CPU Cold-Miss GEMV).
    pub fn matvec(&self, out: &mut [f32], x: &[f32]) {
        let groups_per_row = self.in_dim.div_ceil(self.group_size);
        parallel_matvec_rows(out, self.out_dim, |r| {
            let mut acc = 0.0_f32;
            let row_base = r * self.in_dim;
            for c in 0..self.in_dim {
                let flat = row_base + c;
                let byte = self.packed[flat / 2];
                let nibble = if flat % 2 == 0 {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                let q = (nibble as i8) - 8;
                let scale = self.scales[r * groups_per_row + c / self.group_size];
                acc += (q as f32 * scale) * x[c];
            }
            acc
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_w4a16_quantize_and_matvec_accuracy() {
        let w = vec![0.5, -1.0, 0.25, 0.75, -0.5, 0.5, 1.0, -0.25];
        let x = vec![1.0, 2.0, -1.0, 0.5];
        let q = W4A16Matrix::quantize(&w, 2, 4, 4);
        let mut out = vec![0.0; 2];
        q.matvec(&mut out, &x);

        // Exact: row0 = 0.5*1 - 1.0*2 + 0.25*(-1) + 0.75*0.5 = -1.375
        // Exact: row1 = -0.5*1 + 0.5*2 + 1.0*(-1) - 0.25*0.5 = -0.625
        assert!((out[0] - (-1.375)).abs() < 0.25, "out[0]={}", out[0]);
        assert!((out[1] - (-0.625)).abs() < 0.25, "out[1]={}", out[1]);
    }

    #[test]
    fn test_rmsnorm_and_swiglu() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let w = [1.0, 1.0, 1.0, 1.0];
        let mut out = [0.0; 4];
        rmsnorm(&mut out, &x, &w, 1e-5);
        assert!(out[3] > out[0] && out[0] > 0.0);

        let mut sw = [0.0; 4];
        swiglu(&mut sw, &x, &w);
        assert!(sw[0] > 0.7 && sw[0] < 0.75);
    }

    #[test]
    fn test_parallel_matvec_bf16_matches_exact() {
        let out_dim = 512usize;
        let in_dim = 128usize;
        let one_bf16 = ((1.0_f32.to_bits() >> 16) as u16).to_le_bytes();
        let mut w_bytes = Vec::with_capacity(out_dim * in_dim * 2);
        for _ in 0..(out_dim * in_dim) {
            w_bytes.extend_from_slice(&one_bf16);
        }
        let x = vec![2.0_f32; in_dim];
        let mut out = vec![0.0_f32; out_dim];
        matvec_bf16(&mut out, &w_bytes, &x, out_dim, in_dim);
        for (r, &v) in out.iter().enumerate() {
            assert!((v - 256.0).abs() < 1e-3, "row {r} got {v}");
        }
    }
}
