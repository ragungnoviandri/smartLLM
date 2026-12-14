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

/// Fused SwiGLU activation: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu(out: &mut [f32], gate: &[f32], up: &[f32]) {
    for i in 0..out.len() {
        let g = gate[i];
        let silu = g / (1.0_f32 + (-g).exp());
        out[i] = silu * up[i];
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

/// Matrix-vector multiply over row-major BF16 bytes: `out[r] = dot(W[r, :], x)`.
pub fn matvec_bf16(out: &mut [f32], weight_bytes: &[u8], x: &[f32], out_dim: usize, in_dim: usize) {
    for (r, out_slot) in out.iter_mut().enumerate().take(out_dim) {
        let row_byte_start = r * in_dim * 2;
        let mut acc = 0.0_f32;
        for c in 0..in_dim {
            let off = row_byte_start + c * 2;
            let bits = u16::from_le_bytes([weight_bytes[off], weight_bytes[off + 1]]);
            acc += bf16_to_f32(bits) * x[c];
        }
        *out_slot = acc;
    }
}

/// Matrix-vector multiply over row-major FP16 bytes.
pub fn matvec_f16(out: &mut [f32], weight_bytes: &[u8], x: &[f32], out_dim: usize, in_dim: usize) {
    for (r, out_slot) in out.iter_mut().enumerate().take(out_dim) {
        let row_byte_start = r * in_dim * 2;
        let mut acc = 0.0_f32;
        for c in 0..in_dim {
            let off = row_byte_start + c * 2;
            let bits = u16::from_le_bytes([weight_bytes[off], weight_bytes[off + 1]]);
            acc += f16_to_f32(bits) * x[c];
        }
        *out_slot = acc;
    }
}

/// Matrix-vector multiply over row-major FP32 bytes.
pub fn matvec_f32(out: &mut [f32], weight_bytes: &[u8], x: &[f32], out_dim: usize, in_dim: usize) {
    for (r, out_slot) in out.iter_mut().enumerate().take(out_dim) {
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
        *out_slot = acc;
    }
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
        for (r, out_slot) in out.iter_mut().enumerate().take(self.out_dim) {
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
            *out_slot = acc;
        }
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
}
