use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use eframe::egui;

pub const ICON_SIZE: u32 = 64;

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn alpha_blend(dst: &mut [u8; 4], src: [f32; 4]) {
    let sa = src[3].clamp(0.0, 1.0);
    if sa <= 0.0 {
        return;
    }
    let da = dst[3] as f32 / 255.0;
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        return;
    }
    for c in 0..3 {
        let dc = dst[c] as f32 / 255.0;
        let out_c = (src[c] * sa + dc * da * (1.0 - sa)) / out_a;
        dst[c] = (out_c.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    dst[3] = (out_a.clamp(0.0, 1.0) * 255.0).round() as u8;
}

/// Signed distance from point `(px, py)` to a rounded box centered at `(0, 0)` with half-size `(bx, by)`.
fn sd_rounded_box(px: f32, py: f32, bx: f32, by: f32, r: f32) -> f32 {
    let qx = px.abs() - bx + r;
    let qy = py.abs() - by + r;
    let outside = (qx.max(0.0).hypot(qy.max(0.0))) - r;
    let inside = qx.max(qy).min(0.0);
    outside + inside
}

/// Signed distance to a regular hexagon centered at `(0, 0)` with inradius `r`.
fn sd_hexagon(px: f32, py: f32, r: f32) -> f32 {
    // kx = -sqrt(3)/2, ky = 0.5, kz = tan(30 deg) = 1/sqrt(3)
    const KX: f32 = -0.866_025_4;
    const KY: f32 = 0.5;
    const KZ: f32 = 0.577_350_26;
    let mut x = px.abs();
    let mut y = py.abs();
    let dot = (KX * x + KY * y).min(0.0);
    x -= 2.0 * dot * KX;
    y -= 2.0 * dot * KY;
    x -= x.clamp(-KZ * r, KZ * r);
    y -= r;
    let dist = x.hypot(y);
    if y < 0.0 {
        -dist
    } else {
        dist
    }
}

/// Distance from `(px, py)` to line segment `(ax, ay) -> (bx, by)`.
fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let denom = (bax * bax + bay * bay).max(1e-6);
    let h = ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0);
    (pax - bax * h).hypot(pay - bay * h)
}

/// Generates a crisp 64x64 RGBA emblem for smartLLM (dark obsidian rounded tile, cyan/indigo
/// hexagonal shard ring, neural routing spokes, and bright cyan core).
pub fn generate_icon_rgba() -> (Vec<u8>, u32, u32) {
    let size = ICON_SIZE as usize;
    let mut rgba = vec![0u8; size * size * 4];
    let center = (size as f32 - 1.0) * 0.5;

    // 6 shard vertices around the hexagonal ring.
    let ring_r = 18.5_f32;
    let mut hex_nodes = [(0.0_f32, 0.0_f32); 6];
    for (i, node) in hex_nodes.iter_mut().enumerate() {
        let angle = (i as f32) * std::f32::consts::FRAC_PI_3 - std::f32::consts::FRAC_PI_6;
        *node = (ring_r * angle.cos(), ring_r * angle.sin());
    }

    for y in 0..size {
        for x in 0..size {
            let px = x as f32 - center;
            let py = y as f32 - center;
            let mut pixel = [0u8; 4];

            // 1. Rounded obsidian card background with subtle diagonal navy-indigo gradient.
            let bg_sd = sd_rounded_box(px, py, 29.0, 29.0, 11.0);
            let bg_cov = 1.0 - smoothstep(-0.8, 0.8, bg_sd);
            if bg_cov > 0.0 {
                let grad = ((px + py) / 60.0 + 0.5).clamp(0.0, 1.0);
                let r = 0.043 + 0.040 * grad;
                let g = 0.067 + 0.055 * grad;
                let b = 0.125 + 0.130 * grad;
                alpha_blend(&mut pixel, [r, g, b, bg_cov]);

                // Soft border highlight.
                let border_alpha = (1.0 - smoothstep(0.0, 1.6, (bg_sd + 1.0).abs())) * 0.65;
                alpha_blend(&mut pixel, [0.22, 0.74, 0.96, border_alpha * bg_cov]);
            }

            // 2. Subtle ambient cyan/indigo radial glow behind the shard ring.
            let radial = px.hypot(py);
            let glow = (1.0 - smoothstep(2.0, 24.0, radial)) * 0.30;
            if glow > 0.0 && bg_cov > 0.0 {
                alpha_blend(&mut pixel, [0.13, 0.83, 0.93, glow * bg_cov]);
            }

            // 3. Neural routing spokes from center to every other shard node (active top-3 MoE paths).
            for (i, &(nx, ny)) in hex_nodes.iter().enumerate() {
                let d_spoke = dist_to_segment(px, py, 0.0, 0.0, nx, ny);
                let is_hot = i % 2 == 0;
                let thickness = if is_hot { 1.35 } else { 0.9 };
                let spoke_cov = 1.0 - smoothstep(thickness - 0.6, thickness + 0.7, d_spoke);
                if spoke_cov > 0.0 {
                    let color = if is_hot {
                        [0.13, 0.83, 0.93, 0.85 * spoke_cov]
                    } else {
                        [0.39, 0.40, 0.95, 0.48 * spoke_cov]
                    };
                    alpha_blend(&mut pixel, color);
                }
            }

            // 4. Hexagonal shard ring outline (cyan -> indigo blend).
            let hex_sd = sd_hexagon(px, py, 16.5);
            let ring_cov = 1.0 - smoothstep(1.2, 2.5, hex_sd.abs());
            if ring_cov > 0.0 {
                let t = ((px / 32.0) + 0.5).clamp(0.0, 1.0);
                let col = [
                    0.13 * (1.0 - t) + 0.45 * t,
                    0.83 * (1.0 - t) + 0.42 * t,
                    0.93 * (1.0 - t) + 0.96 * t,
                    ring_cov,
                ];
                alpha_blend(&mut pixel, col);
            }

            // 5. Six outer MoE shard nodes.
            for (i, &(nx, ny)) in hex_nodes.iter().enumerate() {
                let d_node = (px - nx).hypot(py - ny);
                let node_cov = 1.0 - smoothstep(2.4, 3.5, d_node);
                if node_cov > 0.0 {
                    let col = if i % 2 == 0 {
                        [0.20, 0.92, 0.98, node_cov]
                    } else {
                        [0.52, 0.54, 0.98, node_cov]
                    };
                    alpha_blend(&mut pixel, col);
                }
            }

            // 6. Central VRAM Tier-0 core diamond/circle.
            let core_d = radial;
            let core_outer = 1.0 - smoothstep(5.4, 6.7, core_d);
            if core_outer > 0.0 {
                alpha_blend(&mut pixel, [0.06, 0.09, 0.17, core_outer]);
            }
            let core_inner = 1.0 - smoothstep(3.4, 4.7, core_d);
            if core_inner > 0.0 {
                alpha_blend(&mut pixel, [0.40, 0.96, 1.00, core_inner]);
            }

            let idx = (y * size + x) * 4;
            rgba[idx..idx + 4].copy_from_slice(&pixel);
        }
    }

    (rgba, ICON_SIZE, ICON_SIZE)
}

/// Builds a `tray_icon::Icon` from the programmatic RGBA emblem.
pub fn build_tray_icon() -> Result<tray_icon::Icon, tray_icon::BadIcon> {
    let (rgba, width, height) = generate_icon_rgba();
    tray_icon::Icon::from_rgba(rgba, width, height)
}

/// Builds an `egui::IconData` for the native window / taskbar icon.
pub fn build_viewport_icon() -> egui::IconData {
    let (rgba, width, height) = generate_icon_rgba();
    egui::IconData {
        rgba,
        width,
        height,
    }
}

/// Encodes the 64x64 RGBA emblem into a valid Windows `.ico` file (32-bit BGRA BMP-in-ICO).
pub fn encode_ico_bytes() -> Vec<u8> {
    let (rgba, width, height) = generate_icon_rgba();
    let w = width as usize;
    let h = height as usize;

    // 40-byte BITMAPINFOHEADER + BGRA bottom-up pixel array + 1-bit AND mask (4-byte row aligned).
    let and_row_bytes = w.div_ceil(32) * 4;
    let pixel_bytes = w * h * 4;
    let and_bytes = and_row_bytes * h;
    let dib_size = 40 + pixel_bytes + and_bytes;

    let mut out = Vec::with_capacity(6 + 16 + dib_size);

    // ICONDIR header (6 bytes): reserved=0, type=1 (ICO), count=1.
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());

    // ICONDIRENTRY (16 bytes).
    out.push(width as u8);
    out.push(height as u8);
    out.push(0); // color count (0 for >= 8bpp)
    out.push(0); // reserved
    out.extend_from_slice(&1u16.to_le_bytes()); // color planes
    out.extend_from_slice(&32u16.to_le_bytes()); // bits per pixel
    out.extend_from_slice(&(dib_size as u32).to_le_bytes());
    out.extend_from_slice(&(22u32).to_le_bytes()); // offset to DIB

    // BITMAPINFOHEADER (40 bytes). Note biHeight = 2 * height (XOR + AND mask).
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    out.extend_from_slice(&((height * 2) as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // planes
    out.extend_from_slice(&32u16.to_le_bytes()); // bpp
    out.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    out.extend_from_slice(&((pixel_bytes + and_bytes) as u32).to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes()); // x ppm
    out.extend_from_slice(&0i32.to_le_bytes()); // y ppm
    out.extend_from_slice(&0u32.to_le_bytes()); // clr used
    out.extend_from_slice(&0u32.to_le_bytes()); // clr important

    // XOR mask: BGRA stored bottom-up.
    for y in (0..h).rev() {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            out.push(rgba[idx + 2]); // B
            out.push(rgba[idx + 1]); // G
            out.push(rgba[idx]); // R
            out.push(rgba[idx + 3]); // A
        }
    }

    // AND mask: 0 = opaque/use alpha channel, 1 = transparent if alpha == 0.
    for y in (0..h).rev() {
        let mut row = vec![0u8; and_row_bytes];
        for x in 0..w {
            let alpha = rgba[(y * w + x) * 4 + 3];
            if alpha == 0 {
                row[x / 8] |= 1 << (7 - (x % 8));
            }
        }
        out.extend_from_slice(&row);
    }

    out
}

/// Writes the generated Windows `.ico` emblem to `path`.
pub fn write_ico_file(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let bytes = encode_ico_bytes();
    let mut file = File::create(path)?;
    file.write_all(&bytes)?;
    file.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_icon_rgba_and_ico_encoding() {
        let (rgba, w, h) = generate_icon_rgba();
        assert_eq!(w, 64);
        assert_eq!(h, 64);
        assert_eq!(rgba.len(), 64 * 64 * 4);

        // Center pixel (32, 32) must be visible (non-zero alpha) inside the bright neural core.
        let center_idx = (32 * 64 + 32) * 4;
        assert!(rgba[center_idx + 3] > 200);

        // Encode Windows ICO and verify magic header: reserved=0, type=1, count=1.
        let ico = encode_ico_bytes();
        assert!(ico.len() > 22);
        assert_eq!(&ico[0..6], &[0, 0, 1, 0, 1, 0]);
    }
}
