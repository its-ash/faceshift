use crate::types::{FrameMut, FrameRef, Landmarks5};
use rayon::prelude::*;

/// Standard InsightFace ArcFace 112x112 5-point landmark template.
pub const ARCFACE_112_DST: Landmarks5 = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// Standard FFHQ 512x512 5-point landmark template (used by GFPGAN / GPEN).
pub const FFHQ_512_DST: Landmarks5 = [
    [192.981_38, 239.947_08],
    [318.902_77, 240.193_6],
    [256.634_16, 314.019_35],
    [201.261_17, 371.410_43],
    [313.089_05, 371.151_18],
];

/// 2x3 affine matrix `[a, b, tx, c, d, ty]` mapping `(x, y) -> (a*x + b*y + tx, c*x + d*y + ty)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine2x3 {
    pub m: [f32; 6],
}

impl Affine2x3 {
    #[inline]
    pub fn apply(self, x: f32, y: f32) -> (f32, f32) {
        (
            self.m[0] * x + self.m[1] * y + self.m[2],
            self.m[3] * x + self.m[4] * y + self.m[5],
        )
    }

    /// Invert the 2x3 affine transform. Returns `None` if singular.
    #[inline]
    pub fn invert(self) -> Option<Self> {
        let [a, b, tx, c, d, ty] = self.m;
        let det = a * d - b * c;
        if det.abs() < 1e-10 {
            return None;
        }
        let inv_det = 1.0 / det;
        let ia = d * inv_det;
        let ib = -b * inv_det;
        let ic = -c * inv_det;
        let id = a * inv_det;
        let itx = -(ia * tx + ib * ty);
        let ity = -(ic * tx + id * ty);
        Some(Self {
            m: [ia, ib, itx, ic, id, ity],
        })
    }
}

/// Return the scaled ArcFace 5-point template for a target crop size (`112`, `128`, `256`, `512`).
pub fn arcface_template(size: usize) -> Landmarks5 {
    let s = size as f32;
    let (ratio, diff_x) = if size.is_multiple_of(112) {
        (s / 112.0, 0.0)
    } else {
        let r = s / 128.0;
        (r, 8.0 * r)
    };
    let mut dst = [[0.0_f32; 2]; 5];
    for i in 0..5 {
        dst[i][0] = ARCFACE_112_DST[i][0] * ratio + diff_x;
        dst[i][1] = ARCFACE_112_DST[i][1] * ratio;
    }
    dst
}

/// Return the scaled FFHQ 5-point template for a target crop size (`256` or `512`).
pub fn ffhq_template(size: usize) -> Landmarks5 {
    let scale = size as f32 / 512.0;
    let mut dst = [[0.0_f32; 2]; 5];
    for i in 0..5 {
        dst[i][0] = FFHQ_512_DST[i][0] * scale;
        dst[i][1] = FFHQ_512_DST[i][1] * scale;
    }
    dst
}

/// Closed-form orientation-preserving 2D similarity transform (Umeyama) mapping `src -> dst`.
pub fn estimate_similarity_transform(src: &Landmarks5, dst: &Landmarks5) -> Affine2x3 {
    let mut mx_s = 0.0_f64;
    let mut my_s = 0.0_f64;
    let mut mx_d = 0.0_f64;
    let mut my_d = 0.0_f64;
    for i in 0..5 {
        mx_s += f64::from(src[i][0]);
        my_s += f64::from(src[i][1]);
        mx_d += f64::from(dst[i][0]);
        my_d += f64::from(dst[i][1]);
    }
    mx_s *= 0.2;
    my_s *= 0.2;
    mx_d *= 0.2;
    my_d *= 0.2;

    let mut denom = 0.0_f64;
    let mut num_a = 0.0_f64;
    let mut num_b = 0.0_f64;
    for i in 0..5 {
        let sx = f64::from(src[i][0]) - mx_s;
        let sy = f64::from(src[i][1]) - my_s;
        let dx = f64::from(dst[i][0]) - mx_d;
        let dy = f64::from(dst[i][1]) - my_d;
        denom += sx * sx + sy * sy;
        num_a += sx * dx + sy * dy;
        num_b += sx * dy - sy * dx;
    }

    if denom < 1e-10 {
        return Affine2x3 {
            m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        };
    }

    let a = num_a / denom;
    let b = num_b / denom;
    let tx = mx_d - (a * mx_s - b * my_s);
    let ty = my_d - (b * mx_s + a * my_s);

    Affine2x3 {
        m: [a as f32, -b as f32, tx as f32, b as f32, a as f32, ty as f32],
    }
}

/// Warp an aligned RGB8 crop (`dst_size x dst_size x 3`) from a BGRA/RGBA frame using `src -> dst` matrix.
pub fn warp_crop_rgb(frame: &FrameRef<'_>, src_to_dst: Affine2x3, dst_size: usize) -> Vec<u8> {
    let mut out = vec![0_u8; dst_size * dst_size * 3];
    let Some(inv) = src_to_dst.invert() else {
        return out;
    };
    let (r_idx, g_idx, b_idx) = frame.format.channel_indices();
    let w = frame.width;
    let h = frame.height;
    let stride = frame.stride;
    let data = frame.data;
    let max_x = (w.saturating_sub(1)) as f32;
    let max_y = (h.saturating_sub(1)) as f32;

    for dy in 0..dst_size {
        let yf = dy as f32;
        let row_off = dy * dst_size * 3;
        for dx in 0..dst_size {
            let (sx, sy) = inv.apply(dx as f32, yf);
            let dst_idx = row_off + dx * 3;
            if sx < -0.5 || sy < -0.5 || sx > max_x + 0.5 || sy > max_y + 0.5 {
                continue;
            }
            let cx = sx.clamp(0.0, max_x);
            let cy = sy.clamp(0.0, max_y);
            let x0 = cx.floor() as usize;
            let y0 = cy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fx = cx - x0 as f32;
            let fy = cy - y0 as f32;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let p00 = y0 * stride + x0 * 4;
            let p10 = y0 * stride + x1 * 4;
            let p01 = y1 * stride + x0 * 4;
            let p11 = y1 * stride + x1 * 4;

            let r = f32::from(data[p00 + r_idx]) * w00
                + f32::from(data[p10 + r_idx]) * w10
                + f32::from(data[p01 + r_idx]) * w01
                + f32::from(data[p11 + r_idx]) * w11;
            let g = f32::from(data[p00 + g_idx]) * w00
                + f32::from(data[p10 + g_idx]) * w10
                + f32::from(data[p01 + g_idx]) * w01
                + f32::from(data[p11 + g_idx]) * w11;
            let b = f32::from(data[p00 + b_idx]) * w00
                + f32::from(data[p10 + b_idx]) * w10
                + f32::from(data[p01 + b_idx]) * w01
                + f32::from(data[p11 + b_idx]) * w11;

            out[dst_idx] = r.round().clamp(0.0, 255.0) as u8;
            out[dst_idx + 1] = g.round().clamp(0.0, 255.0) as u8;
            out[dst_idx + 2] = b.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Resize an RGB8 image using bilinear interpolation.
pub fn resize_rgb_bilinear(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut out = vec![0_u8; dst_w * dst_h * 3];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    let max_x = (src_w.saturating_sub(1)) as f32;
    let max_y = (src_h.saturating_sub(1)) as f32;

    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        let row_dst = dy * dst_w * 3;
        for dx in 0..dst_w {
            let sx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let p00 = (y0 * src_w + x0) * 3;
            let p10 = (y0 * src_w + x1) * 3;
            let p01 = (y1 * src_w + x0) * 3;
            let p11 = (y1 * src_w + x1) * 3;
            let d = row_dst + dx * 3;

            for c in 0..3 {
                let v = f32::from(src[p00 + c]) * w00
                    + f32::from(src[p10 + c]) * w10
                    + f32::from(src[p01 + c]) * w01
                    + f32::from(src[p11 + c]) * w11;
                out[d + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Resize a single-channel `f32` mask using bilinear interpolation.
pub fn resize_mask_bilinear(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut out = vec![0.0_f32; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    let max_x = (src_w.saturating_sub(1)) as f32;
    let max_y = (src_h.saturating_sub(1)) as f32;

    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        for dx in 0..dst_w {
            let sx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let v = src[y0 * src_w + x0] * (1.0 - fx) * (1.0 - fy)
                + src[y0 * src_w + x1] * fx * (1.0 - fy)
                + src[y1 * src_w + x0] * (1.0 - fx) * fy
                + src[y1 * src_w + x1] * fx * fy;
            out[dy * dst_w + dx] = v.clamp(0.0, 1.0);
        }
    }
    out
}

/// Warp an aligned swapped RGB8 face and its `f32` alpha mask (`crop_size x crop_size`)
/// back onto `frame` using `src_to_dst` (the frame -> crop affine transform).
/// Respects optional split-screen divider `split_x` (pixels to the left of `split_x` stay untouched).
pub fn blend_face_back(
    frame: &mut FrameMut<'_>,
    swapped_rgb: &[u8],
    mask: &[f32],
    crop_size: usize,
    src_to_dst: Affine2x3,
    blend_strength: f32,
    split_x: usize,
) {
    let Some(dst_to_src) = src_to_dst.invert() else {
        return;
    };

    // Project crop corners back to frame space to bound the tight ROI.
    let s = (crop_size - 1) as f32;
    let corners = [
        dst_to_src.apply(0.0, 0.0),
        dst_to_src.apply(s, 0.0),
        dst_to_src.apply(0.0, s),
        dst_to_src.apply(s, s),
    ];
    let min_x = corners
        .iter()
        .map(|c| c.0)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(split_x as f32)
        .max(0.0) as usize;
    let max_x = corners
        .iter()
        .map(|c| c.0)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min((frame.width.saturating_sub(1)) as f32) as usize;
    let min_y = corners
        .iter()
        .map(|c| c.1)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as usize;
    let max_y = corners
        .iter()
        .map(|c| c.1)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min((frame.height.saturating_sub(1)) as f32) as usize;

    if min_x > max_x || min_y > max_y {
        return;
    }

    let (r_idx, g_idx, b_idx) = frame.format.channel_indices();
    let stride = frame.stride;
    let max_c = (crop_size - 1) as f32;
    let strength = blend_strength.clamp(0.0, 1.0);
    let m = src_to_dst.m;

    let roi_rows = max_y - min_y + 1;
    let slice_start = min_y * stride;
    let slice_end = (max_y + 1) * stride;
    let roi_slice = &mut frame.data[slice_start..slice_end];

    let process_row = |(rel_y, row): (usize, &mut [u8])| {
        let fy_frame = (min_y + rel_y) as f32;
        let base_cx = m[1] * fy_frame + m[2];
        let base_cy = m[4] * fy_frame + m[5];

        for x in min_x..=max_x {
            let fx_frame = x as f32;
            let cx = m[0] * fx_frame + base_cx;
            let cy = m[3] * fx_frame + base_cy;
            if cx < 0.0 || cy < 0.0 || cx >= max_c || cy >= max_c {
                continue;
            }

            let x0 = cx as usize;
            let y0 = cy as usize;
            let x1 = x0 + 1;
            let y1 = y0 + 1;
            let fx = cx - x0 as f32;
            let fy = cy - y0 as f32;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let m00 = mask[y0 * crop_size + x0];
            let m10 = mask[y0 * crop_size + x1];
            let m01 = mask[y1 * crop_size + x0];
            let m11 = mask[y1 * crop_size + x1];
            let alpha = (m00 * w00 + m10 * w10 + m01 * w01 + m11 * w11) * strength;
            if alpha <= 0.002 {
                continue;
            }

            let p00 = (y0 * crop_size + x0) * 3;
            let p10 = (y0 * crop_size + x1) * 3;
            let p01 = (y1 * crop_size + x0) * 3;
            let p11 = (y1 * crop_size + x1) * 3;

            let sr = f32::from(swapped_rgb[p00]) * w00
                + f32::from(swapped_rgb[p10]) * w10
                + f32::from(swapped_rgb[p01]) * w01
                + f32::from(swapped_rgb[p11]) * w11;
            let sg = f32::from(swapped_rgb[p00 + 1]) * w00
                + f32::from(swapped_rgb[p10 + 1]) * w10
                + f32::from(swapped_rgb[p01 + 1]) * w01
                + f32::from(swapped_rgb[p11 + 1]) * w11;
            let sb = f32::from(swapped_rgb[p00 + 2]) * w00
                + f32::from(swapped_rgb[p10 + 2]) * w10
                + f32::from(swapped_rgb[p01 + 2]) * w01
                + f32::from(swapped_rgb[p11 + 2]) * w11;

            let inv_a = 1.0 - alpha;
            let dst_off = x * 4;
            row[dst_off + r_idx] = (sr * alpha + f32::from(row[dst_off + r_idx]) * inv_a)
                .round()
                .clamp(0.0, 255.0) as u8;
            row[dst_off + g_idx] = (sg * alpha + f32::from(row[dst_off + g_idx]) * inv_a)
                .round()
                .clamp(0.0, 255.0) as u8;
            row[dst_off + b_idx] = (sb * alpha + f32::from(row[dst_off + b_idx]) * inv_a)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    };

    if roi_rows >= 96 {
        roi_slice
            .par_chunks_exact_mut(stride)
            .enumerate()
            .for_each(process_row);
    } else {
        roi_slice
            .chunks_exact_mut(stride)
            .enumerate()
            .for_each(process_row);
    }
}

/// Draw a crisp 2-pixel vertical split-screen divider line at `split_x`.
pub fn draw_split_divider(frame: &mut FrameMut<'_>, split_x: usize) {
    if split_x == 0 || split_x + 1 >= frame.width {
        return;
    }
    let (r_idx, g_idx, b_idx) = frame.format.channel_indices();
    for y in 0..frame.height {
        let row = y * frame.stride;
        for dx in 0..2 {
            let off = row + (split_x + dx) * 4;
            frame.data[off + r_idx] = 255;
            frame.data[off + g_idx] = 255;
            frame.data[off + b_idx] = 255;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_transform_roundtrip() {
        let dst = arcface_template(128);
        let src: Landmarks5 = dst.map(|[x, y]| [x * 1.8 + 120.0, y * 1.8 + 80.0]);
        let m = estimate_similarity_transform(&src, &dst);
        for i in 0..5 {
            let (px, py) = m.apply(src[i][0], src[i][1]);
            assert!((px - dst[i][0]).abs() < 1e-3);
            assert!((py - dst[i][1]).abs() < 1e-3);
        }
        let inv = m.invert().expect("invertible");
        for i in 0..5 {
            let (ox, oy) = inv.apply(dst[i][0], dst[i][1]);
            assert!((ox - src[i][0]).abs() < 1e-3);
            assert!((oy - src[i][1]).abs() < 1e-3);
        }
    }
}
