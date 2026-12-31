/// Build a smooth feathered elliptical + border-inset face mask (`size x size`, values in `0.0..=1.0`).
/// Inset margins prevent any rectangular border artifact when warping back into the full frame.
pub fn build_soft_face_mask(size: usize, feather: f32) -> Vec<f32> {
    let mut mask = vec![0.0_f32; size * size];
    let f = feather.clamp(0.05, 0.45);
    let inv_s = 1.0 / size as f32;
    let margin = 0.045_f32;

    for y in 0..size {
        let ny = (y as f32 + 0.5) * inv_s;
        // Slightly taller vertical ellipse matching natural facial contour.
        let ey = (ny - 0.51) / 0.44;
        let top_fade = smoothstep(margin, margin + f, ny);
        let bot_fade = smoothstep(margin, margin + f, 1.0 - ny);
        for x in 0..size {
            let nx = (x as f32 + 0.5) * inv_s;
            let ex = (nx - 0.50) / 0.41;
            let dist = (ex * ex + ey * ey).sqrt();
            let radial = 1.0 - smoothstep(1.0 - f * 1.4, 1.04, dist);
            let left_fade = smoothstep(margin, margin + f, nx);
            let right_fade = smoothstep(margin, margin + f, 1.0 - nx);
            let box_fade = top_fade.min(bot_fade).min(left_fade).min(right_fade);
            mask[y * size + x] = (radial * box_fade).clamp(0.0, 1.0);
        }
    }
    mask
}

/// Apply a fast separable box blur (2 passes approximates Gaussian) to a `size x size` mask.
pub fn blur_mask(mask: &mut [f32], size: usize, radius: usize) {
    if radius == 0 || size < 4 {
        return;
    }
    let mut tmp = vec![0.0_f32; size * size];
    for _ in 0..2 {
        // Horizontal pass
        for y in 0..size {
            let row = y * size;
            for x in 0..size {
                let x0 = x.saturating_sub(radius);
                let x1 = (x + radius).min(size - 1);
                let mut sum = 0.0_f32;
                for xi in x0..=x1 {
                    sum += mask[row + xi];
                }
                tmp[row + x] = sum / (x1 - x0 + 1) as f32;
            }
        }
        // Vertical pass
        for y in 0..size {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius).min(size - 1);
            let count = (y1 - y0 + 1) as f32;
            for x in 0..size {
                let mut sum = 0.0_f32;
                for yi in y0..=y1 {
                    sum += tmp[yi * size + x];
                }
                mask[y * size + x] = sum / count;
            }
        }
    }
}

/// Reinhard color transfer in perceptual YCbCr-like luma/chroma space strictly over mask-weighted face pixels.
/// Matches skin tone and scene lighting of `swapped_rgb` to `target_rgb` without blowing out highlights.
pub fn match_skin_color(
    swapped_rgb: &mut [u8],
    target_rgb: &[u8],
    mask: &[f32],
    strength: f32,
) {
    let alpha = strength.clamp(0.0, 1.0);
    if alpha < 0.01 || swapped_rgb.len() != target_rgb.len() {
        return;
    }
    let n = mask.len();
    let mut weight_sum = 0.0_f64;
    let mut mean_s = [0.0_f64; 3];
    let mut mean_t = [0.0_f64; 3];

    for (i, &mv) in mask.iter().enumerate() {
        let w = f64::from(mv);
        if w < 0.25 {
            continue;
        }
        let off = i * 3;
        let s = rgb_to_ycbcr(swapped_rgb[off], swapped_rgb[off + 1], swapped_rgb[off + 2]);
        let t = rgb_to_ycbcr(target_rgb[off], target_rgb[off + 1], target_rgb[off + 2]);
        weight_sum += w;
        for c in 0..3 {
            mean_s[c] += s[c] * w;
            mean_t[c] += t[c] * w;
        }
    }

    if weight_sum < 16.0 {
        return;
    }
    for c in 0..3 {
        mean_s[c] /= weight_sum;
        mean_t[c] /= weight_sum;
    }

    let mut var_s = [0.0_f64; 3];
    let mut var_t = [0.0_f64; 3];
    for (i, &mv) in mask.iter().enumerate() {
        let w = f64::from(mv);
        if w < 0.25 {
            continue;
        }
        let off = i * 3;
        let s = rgb_to_ycbcr(swapped_rgb[off], swapped_rgb[off + 1], swapped_rgb[off + 2]);
        let t = rgb_to_ycbcr(target_rgb[off], target_rgb[off + 1], target_rgb[off + 2]);
        for c in 0..3 {
            let ds = s[c] - mean_s[c];
            let dt = t[c] - mean_t[c];
            var_s[c] += ds * ds * w;
            var_t[c] += dt * dt * w;
        }
    }

    let mut gain = [1.0_f64; 3];
    for c in 0..3 {
        let std_s = (var_s[c] / weight_sum).sqrt().max(1.0);
        let std_t = (var_t[c] / weight_sum).sqrt().max(1.0);
        // Clamp contrast ratio to prevent extreme color shifts under harsh shadows.
        gain[c] = (std_t / std_s).clamp(0.65, 1.45);
    }

    let a = f64::from(alpha);
    let inv_a = 1.0 - a;
    for i in 0..n {
        let off = i * 3;
        let s = rgb_to_ycbcr(swapped_rgb[off], swapped_rgb[off + 1], swapped_rgb[off + 2]);
        let adj = [
            (s[0] - mean_s[0]) * gain[0] + mean_t[0],
            (s[1] - mean_s[1]) * gain[1] + mean_t[1],
            (s[2] - mean_s[2]) * gain[2] + mean_t[2],
        ];
        let blended = [
            s[0] * inv_a + adj[0] * a,
            s[1] * inv_a + adj[1] * a,
            s[2] * inv_a + adj[2] * a,
        ];
        let [r, g, b] = ycbcr_to_rgb(blended);
        swapped_rgb[off] = r;
        swapped_rgb[off + 1] = g;
        swapped_rgb[off + 2] = b;
    }
}

#[inline]
fn rgb_to_ycbcr(r: u8, g: u8, b: u8) -> [f64; 3] {
    let rf = f64::from(r);
    let gf = f64::from(g);
    let bf = f64::from(b);
    let y = 0.299 * rf + 0.587 * gf + 0.114 * bf;
    let cb = -0.168_736 * rf - 0.331_264 * gf + 0.5 * bf + 128.0;
    let cr = 0.5 * rf - 0.418_688 * gf - 0.081_312 * bf + 128.0;
    [y, cb, cr]
}

#[inline]
fn ycbcr_to_rgb(ycc: [f64; 3]) -> [u8; 3] {
    let y = ycc[0];
    let cb = ycc[1] - 128.0;
    let cr = ycc[2] - 128.0;
    let r = (y + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
    let g = (y - 0.344_136 * cb - 0.714_136 * cr).round().clamp(0.0, 255.0) as u8;
    let b = (y + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
    [r, g, b]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_mask_zero_on_border_one_in_center() {
        let mask = build_soft_face_mask(128, 0.18);
        assert!(mask[0] < 0.01);
        assert!(mask[127] < 0.01);
        assert!(mask[64 * 128 + 64] > 0.95);
    }

    #[test]
    fn color_match_preserves_identical_image() {
        let target = [140_u8, 110, 95].repeat(32 * 32);
        let mut swapped = target.clone();
        let mask = build_soft_face_mask(32, 0.18);
        match_skin_color(&mut swapped, &target, &mask, 1.0);
        for (a, b) in swapped.iter().zip(&target) {
            assert!((i16::from(*a) - i16::from(*b)).abs() <= 1);
        }
    }
}
