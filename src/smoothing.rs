use crate::types::{BBox, DetectedFace, Landmarks5};
use std::f32::consts::TAU;

/// Scalar One-Euro adaptive low-pass filter (Casiez et al., CHI 2012).
/// Eliminates landmark jitter at rest while responding immediately to fast head/camera movement.
#[derive(Debug, Clone)]
struct OneEuroScalar {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: Option<f32>,
    dx_prev: f32,
}

impl OneEuroScalar {
    const fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            x_prev: None,
            dx_prev: 0.0,
        }
    }

    fn alpha(dt: f32, cutoff: f32) -> f32 {
        let tau = 1.0 / (TAU * cutoff.max(1e-4));
        1.0 / (1.0 + tau / dt.max(1e-4))
    }

    fn filter(&mut self, x: f32, dt: f32) -> f32 {
        let Some(prev) = self.x_prev else {
            self.x_prev = Some(x);
            self.dx_prev = 0.0;
            return x;
        };
        let dx = (x - prev) / dt.max(1e-4);
        let a_d = Self::alpha(dt, self.d_cutoff);
        let edx = a_d * dx + (1.0 - a_d) * self.dx_prev;
        let cutoff = self.min_cutoff + self.beta * edx.abs();
        let a = Self::alpha(dt, cutoff);
        let x_hat = a * x + (1.0 - a) * prev;
        self.x_prev = Some(x_hat);
        self.dx_prev = edx;
        x_hat
    }

    fn advance_predicted(&mut self, predicted_x: f32) {
        self.x_prev = Some(predicted_x);
        self.dx_prev *= 0.65;
    }
}

/// Output of `FaceTracker::update`, including a smooth blend multiplier for fade-in/coasting.
#[derive(Debug, Clone, Copy)]
pub struct TrackedOutput {
    pub track_id: u64,
    pub face: DetectedFace,
    /// Smooth `[0.0, 1.0]` multiplier: ramps in over 3 frames on sudden appearance and decays
    /// smoothly during brief motion-blur coasting so the swap never pops or flashes.
    pub blend_weight: f32,
    pub is_coasting: bool,
}

#[derive(Debug, Clone)]
struct TrackedFace {
    id: u64,
    bbox: BBox,
    last_face: DetectedFace,
    vx: f32,
    vy: f32,
    seen_frames: u32,
    missed_frames: u32,
    filters: [[OneEuroScalar; 2]; 5],
}

const MAX_COAST_FRAMES: u32 = 3;
const MAX_KEEP_FRAMES: u32 = 12;

impl TrackedFace {
    fn new(id: u64, face: &DetectedFace) -> Self {
        let filters = std::array::from_fn(|i| {
            // Higher d_cutoff (3.0) + beta (0.08) reacts on frame 1 of sudden camera movement
            // without rubber-banding, while min_cutoff (1.8) keeps landmarks steady at rest.
            let mut fx = OneEuroScalar::new(1.8, 0.08, 3.0);
            let mut fy = OneEuroScalar::new(1.8, 0.08, 3.0);
            let _ = fx.filter(face.landmarks[i][0], 1.0 / 30.0);
            let _ = fy.filter(face.landmarks[i][1], 1.0 / 30.0);
            [fx, fy]
        });
        Self {
            id,
            bbox: face.bbox,
            last_face: *face,
            vx: 0.0,
            vy: 0.0,
            seen_frames: 1,
            missed_frames: 0,
            filters,
        }
    }

    fn predicted_bbox(&self, dt: f32) -> BBox {
        let dx = self.vx * dt;
        let dy = self.vy * dt;
        BBox {
            x1: self.bbox.x1 + dx,
            y1: self.bbox.y1 + dy,
            x2: self.bbox.x2 + dx,
            y2: self.bbox.y2 + dy,
        }
    }

    fn update(&mut self, face: &DetectedFace, dt: f32) -> Landmarks5 {
        let safe_dt = dt.max(1e-3);
        let prev_cx = 0.5 * (self.bbox.x1 + self.bbox.x2);
        let prev_cy = 0.5 * (self.bbox.y1 + self.bbox.y2);
        let new_cx = 0.5 * (face.bbox.x1 + face.bbox.x2);
        let new_cy = 0.5 * (face.bbox.y1 + face.bbox.y2);
        let inst_vx = (new_cx - prev_cx) / safe_dt;
        let inst_vy = (new_cy - prev_cy) / safe_dt;
        self.vx = 0.55 * inst_vx + 0.45 * self.vx;
        self.vy = 0.55 * inst_vy + 0.45 * self.vy;

        self.bbox = face.bbox;
        self.missed_frames = 0;
        self.seen_frames = self.seen_frames.saturating_add(1);

        let mut out = [[0.0_f32; 2]; 5];
        for (i, pt) in out.iter_mut().enumerate() {
            pt[0] = self.filters[i][0].filter(face.landmarks[i][0], safe_dt);
            pt[1] = self.filters[i][1].filter(face.landmarks[i][1], safe_dt);
        }
        let mut smoothed_face = *face;
        smoothed_face.landmarks = out;
        self.last_face = smoothed_face;
        out
    }

    fn coast(&mut self, dt: f32) -> DetectedFace {
        // Dampen velocity each missed frame so predicted pose never overshoots off-screen.
        self.vx *= 0.65;
        self.vy *= 0.65;
        let dx = self.vx * dt;
        let dy = self.vy * dt;
        self.bbox.x1 += dx;
        self.bbox.x2 += dx;
        self.bbox.y1 += dy;
        self.bbox.y2 += dy;
        self.last_face.bbox = self.bbox;
        for (i, pt) in self.last_face.landmarks.iter_mut().enumerate() {
            pt[0] += dx;
            pt[1] += dy;
            self.filters[i][0].advance_predicted(pt[0]);
            self.filters[i][1].advance_predicted(pt[1]);
        }
        self.last_face
    }

    /// Smooth ease-in when a face suddenly enters the frame, preventing harsh pop-in.
    fn appearance_weight(&self) -> f32 {
        match self.seen_frames {
            0 | 1 => 0.45,
            2 => 0.78,
            3 => 0.94,
            _ => 1.0,
        }
    }
}

/// Multi-face velocity-predicted tracker with One-Euro smoothing, hysteresis, and motion-blur coasting.
#[derive(Debug, Default)]
pub struct FaceTracker {
    next_id: u64,
    tracks: Vec<TrackedFace>,
}

impl FaceTracker {
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.next_id = 0;
    }

    pub fn has_active_tracks(&self) -> bool {
        !self.tracks.is_empty()
    }

    /// Associate detected faces to existing tracks using predicted IoU + center-distance fallback.
    ///
    /// - Existing tracks can match weaker detections down to `min_continue_score` (hysteresis)
    ///   so motion blur during fast camera pans does not drop the swap.
    /// - Brand-new tracks require `spawn_threshold` to avoid false-positive pops.
    /// - Briefly missed tracks (`<= 3` frames) coast smoothly with damped velocity so the swap
    ///   never flickers back to the original face for a single frame.
    pub fn update(
        &mut self,
        detections: &[DetectedFace],
        dt: f32,
        spawn_threshold: f32,
    ) -> Vec<TrackedOutput> {
        let mut used_tracks = vec![false; self.tracks.len()];
        let mut results = Vec::with_capacity(detections.len() + self.tracks.len());

        for det in detections {
            let mut best_idx = None;
            let mut best_score = 0.0_f32;

            for (ti, track) in self.tracks.iter().enumerate() {
                if used_tracks[ti] {
                    continue;
                }
                let pred = track.predicted_bbox(dt);
                let iou = pred.iou(det.bbox).max(track.bbox.iou(det.bbox));
                let match_score = if iou >= 0.18 {
                    1.0 + iou
                } else {
                    // Fallback for fast camera pans where bboxes barely overlap between frames.
                    let pcx = 0.5 * (pred.x1 + pred.x2);
                    let pcy = 0.5 * (pred.y1 + pred.y2);
                    let dcx = 0.5 * (det.bbox.x1 + det.bbox.x2);
                    let dcy = 0.5 * (det.bbox.y1 + det.bbox.y2);
                    let size = pred.width().max(pred.height()).max(det.bbox.width()).max(32.0);
                    let dist = ((pcx - dcx).powi(2) + (pcy - dcy).powi(2)).sqrt();
                    let size_ratio = (pred.width() / det.bbox.width().max(1.0))
                        .min(det.bbox.width() / pred.width().max(1.0));
                    if dist < size * 1.45 && size_ratio > 0.45 {
                        1.0 - (dist / (size * 1.45))
                    } else {
                        0.0
                    }
                };

                if match_score > best_score {
                    best_score = match_score;
                    best_idx = Some(ti);
                }
            }

            if let Some(ti) = best_idx {
                used_tracks[ti] = true;
                let smoothed = self.tracks[ti].update(det, dt);
                let mut f = *det;
                f.landmarks = smoothed;
                results.push(TrackedOutput {
                    track_id: self.tracks[ti].id,
                    face: f,
                    blend_weight: self.tracks[ti].appearance_weight(),
                    is_coasting: false,
                });
            } else if det.score >= spawn_threshold {
                self.next_id += 1;
                let id = self.next_id;
                let track = TrackedFace::new(id, det);
                let weight = track.appearance_weight();
                self.tracks.push(track);
                used_tracks.push(true);
                results.push(TrackedOutput {
                    track_id: id,
                    face: *det,
                    blend_weight: weight,
                    is_coasting: false,
                });
            }
        }

        for (ti, track) in self.tracks.iter_mut().enumerate() {
            if !used_tracks[ti] {
                track.missed_frames += 1;
                // Only coast tracks that were established (>= 2 frames) to avoid ghosting spurious detections.
                if track.seen_frames >= 2 && track.missed_frames <= MAX_COAST_FRAMES {
                    let coasted = track.coast(dt);
                    let decay = match track.missed_frames {
                        1 => 0.92,
                        2 => 0.75,
                        _ => 0.50,
                    };
                    results.push(TrackedOutput {
                        track_id: track.id,
                        face: coasted,
                        blend_weight: decay,
                        is_coasting: true,
                    });
                }
            }
        }

        self.tracks.retain(|t| t.missed_frames <= MAX_KEEP_FRAMES);

        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_face(x: f32, y: f32, score: f32) -> DetectedFace {
        DetectedFace {
            bbox: BBox {
                x1: x,
                y1: y,
                x2: x + 100.0,
                y2: y + 100.0,
            },
            score,
            landmarks: [
                [x + 30.0, y + 40.0],
                [x + 70.0, y + 40.0],
                [x + 50.0, y + 60.0],
                [x + 35.0, y + 80.0],
                [x + 65.0, y + 80.0],
            ],
        }
    }

    #[test]
    fn tracker_keeps_id_and_smooths_jitter() {
        let mut tracker = FaceTracker::default();
        let base = sample_face(100.0, 100.0, 0.95);
        let r1 = tracker.update(&[base], 1.0 / 30.0, 0.45);
        assert!(r1[0].blend_weight < 1.0); // smooth fade-in on sudden appearance

        let mut jittered = base;
        jittered.landmarks[0][0] += 2.0;
        let r2 = tracker.update(&[jittered], 1.0 / 30.0, 0.45);
        assert_eq!(r1[0].track_id, r2[0].track_id);
        assert!(r2[0].face.landmarks[0][0] > 130.0 && r2[0].face.landmarks[0][0] < 132.0);
        assert!(r2[0].blend_weight > r1[0].blend_weight);
    }

    #[test]
    fn tracker_coasts_brief_motion_blur_and_follows_fast_pan() {
        let mut tracker = FaceTracker::default();
        let f1 = sample_face(100.0, 100.0, 0.92);
        let f2 = sample_face(125.0, 100.0, 0.90);
        let r1 = tracker.update(&[f1], 1.0 / 30.0, 0.45);
        let r2 = tracker.update(&[f2], 1.0 / 30.0, 0.45);
        assert_eq!(r1[0].track_id, r2[0].track_id);

        // Motion blur drops detection for 1 frame -> tracker coasts smoothly without flashing original face.
        let r_coast = tracker.update(&[], 1.0 / 30.0, 0.45);
        assert_eq!(r_coast.len(), 1);
        assert!(r_coast[0].is_coasting);
        assert_eq!(r_coast[0].track_id, r1[0].track_id);
        assert!(r_coast[0].face.bbox.x1 > 125.0);

        // Fast camera pan moves face 95px (zero IoU with old box) + lower score (hysteresis) -> still keeps track ID!
        let f_pan = sample_face(220.0, 100.0, 0.34);
        let r_pan = tracker.update(&[f_pan], 1.0 / 30.0, 0.45);
        assert_eq!(r_pan.len(), 1);
        assert!(!r_pan[0].is_coasting);
        assert_eq!(r_pan[0].track_id, r1[0].track_id);
    }
}
