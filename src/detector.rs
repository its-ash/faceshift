use crate::error::{EngineError, EngineResult};
use crate::ort_env::build_session_with_units;
use crate::types::{BBox, DetectedFace, ExecutionProvider, FrameRef, Landmarks5};
use ndarray::Array4;
use ort::ep::coreml::ComputeUnits;
use ort::session::Session;
use ort::value::{TensorRef, ValueType};
use std::path::Path;

const STRIDES: [usize; 3] = [8, 16, 32];
const NUM_ANCHORS: usize = 2;
const NMS_THRESHOLD: f32 = 0.4;

/// SCRFD (`scrfd_2.5g.onnx` / `det_10g.onnx`) face detector with 5-point facial landmarks.
pub struct FaceDetector {
    session: Session,
    input_name: String,
    input_size: usize,
    /// Preallocated NCHW input buffer `[1, 3, input_size, input_size]`.
    input_buf: Vec<f32>,
}

impl FaceDetector {
    pub fn load(
        model_path: &Path,
        provider: ExecutionProvider,
        cache_dir: Option<&Path>,
    ) -> EngineResult<Self> {
        let session = build_session_with_units(
            model_path,
            provider,
            ComputeUnits::CPUAndNeuralEngine,
            cache_dir,
        )?;
        let input = session
            .inputs()
            .first()
            .ok_or_else(|| EngineError::InvalidModel("detector has no inputs".into()))?;
        let input_name = input.name().to_string();
        let input_size = match input.dtype() {
            ValueType::Tensor { shape, .. } if shape.len() == 4 && shape[2] > 0 => {
                shape[2] as usize
            }
            _ => 640,
        };
        let input_buf = vec![0.0_f32; 3 * input_size * input_size];
        Ok(Self {
            session,
            input_name,
            input_size,
            input_buf,
        })
    }

    pub fn detect(&mut self, frame: &FrameRef<'_>, score_threshold: f32) -> EngineResult<Vec<DetectedFace>> {
        if frame.width == 0 || frame.height == 0 {
            return Err(EngineError::InvalidFrame("zero dimensions".into()));
        }

        let target = self.input_size;
        let det_scale = (target as f32 / frame.width as f32).min(target as f32 / frame.height as f32);
        let new_w = ((frame.width as f32 * det_scale).round() as usize).clamp(1, target);
        let new_h = ((frame.height as f32 * det_scale).round() as usize).clamp(1, target);

        self.fill_letterbox_input(frame, new_w, new_h);

        let tensor_view = Array4::from_shape_vec(
            (1, 3, target, target),
            std::mem::take(&mut self.input_buf),
        )
        .map_err(|e| EngineError::InvalidFrame(e.to_string()))?;

        let input_ref = TensorRef::from_array_view(tensor_view.view())?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input_ref])?;

        // Extract all output tensors grouped by trailing channel count (1=score, 4=bbox, 10=kps) and anchor count.
        let mut score_maps: [Option<Vec<f32>>; 3] = [None, None, None];
        let mut bbox_maps: [Option<Vec<f32>>; 3] = [None, None, None];
        let mut kps_maps: [Option<Vec<f32>>; 3] = [None, None, None];

        let expected_counts: [usize; 3] = STRIDES.map(|s| (target / s) * (target / s) * NUM_ANCHORS);

        for (_, val) in &outputs {
            let (shape, slice) = val.try_extract_tensor::<f32>()?;
            let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
            let (anchors, channels) = match dims.as_slice() {
                [1, n] if *n > 10 => (*n, 1),
                [n, c] | [1, n, c] => (*n, *c),
                [n] => (*n, 1),
                _ => continue,
            };
            let Some(stride_idx) = expected_counts.iter().position(|&c| c == anchors) else {
                continue;
            };
            match channels {
                1 => score_maps[stride_idx] = Some(slice.to_vec()),
                4 => bbox_maps[stride_idx] = Some(slice.to_vec()),
                10 => kps_maps[stride_idx] = Some(slice.to_vec()),
                _ => {}
            }
        }

        // Return preallocated backing vector so we avoid per-frame 5MB allocations.
        self.input_buf = tensor_view.into_raw_vec_and_offset().0;

        let inv_scale = 1.0 / det_scale;
        let mut candidates = Vec::new();
        let max_w = frame.width as f32;
        let max_h = frame.height as f32;

        for (si, &stride) in STRIDES.iter().enumerate() {
            let (Some(scores), Some(bboxes), Some(kps)) = (
                score_maps[si].as_ref(),
                bbox_maps[si].as_ref(),
                kps_maps[si].as_ref(),
            ) else {
                continue;
            };
            let grid_w = target / stride;
            let stride_f = stride as f32;

            for (idx, &score) in scores.iter().enumerate() {
                if score < score_threshold {
                    continue;
                }
                let cell = idx / NUM_ANCHORS;
                let gx = (cell % grid_w) as f32 * stride_f;
                let gy = (cell / grid_w) as f32 * stride_f;

                let bo = idx * 4;
                let x1 = ((gx - bboxes[bo] * stride_f) * inv_scale).clamp(0.0, max_w);
                let y1 = ((gy - bboxes[bo + 1] * stride_f) * inv_scale).clamp(0.0, max_h);
                let x2 = ((gx + bboxes[bo + 2] * stride_f) * inv_scale).clamp(0.0, max_w);
                let y2 = ((gy + bboxes[bo + 3] * stride_f) * inv_scale).clamp(0.0, max_h);
                if x2 - x1 < 12.0 || y2 - y1 < 12.0 {
                    continue;
                }

                let ko = idx * 10;
                let mut landmarks: Landmarks5 = [[0.0; 2]; 5];
                for p in 0..5 {
                    landmarks[p][0] = (gx + kps[ko + p * 2] * stride_f) * inv_scale;
                    landmarks[p][1] = (gy + kps[ko + p * 2 + 1] * stride_f) * inv_scale;
                }

                candidates.push(DetectedFace {
                    bbox: BBox { x1, y1, x2, y2 },
                    score,
                    landmarks,
                });
            }
        }

        Ok(nms(candidates, NMS_THRESHOLD))
    }

    fn fill_letterbox_input(&mut self, frame: &FrameRef<'_>, new_w: usize, new_h: usize) {
        let target = self.input_size;
        let plane = target * target;
        // Fill pad region with normalized zero pixel: (0 - 127.5) / 128.0
        let pad_val = -127.5_f32 / 128.0_f32;
        self.input_buf.fill(pad_val);

        let (r_idx, g_idx, b_idx) = frame.format.channel_indices();
        let scale_x = frame.width as f32 / new_w as f32;
        let scale_y = frame.height as f32 / new_h as f32;
        let max_x = frame.width - 1;
        let max_y = frame.height - 1;
        let stride = frame.stride;
        let data = frame.data;

        for y in 0..new_h {
            let sy = ((y as f32 + 0.5) * scale_y) as usize;
            let sy = sy.min(max_y);
            let src_row = sy * stride;
            let dst_row = y * target;
            for x in 0..new_w {
                let sx = ((x as f32 + 0.5) * scale_x) as usize;
                let sx = sx.min(max_x);
                let off = src_row + sx * 4;
                let dst = dst_row + x;
                self.input_buf[dst] = (f32::from(data[off + r_idx]) - 127.5) / 128.0;
                self.input_buf[plane + dst] = (f32::from(data[off + g_idx]) - 127.5) / 128.0;
                self.input_buf[2 * plane + dst] = (f32::from(data[off + b_idx]) - 127.5) / 128.0;
            }
        }
    }
}

fn nms(mut faces: Vec<DetectedFace>, iou_threshold: f32) -> Vec<DetectedFace> {
    faces.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep = Vec::with_capacity(faces.len());
    let mut suppressed = vec![false; faces.len()];

    for i in 0..faces.len() {
        if suppressed[i] {
            continue;
        }
        keep.push(faces[i]);
        for j in (i + 1)..faces.len() {
            if !suppressed[j] && faces[i].bbox.iou(faces[j].bbox) > iou_threshold {
                suppressed[j] = true;
            }
        }
    }
    // Sort kept faces by bounding-box area descending (primary/closest subject first).
    keep.sort_unstable_by(|a, b| b.bbox.area().total_cmp(&a.bbox.area()));
    keep
}
