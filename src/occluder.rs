use crate::color::blur_mask;
use crate::error::{EngineError, EngineResult};
use crate::geometry::resize_rgb_bilinear;
use crate::ort_env::build_session_with_units;
use crate::types::ExecutionProvider;
use ndarray::Array4;
use ort::ep::coreml::ComputeUnits;
use ort::session::Session;
use ort::value::{TensorRef, ValueType};
use std::path::Path;

/// XSeg (`xseg_3.onnx` / `xseg_1.onnx` / `dfl_xseg.onnx`) occlusion mask predictor.
/// Predicts foreground face visibility so glasses, hands, microphones, and hair stay intact.
pub struct FaceOccluder {
    session: Session,
    input_name: String,
    size: usize,
    is_nhwc: bool,
}

impl FaceOccluder {
    pub fn load(
        model_path: &Path,
        provider: ExecutionProvider,
        cache_dir: Option<&Path>,
    ) -> EngineResult<Self> {
        let session = build_session_with_units(
            model_path,
            provider,
            ComputeUnits::CPUAndGPU,
            cache_dir,
        )?;
        let input = session
            .inputs()
            .first()
            .ok_or_else(|| EngineError::InvalidModel("occluder has no inputs".into()))?;
        let input_name = input.name().to_string();
        let (size, is_nhwc) = match input.dtype() {
            ValueType::Tensor { shape, .. } if shape.len() == 4 => {
                if shape[3] == 3 {
                    (shape[1].max(256) as usize, true)
                } else {
                    (shape[2].max(256) as usize, false)
                }
            }
            _ => (256, true),
        };
        Ok(Self {
            session,
            input_name,
            size,
            is_nhwc,
        })
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Predict occlusion mask (`size x size`, `0.0` = occluded, `1.0` = visible face) from an aligned RGB8 crop.
    pub fn predict_mask(&mut self, crop_rgb: &[u8], crop_size: usize) -> EngineResult<Vec<f32>> {
        let s = self.size;
        let resized = resize_rgb_bilinear(crop_rgb, crop_size, crop_size, s, s);
        let plane = s * s;

        let arr = if self.is_nhwc {
            let mut buf = vec![0.0_f32; plane * 3];
            for (dst, &src) in buf.iter_mut().zip(&resized) {
                *dst = f32::from(src) / 255.0;
            }
            Array4::from_shape_vec((1, s, s, 3), buf)
        } else {
            let mut buf = vec![0.0_f32; plane * 3];
            for i in 0..plane {
                let off = i * 3;
                buf[i] = f32::from(resized[off]) / 255.0;
                buf[plane + i] = f32::from(resized[off + 1]) / 255.0;
                buf[2 * plane + i] = f32::from(resized[off + 2]) / 255.0;
            }
            Array4::from_shape_vec((1, 3, s, s), buf)
        }
        .map_err(|e| EngineError::InvalidFrame(e.to_string()))?;

        let input_ref = TensorRef::from_array_view(arr.view())?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input_ref])?;
        let first = outputs
            .iter()
            .next()
            .ok_or_else(|| EngineError::InvalidModel("occluder returned no outputs".into()))?;
        let (_, slice) = first.1.try_extract_tensor::<f32>()?;

        let mut mask: Vec<f32> = slice
            .iter()
            .take(plane)
            .map(|&v| v.clamp(0.0, 1.0))
            .collect();
        if mask.len() != plane {
            mask.resize(plane, 1.0);
        }
        // Soften jagged occlusion edges slightly for natural hair/glasses transitions.
        blur_mask(&mut mask, s, 3);
        Ok(mask)
    }
}
