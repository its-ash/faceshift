use crate::error::{EngineError, EngineResult};
use crate::geometry::resize_rgb_bilinear;
use crate::ort_env::build_session_with_units;
use crate::types::ExecutionProvider;
use ndarray::Array4;
use ort::ep::coreml::ComputeUnits;
use ort::session::Session;
use ort::value::{TensorRef, ValueType};
use std::path::Path;

/// Face restorer (`gpen_bfr_256.onnx` or `gfpgan_1.4.onnx`) for sharp facial detail recovery.
pub struct FaceEnhancer {
    session: Session,
    input_name: String,
    size: usize,
}

impl FaceEnhancer {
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
            .ok_or_else(|| EngineError::InvalidModel("enhancer has no inputs".into()))?;
        let input_name = input.name().to_string();
        let size = match input.dtype() {
            ValueType::Tensor { shape, .. } if shape.len() == 4 && shape[2] > 0 => {
                shape[2] as usize
            }
            _ => 512,
        };
        Ok(Self {
            session,
            input_name,
            size,
        })
    }

    #[inline]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Enhance an aligned FFHQ RGB8 crop (`size x size x 3`) and blend with the input by `blend` (`0..=1`).
    pub fn enhance(&mut self, crop_rgb: &[u8], crop_size: usize, blend: f32) -> EngineResult<Vec<u8>> {
        let s = self.size;
        let resized = resize_rgb_bilinear(crop_rgb, crop_size, crop_size, s, s);
        let plane = s * s;

        let mut buf = vec![0.0_f32; 3 * plane];
        for i in 0..plane {
            let off = i * 3;
            buf[i] = (f32::from(resized[off]) / 255.0 - 0.5) * 2.0;
            buf[plane + i] = (f32::from(resized[off + 1]) / 255.0 - 0.5) * 2.0;
            buf[2 * plane + i] = (f32::from(resized[off + 2]) / 255.0 - 0.5) * 2.0;
        }

        let arr = Array4::from_shape_vec((1, 3, s, s), buf)
            .map_err(|e| EngineError::InvalidFrame(e.to_string()))?;
        let input_ref = TensorRef::from_array_view(arr.view())?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input_ref])?;
        let first = outputs
            .iter()
            .next()
            .ok_or_else(|| EngineError::InvalidModel("enhancer returned no outputs".into()))?;
        let (_, slice) = first.1.try_extract_tensor::<f32>()?;

        let alpha = blend.clamp(0.0, 1.0);
        let inv_a = 1.0 - alpha;
        let mut out = vec![0_u8; plane * 3];
        for i in 0..plane {
            let off = i * 3;
            let er = ((slice[i] * 0.5 + 0.5).clamp(0.0, 1.0)) * 255.0;
            let eg = ((slice[plane + i] * 0.5 + 0.5).clamp(0.0, 1.0)) * 255.0;
            let eb = ((slice[2 * plane + i] * 0.5 + 0.5).clamp(0.0, 1.0)) * 255.0;
            out[off] = (er * alpha + f32::from(resized[off]) * inv_a)
                .round()
                .clamp(0.0, 255.0) as u8;
            out[off + 1] = (eg * alpha + f32::from(resized[off + 1]) * inv_a)
                .round()
                .clamp(0.0, 255.0) as u8;
            out[off + 2] = (eb * alpha + f32::from(resized[off + 2]) * inv_a)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
        Ok(out)
    }
}
