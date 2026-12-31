use crate::error::{EngineError, EngineResult};
use crate::onnx_emap::extract_inswapper_emap;
use crate::ort_env::build_session_with_units;
use crate::types::{ExecutionProvider, FaceEmbedding, l2_normalize_in_place};
use half::f16;
use ndarray::{Array2, Array4};
use ort::ep::coreml::ComputeUnits;
use ort::session::Session;
use ort::value::{TensorElementType, TensorRef, ValueType};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapperKind {
    /// InsightFace `inswapper_128` (`[0, 1]` input/output, uses 512x512 `emap` projection).
    InSwapper128,
    /// `hyperswap_1a/1b/1c_256` (`[-1, 1]` input/output, direct ArcFace embedding).
    HyperSwap256,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorDtype {
    F32,
    F16,
}

/// Face swapper inference session supporting both `InSwapper-128` (FP16/FP32) and `HyperSwap-256`.
pub struct FaceSwapper {
    session: Session,
    kind: SwapperKind,
    crop_size: usize,
    target_input_name: String,
    source_input_name: String,
    target_dtype: TensorDtype,
    source_dtype: TensorDtype,
    emap: Option<Vec<f32>>,
}

impl FaceSwapper {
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

        let mut target_input_name = None;
        let mut source_input_name = None;
        let mut target_dtype = TensorDtype::F32;
        let mut source_dtype = TensorDtype::F32;
        let mut crop_size = 128_usize;

        for input in session.inputs() {
            if let ValueType::Tensor { ty, shape, .. } = input.dtype() {
                let dt = match ty {
                    TensorElementType::Float16 => TensorDtype::F16,
                    _ => TensorDtype::F32,
                };
                if shape.len() == 4 {
                    target_input_name = Some(input.name().to_string());
                    target_dtype = dt;
                    if shape[2] > 0 {
                        crop_size = shape[2] as usize;
                    }
                } else if shape.len() == 2 {
                    source_input_name = Some(input.name().to_string());
                    source_dtype = dt;
                }
            }
        }

        let target_input_name = target_input_name
            .ok_or_else(|| EngineError::InvalidModel("swapper missing 4D target image input".into()))?;
        let source_input_name = source_input_name
            .ok_or_else(|| EngineError::InvalidModel("swapper missing 2D source embedding input".into()))?;

        let (kind, emap) = if crop_size == 128 {
            let emap = extract_inswapper_emap(model_path)?;
            (SwapperKind::InSwapper128, Some(emap))
        } else {
            (SwapperKind::HyperSwap256, None)
        };

        Ok(Self {
            session,
            kind,
            crop_size,
            target_input_name,
            source_input_name,
            target_dtype,
            source_dtype,
            emap,
        })
    }

    #[inline]
    pub const fn crop_size(&self) -> usize {
        self.crop_size
    }

    #[inline]
    pub const fn kind(&self) -> SwapperKind {
        self.kind
    }

    /// Project a normalized 512-D ArcFace embedding into the swapper's latent space.
    pub fn prepare_latent(&self, embedding: &FaceEmbedding) -> Vec<f32> {
        let mut latent = if let Some(emap) = &self.emap {
            let mut out = vec![0.0_f32; 512];
            for (i, &ev) in embedding.values.iter().take(512).enumerate() {
                let row = &emap[i * 512..(i + 1) * 512];
                for j in 0..512 {
                    out[j] += ev * row[j];
                }
            }
            out
        } else {
            embedding.values.clone()
        };
        l2_normalize_in_place(&mut latent);
        latent
    }

    /// Swap identity `prepared_latent` onto aligned RGB8 `target_crop` (`crop_size x crop_size x 3`).
    pub fn swap(&mut self, target_crop_rgb: &[u8], prepared_latent: &[f32]) -> EngineResult<Vec<u8>> {
        let s = self.crop_size;
        let plane = s * s;
        if target_crop_rgb.len() != plane * 3 {
            return Err(EngineError::InvalidFrame(format!(
                "expected {s}x{s} RGB crop for swapper"
            )));
        }

        let norm_fn: fn(u8) -> f32 = match self.kind {
            SwapperKind::InSwapper128 => |v| f32::from(v) / 255.0,
            SwapperKind::HyperSwap256 => |v| (f32::from(v) / 255.0 - 0.5) / 0.5,
        };

        let mut img_f32 = vec![0.0_f32; 3 * plane];
        for i in 0..plane {
            let off = i * 3;
            img_f32[i] = norm_fn(target_crop_rgb[off]);
            img_f32[plane + i] = norm_fn(target_crop_rgb[off + 1]);
            img_f32[2 * plane + i] = norm_fn(target_crop_rgb[off + 2]);
        }

        let target_name = self.target_input_name.clone();
        let source_name = self.source_input_name.clone();

        let (out_f32, out_h, out_w) = match (self.target_dtype, self.source_dtype) {
            (TensorDtype::F32, TensorDtype::F32) => {
                let t_arr = Array4::from_shape_vec((1, 3, s, s), img_f32)
                    .map_err(|e| EngineError::InvalidFrame(e.to_string()))?;
                let s_arr = Array2::from_shape_vec((1, prepared_latent.len()), prepared_latent.to_vec())
                    .map_err(|e| EngineError::InvalidFrame(e.to_string()))?;
                let t_ref = TensorRef::from_array_view(t_arr.view())?;
                let s_ref = TensorRef::from_array_view(s_arr.view())?;
                let outputs = self.session.run(ort::inputs![
                    target_name.as_str() => t_ref,
                    source_name.as_str() => s_ref
                ])?;
                extract_output_image(&outputs)?
            }
            (TensorDtype::F16, TensorDtype::F16) => {
                let img_f16: Vec<f16> = img_f32.into_iter().map(f16::from_f32).collect();
                let lat_f16: Vec<f16> = prepared_latent.iter().copied().map(f16::from_f32).collect();
                let t_arr = Array4::from_shape_vec((1, 3, s, s), img_f16)
                    .map_err(|e| EngineError::InvalidFrame(e.to_string()))?;
                let s_arr = Array2::from_shape_vec((1, lat_f16.len()), lat_f16)
                    .map_err(|e| EngineError::InvalidFrame(e.to_string()))?;
                let t_ref = TensorRef::from_array_view(t_arr.view())?;
                let s_ref = TensorRef::from_array_view(s_arr.view())?;
                let outputs = self.session.run(ort::inputs![
                    target_name.as_str() => t_ref,
                    source_name.as_str() => s_ref
                ])?;
                extract_output_image(&outputs)?
            }
            (TensorDtype::F16, TensorDtype::F32) => {
                let img_f16: Vec<f16> = img_f32.into_iter().map(f16::from_f32).collect();
                let t_arr = Array4::from_shape_vec((1, 3, s, s), img_f16)
                    .map_err(|e| EngineError::InvalidFrame(e.to_string()))?;
                let s_arr = Array2::from_shape_vec((1, prepared_latent.len()), prepared_latent.to_vec())
                    .map_err(|e| EngineError::InvalidFrame(e.to_string()))?;
                let t_ref = TensorRef::from_array_view(t_arr.view())?;
                let s_ref = TensorRef::from_array_view(s_arr.view())?;
                let outputs = self.session.run(ort::inputs![
                    target_name.as_str() => t_ref,
                    source_name.as_str() => s_ref
                ])?;
                extract_output_image(&outputs)?
            }
            (TensorDtype::F32, TensorDtype::F16) => {
                let lat_f16: Vec<f16> = prepared_latent.iter().copied().map(f16::from_f32).collect();
                let t_arr = Array4::from_shape_vec((1, 3, s, s), img_f32)
                    .map_err(|e| EngineError::InvalidFrame(e.to_string()))?;
                let s_arr = Array2::from_shape_vec((1, lat_f16.len()), lat_f16)
                    .map_err(|e| EngineError::InvalidFrame(e.to_string()))?;
                let t_ref = TensorRef::from_array_view(t_arr.view())?;
                let s_ref = TensorRef::from_array_view(s_arr.view())?;
                let outputs = self.session.run(ort::inputs![
                    target_name.as_str() => t_ref,
                    source_name.as_str() => s_ref
                ])?;
                extract_output_image(&outputs)?
            }
        };

        let out_plane = out_h * out_w;
        let mut rgb = vec![0_u8; out_plane * 3];
        let denorm: fn(f32) -> u8 = match self.kind {
            SwapperKind::InSwapper128 => |v| (v.clamp(0.0, 1.0) * 255.0).round() as u8,
            SwapperKind::HyperSwap256 => {
                |v| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8
            }
        };

        for i in 0..out_plane {
            let off = i * 3;
            rgb[off] = denorm(out_f32[i]);
            rgb[off + 1] = denorm(out_f32[out_plane + i]);
            rgb[off + 2] = denorm(out_f32[2 * out_plane + i]);
        }
        Ok(rgb)
    }
}

fn extract_output_image(outputs: &ort::session::SessionOutputs<'_>) -> EngineResult<(Vec<f32>, usize, usize)> {
    let first = outputs
        .iter()
        .next()
        .ok_or_else(|| EngineError::InvalidModel("swapper returned no outputs".into()))?;
    if let Ok((shape, slice)) = first.1.try_extract_tensor::<f32>() {
        let h = shape.get(2).copied().unwrap_or(128) as usize;
        let w = shape.get(3).copied().unwrap_or(128) as usize;
        return Ok((slice.to_vec(), h, w));
    }
    if let Ok((shape, slice)) = first.1.try_extract_tensor::<f16>() {
        let h = shape.get(2).copied().unwrap_or(128) as usize;
        let w = shape.get(3).copied().unwrap_or(128) as usize;
        let vals = slice.iter().map(|v| v.to_f32()).collect();
        return Ok((vals, h, w));
    }
    Err(EngineError::InvalidModel(
        "swapper output tensor is neither float32 nor float16".into(),
    ))
}
