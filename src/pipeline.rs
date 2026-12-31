use crate::color::{build_soft_face_mask, match_skin_color};
use crate::detector::FaceDetector;
use crate::enhancer::FaceEnhancer;
use crate::error::{EngineError, EngineResult};
use crate::geometry::{
    arcface_template, blend_face_back, draw_split_divider, estimate_similarity_transform,
    ffhq_template, resize_mask_bilinear, warp_crop_rgb,
};
use crate::models::{default_coreml_cache_dir, default_models_dir};
use crate::occluder::FaceOccluder;
use crate::recognizer::FaceRecognizer;
use crate::smoothing::{FaceTracker, TrackedOutput};
use crate::swapper::FaceSwapper;
use crate::types::{
    DetectedFace, ExecutionProvider, FaceEmbedding, FaceMapping, FrameMut, FrameRef,
    FrameTelemetry, PixelFormat, ScannedFace, SwapConfig,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Paths to ONNX models used by `FaceSwapEngine`.
#[derive(Debug, Clone)]
pub struct EngineModelPaths {
    pub detector: PathBuf,
    pub recognizer: PathBuf,
    pub swapper: PathBuf,
    pub occluder: Option<PathBuf>,
    pub enhancer: Option<PathBuf>,
    pub provider: ExecutionProvider,
    pub cache_dir: Option<PathBuf>,
}

impl EngineModelPaths {
    /// Discover installed models in `models_dir` with sensible priority defaults.
    pub fn discover(models_dir: &Path, provider: ExecutionProvider) -> Self {
        let pick = |candidates: &[&str]| -> Option<PathBuf> {
            candidates
                .iter()
                .map(|f| models_dir.join(f))
                .find(|p| p.exists())
        };

        let detector = pick(&["scrfd_2.5g.onnx", "det_10g.onnx"])
            .unwrap_or_else(|| models_dir.join("scrfd_2.5g.onnx"));
        let recognizer = pick(&["arcface_w600k_r50.onnx", "w600k_r50.onnx"])
            .unwrap_or_else(|| models_dir.join("arcface_w600k_r50.onnx"));
        let swapper = pick(&[
            "inswapper_128_fp16.onnx",
            "inswapper_128.onnx",
            "hyperswap_1a_256.onnx",
        ])
        .unwrap_or_else(|| models_dir.join("inswapper_128_fp16.onnx"));
        let occluder = pick(&["xseg_3.onnx", "xseg_1.onnx", "dfl_xseg.onnx"]);
        let enhancer = pick(&["gpen_bfr_256.onnx", "gfpgan_1.4.onnx"]);

        Self {
            detector,
            recognizer,
            swapper,
            occluder,
            enhancer,
            provider,
            cache_dir: Some(default_coreml_cache_dir()),
        }
    }

    pub fn default_discovered(provider: ExecutionProvider) -> Self {
        Self::discover(&default_models_dir(), provider)
    }
}

/// Extracted identity + preview thumbnail from a source face image.
#[derive(Debug, Clone)]
pub struct SourceFaceInfo {
    pub embedding: FaceEmbedding,
    pub score: f32,
    pub thumbnail_rgb: Vec<u8>,
    pub thumbnail_size: u32,
}

struct CachedTrackIdentity {
    mapping_idx: Option<usize>,
    frames_since_verify: u32,
}

/// High-performance, stateful on-device face-swapping engine.
pub struct FaceSwapEngine {
    detector: FaceDetector,
    recognizer: FaceRecognizer,
    swapper: FaceSwapper,
    occluder: Option<FaceOccluder>,
    enhancer: Option<FaceEnhancer>,
    tracker: FaceTracker,
    track_identities: HashMap<u64, CachedTrackIdentity>,
    last_mappings_hash: u64,
    /// Cached projected latents keyed by a fast hash of the source embedding.
    latent_cache: HashMap<u64, Vec<f32>>,
    /// Cached soft mask keyed by `(crop_size, quantized_feather)`.
    mask_cache: HashMap<(usize, u32), Vec<f32>>,
}

impl FaceSwapEngine {
    pub fn load(paths: &EngineModelPaths) -> EngineResult<Self> {
        let cache = paths.cache_dir.as_deref();
        let detector = FaceDetector::load(&paths.detector, paths.provider, cache)?;
        let recognizer = FaceRecognizer::load(&paths.recognizer, paths.provider, cache)?;
        let swapper = FaceSwapper::load(&paths.swapper, paths.provider, cache)?;

        let occluder = match &paths.occluder {
            Some(p) if p.exists() => FaceOccluder::load(p, paths.provider, cache).ok(),
            _ => None,
        };
        let enhancer = match &paths.enhancer {
            Some(p) if p.exists() => FaceEnhancer::load(p, paths.provider, cache).ok(),
            _ => None,
        };

        Ok(Self {
            detector,
            recognizer,
            swapper,
            occluder,
            enhancer,
            tracker: FaceTracker::default(),
            track_identities: HashMap::new(),
            last_mappings_hash: 0,
            latent_cache: HashMap::new(),
            mask_cache: HashMap::new(),
        })
    }

    pub const fn has_occluder(&self) -> bool {
        self.occluder.is_some()
    }

    pub const fn has_enhancer(&self) -> bool {
        self.enhancer.is_some()
    }

    pub const fn swapper_crop_size(&self) -> usize {
        self.swapper.crop_size()
    }

    /// Reset temporal tracking state (call when starting a new video or seeking).
    pub fn reset_tracking(&mut self) {
        self.tracker.reset();
        self.track_identities.clear();
        self.last_mappings_hash = 0;
    }

    /// Detect faces and extract the primary face identity + aligned 128x128 RGB thumbnail from a frame.
    /// Automatically retries with border padding when given tightly-cropped headshots/avatars.
    pub fn extract_source_face(&mut self, frame: &FrameRef<'_>) -> EngineResult<SourceFaceInfo> {
        if let Some(best) = self.detector.detect(frame, 0.35)?.into_iter().next() {
            return self.finalize_source_face(frame, &best);
        }

        // Retry with 60% border padding so tightly-cropped face images still detect cleanly.
        let pad_x = (frame.width * 3 / 5).max(48);
        let pad_y = (frame.height * 3 / 5).max(48);
        let pw = frame.width + pad_x * 2;
        let ph = frame.height + pad_y * 2;
        let p_stride = pw * 4;
        let mut padded = vec![0_u8; ph * p_stride];
        let row_bytes = frame.width * 4;
        for y in 0..frame.height {
            let src_off = y * frame.stride;
            let dst_off = (y + pad_y) * p_stride + pad_x * 4;
            padded[dst_off..dst_off + row_bytes]
                .copy_from_slice(&frame.data[src_off..src_off + row_bytes]);
        }
        let padded_frame = FrameRef {
            data: &padded,
            width: pw,
            height: ph,
            stride: p_stride,
            format: frame.format,
        };
        let best = self
            .detector
            .detect(&padded_frame, 0.25)?
            .into_iter()
            .next()
            .ok_or(EngineError::NoFaceDetected)?;
        self.finalize_source_face(&padded_frame, &best)
    }

    fn finalize_source_face(
        &mut self,
        frame: &FrameRef<'_>,
        best: &DetectedFace,
    ) -> EngineResult<SourceFaceInfo> {
        let embedding = self.recognizer.embed(frame, &best.landmarks)?;
        let thumb_size = 128_usize;
        let thumb_affine =
            estimate_similarity_transform(&best.landmarks, &arcface_template(thumb_size));
        let thumbnail_rgb = warp_crop_rgb(frame, thumb_affine, thumb_size);

        Ok(SourceFaceInfo {
            embedding,
            score: best.score,
            thumbnail_rgb,
            thumbnail_size: thumb_size as u32,
        })
    }

    /// Load an image file (PNG/JPEG/WebP) from disk (detecting format by magic bytes) and extract the primary source face.
    pub fn extract_source_face_from_file(&mut self, path: &Path) -> EngineResult<SourceFaceInfo> {
        let img = image::ImageReader::open(path)?
            .with_guessed_format()?
            .decode()?
            .to_rgba8();
        let (w, h) = img.dimensions();
        let frame = FrameRef {
            data: img.as_raw(),
            width: w as usize,
            height: h as usize,
            stride: w as usize * 4,
            format: PixelFormat::Rgba8,
        };
        self.extract_source_face(&frame)
    }

    /// Detect all faces in a frame and extract embeddings + 128x128 thumbnails for video person clustering.
    pub fn scan_frame(
        &mut self,
        frame: &FrameRef<'_>,
        timestamp_sec: f64,
        det_threshold: f32,
    ) -> EngineResult<Vec<ScannedFace>> {
        let faces = self.detector.detect(frame, det_threshold)?;
        let thumb_size = 128_usize;
        let dst = arcface_template(thumb_size);
        let mut out = Vec::with_capacity(faces.len());

        for face in faces {
            let embedding = self.recognizer.embed(frame, &face.landmarks)?;
            let affine = estimate_similarity_transform(&face.landmarks, &dst);
            let thumbnail_rgb = warp_crop_rgb(frame, affine, thumb_size);
            out.push(ScannedFace {
                embedding,
                score: face.score,
                bbox: face.bbox,
                thumbnail_rgb,
                thumbnail_size: thumb_size as u32,
                timestamp_sec,
            });
        }
        Ok(out)
    }

    /// Swap mapped faces directly inside `frame` (zero-copy in-place BGRA8/RGBA8 buffer).
    pub fn swap_frame(
        &mut self,
        frame: &mut FrameMut<'_>,
        config: &SwapConfig,
        mappings: &[FaceMapping],
        dt_sec: f32,
    ) -> EngineResult<FrameTelemetry> {
        let t_start = Instant::now();
        let mut stats = FrameTelemetry::default();

        if mappings.is_empty() || config.blend_strength <= 0.001 {
            return Ok(stats);
        }

        let m_hash = hash_mappings(mappings);
        if m_hash != self.last_mappings_hash {
            self.track_identities.clear();
            self.last_mappings_hash = m_hash;
        }

        let t_det = Instant::now();
        // Hysteresis: when tracking active faces, allow weaker detections through so motion blur
        // during camera movement doesn't drop the track; new faces still require `config.det_threshold`.
        let detect_thresh = if config.enable_smoothing && self.tracker.has_active_tracks() {
            (config.det_threshold - 0.15).max(0.24)
        } else {
            config.det_threshold
        };
        let mut raw_faces = self.detector.detect(&frame.as_ref(), detect_thresh)?;
        stats.detect_ms = t_det.elapsed().as_secs_f32() * 1000.0;
        stats.faces_detected = raw_faces.len() as u32;

        if config.max_faces > 0 && raw_faces.len() > config.max_faces as usize {
            raw_faces.truncate(config.max_faces as usize);
        }

        let mut tracked: Vec<TrackedOutput> = if config.enable_smoothing {
            self.tracker.update(&raw_faces, dt_sec, config.det_threshold)
        } else {
            raw_faces
                .into_iter()
                .enumerate()
                .map(|(i, f)| TrackedOutput {
                    track_id: i as u64,
                    face: f,
                    blend_weight: 1.0,
                    is_coasting: false,
                })
                .collect()
        };

        if tracked.is_empty() {
            stats.total_ms = t_start.elapsed().as_secs_f32() * 1000.0;
            return Ok(stats);
        }

        if config.max_faces > 0 && tracked.len() > config.max_faces as usize {
            tracked.truncate(config.max_faces as usize);
        }

        let needs_identity_match = mappings.iter().any(|m| m.target_embedding.is_some());
        let crop_size = self.swapper.crop_size();
        let swap_template = arcface_template(crop_size);
        let split_x = if config.split_ratio > 0.01 && config.split_ratio < 0.99 {
            (frame.width as f32 * config.split_ratio).round() as usize
        } else {
            0
        };

        for item in tracked {
            let track_id = item.track_id;
            let face = item.face;
            let effective_blend = (config.blend_strength * item.blend_weight).clamp(0.0, 1.0);
            if effective_blend <= 0.01 {
                continue;
            }
            let mapping_idx = if needs_identity_match {
                self.resolve_mapping_for_track(
                    track_id,
                    &frame.as_ref(),
                    &face,
                    mappings,
                    config.enable_smoothing,
                )?
            } else {
                Some(0)
            };

            let Some(m_idx) = mapping_idx else {
                continue;
            };
            let Some(mapping) = mappings.get(m_idx) else {
                continue;
            };
            let latent = self.get_or_prepare_latent(&mapping.source_embedding);

            // 1. Align target crop for swapper.
            let t_swap = Instant::now();
            let swap_affine = estimate_similarity_transform(&face.landmarks, &swap_template);
            let target_crop = warp_crop_rgb(&frame.as_ref(), swap_affine, crop_size);
            let mut swapped_crop = self.swapper.swap(&target_crop, &latent)?;
            stats.swap_ms += t_swap.elapsed().as_secs_f32() * 1000.0;

            // 2. Build mask (soft elliptical + optional XSeg occlusion mask).
            let t_blend = Instant::now();
            let mut mask = self.soft_mask(crop_size, config.mask_feather);
            if config.enable_occluder
                && let Some(occluder) = self.occluder.as_mut()
                && let Ok(occ_mask) = occluder.predict_mask(&target_crop, crop_size)
            {
                let resized_occ =
                    resize_mask_bilinear(&occ_mask, occluder.size(), occluder.size(), crop_size, crop_size);
                for (m, o) in mask.iter_mut().zip(&resized_occ) {
                    *m *= *o;
                }
            }

            // 3. Match skin tone & scene lighting inside the face mask.
            if config.color_correction > 0.01 {
                match_skin_color(&mut swapped_crop, &target_crop, &mask, config.color_correction);
            }

            // 4. Blend swapped face onto full-resolution frame.
            blend_face_back(
                frame,
                &swapped_crop,
                &mask,
                crop_size,
                swap_affine,
                effective_blend,
                split_x,
            );
            stats.blend_ms += t_blend.elapsed().as_secs_f32() * 1000.0;

            // 5. Optional face restorer pass on the FFHQ-aligned swapped region for crisp 256/512 detail.
            if config.enable_enhancer
                && config.enhancer_blend > 0.01
                && let Some(enhancer) = self.enhancer.as_mut()
            {
                let t_enh = Instant::now();
                let enh_size = enhancer.size();
                let enh_affine =
                    estimate_similarity_transform(&face.landmarks, &ffhq_template(enh_size));
                let enh_crop = warp_crop_rgb(&frame.as_ref(), enh_affine, enh_size);
                if let Ok(restored) =
                    enhancer.enhance(&enh_crop, enh_size, config.enhancer_blend)
                {
                    let enh_mask = build_soft_face_mask(enh_size, 0.22);
                    blend_face_back(
                        frame,
                        &restored,
                        &enh_mask,
                        enh_size,
                        enh_affine,
                        effective_blend,
                        split_x,
                    );
                }
                stats.enhance_ms += t_enh.elapsed().as_secs_f32() * 1000.0;
            }

            stats.faces_swapped += 1;
        }

        if split_x > 0 {
            draw_split_divider(frame, split_x);
        }

        stats.total_ms = t_start.elapsed().as_secs_f32() * 1000.0;
        Ok(stats)
    }

    fn resolve_mapping_for_track(
        &mut self,
        track_id: u64,
        frame: &FrameRef<'_>,
        face: &DetectedFace,
        mappings: &[FaceMapping],
        use_cache: bool,
    ) -> EngineResult<Option<usize>> {
        if use_cache
            && let Some(cached) = self.track_identities.get_mut(&track_id)
            && cached.frames_since_verify < 15
        {
            cached.frames_since_verify += 1;
            return Ok(cached.mapping_idx);
        }

        let emb = self.recognizer.embed(frame, &face.landmarks)?;
        let mut best_idx = None;
        let mut best_sim = -1.0_f32;
        let mut fallback_wildcard = None;

        for (i, mapping) in mappings.iter().enumerate() {
            if let Some(target) = &mapping.target_embedding {
                let sim = emb.cosine_similarity(target);
                if sim >= mapping.similarity_threshold && sim > best_sim {
                    best_sim = sim;
                    best_idx = Some(i);
                }
            } else if fallback_wildcard.is_none() {
                fallback_wildcard = Some(i);
            }
        }

        let resolved = best_idx.or(fallback_wildcard);
        if use_cache {
            self.track_identities.insert(
                track_id,
                CachedTrackIdentity {
                    mapping_idx: resolved,
                    frames_since_verify: 0,
                },
            );
            if self.track_identities.len() > 64 {
                self.track_identities.clear();
            }
        }
        Ok(resolved)
    }

    fn get_or_prepare_latent(&mut self, emb: &FaceEmbedding) -> Vec<f32> {
        let key = hash_embedding(&emb.values);
        if let Some(cached) = self.latent_cache.get(&key) {
            return cached.clone();
        }
        let prepared = self.swapper.prepare_latent(emb);
        if self.latent_cache.len() > 32 {
            self.latent_cache.clear();
        }
        self.latent_cache.insert(key, prepared.clone());
        prepared
    }

    fn soft_mask(&mut self, size: usize, feather: f32) -> Vec<f32> {
        let q = (feather.clamp(0.05, 0.45) * 100.0).round() as u32;
        self.mask_cache
            .entry((size, q))
            .or_insert_with(|| build_soft_face_mask(size, f32::from(q as u16) / 100.0))
            .clone()
    }
}

fn hash_embedding(vals: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &v in vals {
        h ^= u64::from(v.to_bits());
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn hash_mappings(mappings: &[FaceMapping]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ (mappings.len() as u64);
    h = h.wrapping_mul(0x0100_0000_01b3);
    for m in mappings {
        h ^= hash_embedding(&m.source_embedding.values);
        h = h.wrapping_mul(0x0100_0000_01b3);
        if let Some(t) = &m.target_embedding {
            h ^= hash_embedding(&t.values) ^ 0x9e37_79b9_7f4a_7c15;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^= u64::from(m.similarity_threshold.to_bits());
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_hash_changes_when_mappings_shrink_or_update() {
        let mut a = vec![0.0_f32; 512];
        a[0] = 1.0;
        let mut b = vec![0.0_f32; 512];
        b[1] = 1.0;

        let m1 = vec![
            FaceMapping {
                source_embedding: FaceEmbedding::from_raw(a.clone()),
                target_embedding: Some(FaceEmbedding::from_raw(b.clone())),
                similarity_threshold: 0.4,
            },
            FaceMapping {
                source_embedding: FaceEmbedding::from_raw(b.clone()),
                target_embedding: Some(FaceEmbedding::from_raw(a.clone())),
                similarity_threshold: 0.4,
            },
        ];
        let m2 = vec![m1[0].clone()];
        assert_ne!(hash_mappings(&m1), hash_mappings(&m2));
        assert_eq!(hash_mappings(&m2), hash_mappings(&m2));
    }
}
