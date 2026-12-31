use crate::error::{EngineError, EngineResult};
use crate::geometry::{arcface_template, estimate_similarity_transform, warp_crop_rgb};
use crate::ort_env::build_session;
use crate::types::{
    ExecutionProvider, FaceEmbedding, FrameRef, Landmarks5, PersonCluster, ScannedFace,
    l2_normalize_in_place,
};
use ndarray::Array4;
use ort::session::Session;
use ort::value::TensorRef;
use std::path::Path;

const ARCFACE_SIZE: usize = 112;

/// ArcFace ResNet-50 (`arcface_w600k_r50.onnx`) 512-D facial identity embedder.
pub struct FaceRecognizer {
    session: Session,
    input_name: String,
    input_buf: Vec<f32>,
}

impl FaceRecognizer {
    pub fn load(
        model_path: &Path,
        provider: ExecutionProvider,
        cache_dir: Option<&Path>,
    ) -> EngineResult<Self> {
        let session = build_session(model_path, provider, cache_dir)?;
        let input_name = session
            .inputs()
            .first()
            .ok_or_else(|| EngineError::InvalidModel("recognizer has no inputs".into()))?
            .name()
            .to_string();
        Ok(Self {
            session,
            input_name,
            input_buf: vec![0.0_f32; 3 * ARCFACE_SIZE * ARCFACE_SIZE],
        })
    }

    pub fn embed(&mut self, frame: &FrameRef<'_>, landmarks: &Landmarks5) -> EngineResult<FaceEmbedding> {
        let dst = arcface_template(ARCFACE_SIZE);
        let affine = estimate_similarity_transform(landmarks, &dst);
        let crop_rgb = warp_crop_rgb(frame, affine, ARCFACE_SIZE);
        self.embed_aligned_112(&crop_rgb)
    }

    pub fn embed_aligned_112(&mut self, crop_rgb: &[u8]) -> EngineResult<FaceEmbedding> {
        let plane = ARCFACE_SIZE * ARCFACE_SIZE;
        if crop_rgb.len() != plane * 3 {
            return Err(EngineError::InvalidFrame(
                "expected 112x112 RGB crop for ArcFace".into(),
            ));
        }

        for i in 0..plane {
            let off = i * 3;
            self.input_buf[i] = (f32::from(crop_rgb[off]) - 127.5) / 127.5;
            self.input_buf[plane + i] = (f32::from(crop_rgb[off + 1]) - 127.5) / 127.5;
            self.input_buf[2 * plane + i] = (f32::from(crop_rgb[off + 2]) - 127.5) / 127.5;
        }

        let arr = Array4::from_shape_vec(
            (1, 3, ARCFACE_SIZE, ARCFACE_SIZE),
            std::mem::take(&mut self.input_buf),
        )
        .map_err(|e| EngineError::InvalidFrame(e.to_string()))?;

        let input_ref = TensorRef::from_array_view(arr.view())?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input_ref])?;

        let first = outputs
            .iter()
            .next()
            .ok_or_else(|| EngineError::InvalidModel("recognizer returned no outputs".into()))?;
        let (_, slice) = first.1.try_extract_tensor::<f32>()?;
        let embedding = FaceEmbedding::from_raw(slice.to_vec());

        self.input_buf = arr.into_raw_vec_and_offset().0;
        Ok(embedding)
    }
}

/// Group sampled video faces into unique people using greedy centroid cosine clustering.
pub fn cluster_scanned_faces(samples: &[ScannedFace], threshold: f32) -> Vec<PersonCluster> {
    struct Accum {
        sum: Vec<f32>,
        centroid: FaceEmbedding,
        appearances: u32,
        best_score: f32,
        first_timestamp_sec: f64,
        thumbnail_rgb: Vec<u8>,
        thumbnail_size: u32,
    }

    let mut groups: Vec<Accum> = Vec::new();
    for sample in samples {
        let mut best_group = None;
        let mut best_sim = threshold;
        for (gi, group) in groups.iter().enumerate() {
            let sim = group.centroid.cosine_similarity(&sample.embedding);
            if sim >= best_sim {
                best_sim = sim;
                best_group = Some(gi);
            }
        }

        if let Some(gi) = best_group {
            let g = &mut groups[gi];
            for (acc, &v) in g.sum.iter_mut().zip(&sample.embedding.values) {
                *acc += v;
            }
            let mut mean = g.sum.clone();
            l2_normalize_in_place(&mut mean);
            g.centroid = FaceEmbedding { values: mean };
            g.appearances += 1;
            g.first_timestamp_sec = g.first_timestamp_sec.min(sample.timestamp_sec);
            // Keep sharpest/highest-confidence thumbnail for the person card.
            if sample.score > g.best_score {
                g.best_score = sample.score;
                g.thumbnail_rgb.clone_from(&sample.thumbnail_rgb);
                g.thumbnail_size = sample.thumbnail_size;
            }
        } else {
            groups.push(Accum {
                sum: sample.embedding.values.clone(),
                centroid: sample.embedding.clone(),
                appearances: 1,
                best_score: sample.score,
                first_timestamp_sec: sample.timestamp_sec,
                thumbnail_rgb: sample.thumbnail_rgb.clone(),
                thumbnail_size: sample.thumbnail_size,
            });
        }
    }

    groups.sort_unstable_by_key(|g| std::cmp::Reverse(g.appearances));
    groups
        .into_iter()
        .enumerate()
        .map(|(idx, g)| PersonCluster {
            cluster_id: (idx + 1) as u32,
            representative_embedding: g.centroid,
            appearances: g.appearances,
            best_score: g.best_score,
            first_timestamp_sec: g.first_timestamp_sec,
            thumbnail_rgb: g.thumbnail_rgb,
            thumbnail_size: g.thumbnail_size,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BBox;

    #[test]
    fn clusters_two_distinct_identities() {
        let mut a = vec![0.0_f32; 512];
        a[0] = 1.0;
        let mut a2 = vec![0.0_f32; 512];
        a2[0] = 0.98;
        a2[1] = 0.2;
        let mut b = vec![0.0_f32; 512];
        b[10] = 1.0;

        let mk = |v: Vec<f32>, score: f32, t: f64| ScannedFace {
            embedding: FaceEmbedding::from_raw(v),
            score,
            bbox: BBox {
                x1: 0.0,
                y1: 0.0,
                x2: 50.0,
                y2: 50.0,
            },
            thumbnail_rgb: vec![0; 12],
            thumbnail_size: 2,
            timestamp_sec: t,
        };

        let clusters = cluster_scanned_faces(
            &[mk(a, 0.9, 1.0), mk(b, 0.95, 2.0), mk(a2, 0.99, 3.0)],
            0.5,
        );
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0].appearances, 2);
        assert_eq!(clusters[1].appearances, 1);
    }
}
