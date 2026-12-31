use serde::{Deserialize, Serialize};

/// Pixel format of input/output image buffers crossing the FFI boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum PixelFormat {
    /// macOS CoreVideo default `kCVPixelFormatType_32BGRA`.
    Bgra8 = 0,
    /// Standard RGBA8.
    Rgba8 = 1,
}

impl PixelFormat {
    #[inline]
    pub const fn channel_indices(self) -> (usize, usize, usize) {
        match self {
            Self::Bgra8 => (2, 1, 0),
            Self::Rgba8 => (0, 1, 2),
        }
    }
}

/// Execution provider preference for ONNX Runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[repr(u32)]
pub enum ExecutionProvider {
    /// CoreML (Apple Neural Engine + Metal GPU) with CPU fallback.
    #[default]
    CoreML = 0,
    /// CPU-only execution (useful for debugging or fallback).
    Cpu = 1,
}

/// Axis-aligned bounding box in pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BBox {
    #[inline]
    pub fn width(self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    #[inline]
    pub fn height(self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    #[inline]
    pub fn area(self) -> f32 {
        self.width() * self.height()
    }

    #[inline]
    pub fn iou(self, other: Self) -> f32 {
        let ix1 = self.x1.max(other.x1);
        let iy1 = self.y1.max(other.y1);
        let ix2 = self.x2.min(other.x2);
        let iy2 = self.y2.min(other.y2);
        let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
        if inter <= 0.0 {
            return 0.0;
        }
        let union = self.area() + other.area() - inter;
        if union <= 0.0 { 0.0 } else { inter / union }
    }
}

/// Five facial keypoints: left eye, right eye, nose tip, left mouth, right mouth.
pub type Landmarks5 = [[f32; 2]; 5];

/// Single detected face with confidence score and 5-point landmarks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetectedFace {
    pub bbox: BBox,
    pub score: f32,
    pub landmarks: Landmarks5,
}

/// L2-normalized 512-dimensional ArcFace identity embedding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceEmbedding {
    pub values: Vec<f32>,
}

impl FaceEmbedding {
    pub const DIM: usize = 512;

    pub fn from_raw(mut values: Vec<f32>) -> Self {
        l2_normalize_in_place(&mut values);
        Self { values }
    }

    #[inline]
    pub fn cosine_similarity(&self, other: &Self) -> f32 {
        if self.values.len() != other.values.len() {
            return 0.0;
        }
        self.values
            .iter()
            .zip(&other.values)
            .map(|(a, b)| a * b)
            .sum()
    }
}

#[inline]
pub fn l2_normalize_in_place(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        let inv = 1.0 / norm;
        for x in v {
            *x *= inv;
        }
    }
}

/// Mapping from a source identity to an optional target identity (None = swap all faces).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceMapping {
    pub source_embedding: FaceEmbedding,
    /// If `Some`, swap only detected faces whose cosine similarity to `target_embedding` >= `similarity_threshold`.
    pub target_embedding: Option<FaceEmbedding>,
    pub similarity_threshold: f32,
}

/// Per-frame swap configuration.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SwapConfig {
    /// Face detection confidence threshold (`0.2..=0.9`, default `0.45`).
    pub det_threshold: f32,
    /// Blend strength of swapped face over target (`0.0..=1.0`, default `1.0`).
    pub blend_strength: f32,
    /// Skin color matching strength (`0.0..=1.0`, default `0.75`).
    pub color_correction: f32,
    /// Mask edge feathering (`0.05..=0.45`, default `0.18`).
    pub mask_feather: f32,
    /// Enable face restorer (GFPGAN / GPEN) if loaded.
    pub enable_enhancer: bool,
    /// Restorer blend weight (`0.0..=1.0`, default `0.75`).
    pub enhancer_blend: f32,
    /// Enable XSeg occlusion mask if loaded.
    pub enable_occluder: bool,
    /// Enable One-Euro landmark temporal smoothing (live webcam / sequential video).
    pub enable_smoothing: bool,
    /// Split-screen before/after divider (`0.0` = disabled, `0.01..=0.99` = x ratio).
    pub split_ratio: f32,
    /// Max faces to swap per frame (`0` = all detected).
    pub max_faces: u32,
}

impl Default for SwapConfig {
    fn default() -> Self {
        Self {
            det_threshold: 0.45,
            blend_strength: 1.0,
            color_correction: 0.75,
            mask_feather: 0.18,
            enable_enhancer: false,
            enhancer_blend: 0.75,
            enable_occluder: true,
            enable_smoothing: true,
            split_ratio: 0.0,
            max_faces: 4,
        }
    }
}

/// Timing and detection metrics for a processed frame.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct FrameTelemetry {
    pub faces_detected: u32,
    pub faces_swapped: u32,
    pub detect_ms: f32,
    pub swap_ms: f32,
    pub enhance_ms: f32,
    pub blend_ms: f32,
    pub total_ms: f32,
}

/// Sampled face observed during video scanning, used for person clustering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScannedFace {
    pub embedding: FaceEmbedding,
    pub score: f32,
    pub bbox: BBox,
    /// 128x128 RGB8 thumbnail bytes for UI preview.
    pub thumbnail_rgb: Vec<u8>,
    pub thumbnail_size: u32,
    pub timestamp_sec: f64,
}

/// Clustered unique person found in a video.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonCluster {
    pub cluster_id: u32,
    pub representative_embedding: FaceEmbedding,
    pub appearances: u32,
    pub best_score: f32,
    pub first_timestamp_sec: f64,
    pub thumbnail_rgb: Vec<u8>,
    pub thumbnail_size: u32,
}

/// Zero-copy mutable view over an interleaved 4-channel frame buffer (`BGRA8` or `RGBA8`).
pub struct FrameMut<'a> {
    pub data: &'a mut [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub format: PixelFormat,
}

/// Zero-copy read-only view over an interleaved 4-channel frame buffer.
pub struct FrameRef<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub format: PixelFormat,
}

impl FrameMut<'_> {
    pub fn as_ref(&self) -> FrameRef<'_> {
        FrameRef {
            data: self.data,
            width: self.width,
            height: self.height,
            stride: self.stride,
            format: self.format,
        }
    }
}
