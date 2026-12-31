pub mod color;
pub mod detector;
pub mod enhancer;
pub mod error;
pub mod ffi;
pub mod geometry;
pub mod models;
pub mod occluder;
pub mod onnx_emap;
pub mod ort_env;
pub mod pipeline;
pub mod recognizer;
pub mod smoothing;
pub mod swapper;
pub mod types;

pub use error::{EngineError, EngineResult};
pub use models::{MODEL_CATALOG, ModelRole, ModelSpec, default_coreml_cache_dir, default_models_dir};
pub use pipeline::{EngineModelPaths, FaceSwapEngine, SourceFaceInfo};
pub use recognizer::cluster_scanned_faces;
pub use types::{
    BBox, DetectedFace, ExecutionProvider, FaceEmbedding, FaceMapping, FrameMut, FrameRef,
    FrameTelemetry, Landmarks5, PersonCluster, PixelFormat, ScannedFace, SwapConfig,
};

pub fn engine_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
