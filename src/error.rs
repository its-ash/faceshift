use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("missing model file: {0}")]
    MissingModel(PathBuf),

    #[error("invalid model format: {0}")]
    InvalidModel(String),

    #[error("onnx runtime error: {0}")]
    Ort(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("image decode error: {0}")]
    Image(#[from] image::ImageError),

    #[error("network error: {0}")]
    Network(String),

    #[error("checksum mismatch for {file}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        file: String,
        expected: String,
        actual: String,
    },

    #[error("no face detected in source image")]
    NoFaceDetected,

    #[error("invalid frame dimensions or stride: {0}")]
    InvalidFrame(String),

    #[error("model not loaded: {0}")]
    ModelNotLoaded(&'static str),
}

pub type EngineResult<T> = Result<T, EngineError>;

impl<R> From<ort::Error<R>> for EngineError {
    fn from(err: ort::Error<R>) -> Self {
        Self::Ort(err.to_string())
    }
}
