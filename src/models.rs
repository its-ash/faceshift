use crate::error::{EngineError, EngineResult};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelRole {
    Detector,
    Recognizer,
    Swapper,
    Occluder,
    Enhancer,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: &'static str,
    pub display_name: &'static str,
    pub filename: &'static str,
    pub role: ModelRole,
    pub required: bool,
    pub size_bytes: u64,
    pub sha256: &'static str,
    pub url: &'static str,
    pub description: &'static str,
}

pub const MODEL_CATALOG: &[ModelSpec] = &[
    ModelSpec {
        id: "scrfd_2.5g",
        display_name: "SCRFD 2.5G Detector",
        filename: "scrfd_2.5g.onnx",
        role: ModelRole::Detector,
        required: true,
        size_bytes: 3_301_547,
        sha256: "2c07342347cef21a619c49dd5664fb8c09570ae9eda5bff3e385c11eafc45ada",
        url: "https://huggingface.co/facefusion/models-3.0.0/resolve/main/scrfd_2.5g.onnx",
        description: "Fast 5-point face detector for live camera and video.",
    },
    ModelSpec {
        id: "arcface_w600k_r50",
        display_name: "ArcFace ResNet-50",
        filename: "arcface_w600k_r50.onnx",
        role: ModelRole::Recognizer,
        required: true,
        size_bytes: 174_385_860,
        sha256: "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1",
        url: "https://huggingface.co/facefusion/models-3.0.0/resolve/main/arcface_w600k_r50.onnx",
        description: "512-D facial identity embeddings and person clustering.",
    },
    ModelSpec {
        id: "inswapper_128_fp16",
        display_name: "InSwapper 128 (FP16 Fast)",
        filename: "inswapper_128_fp16.onnx",
        role: ModelRole::Swapper,
        required: true,
        size_bytes: 277_678_058,
        sha256: "c4eccca86ad177586c85c28bf1a64a9d9ed237e283a15818d831f7facfd3f420",
        url: "https://huggingface.co/facefusion/models-3.0.0/resolve/main/inswapper_128_fp16.onnx",
        description: "Fast real-time face swapper optimized for Apple Silicon.",
    },
    ModelSpec {
        id: "xseg_3",
        display_name: "XSeg v3 Occlusion Mask",
        filename: "xseg_3.onnx",
        role: ModelRole::Occluder,
        required: false,
        size_bytes: 70_330_000,
        sha256: "48ccd7e8541e159a5a754ec9e62df2f12065f7df8f9af842c1750342c6533559",
        url: "https://huggingface.co/facefusion/models-3.2.0/resolve/main/xseg_3.onnx",
        description: "Keeps glasses, hands, microphones, and hair over the swapped face.",
    },
    ModelSpec {
        id: "gpen_bfr_256",
        display_name: "GPEN-BFR 256 Enhancer",
        filename: "gpen_bfr_256.onnx",
        role: ModelRole::Enhancer,
        required: false,
        size_bytes: 75_790_000,
        sha256: "bad8bf0426873828df2dbf4e3b3d9ababba9da7965b8b72426569486f7ae5c25",
        url: "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_256.onnx",
        description: "Fast 256px face sharpener for crisp live and video output.",
    },
    ModelSpec {
        id: "gfpgan_1.4",
        display_name: "GFPGAN 1.4 Cinema Enhancer",
        filename: "gfpgan_1.4.onnx",
        role: ModelRole::Enhancer,
        required: false,
        size_bytes: 340_300_000,
        sha256: "accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385",
        url: "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx",
        description: "High-detail 512px face restorer for offline video exports.",
    },
    ModelSpec {
        id: "hyperswap_1a_256",
        display_name: "HyperSwap 1A (256px)",
        filename: "hyperswap_1a_256.onnx",
        role: ModelRole::Swapper,
        required: false,
        size_bytes: 402_740_000,
        sha256: "c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add",
        url: "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx",
        description: "High-resolution 256px face swapper for video production.",
    },
    ModelSpec {
        id: "inswapper_128",
        display_name: "InSwapper 128 (FP32)",
        filename: "inswapper_128.onnx",
        role: ModelRole::Swapper,
        required: false,
        size_bytes: 555_300_000,
        sha256: "a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7",
        url: "https://huggingface.co/facefusion/models-3.0.0/resolve/main/inswapper_128.onnx",
        description: "Full-precision FP32 InSwapper fallback model.",
    },
];

pub fn find_model_spec(id: &str) -> Option<&'static ModelSpec> {
    MODEL_CATALOG.iter().find(|m| m.id == id)
}

pub fn default_models_dir() -> PathBuf {
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
    home.join("Library/Application Support/FaceShift/models")
}

pub fn default_coreml_cache_dir() -> PathBuf {
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
    home.join("Library/Caches/dev.faceshift.app/coreml-cache")
}

/// Download a model from `spec.url` into `dir/spec.filename`, verify SHA-256, and atomically rename.
pub fn download_model(
    spec: &ModelSpec,
    dir: &Path,
    mut on_progress: impl FnMut(u64, u64),
) -> EngineResult<PathBuf> {
    fs::create_dir_all(dir)?;
    let dst = dir.join(spec.filename);
    if dst.exists() && verify_sha256(&dst, spec.sha256).unwrap_or(false) {
        let len = fs::metadata(&dst)?.len();
        on_progress(len, len);
        return Ok(dst);
    }

    let tmp = dir.join(format!("{}.part", spec.filename));
    let response = ureq::get(spec.url)
        .header("User-Agent", "FaceShift/0.1")
        .call()
        .map_err(|e| EngineError::Network(e.to_string()))?;

    let total = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(spec.size_bytes);

    let mut reader = response.into_body().into_reader();
    let mut file = File::create(&tmp)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 256 * 1024];
    let mut downloaded = 0_u64;

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        downloaded += n as u64;
        on_progress(downloaded, total);
    }
    file.flush()?;
    drop(file);

    let actual = hex::encode(hasher.finalize());
    if !spec.sha256.is_empty() && actual != spec.sha256 {
        let _ = fs::remove_file(&tmp);
        return Err(EngineError::ChecksumMismatch {
            file: spec.filename.to_string(),
            expected: spec.sha256.to_string(),
            actual,
        });
    }

    fs::rename(&tmp, &dst)?;
    Ok(dst)
}

pub fn verify_sha256(path: &Path, expected_hex: &str) -> EngineResult<bool> {
    if expected_hex.is_empty() {
        return Ok(path.exists());
    }
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()) == expected_hex)
}
