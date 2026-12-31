use crate::error::{EngineError, EngineResult};
use crate::types::ExecutionProvider;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

pub fn global_ort_env() -> EngineResult<&'static ort::environment::Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("FaceShift")
        .with_telemetry(false)
        .build()?;
    let _ = ORT_ENV.set(env);
    ORT_ENV
        .get()
        .ok_or_else(|| EngineError::InvalidModel("failed to initialize ORT environment".into()))
}

/// Build an optimized ONNX Runtime session using `CoreML` EP (default compute units `All`) with CPU fallback.
pub fn build_session(
    model_path: &Path,
    provider: ExecutionProvider,
    cache_dir: Option<&Path>,
) -> EngineResult<Session> {
    build_session_with_units(model_path, provider, ep::coreml::ComputeUnits::All, cache_dir)
}

/// Build an optimized ONNX Runtime session targeting a preferred Apple Silicon `CoreML` compute unit
/// (e.g. `CPUAndNeuralEngine` for SCRFD detection, `CPUAndGPU` for FP16 generator networks).
pub fn build_session_with_units(
    model_path: &Path,
    provider: ExecutionProvider,
    preferred_units: ep::coreml::ComputeUnits,
    cache_dir: Option<&Path>,
) -> EngineResult<Session> {
    if !model_path.exists() {
        return Err(EngineError::MissingModel(model_path.to_path_buf()));
    }
    let env = global_ort_env()?;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 6));

    if provider == ExecutionProvider::CoreML {
        let fmt = match std::env::var("FACESHIFT_COREML_FORMAT").as_deref() {
            Ok("nn") => ep::coreml::ModelFormat::NeuralNetwork,
            _ => ep::coreml::ModelFormat::MLProgram,
        };
        let units = match std::env::var("FACESHIFT_COREML_UNITS").as_deref() {
            Ok("gpu") => ep::coreml::ComputeUnits::CPUAndGPU,
            Ok("ane") => ep::coreml::ComputeUnits::CPUAndNeuralEngine,
            Ok("cpu") => ep::coreml::ComputeUnits::CPUOnly,
            Ok("all") => ep::coreml::ComputeUnits::All,
            _ => preferred_units,
        };
        let mut coreml = ep::CoreML::default()
            .with_model_format(fmt)
            .with_compute_units(units)
            .with_specialization_strategy(ep::coreml::SpecializationStrategy::FastPrediction)
            .with_low_precision_accumulation_on_gpu(true);

        if let Some(dir) = cache_dir {
            let sub = dir.join(format!("{fmt}_{units}"));
            if fs::create_dir_all(&sub).is_ok() {
                coreml = coreml.with_model_cache_dir(sub.to_string_lossy());
            }
        }

        if let Ok(session) = Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(threads)?
            .with_execution_providers([coreml.build(), ep::CPU::default().build()])?
            .commit_from_file(model_path)
        {
            return Ok(session);
        }
    }

    let session = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(threads)?
        .with_execution_providers([ep::CPU::default().build()])?
        .commit_from_file(model_path)?;
    Ok(session)
}
