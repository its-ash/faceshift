use crate::pipeline::{EngineModelPaths, FaceSwapEngine};
use crate::recognizer::cluster_scanned_faces;
use crate::types::{
    BBox, ExecutionProvider, FaceEmbedding, FaceMapping, FrameMut, FrameRef, FrameTelemetry,
    PixelFormat, ScannedFace, SwapConfig,
};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::ptr;

/// Opaque engine handle owned by the C/Swift caller.
pub struct FaceShiftHandle {
    engine: FaceSwapEngine,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_last_error(msg: impl AsRef<str>) {
    let clean = msg.as_ref().replace('\0', " ");
    let cs = CString::new(clean).unwrap_or_default();
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = cs;
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::default();
    });
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FfiEngineCapabilities {
    pub has_occluder: bool,
    pub has_enhancer: bool,
    pub swapper_crop_size: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfiSwapConfig {
    pub det_threshold: f32,
    pub blend_strength: f32,
    pub color_correction: f32,
    pub mask_feather: f32,
    pub enable_enhancer: bool,
    pub enhancer_blend: f32,
    pub enable_occluder: bool,
    pub enable_smoothing: bool,
    pub split_ratio: f32,
    pub max_faces: u32,
}

impl From<FfiSwapConfig> for SwapConfig {
    fn from(c: FfiSwapConfig) -> Self {
        Self {
            det_threshold: c.det_threshold,
            blend_strength: c.blend_strength,
            color_correction: c.color_correction,
            mask_feather: c.mask_feather,
            enable_enhancer: c.enable_enhancer,
            enhancer_blend: c.enhancer_blend,
            enable_occluder: c.enable_occluder,
            enable_smoothing: c.enable_smoothing,
            split_ratio: c.split_ratio,
            max_faces: c.max_faces,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfiFaceMapping {
    pub source_embedding: *const f32,
    pub target_embedding: *const f32,
    pub similarity_threshold: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FfiFrameTelemetry {
    pub faces_detected: u32,
    pub faces_swapped: u32,
    pub detect_ms: f32,
    pub swap_ms: f32,
    pub enhance_ms: f32,
    pub blend_ms: f32,
    pub total_ms: f32,
}

impl From<FrameTelemetry> for FfiFrameTelemetry {
    fn from(t: FrameTelemetry) -> Self {
        Self {
            faces_detected: t.faces_detected,
            faces_swapped: t.faces_swapped,
            detect_ms: t.detect_ms,
            swap_ms: t.swap_ms,
            enhance_ms: t.enhance_ms,
            blend_ms: t.blend_ms,
            total_ms: t.total_ms,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfiScannedFace {
    pub embedding: [f32; 512],
    pub score: f32,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub timestamp_sec: f64,
    pub thumbnail_rgb: *mut u8,
    pub thumbnail_len: usize,
    pub thumbnail_size: u32,
}

#[repr(C)]
#[derive(Debug)]
pub struct FfiScannedFaceList {
    pub items: *mut FfiScannedFace,
    pub len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfiPersonCluster {
    pub cluster_id: u32,
    pub appearances: u32,
    pub best_score: f32,
    pub first_timestamp_sec: f64,
    pub embedding: [f32; 512],
    pub thumbnail_rgb: *mut u8,
    pub thumbnail_len: usize,
    pub thumbnail_size: u32,
}

#[repr(C)]
#[derive(Debug)]
pub struct FfiPersonClusterList {
    pub items: *mut FfiPersonCluster,
    pub len: usize,
}

unsafe fn cstr_to_path(ptr: *const c_char) -> Option<PathBuf> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `ptr` is null or points to a valid NUL-terminated UTF-8 C string.
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().ok()?;
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s))
    }
}

fn pixel_format_from_u32(v: u32) -> PixelFormat {
    match v {
        1 => PixelFormat::Rgba8,
        _ => PixelFormat::Bgra8,
    }
}

/// Return static NUL-terminated engine version string.
#[unsafe(no_mangle)]
pub extern "C" fn faceshift_engine_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Return thread-local last error message (valid until next FFI call on the same thread).
#[unsafe(no_mangle)]
pub extern "C" fn faceshift_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

/// Create and load a new `FaceSwapEngine` instance. Returns null on failure (check `faceshift_last_error`).
///
/// # Safety
/// String pointers must be valid NUL-terminated UTF-8 strings (or null for optional paths).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn faceshift_create_engine(
    detector_path: *const c_char,
    recognizer_path: *const c_char,
    swapper_path: *const c_char,
    occluder_path: *const c_char,
    enhancer_path: *const c_char,
    provider: u32,
    cache_dir: *const c_char,
) -> *mut FaceShiftHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Validated by function contract.
        let detector = unsafe { cstr_to_path(detector_path) }
            .ok_or_else(|| "detector_path is required".to_string())?;
        // SAFETY: Validated by function contract.
        let recognizer = unsafe { cstr_to_path(recognizer_path) }
            .ok_or_else(|| "recognizer_path is required".to_string())?;
        // SAFETY: Validated by function contract.
        let swapper = unsafe { cstr_to_path(swapper_path) }
            .ok_or_else(|| "swapper_path is required".to_string())?;
        // SAFETY: Validated by function contract.
        let occluder = unsafe { cstr_to_path(occluder_path) };
        // SAFETY: Validated by function contract.
        let enhancer = unsafe { cstr_to_path(enhancer_path) };
        // SAFETY: Validated by function contract.
        let cache = unsafe { cstr_to_path(cache_dir) };

        let ep = if provider == 1 {
            ExecutionProvider::Cpu
        } else {
            ExecutionProvider::CoreML
        };
        let paths = EngineModelPaths {
            detector,
            recognizer,
            swapper,
            occluder,
            enhancer,
            provider: ep,
            cache_dir: cache,
        };
        FaceSwapEngine::load(&paths).map_err(|e| e.to_string())
    }));

    match res {
        Ok(Ok(engine)) => Box::into_raw(Box::new(FaceShiftHandle { engine })),
        Ok(Err(msg)) => {
            set_last_error(msg);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic while initializing FaceShift engine");
            ptr::null_mut()
        }
    }
}

/// Free an engine handle previously created by `faceshift_create_engine`.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by `faceshift_create_engine` and not freed before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn faceshift_destroy_engine(handle: *mut FaceShiftHandle) {
    if !handle.is_null() {
        // SAFETY: Caller transfers sole ownership back to Rust.
        let _ = unsafe { Box::from_raw(handle) };
    }
}

/// Query loaded optional capabilities for the engine.
///
/// # Safety
/// `handle` and `out_caps` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn faceshift_engine_capabilities(
    handle: *const FaceShiftHandle,
    out_caps: *mut FfiEngineCapabilities,
) -> bool {
    if handle.is_null() || out_caps.is_null() {
        return false;
    }
    // SAFETY: Non-null pointers checked above.
    let engine = unsafe { &(*handle).engine };
    // SAFETY: Caller guarantees `out_caps` points to writable memory.
    unsafe {
        *out_caps = FfiEngineCapabilities {
            has_occluder: engine.has_occluder(),
            has_enhancer: engine.has_enhancer(),
            swapper_crop_size: engine.swapper_crop_size() as u32,
        };
    }
    true
}

/// Reset temporal face tracker state (call before starting a new stream or after seeking).
///
/// # Safety
/// `handle` must be valid and exclusively accessed on the caller's serial engine queue.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn faceshift_reset_tracking(handle: *mut FaceShiftHandle) {
    if !handle.is_null() {
        // SAFETY: Checked non-null; caller ensures serialized access.
        unsafe { (*handle).engine.reset_tracking() };
    }
}

/// Extract primary face embedding (512 floats) and 128x128 RGB thumbnail (49152 bytes) from an image file.
///
/// # Safety
/// `out_embedding_512` must have space for 512 `f32` values; `out_thumb_rgb_128` must have space for `128 * 128 * 3` bytes (or be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn faceshift_extract_source_face_from_file(
    handle: *mut FaceShiftHandle,
    image_path: *const c_char,
    out_embedding_512: *mut f32,
    out_thumb_rgb_128: *mut u8,
    out_score: *mut f32,
) -> bool {
    clear_last_error();
    if handle.is_null() || image_path.is_null() || out_embedding_512.is_null() {
        set_last_error("null pointer passed to faceshift_extract_source_face_from_file");
        return false;
    }

    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Checked non-null above.
        let path = unsafe { cstr_to_path(image_path) }
            .ok_or_else(|| "invalid UTF-8 path".to_string())?;
        // SAFETY: Serialized access guaranteed by caller.
        let engine = unsafe { &mut (*handle).engine };
        engine
            .extract_source_face_from_file(&path)
            .map_err(|e| e.to_string())
    }));

    match res {
        Ok(Ok(info)) => {
            // SAFETY: Caller guarantees buffers meet required sizes.
            unsafe {
                ptr::copy_nonoverlapping(
                    info.embedding.values.as_ptr(),
                    out_embedding_512,
                    info.embedding.values.len().min(FaceEmbedding::DIM),
                );
                if !out_thumb_rgb_128.is_null() && info.thumbnail_rgb.len() == 128 * 128 * 3 {
                    ptr::copy_nonoverlapping(
                        info.thumbnail_rgb.as_ptr(),
                        out_thumb_rgb_128,
                        128 * 128 * 3,
                    );
                }
                if !out_score.is_null() {
                    *out_score = info.score;
                }
            }
            true
        }
        Ok(Err(msg)) => {
            set_last_error(msg);
            false
        }
        Err(_) => {
            set_last_error("panic while extracting source face from file");
            false
        }
    }
}

/// Extract primary face embedding (512 floats) and 128x128 RGB thumbnail from a raw BGRA/RGBA frame buffer.
///
/// # Safety
/// `data` must be readable for `height * stride` bytes; `out_embedding_512` holds 512 floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn faceshift_extract_source_face_from_frame(
    handle: *mut FaceShiftHandle,
    data: *const u8,
    width: u32,
    height: u32,
    stride: u32,
    pixel_format: u32,
    out_embedding_512: *mut f32,
    out_thumb_rgb_128: *mut u8,
    out_score: *mut f32,
) -> bool {
    clear_last_error();
    if handle.is_null() || data.is_null() || out_embedding_512.is_null() {
        set_last_error("null pointer passed to faceshift_extract_source_face_from_frame");
        return false;
    }
    let w = width as usize;
    let h = height as usize;
    let s = stride as usize;
    if w == 0 || h == 0 || s < w * 4 {
        set_last_error("invalid frame dimensions or stride");
        return false;
    }

    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `data` spans at least `h * s` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(data, h * s) };
        let frame = FrameRef {
            data: bytes,
            width: w,
            height: h,
            stride: s,
            format: pixel_format_from_u32(pixel_format),
        };
        // SAFETY: Serialized access guaranteed by caller.
        let engine = unsafe { &mut (*handle).engine };
        engine
            .extract_source_face(&frame)
            .map_err(|e| e.to_string())
    }));

    match res {
        Ok(Ok(info)) => {
            // SAFETY: Caller guarantees output buffer capacities.
            unsafe {
                ptr::copy_nonoverlapping(
                    info.embedding.values.as_ptr(),
                    out_embedding_512,
                    info.embedding.values.len().min(FaceEmbedding::DIM),
                );
                if !out_thumb_rgb_128.is_null() && info.thumbnail_rgb.len() == 128 * 128 * 3 {
                    ptr::copy_nonoverlapping(
                        info.thumbnail_rgb.as_ptr(),
                        out_thumb_rgb_128,
                        128 * 128 * 3,
                    );
                }
                if !out_score.is_null() {
                    *out_score = info.score;
                }
            }
            true
        }
        Ok(Err(msg)) => {
            set_last_error(msg);
            false
        }
        Err(_) => {
            set_last_error("panic while extracting source face from frame");
            false
        }
    }
}

/// Swap mapped faces in place inside a BGRA8 or RGBA8 buffer (`CVPixelBuffer` base address).
///
/// # Safety
/// `data` must be writable for `height * stride` bytes; `mappings` must hold `mappings_len` valid entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn faceshift_swap_frame(
    handle: *mut FaceShiftHandle,
    data: *mut u8,
    width: u32,
    height: u32,
    stride: u32,
    pixel_format: u32,
    config: FfiSwapConfig,
    mappings: *const FfiFaceMapping,
    mappings_len: usize,
    dt_sec: f32,
    out_telemetry: *mut FfiFrameTelemetry,
) -> bool {
    clear_last_error();
    if handle.is_null() || data.is_null() {
        set_last_error("null pointer passed to faceshift_swap_frame");
        return false;
    }
    let w = width as usize;
    let h = height as usize;
    let s = stride as usize;
    if w == 0 || h == 0 || s < w * 4 {
        set_last_error("invalid frame dimensions or stride");
        return false;
    }

    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `data` spans at least `h * s` writable bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, h * s) };
        let mut frame = FrameMut {
            data: bytes,
            width: w,
            height: h,
            stride: s,
            format: pixel_format_from_u32(pixel_format),
        };

        let mut rust_mappings = Vec::with_capacity(mappings_len);
        if !mappings.is_null() && mappings_len > 0 {
            // SAFETY: Caller guarantees `mappings` has `mappings_len` initialized structs.
            let slice = unsafe { std::slice::from_raw_parts(mappings, mappings_len) };
            for m in slice {
                if m.source_embedding.is_null() {
                    continue;
                }
                // SAFETY: Non-null source_embedding points to 512 floats.
                let src = unsafe { std::slice::from_raw_parts(m.source_embedding, FaceEmbedding::DIM) };
                let target = if m.target_embedding.is_null() {
                    None
                } else {
                    // SAFETY: Non-null target_embedding points to 512 floats.
                    let t = unsafe { std::slice::from_raw_parts(m.target_embedding, FaceEmbedding::DIM) };
                    Some(FaceEmbedding::from_raw(t.to_vec()))
                };
                rust_mappings.push(FaceMapping {
                    source_embedding: FaceEmbedding::from_raw(src.to_vec()),
                    target_embedding: target,
                    similarity_threshold: m.similarity_threshold,
                });
            }
        }

        // SAFETY: Serialized engine access guaranteed by caller.
        let engine = unsafe { &mut (*handle).engine };
        let swap_cfg: SwapConfig = config.into();
        engine
            .swap_frame(&mut frame, &swap_cfg, &rust_mappings, dt_sec)
            .map_err(|e| e.to_string())
    }));

    match res {
        Ok(Ok(telemetry)) => {
            if !out_telemetry.is_null() {
                // SAFETY: Non-null output struct pointer.
                unsafe { *out_telemetry = telemetry.into() };
            }
            true
        }
        Ok(Err(msg)) => {
            set_last_error(msg);
            false
        }
        Err(_) => {
            set_last_error("panic while swapping frame");
            false
        }
    }
}

/// Detect and embed all faces in a frame for video person scanning.
/// Caller must free the returned list with `faceshift_free_scanned_faces`.
///
/// # Safety
/// `data` must be readable for `height * stride` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn faceshift_scan_frame(
    handle: *mut FaceShiftHandle,
    data: *const u8,
    width: u32,
    height: u32,
    stride: u32,
    pixel_format: u32,
    timestamp_sec: f64,
    det_threshold: f32,
) -> FfiScannedFaceList {
    clear_last_error();
    let empty = FfiScannedFaceList {
        items: ptr::null_mut(),
        len: 0,
    };
    if handle.is_null() || data.is_null() {
        return empty;
    }
    let w = width as usize;
    let h = height as usize;
    let s = stride as usize;
    if w == 0 || h == 0 || s < w * 4 {
        return empty;
    }

    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `data` spans at least `h * s` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(data, h * s) };
        let frame = FrameRef {
            data: bytes,
            width: w,
            height: h,
            stride: s,
            format: pixel_format_from_u32(pixel_format),
        };
        // SAFETY: Serialized engine access guaranteed by caller.
        let engine = unsafe { &mut (*handle).engine };
        engine
            .scan_frame(&frame, timestamp_sec, det_threshold)
            .map_err(|e| e.to_string())
    }));

    match res {
        Ok(Ok(faces)) => {
            if faces.is_empty() {
                return empty;
            }
            let mut items: Box<[FfiScannedFace]> = faces
                .into_iter()
                .map(|f| {
                    let mut emb = [0.0_f32; 512];
                    let n = f.embedding.values.len().min(512);
                    emb[..n].copy_from_slice(&f.embedding.values[..n]);
                    let mut thumb = f.thumbnail_rgb.into_boxed_slice();
                    let thumb_len = thumb.len();
                    let thumb_ptr = thumb.as_mut_ptr();
                    std::mem::forget(thumb);
                    FfiScannedFace {
                        embedding: emb,
                        score: f.score,
                        x1: f.bbox.x1,
                        y1: f.bbox.y1,
                        x2: f.bbox.x2,
                        y2: f.bbox.y2,
                        timestamp_sec: f.timestamp_sec,
                        thumbnail_rgb: thumb_ptr,
                        thumbnail_len: thumb_len,
                        thumbnail_size: f.thumbnail_size,
                    }
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let len = items.len();
            let ptr = items.as_mut_ptr();
            std::mem::forget(items);
            FfiScannedFaceList { items: ptr, len }
        }
        Ok(Err(msg)) => {
            set_last_error(msg);
            empty
        }
        Err(_) => {
            set_last_error("panic while scanning frame");
            empty
        }
    }
}

/// Free a scanned-face list returned by `faceshift_scan_frame`.
///
/// # Safety
/// `list` must have been returned by `faceshift_scan_frame` and not freed before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn faceshift_free_scanned_faces(list: FfiScannedFaceList) {
    if list.items.is_null() || list.len == 0 {
        return;
    }
    // SAFETY: Reconstruct boxed slice allocated via `into_boxed_slice()`.
    let items = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(list.items, list.len)) };
    for item in &items {
        if !item.thumbnail_rgb.is_null() && item.thumbnail_len > 0 {
            // SAFETY: Thumbnail was allocated via `into_boxed_slice()`.
            let _ = unsafe {
                Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                    item.thumbnail_rgb,
                    item.thumbnail_len,
                ))
            };
        }
    }
}

/// Cluster an array of `FfiScannedFace` samples into unique people.
/// Caller must free the returned list with `faceshift_free_person_clusters`.
///
/// # Safety
/// `samples` must point to `len` valid `FfiScannedFace` structs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn faceshift_cluster_faces(
    samples: *const FfiScannedFace,
    len: usize,
    similarity_threshold: f32,
) -> FfiPersonClusterList {
    let empty = FfiPersonClusterList {
        items: ptr::null_mut(),
        len: 0,
    };
    if samples.is_null() || len == 0 {
        return empty;
    }

    // SAFETY: Caller guarantees `samples` has `len` initialized entries.
    let slice = unsafe { std::slice::from_raw_parts(samples, len) };
    let rust_samples: Vec<ScannedFace> = slice
        .iter()
        .map(|s| {
            let thumb = if !s.thumbnail_rgb.is_null() && s.thumbnail_len > 0 {
                // SAFETY: Valid thumbnail buffer for duration of call.
                unsafe { std::slice::from_raw_parts(s.thumbnail_rgb, s.thumbnail_len) }.to_vec()
            } else {
                Vec::new()
            };
            ScannedFace {
                embedding: FaceEmbedding::from_raw(s.embedding.to_vec()),
                score: s.score,
                bbox: BBox {
                    x1: s.x1,
                    y1: s.y1,
                    x2: s.x2,
                    y2: s.y2,
                },
                thumbnail_rgb: thumb,
                thumbnail_size: s.thumbnail_size,
                timestamp_sec: s.timestamp_sec,
            }
        })
        .collect();

    let clusters = cluster_scanned_faces(&rust_samples, similarity_threshold);
    if clusters.is_empty() {
        return empty;
    }

    let mut out: Box<[FfiPersonCluster]> = clusters
        .into_iter()
        .map(|c| {
            let mut emb = [0.0_f32; 512];
            let n = c.representative_embedding.values.len().min(512);
            emb[..n].copy_from_slice(&c.representative_embedding.values[..n]);
            let mut thumb = c.thumbnail_rgb.into_boxed_slice();
            let thumb_len = thumb.len();
            let thumb_ptr = thumb.as_mut_ptr();
            std::mem::forget(thumb);
            FfiPersonCluster {
                cluster_id: c.cluster_id,
                appearances: c.appearances,
                best_score: c.best_score,
                first_timestamp_sec: c.first_timestamp_sec,
                embedding: emb,
                thumbnail_rgb: thumb_ptr,
                thumbnail_len: thumb_len,
                thumbnail_size: c.thumbnail_size,
            }
        })
        .collect::<Vec<_>>()
        .into_boxed_slice();

    let out_len = out.len();
    let out_ptr = out.as_mut_ptr();
    std::mem::forget(out);
    FfiPersonClusterList {
        items: out_ptr,
        len: out_len,
    }
}

/// Free a cluster list returned by `faceshift_cluster_faces`.
///
/// # Safety
/// `list` must have been returned by `faceshift_cluster_faces` and not freed before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn faceshift_free_person_clusters(list: FfiPersonClusterList) {
    if list.items.is_null() || list.len == 0 {
        return;
    }
    // SAFETY: Reconstruct exact boxed slice created in `faceshift_cluster_faces`.
    let items = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(list.items, list.len)) };
    for item in &items {
        if !item.thumbnail_rgb.is_null() && item.thumbnail_len > 0 {
            // SAFETY: Thumbnail was allocated via `into_boxed_slice()`.
            let _ = unsafe {
                Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                    item.thumbnail_rgb,
                    item.thumbnail_len,
                ))
            };
        }
    }
}
