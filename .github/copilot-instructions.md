# FaceShift

Native macOS real-time and video face-swapping app powered by SwiftUI, AVFoundation, Metal, and an in-process Rust ONNX Runtime (CoreML EP) engine.

## Architecture

- `src/` — Rust engine (`faceshift_engine` rlib + cdylib) and `faceshift-cli` binary.
  - `detector.rs`: SCRFD (`scrfd_2.5g.onnx` / `det_10g.onnx`) face detector + 5-point landmark decoder.
  - `recognizer.rs`: ArcFace (`arcface_w600k_r50.onnx`) 512-D L2-normalized identity embeddings.
  - `swapper.rs`: `InSwapper-128` (FP16/FP32 with automatic ONNX `emap` initializer extraction) and pluggable `HyperSwap-256` swapper.
  - `occluder.rs`: `XSeg` occlusion mask predictor for glasses, hands, and hair.
  - `enhancer.rs`: `GPEN-BFR-256` and `GFPGAN-1.4` face restorer.
  - `geometry.rs`, `smoothing.rs`, `color.rs`: Umeyama 5-point affine warp, One-Euro landmark smoothing, cosine+IoU tracking, Lab color transfer, feathered blending.
  - `ffi.rs`: Panic-safe C ABI (`faceshift_*`) linked directly into the Swift app with zero IPC overhead.
- `app/` — SwiftPM macOS 14+ app (`FaceShift` executable + `FaceShiftCore` library + `CFaceShift` C bridge).
  - Live webcam mode with 1-slot backpressure, Metal zero-copy preview, before/after split view, local recording, and borderless Clean-Feed pop-out window for OBS/Zoom.
  - Offline video mode with person clustering, multi-face mapping, scrubbed live preview, hardware `AVAssetReader`/`AVAssetWriter` encoding with audio pass-through, and FFmpeg remux fallback for MKV/WebM.
  - First-run SHA-256 verified ONNX model downloader into `~/Library/Application Support/FaceShift/models/`.

## Commands

- `make run` — Build Rust engine + Swift app (debug) and launch `build/FaceShift.app`.
- `make install` — Build signed release `FaceShift.app`, install to `/Applications`, and launch.
- `make deploy` — Test, bundle with `INSTALL.txt`, tag, push GitHub release, and update `../homebrew-tap`.
