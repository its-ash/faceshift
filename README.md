# FaceShift

Fast, private, on-device real-time and video face-swapping app for macOS (Apple Silicon).

Built with a native **SwiftUI / AVFoundation / Metal / Syphon** front end linked directly in-process to a **Rust ONNX Runtime (CoreML Execution Provider)** engine — no Python runtime, no cloud uploads, zero IPC frame-copy overhead.

Website: [tap.itsash.in/faceshift](https://tap.itsash.in/faceshift/)

## Features

- **Live Camera Studio**:
  - 1-slot backpressure webcam pipeline with zero-copy Metal preview and live FPS/latency HUD.
  - Velocity-predicted face tracking with One-Euro smoothing, detection hysteresis, 3-frame motion-blur coasting, and smooth fade-in on sudden appearance.
  - Before/after split comparison, drag-and-drop face import, webcam face snapshot, and local H.264 MP4 recording with microphone audio.
- **Meetings & Streaming (Syphon + Clean Feed)**:
  - Built-in zero-copy **Syphon Metal** output (`FaceShift Live`) that streams directly to **OBS Studio -> Syphon Client -> OBS Virtual Camera** for Chrome (Google Meet, Teams, Discord), Zoom, and Slack — even when FaceShift is minimized or behind other windows.
  - Borderless **Clean Feed** pop-out window for quick Window Capture or screen sharing.
- **Video Face Swap Studio (Multi-Face Selection)**:
  - Drop any video (MP4, MOV, M4V natively; MKV/WebM/AVI via FFmpeg) and FaceShift automatically scans and clusters every unique person in the clip.
  - When multiple faces are detected, a **Multi-Face Selection** dialog asks which person(s) to swap — jump to any person's frame, assign different source faces per person, or swap all faces.
  - Hardware `AVAssetReader` / `AVAssetWriter` encoding with automatic portrait/rotated video orientation handling, exact PTS preservation, and untouched pass-through audio.
- **On-Device Model Pack**:
  - First-run SHA-256 verified ONNX downloads into `~/Library/Application Support/FaceShift/models/`:
    - **Core Pack**: `SCRFD 2.5G` detector, `ArcFace ResNet-50` recognizer, `InSwapper 128 FP16` swapper.
    - **Optional Upgrades**: `XSeg v3` occlusion mask (glasses/hands/hair), `GPEN-BFR 256` & `GFPGAN 1.4` enhancers, `HyperSwap 1A 256` high-res swapper, plus custom `.onnx` overrides.
- **CLI Included (`faceshift-cli`)**:
  - `faceshift-cli models` — list installed and available models.
  - `faceshift-cli download` — download and SHA-256 verify core or optional models.
  - `faceshift-cli swap-image --source face.jpg --target photo.jpg --output out.png`
  - `faceshift-cli swap-video --source face.jpg --target clip.mp4 --output out.mp4` (interactively asks which person to swap when multiple faces are found, or pass `--faces 1,2` / `--all-faces`).
  - `faceshift-cli bench --source face.jpg --target photo.jpg`

## Install via Homebrew

```bash
# Add and trust the tap (once)
brew tap its-ash/tap
brew trust its-ash/tap

# Install FaceShift (app + faceshift-cli)
brew install --cask faceshift
xattr -cr /Applications/FaceShift.app
```

Or download the latest `FaceShift-*-macos.zip` from [GitHub Releases](https://github.com/its-ash/faceshift/releases/latest), drag `FaceShift.app` to `/Applications`, and run `xattr -cr /Applications/FaceShift.app`.

## Using FaceShift in Chrome, Google Meet, Zoom & Teams

1. Open **FaceShift**, pick a source face, and click **Start Camera** (ensure **Syphon** is enabled in the transport bar).
2. Open **OBS Studio** -> add a **Syphon Client** source -> select **FaceShift Live**.
3. Click **Start Virtual Camera** in OBS.
4. Choose **OBS Virtual Camera** as your camera input in Chrome, Zoom, Meet, Teams, or Discord.

## Requirements

- macOS 14.0 Sonoma or later (Apple Silicon recommended for CoreML ANE/GPU acceleration).
- Optional: `ffmpeg` (`brew install ffmpeg`) for MKV/WebM/AVI video imports and CLI video swapping.

## Build from Source

```bash
make run       # build debug FaceShift.app and launch
make install   # build release FaceShift.app, install to /Applications, and launch
make deploy    # test, zip release with INSTALL.txt, tag, GitHub release, update Homebrew tap
```
