import AppKit
import FaceShiftCore
import SwiftUI
import UniformTypeIdentifiers

struct LiveStudioView: View {
    @Bindable var model: AppModel
    @Environment(\.openWindow) private var openWindow
    @State private var isDropTargeted = false

    var body: some View {
        HSplitView {
            stagePane
                .frame(minWidth: 560, maxWidth: .infinity, maxHeight: .infinity)
            inspectorPane
                .frame(width: 295)
        }
        .overlay {
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 14)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [8]))
                    .background(Color.accentColor.opacity(0.06), in: RoundedRectangle(cornerRadius: 14))
                    .padding(12)
            }
        }
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            handleFaceDrop(providers)
        }
        .onChange(of: model.liveSettings) { _, _ in model.syncLiveConfig() }
        .onChange(of: model.liveSwapEnabled) { _, _ in model.syncLiveConfig() }
        .onChange(of: model.faceLibrary.selectedFaceID) { _, _ in model.syncLiveConfig() }
        .onChange(of: model.liveMirror) { _, _ in model.persistPreferences() }
        .onChange(of: model.syphonEnabled) { _, _ in
            model.persistPreferences()
            model.syncSyphonState()
        }
    }

    private var stagePane: some View {
        VStack(spacing: 0) {
            ZStack {
                Color(nsColor: .windowBackgroundColor).opacity(0.4)
                RoundedRectangle(cornerRadius: 14)
                    .fill(Color.black)
                    .overlay {
                        MetalFrameView(broadcaster: model.liveBroadcaster, mirrored: model.liveMirror)
                            .clipShape(RoundedRectangle(cornerRadius: 14))
                    }
                    .overlay {
                        if !model.isCameraRunning {
                            idleOverlay
                        }
                    }
                    .overlay(alignment: .topLeading) {
                        if model.isCameraRunning {
                            telemetryHUD
                                .padding(14)
                        }
                    }
                    .overlay(alignment: .topTrailing) {
                        HStack(spacing: 8) {
                            if model.isCameraRunning && model.syphonEnabled {
                                HStack(spacing: 6) {
                                    Circle()
                                        .fill(model.syphonHasClients ? Color.green : Color.orange)
                                        .frame(width: 7, height: 7)
                                    Text(model.syphonHasClients ? "Syphon Connected" : "Syphon Ready")
                                        .font(.caption2.weight(.semibold))
                                        .foregroundStyle(.white)
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 5)
                                .background(.black.opacity(0.68), in: Capsule())
                            }
                            if model.isRecording {
                                recordingPill
                            }
                        }
                        .padding(14)
                    }
            }
            .padding(16)

            Divider()

            transportBar
                .padding(.horizontal, 16)
                .padding(.vertical, 12)
        }
    }

    private var idleOverlay: some View {
        VStack(spacing: 14) {
            Image(systemName: "camera.aperture")
                .font(.system(size: 46))
                .foregroundStyle(.white.opacity(0.65))
            Text("Real-Time Face Swap Studio")
                .font(.title3.weight(.semibold))
                .foregroundStyle(.white)
            Text("Pick a face photo on the right, then start your camera for live low-latency swapping.")
                .font(.callout)
                .foregroundStyle(.white.opacity(0.7))
                .multilineTextAlignment(.center)
                .frame(maxWidth: 360)

            HStack(spacing: 10) {
                Button {
                    Task { await model.startCamera() }
                } label: {
                    Label("Start Camera", systemImage: "video.fill")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)

                if model.faceLibrary.faces.isEmpty {
                    Button {
                        model.importSourceFaceFromPanel()
                    } label: {
                        Label("Import Face Photo", systemImage: "person.badge.plus")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.large)
                }
            }
        }
    }

    private var telemetryHUD: some View {
        HStack(spacing: 10) {
            Label(
                String(format: "%.1f FPS", model.liveMetrics.fps),
                systemImage: "speedometer"
            )
            .font(.caption.monospacedDigit().weight(.semibold))
            .foregroundStyle(.green)

            Text(String(format: "%.1f ms", model.liveMetrics.totalMs))
                .font(.caption.monospacedDigit())
                .foregroundStyle(.white.opacity(0.85))

            Text("Det \(Int(model.liveMetrics.detectMs))ms · Swap \(Int(model.liveMetrics.swapMs))ms")
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.white.opacity(0.65))

            if model.liveMetrics.facesDetected > 0 {
                Text("\(model.liveMetrics.facesSwapped)/\(model.liveMetrics.facesDetected) face")
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(.cyan)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(.black.opacity(0.68), in: Capsule())
    }

    private var recordingPill: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(.red)
                .frame(width: 8, height: 8)
            Text("REC \(formatDuration(model.recordingElapsed))")
                .font(.caption.monospacedDigit().weight(.semibold))
                .foregroundStyle(.white)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(.red.opacity(0.82), in: Capsule())
    }

    private var transportBar: some View {
        HStack(spacing: 10) {
            Button {
                Task { await model.toggleCamera() }
            } label: {
                Label(
                    model.isCameraRunning ? "Stop Camera" : "Start Camera",
                    systemImage: model.isCameraRunning ? "stop.fill" : "video.fill"
                )
            }
            .buttonStyle(.borderedProminent)
            .tint(model.isCameraRunning ? .red : .accentColor)

            Toggle(isOn: $model.liveSwapEnabled) {
                Label("Swap Active", systemImage: "sparkles")
            }
            .toggleStyle(.button)
            .disabled(model.faceLibrary.selectedFace == nil || !model.engineState.isReady)

            Button {
                Task { await model.toggleRecording() }
            } label: {
                Label(
                    model.isRecording ? "Stop Rec" : "Record",
                    systemImage: model.isRecording ? "stop.circle.fill" : "record.circle"
                )
            }
            .buttonStyle(.bordered)
            .tint(model.isRecording ? .red : nil)
            .disabled(!model.isCameraRunning)

            Toggle(isOn: $model.syphonEnabled) {
                Label("Syphon", systemImage: "antenna.radiowaves.left.and.right")
            }
            .toggleStyle(.button)
            .help("Publish zero-copy Metal feed ('FaceShift Live') directly to OBS Syphon Client -> OBS Virtual Camera for Chrome, Meet, and Zoom.")

            Button {
                openWindow(id: "clean-feed")
            } label: {
                Label("Clean Feed", systemImage: "rectangle.on.rectangle")
            }
            .buttonStyle(.bordered)
            .help("Open a borderless video-only window for Window Capture or screen sharing.")

            Spacer()

            Button {
                Task { await model.captureFaceFromWebcam() }
            } label: {
                Label("Snapshot Face", systemImage: "person.crop.circle.badge.plus")
            }
            .buttonStyle(.bordered)
            .disabled(!model.isCameraRunning || !model.engineState.isReady)

            if let rec = model.lastRecordingURL {
                Button {
                    NSWorkspace.shared.activateFileViewerSelecting([rec])
                } label: {
                    Image(systemName: "folder")
                }
                .buttonStyle(.bordered)
                .help("Reveal last recording in Finder")
            }
        }
    }

    private var inspectorPane: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                // Source Face Picker
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("Source Face")
                            .font(.headline)
                        Spacer()
                        Button {
                            model.importSourceFaceFromPanel()
                        } label: {
                            Label("Add", systemImage: "plus")
                        }
                        .controlSize(.small)
                    }

                    if model.faceLibrary.faces.isEmpty {
                        Button {
                            model.importSourceFaceFromPanel()
                        } label: {
                            VStack(spacing: 6) {
                                Image(systemName: "person.crop.circle.badge.plus")
                                    .font(.title2)
                                Text("Add a source face photo")
                                    .font(.caption)
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 18)
                        }
                        .buttonStyle(.bordered)
                    } else {
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 68), spacing: 8)], spacing: 8) {
                            ForEach(model.faceLibrary.faces) { face in
                                let selected = model.faceLibrary.selectedFace?.id == face.id
                                Button {
                                    model.faceLibrary.selectedFaceID = face.id
                                } label: {
                                    VStack(spacing: 4) {
                                        if let img = model.faceLibrary.thumbnail(for: face) {
                                            Image(nsImage: img)
                                                .resizable()
                                                .scaledToFill()
                                                .frame(width: 58, height: 58)
                                                .clipShape(RoundedRectangle(cornerRadius: 10))
                                        } else {
                                            RoundedRectangle(cornerRadius: 10)
                                                .fill(.quaternary)
                                                .frame(width: 58, height: 58)
                                        }
                                        Text(face.name)
                                            .font(.caption2)
                                            .lineLimit(1)
                                    }
                                    .padding(4)
                                    .background(
                                        RoundedRectangle(cornerRadius: 12)
                                            .strokeBorder(selected ? Color.accentColor : Color.clear, lineWidth: 2)
                                    )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                }

                Divider()

                // Camera Settings
                VStack(alignment: .leading, spacing: 10) {
                    Text("Camera")
                        .font(.headline)

                    Picker("Device", selection: $model.selectedCameraID) {
                        ForEach(model.cameras) { cam in
                            Text(cam.name).tag(Optional(cam.id))
                        }
                    }
                    .onChange(of: model.selectedCameraID) { _, _ in model.restartCameraIfRunning() }

                    Picker("Resolution", selection: $model.cameraResolution) {
                        ForEach(CameraResolution.allCases) { res in
                            Text(res.rawValue).tag(res)
                        }
                    }
                    .pickerStyle(.segmented)
                    .onChange(of: model.cameraResolution) { _, _ in
                        model.persistPreferences()
                        model.restartCameraIfRunning()
                    }

                    Toggle("Mirror Preview", isOn: $model.liveMirror)
                }

                Divider()

                // Swap Tuning
                VStack(alignment: .leading, spacing: 12) {
                    Text("Swap Quality")
                        .font(.headline)

                    Picker("Preset", selection: $model.livePreset) {
                        ForEach(QualityPreset.allCases) { preset in
                            Text(preset.rawValue).tag(preset)
                        }
                    }
                    .pickerStyle(.segmented)
                    .onChange(of: model.livePreset) { _, newPreset in
                        model.liveSettings.apply(preset: newPreset)
                    }

                    sliderRow("Blend Strength", value: $model.liveSettings.blendStrength, range: 0...1)
                    sliderRow("Skin Color Match", value: $model.liveSettings.colorCorrection, range: 0...1)
                    sliderRow("Edge Feather", value: $model.liveSettings.maskFeather, range: 0.05...0.40)
                    sliderRow("Before / After Split", value: $model.liveSettings.splitRatio, range: 0...0.95)

                    Toggle("Landmark Smoothing (Anti-Jitter)", isOn: $model.liveSettings.enableSmoothing)

                    Toggle("Occlusion Mask (XSeg)", isOn: $model.liveSettings.enableOccluder)
                        .disabled(!(model.engine?.capabilities.hasOccluder ?? false))

                    Toggle("Face Enhancer", isOn: $model.liveSettings.enableEnhancer)
                        .disabled(!(model.engine?.capabilities.hasEnhancer ?? false))

                    if model.liveSettings.enableEnhancer && (model.engine?.capabilities.hasEnhancer ?? false) {
                        sliderRow("Enhancer Strength", value: $model.liveSettings.enhancerBlend, range: 0.1...1.0)
                    }

                    if !(model.engine?.capabilities.hasOccluder ?? false) || !(model.engine?.capabilities.hasEnhancer ?? false) {
                        Button("Get XSeg / Enhancer Models…") {
                            model.selectedTab = .models
                        }
                        .font(.caption)
                        .buttonStyle(.link)
                    }
                }
            }
            .padding(16)
        }
        .background(.background.secondary)
    }

    private func sliderRow(_ title: String, value: Binding<Float>, range: ClosedRange<Float>) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(title).font(.caption)
                Spacer()
                Text("\(Int(value.wrappedValue * 100))%")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Slider(value: value, in: range)
                .controlSize(.small)
        }
    }

    private func handleFaceDrop(_ providers: [NSItemProvider]) -> Bool {
        guard !providers.isEmpty else { return false }
        for provider in providers {
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                guard let data = item as? Data,
                      let url = URL(dataRepresentation: data, relativeTo: nil) else { return }
                Task { @MainActor in
                    await model.importSourceFace(url: url)
                }
            }
        }
        return true
    }
}

func formatDuration(_ seconds: Double) -> String {
    let total = max(0, Int(seconds.rounded()))
    let m = total / 60
    let s = total % 60
    return String(format: "%d:%02d", m, s)
}
