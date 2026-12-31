import AppKit
import FaceShiftCore
import SwiftUI
import UniformTypeIdentifiers

struct VideoStudioView: View {
    @Bindable var model: AppModel
    @State private var isDropTargeted = false

    var body: some View {
        HSplitView {
            videoStagePane
                .frame(minWidth: 560, maxWidth: .infinity, maxHeight: .infinity)
            videoInspectorPane
                .frame(width: 325)
        }
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            handleFileDrop(providers)
        }
        .sheet(isPresented: $model.showMultiFacePicker) {
            MultiFaceSelectionSheet(model: model)
        }
        .onChange(of: model.videoSettings) { _, _ in model.scheduleVideoPreview() }
        .onChange(of: model.videoSwapEnabled) { _, _ in model.scheduleVideoPreview() }
        .onChange(of: model.videoMappingMode) { _, _ in model.scheduleVideoPreview() }
        .onChange(of: model.videoAllFacesSourceID) { _, _ in model.scheduleVideoPreview() }
        .onChange(of: model.personMappings) { _, _ in model.scheduleVideoPreview() }
        .onChange(of: model.exportBitrateMbps) { _, _ in model.persistPreferences() }
    }

    private var videoStagePane: some View {
        VStack(spacing: 0) {
            ZStack {
                RoundedRectangle(cornerRadius: 14)
                    .fill(Color.black)
                    .overlay {
                        if model.videoMetadata != nil {
                            MetalFrameView(broadcaster: model.videoBroadcaster, mirrored: false)
                                .clipShape(RoundedRectangle(cornerRadius: 14))
                        } else {
                            dropZoneOverlay
                        }
                    }
                    .overlay {
                        if isDropTargeted {
                            RoundedRectangle(cornerRadius: 14)
                                .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [8]))
                                .background(Color.accentColor.opacity(0.08), in: RoundedRectangle(cornerRadius: 14))
                        }
                    }
                    .overlay(alignment: .topLeading) {
                        if let meta = model.videoMetadata {
                            HStack(spacing: 10) {
                                Text(meta.originalURL.lastPathComponent)
                                    .font(.caption.weight(.semibold))
                                    .lineLimit(1)
                                Text("\(meta.resolutionText) · \(Int(meta.nominalFPS.rounded())) fps")
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.white.opacity(0.75))
                                if model.videoPreviewMetrics.totalMs > 0 {
                                    Text(String(format: "%.1f ms/frame", model.videoPreviewMetrics.totalMs))
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(.green)
                                }
                            }
                            .foregroundStyle(.white)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(.black.opacity(0.68), in: Capsule())
                            .padding(14)
                        }
                    }
            }
            .padding(16)

            Divider()

            timelineBar
                .padding(.horizontal, 16)
                .padding(.vertical, 12)
        }
    }

    private var dropZoneOverlay: some View {
        VStack(spacing: 14) {
            Image(systemName: "film.stack")
                .font(.system(size: 46))
                .foregroundStyle(.white.opacity(0.65))
            Text("Drop a Video to Swap Faces")
                .font(.title3.weight(.semibold))
                .foregroundStyle(.white)
            Text("Supports MP4, MOV, M4V natively (plus MKV/WebM via FFmpeg). Original audio stays untouched.")
                .font(.callout)
                .foregroundStyle(.white.opacity(0.7))
                .multilineTextAlignment(.center)
                .frame(maxWidth: 400)
            Button {
                model.openVideoFromPanel()
            } label: {
                Label("Choose Video File…", systemImage: "folder.badge.plus")
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
        }
    }

    private var timelineBar: some View {
        VStack(spacing: 8) {
            if let meta = model.videoMetadata {
                HStack(spacing: 10) {
                    Text(formatDuration(model.scrubTime))
                        .font(.caption.monospacedDigit())
                        .frame(width: 44, alignment: .leading)

                    Slider(
                        value: $model.scrubTime,
                        in: 0...max(0.1, meta.durationSeconds)
                    )
                    .disabled(model.isExporting)
                    .onChange(of: model.scrubTime) { _, _ in
                        model.scheduleVideoPreview()
                    }

                    Text(formatDuration(meta.durationSeconds))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .frame(width: 44, alignment: .trailing)
                }
            }

            HStack(spacing: 10) {
                Button {
                    model.openVideoFromPanel()
                } label: {
                    Label(model.videoMetadata == nil ? "Open Video…" : "Change Video…", systemImage: "folder")
                }
                .buttonStyle(.bordered)
                .disabled(model.isExporting)

                Toggle(isOn: $model.videoSwapEnabled) {
                    Label("Preview Swap", systemImage: "sparkles")
                }
                .toggleStyle(.button)
                .disabled(model.videoMetadata == nil || model.isExporting)

                if model.videoMetadata != nil {
                    Button {
                        Task { await model.scanVideoPeople() }
                    } label: {
                        Label("Re-Scan People", systemImage: "person.2.wave.2")
                    }
                    .buttonStyle(.bordered)
                    .disabled(model.isScanningPeople || model.isExporting || !model.engineState.isReady)

                    if model.detectedPeople.count > 1 {
                        Button {
                            model.showMultiFacePicker = true
                        } label: {
                            Label("Choose Faces (\(model.detectedPeople.count))", systemImage: "person.2.crop.square.stack")
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(model.isExporting)
                    }
                }

                Spacer()

                if let out = model.lastExportURL {
                    Button {
                        NSWorkspace.shared.activateFileViewerSelecting([out])
                    } label: {
                        Label("Reveal Output", systemImage: "folder.fill")
                    }
                    .buttonStyle(.bordered)

                    Button {
                        NSWorkspace.shared.open(out)
                    } label: {
                        Label("Play", systemImage: "play.fill")
                    }
                    .buttonStyle(.bordered)
                }
            }
        }
    }

    private var videoInspectorPane: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                // Mapping Mode + Person Cards
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("Face Mapping")
                            .font(.headline)
                        Spacer()
                        Button {
                            model.importSourceFaceFromPanel()
                        } label: {
                            Label("Add Face", systemImage: "plus")
                        }
                        .controlSize(.small)
                    }

                    Picker("Mode", selection: $model.videoMappingMode) {
                        ForEach(VideoMappingMode.allCases) { m in
                            Text(m.rawValue).tag(m)
                        }
                    }
                    .pickerStyle(.segmented)

                    if model.videoMappingMode == .allFaces {
                        allFacesPicker
                    } else {
                        perPersonMappingSection
                    }
                }

                Divider()

                // Quality & Export Settings
                VStack(alignment: .leading, spacing: 10) {
                    Text("Export Quality")
                        .font(.headline)

                    Picker("Preset", selection: $model.videoPreset) {
                        ForEach(QualityPreset.allCases) { preset in
                            Text(preset.rawValue).tag(preset)
                        }
                    }
                    .pickerStyle(.segmented)
                    .onChange(of: model.videoPreset) { _, preset in
                        model.videoSettings.apply(preset: preset)
                    }

                    sliderRow("Blend Strength", value: $model.videoSettings.blendStrength, range: 0...1)
                    sliderRow("Skin Color Match", value: $model.videoSettings.colorCorrection, range: 0...1)
                    sliderRow("Edge Feather", value: $model.videoSettings.maskFeather, range: 0.05...0.40)
                    sliderRow("Before / After Split", value: $model.videoSettings.splitRatio, range: 0...0.95)

                    VStack(alignment: .leading, spacing: 3) {
                        HStack {
                            Text("Video Bitrate").font(.caption)
                            Spacer()
                            Text("\(Int(model.exportBitrateMbps)) Mbps")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                        Slider(value: $model.exportBitrateMbps, in: 4...24, step: 2)
                            .controlSize(.small)
                    }

                    Toggle("Temporal Landmark Smoothing", isOn: $model.videoSettings.enableSmoothing)

                    Toggle("Occlusion Mask (XSeg)", isOn: $model.videoSettings.enableOccluder)
                        .disabled(!(model.engine?.capabilities.hasOccluder ?? false))

                    Toggle("Face Enhancer", isOn: $model.videoSettings.enableEnhancer)
                        .disabled(!(model.engine?.capabilities.hasEnhancer ?? false))

                    if model.videoSettings.enableEnhancer && (model.engine?.capabilities.hasEnhancer ?? false) {
                        sliderRow("Enhancer Strength", value: $model.videoSettings.enhancerBlend, range: 0.1...1.0)
                    }
                }

                Divider()

                exportCard
            }
            .padding(16)
        }
        .background(.background.secondary)
    }

    private var allFacesPicker: some View {
        VStack(alignment: .leading, spacing: 8) {
            if model.faceLibrary.faces.isEmpty {
                Text("Import a face photo to swap onto every detected face in the video.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                Picker("Replace all faces with", selection: $model.videoAllFacesSourceID) {
                    Text("None").tag(Optional<UUID>.none)
                    ForEach(model.faceLibrary.faces) { face in
                        Text(face.name).tag(Optional(face.id))
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var perPersonMappingSection: some View {
        if model.videoMetadata == nil {
            Text("Load a video to automatically detect and cluster each person.")
                .font(.caption)
                .foregroundStyle(.secondary)
        } else if model.isScanningPeople {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    ProgressView().controlSize(.small)
                    Text("Scanning people in video… \(Int(model.scanProgress * 100))%")
                        .font(.caption)
                }
                ProgressView(value: model.scanProgress)
            }
        } else if model.detectedPeople.isEmpty {
            VStack(alignment: .leading, spacing: 6) {
                Text("No people scanned yet.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Button("Scan Video for Faces") {
                    Task { await model.scanVideoPeople() }
                }
                .controlSize(.small)
                .disabled(!model.engineState.isReady)
            }
        } else {
            VStack(spacing: 8) {
                if model.detectedPeople.count > 1 {
                    HStack {
                        Text("\(model.detectedPeople.count) people detected")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button("Choose Faces…") {
                            model.showMultiFacePicker = true
                        }
                        .controlSize(.mini)
                        .buttonStyle(.bordered)
                    }
                }

                ForEach(model.detectedPeople) { person in
                    HStack(spacing: 10) {
                        Button {
                            model.jumpToPerson(person)
                        } label: {
                            if let cg = person.cgImage {
                                Image(nsImage: NSImage(cgImage: cg, size: NSSize(width: 48, height: 48)))
                                    .resizable()
                                    .scaledToFill()
                                    .frame(width: 44, height: 44)
                                    .clipShape(RoundedRectangle(cornerRadius: 8))
                            } else {
                                RoundedRectangle(cornerRadius: 8)
                                    .fill(.quaternary)
                                    .frame(width: 44, height: 44)
                            }
                        }
                        .buttonStyle(.plain)
                        .help("Jump preview to Person \(person.id) at \(formatDuration(person.firstTimestampSec))")

                        VStack(alignment: .leading, spacing: 3) {
                            Text("Person \(person.id)")
                                .font(.caption.weight(.semibold))
                            Text("\(person.appearances) sampled · first at \(formatDuration(person.firstTimestampSec))")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                            Picker("", selection: Binding(
                                get: { model.personMappings[person.id] },
                                set: { newID in
                                    if let newID {
                                        model.personMappings[person.id] = newID
                                    } else {
                                        model.personMappings.removeValue(forKey: person.id)
                                    }
                                }
                            )) {
                                Text("Keep Original").tag(Optional<UUID>.none)
                                ForEach(model.faceLibrary.faces) { face in
                                    Text("Swap -> \(face.name)").tag(Optional(face.id))
                                }
                            }
                            .labelsHidden()
                            .controlSize(.small)
                        }
                    }
                    .padding(8)
                    .background(.background, in: RoundedRectangle(cornerRadius: 10))
                }
            }
        }
    }

    private var exportCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            if model.isExporting {
                let p = model.exportProgress
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("Exporting Video…")
                            .font(.subheadline.weight(.semibold))
                        Spacer()
                        Text("\(Int((p?.progress ?? 0) * 100))%")
                            .font(.caption.monospacedDigit())
                    }
                    ProgressView(value: p?.progress ?? 0)
                    HStack {
                        Text("\(p?.processedFrames ?? 0) / \(p?.estimatedTotalFrames ?? 0) frames")
                        Spacer()
                        Text(String(format: "%.1f fps · ETA %@", p?.currentFPS ?? 0, formatDuration(p?.etaSeconds ?? 0)))
                    }
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)

                    Button(role: .destructive) {
                        model.cancelVideoExport()
                    } label: {
                        Label("Cancel Export", systemImage: "xmark.circle")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                }
            } else {
                Button {
                    model.startVideoExport()
                } label: {
                    Label("Export Swapped Video", systemImage: "square.and.arrow.up.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(
                    model.videoMetadata == nil
                        || !model.engineState.isReady
                        || model.activeVideoMappings().isEmpty
                )
            }
        }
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

    private func handleFileDrop(_ providers: [NSItemProvider]) -> Bool {
        guard !providers.isEmpty else { return false }
        let imageExts: Set<String> = ["png", "jpg", "jpeg", "webp", "heic", "heif", "tiff", "bmp"]
        for provider in providers {
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                guard let data = item as? Data,
                      let url = URL(dataRepresentation: data, relativeTo: nil) else { return }
                let ext = url.pathExtension.lowercased()
                Task { @MainActor in
                    if imageExts.contains(ext) {
                        await model.importSourceFace(url: url)
                    } else {
                        await model.loadVideo(url: url)
                    }
                }
            }
        }
        return true
    }
}

private struct MultiFaceSelectionSheet: View {
    @Bindable var model: AppModel
    @Environment(\.dismiss) private var dismiss

    private var defaultSourceFace: SavedFace? {
        model.faceLibrary.selectedFace ?? model.faceLibrary.faces.first
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Multiple Faces Detected (\(model.detectedPeople.count))")
                        .font(.title3.weight(.semibold))
                    Text("Choose which person(s) in this video should be swapped, and with which source face.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button {
                    model.importSourceFaceFromPanel()
                } label: {
                    Label("Add Face Photo", systemImage: "person.badge.plus")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }

            if model.faceLibrary.faces.isEmpty {
                HStack(spacing: 10) {
                    Image(systemName: "info.circle.fill")
                        .foregroundStyle(.orange)
                    Text("Import at least one source face photo so you can assign it to a person below.")
                        .font(.caption)
                    Spacer()
                }
                .padding(10)
                .background(.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
            }

            ScrollView {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 220), spacing: 12)], spacing: 12) {
                    ForEach(model.detectedPeople) { person in
                        personSelectionCard(person)
                    }
                }
                .padding(.vertical, 2)
            }
            .frame(minHeight: 220, maxHeight: 380)

            Divider()

            HStack(spacing: 10) {
                if let face = defaultSourceFace {
                    Button("Swap All with \(face.name)") {
                        model.assignSourceFaceToAllPeople(face.id)
                    }
                    .buttonStyle(.bordered)
                }

                Button("Clear All") {
                    model.assignSourceFaceToAllPeople(nil)
                }
                .buttonStyle(.bordered)

                Spacer()

                Text("\(model.personMappings.count) of \(model.detectedPeople.count) selected")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)

                Button("Apply & Preview") {
                    model.scheduleVideoPreview()
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 660)
    }

    private func personSelectionCard(_ person: DetectedPerson) -> some View {
        let assignedID = model.personMappings[person.id]
        let isAssigned = assignedID != nil

        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                Button {
                    model.jumpToPerson(person)
                } label: {
                    if let cg = person.cgImage {
                        Image(nsImage: NSImage(cgImage: cg, size: NSSize(width: 64, height: 64)))
                            .resizable()
                            .scaledToFill()
                            .frame(width: 60, height: 60)
                            .clipShape(RoundedRectangle(cornerRadius: 10))
                    } else {
                        RoundedRectangle(cornerRadius: 10)
                            .fill(.quaternary)
                            .frame(width: 60, height: 60)
                    }
                }
                .buttonStyle(.plain)
                .help("Preview this person at \(formatDuration(person.firstTimestampSec))")

                VStack(alignment: .leading, spacing: 3) {
                    HStack {
                        Text("Person \(person.id)")
                            .font(.headline)
                        Spacer()
                        if isAssigned {
                            Image(systemName: "checkmark.circle.fill")
                                .foregroundStyle(Color.accentColor)
                        }
                    }
                    Text("\(person.appearances) frames · \(formatDuration(person.firstTimestampSec))")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button {
                        if isAssigned {
                            model.personMappings.removeValue(forKey: person.id)
                        } else if let face = defaultSourceFace {
                            model.personMappings[person.id] = face.id
                        }
                    } label: {
                        Text(isAssigned ? "Swapping" : "Select to Swap")
                            .font(.caption2.weight(.semibold))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                    .disabled(!isAssigned && defaultSourceFace == nil)
                }
            }

            Picker("Source Face", selection: Binding(
                get: { model.personMappings[person.id] },
                set: { newID in
                    if let newID {
                        model.personMappings[person.id] = newID
                    } else {
                        model.personMappings.removeValue(forKey: person.id)
                    }
                }
            )) {
                Text("Keep Original").tag(Optional<UUID>.none)
                ForEach(model.faceLibrary.faces) { face in
                    Text("Swap -> \(face.name)").tag(Optional(face.id))
                }
            }
            .labelsHidden()
            .controlSize(.small)
        }
        .padding(12)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .strokeBorder(isAssigned ? Color.accentColor : Color.secondary.opacity(0.18), lineWidth: isAssigned ? 2 : 1)
        )
    }
}
