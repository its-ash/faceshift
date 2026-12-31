import AppKit
import CoreVideo
import FaceShiftCore
import Foundation
import Observation
import UniformTypeIdentifiers

public enum StudioTab: String, CaseIterable, Identifiable {
    case live = "Live Camera"
    case video = "Video Swap"
    case faces = "Face Library"
    case models = "Models"

    public var id: String { rawValue }

    public var symbol: String {
        switch self {
        case .live: "video.fill"
        case .video: "film.stack"
        case .faces: "person.crop.rectangle.stack"
        case .models: "cpu"
        }
    }
}

public enum EngineLoadState: Equatable {
    case needsModels
    case loading
    case ready(EngineCapabilities)
    case failed(String)

    public var isReady: Bool {
        if case .ready = self { return true }
        return false
    }
}

public enum VideoMappingMode: String, CaseIterable, Identifiable {
    case perPerson = "Map People"
    case allFaces = "Swap All"

    public var id: String { rawValue }
}

@MainActor
@Observable
public final class AppModel {
    public let modelManager = ModelManager()
    public let faceLibrary = FaceLibraryStore()
    public let liveBroadcaster = FrameBroadcaster()
    public let videoBroadcaster = FrameBroadcaster()
    public let cameraPipeline: CameraPipeline
    public let syphonPublisher: SyphonPublisher

    public var selectedTab: StudioTab = .live
    public var provider: EngineProvider = .coreML
    public private(set) var engineState: EngineLoadState = .needsModels
    public private(set) var engine: FaceShiftEngine?

    // MARK: - Live Studio State
    public var cameras: [CameraDeviceInfo] = []
    public var selectedCameraID: String?
    public var cameraResolution: CameraResolution = .hd720
    public var cameraPermission: CameraPermissionState = .unknown
    public var isCameraRunning = false
    public var liveSwapEnabled = true
    public var liveMirror = true
    public var syphonEnabled = true
    public private(set) var syphonHasClients = false
    public var livePreset: QualityPreset = .balanced
    public var liveSettings = SwapSettings()
    public var liveMetrics: FrameMetrics = .zero
    public var isRecording = false
    public var recordingElapsed: TimeInterval = 0
    public var lastRecordingURL: URL?

    // MARK: - Video Studio State
    public var videoMetadata: VideoMetadata?
    public var detectedPeople: [DetectedPerson] = []
    public var videoMappingMode: VideoMappingMode = .perPerson
    public var personMappings: [UInt32: UUID] = [:]
    public var videoAllFacesSourceID: UUID?
    public var showMultiFacePicker = false
    public var videoPreset: QualityPreset = .balanced
    public var videoSettings = SwapSettings(enableSmoothing: true)
    public var videoSwapEnabled = true
    public var scrubTime: Double = 0
    public var videoPreviewMetrics: FrameMetrics = .zero
    public var isScanningPeople = false
    public var scanProgress: Double = 0
    public var isExporting = false
    public var exportProgress: VideoExportProgress?
    public var lastExportURL: URL?
    public var exportBitrateMbps: Double = 10.0

    // MARK: - Global Feedback
    public var alertMessage: String?
    public var statusMessage: String?

    private var recordingTimer: Timer?
    private var previewTask: Task<Void, Never>?
    private var scanTask: Task<Void, Never>?
    private var exportTask: Task<Void, Never>?

    private enum PrefKey {
        static let provider = "faceshift.provider"
        static let cameraResolution = "faceshift.cameraResolution"
        static let liveMirror = "faceshift.liveMirror"
        static let syphonEnabled = "faceshift.syphonEnabled"
        static let exportBitrateMbps = "faceshift.exportBitrateMbps"
    }

    public init() {
        let defaults = UserDefaults.standard
        if defaults.object(forKey: PrefKey.provider) != nil,
           let savedProvider = EngineProvider(rawValue: UInt32(defaults.integer(forKey: PrefKey.provider))) {
            self.provider = savedProvider
        }
        if let resRaw = defaults.string(forKey: PrefKey.cameraResolution),
           let savedRes = CameraResolution(rawValue: resRaw) {
            self.cameraResolution = savedRes
        }
        if defaults.object(forKey: PrefKey.liveMirror) != nil {
            self.liveMirror = defaults.bool(forKey: PrefKey.liveMirror)
        }
        if defaults.object(forKey: PrefKey.syphonEnabled) != nil {
            self.syphonEnabled = defaults.bool(forKey: PrefKey.syphonEnabled)
        }
        let savedBitrate = defaults.double(forKey: PrefKey.exportBitrateMbps)
        if savedBitrate >= 4 && savedBitrate <= 24 {
            self.exportBitrateMbps = savedBitrate
        }

        self.cameraPipeline = CameraPipeline(broadcaster: liveBroadcaster)
        self.syphonPublisher = SyphonPublisher(broadcaster: liveBroadcaster, serverName: "FaceShift Live")
        self.cameras = CameraPipeline.availableCameras()
        self.selectedCameraID = cameras.first?.id

        cameraPipeline.onMetrics = { [weak self] metrics in
            Task { @MainActor [weak self] in
                self?.liveMetrics = metrics
            }
        }
        cameraPipeline.onError = { [weak self] msg in
            Task { @MainActor [weak self] in
                self?.statusMessage = msg
            }
        }
        syphonPublisher.onClientStatusChanged = { [weak self] connected in
            Task { @MainActor [weak self] in
                self?.syphonHasClients = connected
            }
        }
    }

    public func persistPreferences() {
        let defaults = UserDefaults.standard
        defaults.set(Int(provider.rawValue), forKey: PrefKey.provider)
        defaults.set(cameraResolution.rawValue, forKey: PrefKey.cameraResolution)
        defaults.set(liveMirror, forKey: PrefKey.liveMirror)
        defaults.set(syphonEnabled, forKey: PrefKey.syphonEnabled)
        defaults.set(exportBitrateMbps, forKey: PrefKey.exportBitrateMbps)
    }

    public func syncSyphonState() {
        if syphonEnabled && isCameraRunning {
            _ = syphonPublisher.start()
        } else {
            syphonPublisher.stop()
            syphonHasClients = false
        }
    }

    // MARK: - Lifecycle & Engine Loading

    public func bootstrap() async {
        refreshCameras()
        if modelManager.isCorePackInstalled {
            await reloadEngine()
        } else {
            engineState = .needsModels
            selectedTab = .models
        }
    }

    public func reloadEngine() async {
        modelManager.refreshInstalledStates()
        guard let paths = modelManager.activeModelPaths() else {
            engine = nil
            cameraPipeline.updateEngine(nil)
            engineState = .needsModels
            return
        }

        engineState = .loading
        let ep = provider
        do {
            let loaded = try await Task.detached(priority: .userInitiated) {
                try FaceShiftEngine(
                    detectorPath: paths.detector,
                    recognizerPath: paths.recognizer,
                    swapperPath: paths.swapper,
                    occluderPath: paths.occluder,
                    enhancerPath: paths.enhancer,
                    provider: ep,
                    cacheDir: paths.cacheDir
                )
            }.value
            self.engine = loaded
            self.engineState = .ready(loaded.capabilities)
            self.cameraPipeline.updateEngine(loaded)
            self.syncLiveConfig()
            self.statusMessage = "Engine ready (\(loaded.capabilities.swapperCropSize)px)"
            if videoMetadata != nil {
                scheduleVideoPreview()
            }
        } catch {
            self.engine = nil
            self.cameraPipeline.updateEngine(nil)
            self.engineState = .failed(error.localizedDescription)
        }
    }

    public func downloadCorePackAndLoad() async {
        await modelManager.downloadCorePack()
        if modelManager.isCorePackInstalled {
            await reloadEngine()
            if engineState.isReady {
                selectedTab = .live
            }
        }
    }

    // MARK: - Face Library Actions

    public func importSourceFaceFromPanel() {
        let panel = NSOpenPanel()
        panel.title = "Select Face Photo"
        panel.allowedContentTypes = [.png, .jpeg, .webP, .heic, .image]
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        guard panel.runModal() == .OK else { return }
        let urls = panel.urls
        Task {
            for url in urls {
                await importSourceFace(url: url)
            }
        }
    }

    public func importSourceFace(url: URL) async {
        guard let engine else {
            alertMessage = "Download the Core Model Pack first so FaceShift can extract the face identity."
            selectedTab = .models
            return
        }
        do {
            let saved = try await faceLibrary.addFace(fromImageURL: url, engine: engine)
            if videoAllFacesSourceID == nil {
                videoAllFacesSourceID = saved.id
            }
            syncLiveConfig()
            if videoMetadata != nil {
                scheduleVideoPreview()
            }
            statusMessage = "Added \"\(saved.name)\" (\(Int(saved.score * 100))% confidence)"
        } catch {
            alertMessage = "Could not extract a face from \(url.lastPathComponent): \(error.localizedDescription)"
        }
    }

    public func captureFaceFromWebcam() async {
        guard let engine else {
            alertMessage = "Load the engine before capturing a face."
            return
        }
        guard let raw = cameraPipeline.latestRawFrame() else {
            alertMessage = "Start the camera first to capture a face snapshot."
            return
        }
        do {
            let stamp = DateFormatter.localizedString(from: Date(), dateStyle: .none, timeStyle: .short)
            let saved = try await faceLibrary.addFace(fromPixelBuffer: raw, name: "Webcam \(stamp)", engine: engine)
            syncLiveConfig()
            statusMessage = "Captured \"\(saved.name)\""
        } catch {
            alertMessage = "No clear face detected in camera frame: \(error.localizedDescription)"
        }
    }

    // MARK: - Live Camera Actions

    public func refreshCameras() {
        cameras = CameraPipeline.availableCameras()
        if selectedCameraID == nil || !cameras.contains(where: { $0.id == selectedCameraID }) {
            selectedCameraID = cameras.first?.id
        }
    }

    public func toggleCamera() async {
        if isCameraRunning {
            await stopCamera()
        } else {
            await startCamera()
        }
    }

    public func startCamera() async {
        let perm = await CameraPipeline.checkPermission()
        cameraPermission = perm
        guard perm == .authorized else {
            alertMessage = "Camera permission is denied. Enable Camera access for FaceShift in System Settings > Privacy & Security > Camera."
            return
        }
        refreshCameras()
        syncLiveConfig()
        cameraPipeline.start(deviceID: selectedCameraID, resolution: cameraResolution)
        isCameraRunning = true
        syncSyphonState()
    }

    public func stopCamera() async {
        if isRecording {
            await stopRecording()
        }
        cameraPipeline.stop()
        liveBroadcaster.clear()
        isCameraRunning = false
        syncSyphonState()
        liveMetrics = .zero
    }

    public func restartCameraIfRunning() {
        guard isCameraRunning else { return }
        cameraPipeline.start(deviceID: selectedCameraID, resolution: cameraResolution)
    }

    public func syncLiveConfig() {
        cameraPipeline.updateSettings(liveSettings)
        cameraPipeline.setSwapEnabled(liveSwapEnabled)
        if let face = faceLibrary.selectedFace {
            cameraPipeline.updateMappings([FaceMappingSpec(sourceEmbedding: face.embedding)])
        } else {
            cameraPipeline.updateMappings([])
        }
    }

    public func toggleRecording() async {
        if isRecording {
            await stopRecording()
        } else {
            startRecording()
        }
    }

    private func startRecording() {
        let moviesDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Movies/FaceShift", isDirectory: true)
        try? FileManager.default.createDirectory(at: moviesDir, withIntermediateDirectories: true)
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        let outURL = moviesDir.appendingPathComponent("FaceShift_Live_\(formatter.string(from: Date())).mp4")

        do {
            try cameraPipeline.startRecording(to: outURL)
            isRecording = true
            recordingElapsed = 0
            recordingTimer?.invalidate()
            recordingTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
                Task { @MainActor [weak self] in
                    self?.recordingElapsed += 0.5
                }
            }
            statusMessage = "Recording to Movies/FaceShift…"
        } catch {
            alertMessage = error.localizedDescription
        }
    }

    private func stopRecording() async {
        recordingTimer?.invalidate()
        recordingTimer = nil
        isRecording = false
        if let url = await cameraPipeline.stopRecording() {
            lastRecordingURL = url
            statusMessage = "Saved recording: \(url.lastPathComponent)"
        }
    }

    // MARK: - Video Studio Actions

    public func openVideoFromPanel() {
        let panel = NSOpenPanel()
        panel.title = "Select Video File"
        panel.allowedContentTypes = [.mpeg4Movie, .quickTimeMovie, .movie, .avi]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        Task { await loadVideo(url: url) }
    }

    public func loadVideo(url: URL) async {
        scanTask?.cancel()
        previewTask?.cancel()
        videoMetadata?.cleanupTempIfNeeded()
        do {
            statusMessage = "Loading \(url.lastPathComponent)…"
            let meta = try await VideoPipeline.inspect(url: url)
            self.videoMetadata = meta
            self.detectedPeople = []
            self.personMappings = [:]
            self.showMultiFacePicker = false
            self.scrubTime = min(1.0, meta.durationSeconds * 0.1)
            self.lastExportURL = nil
            self.exportProgress = nil
            if self.videoAllFacesSourceID == nil {
                self.videoAllFacesSourceID = faceLibrary.selectedFace?.id ?? faceLibrary.faces.first?.id
            }
            self.statusMessage = "Loaded \(url.lastPathComponent) (\(meta.resolutionText), \(Int(meta.nominalFPS.rounded())) fps)"
            scheduleVideoPreview()
            if engine != nil {
                await scanVideoPeople()
            }
        } catch {
            alertMessage = error.localizedDescription
        }
    }

    public func jumpToPerson(_ person: DetectedPerson) {
        scrubTime = person.firstTimestampSec
        scheduleVideoPreview()
    }

    public func assignSourceFaceToAllPeople(_ faceID: UUID?) {
        guard let faceID else {
            personMappings.removeAll()
            scheduleVideoPreview()
            return
        }
        videoMappingMode = .perPerson
        for person in detectedPeople {
            personMappings[person.id] = faceID
        }
        scheduleVideoPreview()
    }

    public func scanVideoPeople() async {
        guard let meta = videoMetadata, let engine else { return }
        scanTask?.cancel()
        isScanningPeople = true
        scanProgress = 0

        let detThreshold = videoSettings.detThreshold
        let task = Task { [weak self] in
            guard let self else { return }
            do {
                let people = try await VideoPipeline.scanPeople(
                    metadata: meta,
                    engine: engine,
                    sampleCount: 24,
                    detThreshold: detThreshold,
                    onProgress: { [weak self] pct in
                        Task { @MainActor [weak self] in
                            self?.scanProgress = pct
                        }
                    }
                )
                guard !Task.isCancelled else { return }
                self.detectedPeople = people
                if people.count == 1,
                   let onlyPerson = people.first,
                   self.personMappings[onlyPerson.id] == nil,
                   let defaultFace = self.faceLibrary.selectedFace ?? self.faceLibrary.faces.first {
                    self.personMappings[onlyPerson.id] = defaultFace.id
                } else if people.count > 1 {
                    self.videoMappingMode = .perPerson
                    self.showMultiFacePicker = true
                }
                self.isScanningPeople = false
                self.statusMessage = people.isEmpty
                    ? "No faces detected in sampled video frames."
                    : (people.count == 1
                        ? "Found 1 person in video."
                        : "Found \(people.count) people in video — choose which face(s) to swap.")
                self.scheduleVideoPreview()
            } catch {
                guard !Task.isCancelled else { return }
                self.isScanningPeople = false
                self.alertMessage = error.localizedDescription
            }
        }
        scanTask = task
        await task.value
    }

    public func activeVideoMappings() -> [FaceMappingSpec] {
        switch videoMappingMode {
        case .allFaces:
            guard let faceID = videoAllFacesSourceID ?? faceLibrary.selectedFace?.id,
                  let face = faceLibrary.faces.first(where: { $0.id == faceID }) else {
                return []
            }
            return [FaceMappingSpec(sourceEmbedding: face.embedding)]
        case .perPerson:
            var out: [FaceMappingSpec] = []
            for person in detectedPeople {
                if let sourceID = personMappings[person.id],
                   let face = faceLibrary.faces.first(where: { $0.id == sourceID }) {
                    out.append(
                        FaceMappingSpec(
                            sourceEmbedding: face.embedding,
                            targetEmbedding: person.embedding,
                            similarityThreshold: 0.38
                        )
                    )
                }
            }
            return out
        }
    }

    public func scheduleVideoPreview() {
        guard let meta = videoMetadata else { return }
        previewTask?.cancel()
        let time = scrubTime
        let eng = engine
        let settings = videoSettings
        let mappings = activeVideoMappings()
        let swapOn = videoSwapEnabled

        previewTask = Task {
            try? await Task.sleep(for: .milliseconds(45))
            guard !Task.isCancelled else { return }
            do {
                let (bufferBox, metrics) = try await VideoPipeline.previewFrame(
                    metadata: meta,
                    at: time,
                    engine: eng,
                    settings: settings,
                    mappings: mappings,
                    swapEnabled: swapOn
                )
                guard !Task.isCancelled else { return }
                videoBroadcaster.publish(bufferBox.buffer)
                videoPreviewMetrics = metrics
            } catch {
                // Ignore transient seek cancellations.
            }
        }
    }

    public func startVideoExport() {
        guard let meta = videoMetadata else { return }
        guard let engine else {
            alertMessage = "Load the Core Model Pack before exporting."
            selectedTab = .models
            return
        }
        let mappings = activeVideoMappings()
        guard !mappings.isEmpty else {
            alertMessage = "Select at least one source face to map onto the video."
            return
        }

        let panel = NSSavePanel()
        panel.title = "Export Swapped Video"
        panel.allowedContentTypes = [.mpeg4Movie, .quickTimeMovie]
        let baseName = meta.originalURL.deletingPathExtension().lastPathComponent
        panel.nameFieldStringValue = "\(baseName)_faceshift.mp4"
        guard panel.runModal() == .OK, let outputURL = panel.url else { return }

        // Pause live camera during offline video export so the engine has 100% of ANE/GPU.
        let wasCameraRunning = isCameraRunning
        let settings = videoSettings
        let bitrate = exportBitrateMbps

        exportTask?.cancel()
        isExporting = true
        exportProgress = nil
        lastExportURL = nil

        exportTask = Task { [weak self] in
            guard let self else { return }
            if wasCameraRunning {
                await stopCamera()
            }
            do {
                try await VideoPipeline.exportVideo(
                    metadata: meta,
                    outputURL: outputURL,
                    engine: engine,
                    settings: settings,
                    mappings: mappings,
                    bitrateMbps: bitrate,
                    onProgress: { [weak self] prog in
                        Task { @MainActor [weak self] in
                            self?.exportProgress = prog
                        }
                    },
                    onPreviewFrame: { [weak self] box in
                        self?.videoBroadcaster.publish(box.buffer)
                    }
                )
                self.isExporting = false
                self.lastExportURL = outputURL
                self.statusMessage = "Export complete: \(outputURL.lastPathComponent)"
            } catch is CancellationError {
                self.isExporting = false
                self.statusMessage = "Export cancelled."
            } catch {
                self.isExporting = false
                self.alertMessage = error.localizedDescription
            }
        }
    }

    public func cancelVideoExport() {
        exportTask?.cancel()
        exportTask = nil
    }
}
