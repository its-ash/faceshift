import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import os

public struct CameraDeviceInfo: Identifiable, Hashable, Sendable {
    public let id: String
    public let name: String

    public init(id: String, name: String) {
        self.id = id
        self.name = name
    }
}

public enum CameraResolution: String, CaseIterable, Identifiable, Sendable {
    case hd720 = "720p"
    case hd1080 = "1080p"
    case sd480 = "480p"

    public var id: String { rawValue }

    var sessionPreset: AVCaptureSession.Preset {
        switch self {
        case .hd720: .hd1280x720
        case .hd1080: .hd1920x1080
        case .sd480: .vga640x480
        }
    }
}

public enum CameraPermissionState: Sendable, Equatable {
    case unknown
    case authorized
    case denied
}

/// Real-time webcam capture + 1-slot backpressure swapper + local MP4/MOV recorder.
public final class CameraPipeline: NSObject, @unchecked Sendable {
    public let broadcaster: FrameBroadcaster
    public var onMetrics: (@Sendable (FrameMetrics) -> Void)?
    public var onError: (@Sendable (String) -> Void)?

    private struct RuntimeConfig {
        var engine: FaceShiftEngine?
        var settings: SwapSettings = SwapSettings()
        var mappings: [FaceMappingSpec] = []
        var swapEnabled: Bool = true
        var isRunning: Bool = false
        var hasAudioCapture: Bool = false
    }

    private struct PendingFrame {
        var buffer: CVPixelBuffer?
        var pts: CMTime = .invalid
    }

    private struct RecorderState {
        var writer: AVAssetWriter?
        var videoInput: AVAssetWriterInput?
        var audioInput: AVAssetWriterInput?
        var adaptor: AVAssetWriterInputPixelBufferAdaptor?
        var started: Bool = false
        var outputURL: URL?
        var width: Int = 0
        var height: Int = 0
    }

    private let configLock = OSAllocatedUnfairLock(initialState: RuntimeConfig())
    private let pendingLock = OSAllocatedUnfairLock(uncheckedState: PendingFrame())
    private let rawSnapshotLock = OSAllocatedUnfairLock<CVPixelBuffer?>(uncheckedState: nil)
    private let recorderLock = OSAllocatedUnfairLock(uncheckedState: RecorderState())
    private let frameSignal = DispatchSemaphore(value: 0)

    private let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "dev.faceshift.camera.session", qos: .userInitiated)
    private let captureQueue = DispatchQueue(label: "dev.faceshift.camera.capture", qos: .userInteractive)
    private let workerQueue = DispatchQueue(label: "dev.faceshift.camera.worker", qos: .userInteractive)
    private let workerActiveLock = OSAllocatedUnfairLock(initialState: false)

    public init(broadcaster: FrameBroadcaster = FrameBroadcaster()) {
        self.broadcaster = broadcaster
        super.init()
    }

    public static func availableCameras() -> [CameraDeviceInfo] {
        var types: [AVCaptureDevice.DeviceType] = [.builtInWideAngleCamera]
        if #available(macOS 14.0, *) {
            types.append(.external)
            types.append(.continuityCamera)
        } else {
            types.append(.externalUnknown)
        }
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: types,
            mediaType: .video,
            position: .unspecified
        )
        return discovery.devices.map { CameraDeviceInfo(id: $0.uniqueID, name: $0.localizedName) }
    }

    public static func checkPermission() async -> CameraPermissionState {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            return .authorized
        case .notDetermined:
            let granted = await AVCaptureDevice.requestAccess(for: .video)
            return granted ? .authorized : .denied
        default:
            return .denied
        }
    }

    public func updateEngine(_ engine: FaceShiftEngine?) {
        configLock.withLock { $0.engine = engine }
    }

    public func updateSettings(_ settings: SwapSettings) {
        configLock.withLock { $0.settings = settings }
    }

    public func updateMappings(_ mappings: [FaceMappingSpec]) {
        configLock.withLock { $0.mappings = mappings }
    }

    public func setSwapEnabled(_ enabled: Bool) {
        configLock.withLock { $0.swapEnabled = enabled }
    }

    public func latestRawFrame() -> CVPixelBuffer? {
        rawSnapshotLock.withLockUnchecked { $0 }
    }

    public func start(deviceID: String?, resolution: CameraResolution = .hd720) {
        configLock.withLock { state in
            state.isRunning = true
            state.engine?.resetTracking()
        }
        startWorkerIfNeeded()

        sessionQueue.async { [weak self] in
            guard let self else { return }
            guard self.configureSession(deviceID: deviceID, resolution: resolution) else {
                return
            }
            // Must run strictly AFTER commitConfiguration() finishes.
            if !self.session.isRunning {
                self.session.startRunning()
            }
        }
    }

    private func configureSession(deviceID: String?, resolution: CameraResolution) -> Bool {
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        for input in session.inputs {
            session.removeInput(input)
        }
        for output in session.outputs {
            session.removeOutput(output)
        }

        if session.canSetSessionPreset(resolution.sessionPreset) {
            session.sessionPreset = resolution.sessionPreset
        } else if session.canSetSessionPreset(.hd1280x720) {
            session.sessionPreset = .hd1280x720
        } else if session.canSetSessionPreset(.high) {
            session.sessionPreset = .high
        }

        let device: AVCaptureDevice?
        if let deviceID, let chosen = AVCaptureDevice(uniqueID: deviceID) {
            device = chosen
        } else {
            device = AVCaptureDevice.default(for: .video)
        }

        guard let camera = device else {
            onError?("No camera device found.")
            return false
        }

        do {
            let videoInput = try AVCaptureDeviceInput(device: camera)
            if session.canAddInput(videoInput) {
                session.addInput(videoInput)
            }
        } catch {
            onError?("Could not open camera: \(error.localizedDescription)")
            return false
        }

        let videoOutput = AVCaptureVideoDataOutput()
        videoOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.setSampleBufferDelegate(self, queue: captureQueue)
        if session.canAddOutput(videoOutput) {
            session.addOutput(videoOutput)
        }

        // Optional microphone input for recorded clips (ignored if denied or unavailable).
        var audioAttached = false
        if AVCaptureDevice.authorizationStatus(for: .audio) == .authorized,
           let mic = AVCaptureDevice.default(for: .audio),
           let audioIn = try? AVCaptureDeviceInput(device: mic),
           session.canAddInput(audioIn) {
            session.addInput(audioIn)
            let audioOut = AVCaptureAudioDataOutput()
            audioOut.setSampleBufferDelegate(self, queue: captureQueue)
            if session.canAddOutput(audioOut) {
                session.addOutput(audioOut)
                audioAttached = true
            }
        }
        let hasAudio = audioAttached
        configLock.withLock { $0.hasAudioCapture = hasAudio }

        return true
    }

    public func stop() {
        configLock.withLock { $0.isRunning = false }
        frameSignal.signal()
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if self.session.isRunning {
                self.session.stopRunning()
            }
        }
    }

    public func startRecording(to url: URL) throws {
        if FileManager.default.fileExists(atPath: url.path) {
            try FileManager.default.removeItem(at: url)
        }
        guard let sample = broadcaster.latestPixelBuffer() ?? latestRawFrame() else {
            throw NSError(domain: "FaceShift", code: 10, userInfo: [
                NSLocalizedDescriptionKey: "Start the camera before recording."
            ])
        }
        let width = CVPixelBufferGetWidth(sample)
        let height = CVPixelBufferGetHeight(sample)

        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        let videoSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: 8_000_000,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            ],
        ]
        let vInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        vInput.expectsMediaDataInRealTime = true
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: vInput,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height,
            ]
        )
        guard writer.canAdd(vInput) else {
            throw NSError(domain: "FaceShift", code: 11, userInfo: [NSLocalizedDescriptionKey: "Cannot configure video writer."])
        }
        writer.add(vInput)

        var aInput: AVAssetWriterInput?
        let hasAudio = configLock.withLock { $0.hasAudioCapture }
        if hasAudio {
            let audioSettings: [String: Any] = [
                AVFormatIDKey: kAudioFormatMPEG4AAC,
                AVSampleRateKey: 44_100,
                AVNumberOfChannelsKey: 1,
                AVEncoderBitRateKey: 128_000,
            ]
            let ai = AVAssetWriterInput(mediaType: .audio, outputSettings: audioSettings)
            ai.expectsMediaDataInRealTime = true
            if writer.canAdd(ai) {
                writer.add(ai)
                aInput = ai
            }
        }

        guard writer.startWriting() else {
            throw writer.error ?? NSError(domain: "FaceShift", code: 12, userInfo: [NSLocalizedDescriptionKey: "Failed to start recording."])
        }

        recorderLock.withLockUnchecked { rec in
            rec.writer = writer
            rec.videoInput = vInput
            rec.audioInput = aInput
            rec.adaptor = adaptor
            rec.started = false
            rec.outputURL = url
            rec.width = width
            rec.height = height
        }
    }

    public func stopRecording() async -> URL? {
        let state = recorderLock.withLockUnchecked { rec -> RecorderState in
            let old = rec
            rec = RecorderState()
            return old
        }
        guard let writer = state.writer else { return nil }
        state.videoInput?.markAsFinished()
        state.audioInput?.markAsFinished()
        if state.started {
            await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                writer.finishWriting { cont.resume() }
            }
            return state.outputURL
        } else {
            writer.cancelWriting()
            if let url = state.outputURL {
                try? FileManager.default.removeItem(at: url)
            }
            return nil
        }
    }

    private func startWorkerIfNeeded() {
        let shouldStart = workerActiveLock.withLock { active -> Bool in
            if active { return false }
            active = true
            return true
        }
        guard shouldStart else { return }

        workerQueue.async { [weak self] in
            guard let self else { return }
            var lastTimestamp = CFAbsoluteTimeGetCurrent()
            var lastPtsSeconds: Double?
            var lastMetricsEmit = CFAbsoluteTimeGetCurrent()

            while true {
                self.frameSignal.wait()
                let shouldExit = self.workerActiveLock.withLock { active -> Bool in
                    let running = self.configLock.withLock { $0.isRunning }
                    if !running {
                        active = false
                        return true
                    }
                    return false
                }
                if shouldExit {
                    return
                }
                let cfg = self.configLock.withLock { $0 }

                let next = self.pendingLock.withLockUnchecked { state -> PendingFrame in
                    let f = state
                    state = PendingFrame()
                    return f
                }
                guard let pixelBuffer = next.buffer else { continue }

                let now = CFAbsoluteTimeGetCurrent()
                let rawDt: Double
                if next.pts.isValid {
                    let ptsSec = CMTimeGetSeconds(next.pts)
                    if let prev = lastPtsSeconds, ptsSec > prev {
                        rawDt = ptsSec - prev
                    } else {
                        rawDt = now - lastTimestamp
                    }
                    lastPtsSeconds = ptsSec
                } else {
                    rawDt = now - lastTimestamp
                }
                let dt = Float(max(0.005, min(0.15, rawDt)))
                lastTimestamp = now

                var metrics = FrameMetrics.zero
                if cfg.swapEnabled, let engine = cfg.engine, !cfg.mappings.isEmpty {
                    do {
                        metrics = try engine.swapPixelBuffer(
                            pixelBuffer,
                            settings: cfg.settings,
                            mappings: cfg.mappings,
                            dt: dt
                        )
                    } catch {
                        self.onError?(error.localizedDescription)
                    }
                }

                self.broadcaster.publish(pixelBuffer)
                self.appendRecordedVideo(pixelBuffer: pixelBuffer, pts: next.pts)

                if now - lastMetricsEmit >= 0.1 {
                    lastMetricsEmit = now
                    self.onMetrics?(metrics)
                }
            }
        }
    }

    private func appendRecordedVideo(pixelBuffer: CVPixelBuffer, pts: CMTime) {
        guard pts.isValid else { return }
        recorderLock.withLockUnchecked { rec in
            guard let writer = rec.writer,
                  let vInput = rec.videoInput,
                  let adaptor = rec.adaptor,
                  writer.status == .writing else { return }
            if !rec.started {
                writer.startSession(atSourceTime: pts)
                rec.started = true
            }
            if vInput.isReadyForMoreMediaData {
                adaptor.append(pixelBuffer, withPresentationTime: pts)
            }
        }
    }
}

extension CameraPipeline: AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureAudioDataOutputSampleBufferDelegate {
    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        if output is AVCaptureAudioDataOutput {
            recorderLock.withLockUnchecked { rec in
                guard rec.started,
                      let writer = rec.writer,
                      let aInput = rec.audioInput,
                      writer.status == .writing,
                      aInput.isReadyForMoreMediaData else { return }
                aInput.append(sampleBuffer)
            }
            return
        }

        guard let srcBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)

        // Keep an untouched copy for raw face snapshot capture and copy into a private pixel buffer
        // so swapping never mutates AVFoundation's capture pool buffer in flight.
        guard let workBuffer = cloneBGRA(srcBuffer) else { return }
        rawSnapshotLock.withLockUnchecked { $0 = srcBuffer }

        let hadPending = pendingLock.withLockUnchecked { state -> Bool in
            let alreadyHad = state.buffer != nil
            state.buffer = workBuffer
            state.pts = pts
            return alreadyHad
        }
        if !hadPending {
            frameSignal.signal()
        }
    }
}

/// Fast row-wise copy of a 32BGRA `CVPixelBuffer` backed by an IOSurface for zero-copy Metal rendering.
public func cloneBGRA(_ src: CVPixelBuffer) -> CVPixelBuffer? {
    let width = CVPixelBufferGetWidth(src)
    let height = CVPixelBufferGetHeight(src)
    var dst: CVPixelBuffer?
    let attrs: [CFString: Any] = [
        kCVPixelBufferCGImageCompatibilityKey: true,
        kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        kCVPixelBufferMetalCompatibilityKey: true,
        kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
    ]
    guard CVPixelBufferCreate(
        kCFAllocatorDefault,
        width,
        height,
        kCVPixelFormatType_32BGRA,
        attrs as CFDictionary,
        &dst
    ) == kCVReturnSuccess, let dst else {
        return nil
    }

    CVPixelBufferLockBaseAddress(src, .readOnly)
    CVPixelBufferLockBaseAddress(dst, [])
    defer {
        CVPixelBufferUnlockBaseAddress(dst, [])
        CVPixelBufferUnlockBaseAddress(src, .readOnly)
    }

    guard let srcBase = CVPixelBufferGetBaseAddress(src),
          let dstBase = CVPixelBufferGetBaseAddress(dst) else {
        return nil
    }
    let srcRow = CVPixelBufferGetBytesPerRow(src)
    let dstRow = CVPixelBufferGetBytesPerRow(dst)
    let copyBytes = min(srcRow, dstRow)
    if srcRow == dstRow {
        memcpy(dstBase, srcBase, srcRow * height)
    } else {
        for y in 0..<height {
            memcpy(dstBase.advanced(by: y * dstRow), srcBase.advanced(by: y * srcRow), copyBytes)
        }
    }
    return dst
}
