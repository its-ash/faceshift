import AVFoundation
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation

public struct VideoMetadata: Sendable, Equatable {
    public let originalURL: URL
    /// Either `originalURL` or a temporary remuxed `.mp4` when the source container (e.g. MKV/WebM) needs FFmpeg.
    public let readableURL: URL
    public let durationSeconds: Double
    public let width: Int
    public let height: Int
    public let nominalFPS: Double
    public let estimatedFrameCount: Int
    public let hasAudio: Bool

    public var resolutionText: String { "\(width)×\(height)" }
    public var hasTempRemuxFile: Bool { readableURL != originalURL }

    public init(
        originalURL: URL,
        readableURL: URL,
        durationSeconds: Double,
        width: Int,
        height: Int,
        nominalFPS: Double,
        estimatedFrameCount: Int,
        hasAudio: Bool
    ) {
        self.originalURL = originalURL
        self.readableURL = readableURL
        self.durationSeconds = durationSeconds
        self.width = width
        self.height = height
        self.nominalFPS = nominalFPS
        self.estimatedFrameCount = estimatedFrameCount
        self.hasAudio = hasAudio
    }

    public func cleanupTempIfNeeded() {
        if hasTempRemuxFile {
            try? FileManager.default.removeItem(at: readableURL)
        }
    }
}

public struct VideoExportProgress: Sendable {
    public let processedFrames: Int
    public let estimatedTotalFrames: Int
    public let progress: Double
    public let currentFPS: Double
    public let etaSeconds: Double
    public let lastMetrics: FrameMetrics
}

public enum VideoPipelineError: LocalizedError, Sendable {
    case unreadableVideo(String)
    case noVideoTrack
    case exportFailed(String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .unreadableVideo(let msg): "Cannot read video: \(msg)"
        case .noVideoTrack: "Selected file does not contain a video track."
        case .exportFailed(let msg): "Video export failed: \(msg)"
        case .cancelled: "Video export cancelled."
        }
    }
}

public enum VideoPipeline {
    /// Inspect video metadata. Automatically remuxes non-native containers (MKV/WebM/AVI) via FFmpeg if needed.
    public static func inspect(url: URL) async throws -> VideoMetadata {
        let readableURL = try await ensureReadableURL(for: url)
        let asset = AVURLAsset(url: readableURL)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard let videoTrack = tracks.first else {
            throw VideoPipelineError.noVideoTrack
        }
        let duration = try await asset.load(.duration)
        let naturalSize = try await videoTrack.load(.naturalSize)
        let transform = try await videoTrack.load(.preferredTransform)
        let nominalRate = try await videoTrack.load(.nominalFrameRate)
        let audioTracks = (try? await asset.loadTracks(withMediaType: .audio)) ?? []

        let transformed = naturalSize.applying(transform)
        let w = Int(abs(transformed.width).rounded())
        let h = Int(abs(transformed.height).rounded())
        let durSec = max(0.01, CMTimeGetSeconds(duration))
        let fps = nominalRate > 0 ? Double(nominalRate) : 30.0
        let estFrames = max(1, Int((durSec * fps).rounded()))

        return VideoMetadata(
            originalURL: url,
            readableURL: readableURL,
            durationSeconds: durSec,
            width: w,
            height: h,
            nominalFPS: fps,
            estimatedFrameCount: estFrames,
            hasAudio: !audioTracks.isEmpty
        )
    }

    /// Sample frames evenly across the video, detect faces, and cluster them into unique people.
    public static func scanPeople(
        metadata: VideoMetadata,
        engine: FaceShiftEngine,
        sampleCount: Int = 24,
        detThreshold: Float = 0.45,
        onProgress: (@Sendable (Double) -> Void)? = nil
    ) async throws -> [DetectedPerson] {
        try await Task.detached(priority: .userInitiated) {
            let asset = AVURLAsset(url: metadata.readableURL)
            let generator = AVAssetImageGenerator(asset: asset)
            generator.appliesPreferredTrackTransform = true
            generator.requestedTimeToleranceBefore = CMTime(seconds: 0.25, preferredTimescale: 600)
            generator.requestedTimeToleranceAfter = CMTime(seconds: 0.25, preferredTimescale: 600)
            generator.maximumSize = CGSize(width: 1280, height: 1280)

            let count = max(1, min(sampleCount, max(6, Int(metadata.durationSeconds * 3))))
            var allSamples: [ScannedFaceSample] = []

            for i in 0..<count {
                try Task.checkCancellation()
                let frac = count == 1 ? 0.5 : (Double(i) + 0.5) / Double(count)
                let ts = frac * metadata.durationSeconds
                let cmTime = CMTime(seconds: ts, preferredTimescale: 600)
                if let cgImage = try? generator.copyCGImage(at: cmTime, actualTime: nil),
                   let pb = cgImageToBGRAPixelBuffer(cgImage) {
                    if let faces = try? engine.scanFrame(pixelBuffer: pb, timestampSec: ts, detThreshold: detThreshold) {
                        allSamples.append(contentsOf: faces)
                    }
                }
                onProgress?(Double(i + 1) / Double(count))
            }

            return FaceShiftEngine.clusterFaces(allSamples, similarityThreshold: 0.45)
        }.value
    }

    /// Render a single swapped preview frame at `timestampSeconds` (for interactive timeline scrubbing).
    public static func previewFrame(
        metadata: VideoMetadata,
        at timestampSeconds: Double,
        engine: FaceShiftEngine?,
        settings: SwapSettings,
        mappings: [FaceMappingSpec],
        swapEnabled: Bool
    ) async throws -> (PixelBufferBox, FrameMetrics) {
        try await Task.detached(priority: .userInitiated) {
            let asset = AVURLAsset(url: metadata.readableURL)
            let generator = AVAssetImageGenerator(asset: asset)
            generator.appliesPreferredTrackTransform = true
            generator.requestedTimeToleranceBefore = CMTime(seconds: 0.05, preferredTimescale: 600)
            generator.requestedTimeToleranceAfter = CMTime(seconds: 0.05, preferredTimescale: 600)

            let clamped = max(0, min(metadata.durationSeconds - 0.01, timestampSeconds))
            let cg = try generator.copyCGImage(at: CMTime(seconds: clamped, preferredTimescale: 600), actualTime: nil)
            guard let pb = cgImageToBGRAPixelBuffer(cg) else {
                throw VideoPipelineError.unreadableVideo("Could not decode frame.")
            }

            var metrics = FrameMetrics.zero
            if swapEnabled, let engine, !mappings.isEmpty {
                var previewCfg = settings
                previewCfg.enableSmoothing = false
                metrics = try engine.swapPixelBuffer(pb, settings: previewCfg, mappings: mappings, dt: 1.0 / 30.0)
            }
            return (PixelBufferBox(pb), metrics)
        }.value
    }

    /// Hardware-accelerated offline video face swap preserving exact frame PTS timestamps and original audio.
    public static func exportVideo(
        metadata: VideoMetadata,
        outputURL: URL,
        engine: FaceShiftEngine,
        settings: SwapSettings,
        mappings: [FaceMappingSpec],
        bitrateMbps: Double = 10.0,
        onProgress: @escaping @Sendable (VideoExportProgress) -> Void,
        onPreviewFrame: (@Sendable (PixelBufferBox) -> Void)? = nil
    ) async throws {
        try await Task.detached(priority: .userInitiated) {
            if FileManager.default.fileExists(atPath: outputURL.path) {
                try FileManager.default.removeItem(at: outputURL)
            }

            let asset = AVURLAsset(url: metadata.readableURL)
            let videoTracks = try await asset.loadTracks(withMediaType: .video)
            guard let videoTrack = videoTracks.first else {
                throw VideoPipelineError.noVideoTrack
            }
            let audioTracks = (try? await asset.loadTracks(withMediaType: .audio)) ?? []
            let preferredTransform = try await videoTrack.load(.preferredTransform)
            let naturalSize = try await videoTrack.load(.naturalSize)
            let needsOrientationFix = VideoPipeline.transformNeedsUprightRender(preferredTransform)
            let outW: Int
            let outH: Int
            if needsOrientationFix {
                let oriented = naturalSize.applying(preferredTransform)
                outW = max(2, Int(abs(oriented.width).rounded()) & ~1)
                outH = max(2, Int(abs(oriented.height).rounded()) & ~1)
            } else {
                outW = max(2, Int(naturalSize.width.rounded()) & ~1)
                outH = max(2, Int(naturalSize.height.rounded()) & ~1)
            }

            let reader = try AVAssetReader(asset: asset)
            let readerPixelSettings: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:] as CFDictionary,
            ]
            let videoReadOutput: AVAssetReaderOutput
            if needsOrientationFix {
                let compOut = AVAssetReaderVideoCompositionOutput(
                    videoTracks: [videoTrack],
                    videoSettings: readerPixelSettings
                )
                let comp = AVMutableVideoComposition()
                comp.renderSize = CGSize(width: outW, height: outH)
                let nominalFPS = max(1, Int32(metadata.nominalFPS.rounded()))
                comp.frameDuration = CMTime(value: 1, timescale: nominalFPS)
                let instruction = AVMutableVideoCompositionInstruction()
                let duration = try await asset.load(.duration)
                instruction.timeRange = CMTimeRange(start: .zero, duration: duration)
                let layer = AVMutableVideoCompositionLayerInstruction(assetTrack: videoTrack)
                layer.setTransform(
                    VideoPipeline.normalizedUprightTransform(preferredTransform, naturalSize: naturalSize),
                    at: .zero
                )
                instruction.layerInstructions = [layer]
                comp.instructions = [instruction]
                compOut.videoComposition = comp
                compOut.alwaysCopiesSampleData = false
                videoReadOutput = compOut
            } else {
                let trackOut = AVAssetReaderTrackOutput(
                    track: videoTrack,
                    outputSettings: readerPixelSettings
                )
                trackOut.alwaysCopiesSampleData = false
                videoReadOutput = trackOut
            }
            guard reader.canAdd(videoReadOutput) else {
                throw VideoPipelineError.exportFailed("Cannot attach video reader.")
            }
            reader.add(videoReadOutput)

            var audioReadOutput: AVAssetReaderTrackOutput?
            if let audioTrack = audioTracks.first {
                let ao = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: nil)
                ao.alwaysCopiesSampleData = false
                if reader.canAdd(ao) {
                    reader.add(ao)
                    audioReadOutput = ao
                }
            }

            let fileType: AVFileType = outputURL.pathExtension.lowercased() == "mov" ? .mov : .mp4
            let writer = try AVAssetWriter(outputURL: outputURL, fileType: fileType)
            let videoWriteSettings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: outW,
                AVVideoHeightKey: outH,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: Int(bitrateMbps * 1_000_000),
                    AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                ],
            ]
            let videoWriteInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoWriteSettings)
            videoWriteInput.transform = needsOrientationFix ? .identity : preferredTransform
            videoWriteInput.expectsMediaDataInRealTime = false
            let adaptor = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: videoWriteInput,
                sourcePixelBufferAttributes: [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                    kCVPixelBufferWidthKey as String: outW,
                    kCVPixelBufferHeightKey as String: outH,
                ]
            )
            guard writer.canAdd(videoWriteInput) else {
                throw VideoPipelineError.exportFailed("Cannot attach video writer.")
            }
            writer.add(videoWriteInput)

            var audioWriteInput: AVAssetWriterInput?
            if audioReadOutput != nil {
                let ai = AVAssetWriterInput(mediaType: .audio, outputSettings: nil)
                ai.expectsMediaDataInRealTime = false
                if writer.canAdd(ai) {
                    writer.add(ai)
                    audioWriteInput = ai
                }
            }

            guard reader.startReading() else {
                throw VideoPipelineError.exportFailed(reader.error?.localizedDescription ?? "Reader failed to start.")
            }
            guard writer.startWriting() else {
                reader.cancelReading()
                throw VideoPipelineError.exportFailed(writer.error?.localizedDescription ?? "Writer failed to start.")
            }

            engine.resetTracking()
            let dt = Float(1.0 / max(1.0, metadata.nominalFPS))
            let startTime = CFAbsoluteTimeGetCurrent()
            var processed = 0
            var sessionStarted = false
            var firstVideoSec: Double?

            // Pump video frames (swapping in-place with original PTS) and audio pass-through interleaved.
            var videoDone = false
            var audioDone = (audioReadOutput == nil || audioWriteInput == nil)

            while !videoDone || !audioDone {
                if Task.isCancelled {
                    reader.cancelReading()
                    writer.cancelWriting()
                    try? FileManager.default.removeItem(at: outputURL)
                    throw VideoPipelineError.cancelled
                }

                var didWork = false

                if !videoDone && videoWriteInput.isReadyForMoreMediaData {
                    didWork = true
                    guard let sample = videoReadOutput.copyNextSampleBuffer() else {
                        videoWriteInput.markAsFinished()
                        videoDone = true
                        continue
                    }
                    let pts = CMSampleBufferGetPresentationTimeStamp(sample)
                    if !sessionStarted {
                        writer.startSession(atSourceTime: pts.isValid ? pts : .zero)
                        sessionStarted = true
                        firstVideoSec = pts.isValid ? CMTimeGetSeconds(pts) : 0
                    }
                    if let pixelBuffer = CMSampleBufferGetImageBuffer(sample) {
                        let metrics = try engine.swapPixelBuffer(
                            pixelBuffer,
                            settings: settings,
                            mappings: mappings,
                            dt: dt
                        )
                        if !adaptor.append(pixelBuffer, withPresentationTime: pts) {
                            throw VideoPipelineError.exportFailed(
                                writer.error?.localizedDescription ?? "Failed appending frame \(processed)."
                            )
                        }
                        processed += 1

                        if processed % 10 == 1, let onPreviewFrame, let previewCopy = cloneBGRA(pixelBuffer) {
                            onPreviewFrame(PixelBufferBox(previewCopy))
                        }

                        let elapsed = max(0.001, CFAbsoluteTimeGetCurrent() - startTime)
                        let effFPS = Double(processed) / elapsed
                        let ptsSec = max(0.0, CMTimeGetSeconds(pts) - (firstVideoSec ?? 0))
                        let pct = min(0.999, max(0.0, ptsSec / max(0.01, metadata.durationSeconds)))
                        let remaining = pct > 0.005 ? (elapsed / pct) * (1.0 - pct) : 0
                        onProgress(
                            VideoExportProgress(
                                processedFrames: processed,
                                estimatedTotalFrames: metadata.estimatedFrameCount,
                                progress: pct,
                                currentFPS: effFPS,
                                etaSeconds: remaining,
                                lastMetrics: metrics
                            )
                        )
                    }
                }

                if !audioDone, sessionStarted, let aOut = audioReadOutput, let aIn = audioWriteInput {
                    if aIn.isReadyForMoreMediaData {
                        didWork = true
                        if let sample = aOut.copyNextSampleBuffer() {
                            aIn.append(sample)
                        } else {
                            aIn.markAsFinished()
                            audioDone = true
                        }
                    }
                }

                if !didWork {
                    try await Task.sleep(for: .milliseconds(2))
                }
            }

            await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                writer.finishWriting { cont.resume() }
            }
            if writer.status != .completed {
                throw VideoPipelineError.exportFailed(writer.error?.localizedDescription ?? "Writer did not finish.")
            }
            onProgress(
                VideoExportProgress(
                    processedFrames: processed,
                    estimatedTotalFrames: max(processed, metadata.estimatedFrameCount),
                    progress: 1.0,
                    currentFPS: Double(processed) / max(0.001, CFAbsoluteTimeGetCurrent() - startTime),
                    etaSeconds: 0,
                    lastMetrics: .zero
                )
            )
        }.value
    }

    /// Returns true when a track's preferredTransform rotates or flips pixels (e.g. portrait iPhone clips).
    public static func transformNeedsUprightRender(_ t: CGAffineTransform) -> Bool {
        abs(t.b) > 0.001 || abs(t.c) > 0.001 || t.a < 0.999 || t.d < 0.999
    }

    /// Normalize a track transform so the rotated bounding box sits at origin `(0, 0)`.
    public static func normalizedUprightTransform(_ t: CGAffineTransform, naturalSize: CGSize) -> CGAffineTransform {
        let rect = CGRect(origin: .zero, size: naturalSize).applying(t)
        return t.concatenating(CGAffineTransform(translationX: -rect.origin.x, y: -rect.origin.y))
    }

    private static func ensureReadableURL(for url: URL) async throws -> URL {
        let asset = AVURLAsset(url: url)
        if let tracks = try? await asset.loadTracks(withMediaType: .video), !tracks.isEmpty {
            return url
        }

        // Fallback: remux/transcode non-Apple containers (MKV/WebM/AVI) via Homebrew FFmpeg if available.
        let ffmpegPaths = ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"]
        guard let ffmpeg = ffmpegPaths.first(where: { FileManager.default.isExecutableFile(atPath: $0) }) else {
            throw VideoPipelineError.unreadableVideo("Format not supported natively by AVFoundation and ffmpeg was not found.")
        }

        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("faceshift_import_\(UUID().uuidString).mp4")
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: ffmpeg)
        proc.arguments = [
            "-hide_banner", "-loglevel", "error", "-y",
            "-i", url.path,
            "-c:v", "h264_videotoolbox", "-b:v", "12M",
            "-c:a", "aac", "-b:a", "192k",
            tmp.path,
        ]
        try proc.run()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else {
            throw VideoPipelineError.unreadableVideo("ffmpeg failed to convert \(url.lastPathComponent).")
        }
        return tmp
    }
}

public func cgImageToBGRAPixelBuffer(_ image: CGImage) -> CVPixelBuffer? {
    let width = image.width
    let height = image.height
    var pb: CVPixelBuffer?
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
        &pb
    ) == kCVReturnSuccess, let pb else {
        return nil
    }

    CVPixelBufferLockBaseAddress(pb, [])
    defer { CVPixelBufferUnlockBaseAddress(pb, []) }
    guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
    let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
    guard let ctx = CGContext(
        data: base,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: bytesPerRow,
        space: colorSpace,
        bitmapInfo: bitmapInfo
    ) else {
        return nil
    }
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    return pb
}
