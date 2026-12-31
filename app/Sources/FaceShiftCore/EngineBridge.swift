import CFaceShift
import CoreGraphics
import CoreVideo
import Foundation
import os

public enum EngineProvider: UInt32, Sendable, CaseIterable, Identifiable, Codable {
    case coreML = 0
    case cpu = 1

    public var id: UInt32 { rawValue }
    public var label: String {
        switch self {
        case .coreML: "Apple Neural Engine + GPU (CoreML)"
        case .cpu: "CPU Only"
        }
    }
}

public enum QualityPreset: String, Sendable, CaseIterable, Identifiable {
    case fast = "Fast Live"
    case balanced = "Balanced"
    case cinema = "Cinema"

    public var id: String { rawValue }
}

public struct SwapSettings: Sendable, Equatable, Codable {
    public var detThreshold: Float
    public var blendStrength: Float
    public var colorCorrection: Float
    public var maskFeather: Float
    public var enableEnhancer: Bool
    public var enhancerBlend: Float
    public var enableOccluder: Bool
    public var enableSmoothing: Bool
    public var splitRatio: Float
    public var maxFaces: UInt32

    public init(
        detThreshold: Float = 0.45,
        blendStrength: Float = 1.0,
        colorCorrection: Float = 0.75,
        maskFeather: Float = 0.18,
        enableEnhancer: Bool = false,
        enhancerBlend: Float = 0.75,
        enableOccluder: Bool = true,
        enableSmoothing: Bool = true,
        splitRatio: Float = 0.0,
        maxFaces: UInt32 = 4
    ) {
        self.detThreshold = detThreshold
        self.blendStrength = blendStrength
        self.colorCorrection = colorCorrection
        self.maskFeather = maskFeather
        self.enableEnhancer = enableEnhancer
        self.enhancerBlend = enhancerBlend
        self.enableOccluder = enableOccluder
        self.enableSmoothing = enableSmoothing
        self.splitRatio = splitRatio
        self.maxFaces = maxFaces
    }

    public mutating func apply(preset: QualityPreset) {
        switch preset {
        case .fast:
            enableEnhancer = false
            enableOccluder = false
            colorCorrection = 0.65
            enableSmoothing = true
        case .balanced:
            enableEnhancer = false
            enableOccluder = true
            colorCorrection = 0.75
            enableSmoothing = true
        case .cinema:
            enableEnhancer = true
            enhancerBlend = 0.75
            enableOccluder = true
            colorCorrection = 0.80
            enableSmoothing = true
        }
    }

    func toFfi() -> FfiSwapConfig {
        FfiSwapConfig(
            det_threshold: detThreshold,
            blend_strength: blendStrength,
            color_correction: colorCorrection,
            mask_feather: maskFeather,
            enable_enhancer: enableEnhancer,
            enhancer_blend: enhancerBlend,
            enable_occluder: enableOccluder,
            enable_smoothing: enableSmoothing,
            split_ratio: splitRatio,
            max_faces: maxFaces
        )
    }
}

public struct FaceMappingSpec: Sendable, Equatable {
    public var sourceEmbedding: [Float]
    public var targetEmbedding: [Float]?
    public var similarityThreshold: Float

    public init(
        sourceEmbedding: [Float],
        targetEmbedding: [Float]? = nil,
        similarityThreshold: Float = 0.40
    ) {
        self.sourceEmbedding = sourceEmbedding
        self.targetEmbedding = targetEmbedding
        self.similarityThreshold = similarityThreshold
    }
}

public struct EngineCapabilities: Sendable, Equatable {
    public let hasOccluder: Bool
    public let hasEnhancer: Bool
    public let swapperCropSize: Int

    public init(hasOccluder: Bool = false, hasEnhancer: Bool = false, swapperCropSize: Int = 128) {
        self.hasOccluder = hasOccluder
        self.hasEnhancer = hasEnhancer
        self.swapperCropSize = swapperCropSize
    }
}

public struct FrameMetrics: Sendable, Equatable {
    public let facesDetected: UInt32
    public let facesSwapped: UInt32
    public let detectMs: Float
    public let swapMs: Float
    public let enhanceMs: Float
    public let blendMs: Float
    public let totalMs: Float

    public var fps: Double {
        totalMs > 0.01 ? 1000.0 / Double(totalMs) : 0
    }

    public static let zero = FrameMetrics(
        facesDetected: 0,
        facesSwapped: 0,
        detectMs: 0,
        swapMs: 0,
        enhanceMs: 0,
        blendMs: 0,
        totalMs: 0
    )
}

public struct ExtractedFace: Sendable {
    public let embedding: [Float]
    public let score: Float
    public let thumbnailRGB: Data
    public let thumbnailSize: Int

    public var cgImage: CGImage? {
        rgbDataToCGImage(thumbnailRGB, width: thumbnailSize, height: thumbnailSize)
    }
}

public struct ScannedFaceSample: Sendable {
    public let embedding: [Float]
    public let score: Float
    public let x1: Float
    public let y1: Float
    public let x2: Float
    public let y2: Float
    public let timestampSec: Double
    public let thumbnailRGB: Data
    public let thumbnailSize: Int

    public init(
        embedding: [Float],
        score: Float,
        x1: Float,
        y1: Float,
        x2: Float,
        y2: Float,
        timestampSec: Double,
        thumbnailRGB: Data,
        thumbnailSize: Int
    ) {
        self.embedding = embedding
        self.score = score
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.timestampSec = timestampSec
        self.thumbnailRGB = thumbnailRGB
        self.thumbnailSize = thumbnailSize
    }
}

public struct DetectedPerson: Sendable, Identifiable {
    public let id: UInt32
    public let appearances: UInt32
    public let bestScore: Float
    public let firstTimestampSec: Double
    public let embedding: [Float]
    public let thumbnailRGB: Data
    public let thumbnailSize: Int

    public var cgImage: CGImage? {
        rgbDataToCGImage(thumbnailRGB, width: thumbnailSize, height: thumbnailSize)
    }
}

public enum FaceShiftEngineError: LocalizedError, Sendable {
    case loadFailed(String)
    case inferenceFailed(String)
    case invalidBuffer(String)
    case notLoaded

    public var errorDescription: String? {
        switch self {
        case .loadFailed(let msg): "Engine failed to load: \(msg)"
        case .inferenceFailed(let msg): msg
        case .invalidBuffer(let msg): "Invalid frame buffer: \(msg)"
        case .notLoaded: "FaceShift engine is not loaded."
        }
    }
}

/// Explicit `Sendable` box for CoreVideo pixel buffers passed between pipeline stages.
public struct PixelBufferBox: @unchecked Sendable {
    public let buffer: CVPixelBuffer

    public init(_ buffer: CVPixelBuffer) {
        self.buffer = buffer
    }
}

/// Thread-safe Swift wrapper around the in-process Rust `FaceSwapEngine` C ABI.
public final class FaceShiftEngine: @unchecked Sendable {
    private let lock = OSAllocatedUnfairLock<OpaquePointer?>(uncheckedState: nil)
    public let capabilities: EngineCapabilities

    public static var rustVersion: String {
        guard let ptr = faceshift_engine_version() else { return "unknown" }
        return String(cString: ptr)
    }

    public init(
        detectorPath: URL,
        recognizerPath: URL,
        swapperPath: URL,
        occluderPath: URL? = nil,
        enhancerPath: URL? = nil,
        provider: EngineProvider = .coreML,
        cacheDir: URL? = nil
    ) throws {
        let handle: OpaquePointer? = detectorPath.path.withCString { det in
            recognizerPath.path.withCString { rec in
                swapperPath.path.withCString { swp in
                    Self.withOptionalCString(occluderPath?.path) { occ in
                        Self.withOptionalCString(enhancerPath?.path) { enh in
                            Self.withOptionalCString(cacheDir?.path) { cache in
                                faceshift_create_engine(det, rec, swp, occ, enh, provider.rawValue, cache)
                            }
                        }
                    }
                }
            }
        }

        guard let handle else {
            throw FaceShiftEngineError.loadFailed(Self.lastErrorString())
        }

        var caps = FfiEngineCapabilities()
        _ = faceshift_engine_capabilities(handle, &caps)
        self.capabilities = EngineCapabilities(
            hasOccluder: caps.has_occluder,
            hasEnhancer: caps.has_enhancer,
            swapperCropSize: Int(caps.swapper_crop_size)
        )
        self.lock.withLockUnchecked { $0 = handle }
    }

    deinit {
        let handle = lock.withLockUnchecked { state -> OpaquePointer? in
            let h = state
            state = nil
            return h
        }
        if let handle {
            faceshift_destroy_engine(handle)
        }
    }

    public func resetTracking() {
        lock.withLockUnchecked { handle in
            if let handle {
                faceshift_reset_tracking(handle)
            }
        }
    }

    public func extractSourceFace(fromFile url: URL) throws -> ExtractedFace {
        try lock.withLockUnchecked { handle in
            guard let handle else { throw FaceShiftEngineError.notLoaded }
            var embedding = [Float](repeating: 0, count: 512)
            var thumb = [UInt8](repeating: 0, count: 128 * 128 * 3)
            var score: Float = 0

            let ok = url.path.withCString { pathPtr in
                embedding.withUnsafeMutableBufferPointer { embPtr in
                    thumb.withUnsafeMutableBufferPointer { thumbPtr in
                        faceshift_extract_source_face_from_file(
                            handle,
                            pathPtr,
                            embPtr.baseAddress,
                            thumbPtr.baseAddress,
                            &score
                        )
                    }
                }
            }
            guard ok else {
                throw FaceShiftEngineError.inferenceFailed(Self.lastErrorString())
            }
            return ExtractedFace(
                embedding: embedding,
                score: score,
                thumbnailRGB: Data(thumb),
                thumbnailSize: 128
            )
        }
    }

    public func extractSourceFace(fromPixelBuffer pixelBuffer: CVPixelBuffer) throws -> ExtractedFace {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw FaceShiftEngineError.invalidBuffer("null base address")
        }
        let width = UInt32(CVPixelBufferGetWidth(pixelBuffer))
        let height = UInt32(CVPixelBufferGetHeight(pixelBuffer))
        let stride = UInt32(CVPixelBufferGetBytesPerRow(pixelBuffer))
        let fmt: UInt32 = CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32RGBA ? 1 : 0

        return try lock.withLockUnchecked { handle in
            guard let handle else { throw FaceShiftEngineError.notLoaded }
            var embedding = [Float](repeating: 0, count: 512)
            var thumb = [UInt8](repeating: 0, count: 128 * 128 * 3)
            var score: Float = 0

            let ok = embedding.withUnsafeMutableBufferPointer { embPtr in
                thumb.withUnsafeMutableBufferPointer { thumbPtr in
                    faceshift_extract_source_face_from_frame(
                        handle,
                        base.assumingMemoryBound(to: UInt8.self),
                        width,
                        height,
                        stride,
                        fmt,
                        embPtr.baseAddress,
                        thumbPtr.baseAddress,
                        &score
                    )
                }
            }
            guard ok else {
                throw FaceShiftEngineError.inferenceFailed(Self.lastErrorString())
            }
            return ExtractedFace(
                embedding: embedding,
                score: score,
                thumbnailRGB: Data(thumb),
                thumbnailSize: 128
            )
        }
    }

    /// Zero-copy in-place face swap directly on a CoreVideo `CVPixelBuffer`.
    public func swapPixelBuffer(
        _ pixelBuffer: CVPixelBuffer,
        settings: SwapSettings,
        mappings: [FaceMappingSpec],
        dt: Float = 1.0 / 30.0
    ) throws -> FrameMetrics {
        guard !mappings.isEmpty else { return .zero }

        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw FaceShiftEngineError.invalidBuffer("null base address")
        }
        let width = UInt32(CVPixelBufferGetWidth(pixelBuffer))
        let height = UInt32(CVPixelBufferGetHeight(pixelBuffer))
        let stride = UInt32(CVPixelBufferGetBytesPerRow(pixelBuffer))
        let fmt: UInt32 = CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32RGBA ? 1 : 0

        // Flatten embedding buffers so pointers remain pinned across the FFI call.
        let count = mappings.count
        var srcFlat = [Float](repeating: 0, count: count * 512)
        var tgtFlat = [Float](repeating: 0, count: count * 512)
        var hasTarget = [Bool](repeating: false, count: count)
        for (i, m) in mappings.enumerated() {
            let srcN = min(m.sourceEmbedding.count, 512)
            for j in 0..<srcN { srcFlat[i * 512 + j] = m.sourceEmbedding[j] }
            if let t = m.targetEmbedding {
                hasTarget[i] = true
                let tgtN = min(t.count, 512)
                for j in 0..<tgtN { tgtFlat[i * 512 + j] = t[j] }
            }
        }

        return try lock.withLockUnchecked { handle in
            guard let handle else { throw FaceShiftEngineError.notLoaded }
            var telemetry = FfiFrameTelemetry()
            let ok = srcFlat.withUnsafeBufferPointer { srcBuf in
                tgtFlat.withUnsafeBufferPointer { tgtBuf in
                    var ffiMappings = [FfiFaceMapping]()
                    ffiMappings.reserveCapacity(count)
                    for i in 0..<count {
                        let sPtr = srcBuf.baseAddress!.advanced(by: i * 512)
                        let tPtr = hasTarget[i] ? tgtBuf.baseAddress!.advanced(by: i * 512) : nil
                        ffiMappings.append(
                            FfiFaceMapping(
                                source_embedding: sPtr,
                                target_embedding: tPtr,
                                similarity_threshold: mappings[i].similarityThreshold
                            )
                        )
                    }
                    return ffiMappings.withUnsafeBufferPointer { mapBuf in
                        faceshift_swap_frame(
                            handle,
                            base.assumingMemoryBound(to: UInt8.self),
                            width,
                            height,
                            stride,
                            fmt,
                            settings.toFfi(),
                            mapBuf.baseAddress,
                            mapBuf.count,
                            dt,
                            &telemetry
                        )
                    }
                }
            }
            guard ok else {
                throw FaceShiftEngineError.inferenceFailed(Self.lastErrorString())
            }
            return FrameMetrics(
                facesDetected: telemetry.faces_detected,
                facesSwapped: telemetry.faces_swapped,
                detectMs: telemetry.detect_ms,
                swapMs: telemetry.swap_ms,
                enhanceMs: telemetry.enhance_ms,
                blendMs: telemetry.blend_ms,
                totalMs: telemetry.total_ms
            )
        }
    }

    public func scanFrame(
        pixelBuffer: CVPixelBuffer,
        timestampSec: Double,
        detThreshold: Float = 0.45
    ) throws -> [ScannedFaceSample] {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw FaceShiftEngineError.invalidBuffer("null base address")
        }
        let width = UInt32(CVPixelBufferGetWidth(pixelBuffer))
        let height = UInt32(CVPixelBufferGetHeight(pixelBuffer))
        let stride = UInt32(CVPixelBufferGetBytesPerRow(pixelBuffer))
        let fmt: UInt32 = CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32RGBA ? 1 : 0

        return try lock.withLockUnchecked { handle in
            guard let handle else { throw FaceShiftEngineError.notLoaded }
            let list = faceshift_scan_frame(
                handle,
                base.assumingMemoryBound(to: UInt8.self),
                width,
                height,
                stride,
                fmt,
                timestampSec,
                detThreshold
            )
            defer { faceshift_free_scanned_faces(list) }
            guard let ptr = list.items, list.len > 0 else { return [] }

            var results: [ScannedFaceSample] = []
            results.reserveCapacity(list.len)
            for i in 0..<list.len {
                var item = ptr[i]
                let emb: [Float] = withUnsafeBytes(of: &item.embedding) { raw in
                    Array(raw.bindMemory(to: Float.self))
                }
                let thumb = (item.thumbnail_rgb != nil && item.thumbnail_len > 0)
                    ? Data(bytes: item.thumbnail_rgb, count: item.thumbnail_len)
                    : Data()
                results.append(
                    ScannedFaceSample(
                        embedding: emb,
                        score: item.score,
                        x1: item.x1,
                        y1: item.y1,
                        x2: item.x2,
                        y2: item.y2,
                        timestampSec: item.timestamp_sec,
                        thumbnailRGB: thumb,
                        thumbnailSize: Int(item.thumbnail_size)
                    )
                )
            }
            return results
        }
    }

    public static func clusterFaces(
        _ samples: [ScannedFaceSample],
        similarityThreshold: Float = 0.45
    ) -> [DetectedPerson] {
        guard !samples.isEmpty else { return [] }

        // Pack all thumbnail bytes into one contiguous buffer so pointers stay valid for the FFI call.
        var flatThumbs: [UInt8] = []
        var offsets: [Int] = []
        offsets.reserveCapacity(samples.count)
        var ffiSamples: [FfiScannedFace] = []
        ffiSamples.reserveCapacity(samples.count)

        for s in samples {
            var ffi = FfiScannedFace()
            withUnsafeMutableBytes(of: &ffi.embedding) { raw in
                let dst = raw.bindMemory(to: Float.self)
                for j in 0..<min(s.embedding.count, 512) {
                    dst[j] = s.embedding[j]
                }
            }
            ffi.score = s.score
            ffi.x1 = s.x1
            ffi.y1 = s.y1
            ffi.x2 = s.x2
            ffi.y2 = s.y2
            ffi.timestamp_sec = s.timestampSec
            offsets.append(flatThumbs.count)
            flatThumbs.append(contentsOf: s.thumbnailRGB)
            ffi.thumbnail_len = s.thumbnailRGB.count
            ffi.thumbnail_size = UInt32(s.thumbnailSize)
            ffiSamples.append(ffi)
        }

        let list: FfiPersonClusterList = flatThumbs.withUnsafeMutableBufferPointer { thumbBuf in
            for i in 0..<ffiSamples.count {
                if ffiSamples[i].thumbnail_len > 0, let base = thumbBuf.baseAddress {
                    ffiSamples[i].thumbnail_rgb = base.advanced(by: offsets[i])
                }
            }
            return ffiSamples.withUnsafeBufferPointer { buf in
                faceshift_cluster_faces(buf.baseAddress, buf.count, similarityThreshold)
            }
        }
        defer { faceshift_free_person_clusters(list) }

        guard let ptr = list.items, list.len > 0 else { return [] }
        var people: [DetectedPerson] = []
        people.reserveCapacity(list.len)
        for i in 0..<list.len {
            var c = ptr[i]
            let emb: [Float] = withUnsafeBytes(of: &c.embedding) { raw in
                Array(raw.bindMemory(to: Float.self))
            }
            let thumb = (c.thumbnail_rgb != nil && c.thumbnail_len > 0)
                ? Data(bytes: c.thumbnail_rgb, count: c.thumbnail_len)
                : Data()
            people.append(
                DetectedPerson(
                    id: c.cluster_id,
                    appearances: c.appearances,
                    bestScore: c.best_score,
                    firstTimestampSec: c.first_timestamp_sec,
                    embedding: emb,
                    thumbnailRGB: thumb,
                    thumbnailSize: Int(c.thumbnail_size)
                )
            )
        }
        return people
    }

    private static func withOptionalCString<R>(_ value: String?, _ body: (UnsafePointer<CChar>?) -> R) -> R {
        if let value {
            return value.withCString { body($0) }
        }
        return body(nil)
    }

    private static func lastErrorString() -> String {
        guard let ptr = faceshift_last_error() else { return "Unknown Rust engine error" }
        let msg = String(cString: ptr)
        return msg.isEmpty ? "Unknown Rust engine error" : msg
    }
}

/// Convert packed RGB8 bytes into a `CGImage`.
public func rgbDataToCGImage(_ data: Data, width: Int, height: Int) -> CGImage? {
    guard width > 0, height > 0, data.count >= width * height * 3 else { return nil }
    // Expand RGB8 -> RGBA8 for fast CoreGraphics display.
    let pixelCount = width * height
    var rgba = Data(count: pixelCount * 4)
    rgba.withUnsafeMutableBytes { dstRaw in
        data.withUnsafeBytes { srcRaw in
            let dst = dstRaw.bindMemory(to: UInt8.self)
            let src = srcRaw.bindMemory(to: UInt8.self)
            for i in 0..<pixelCount {
                let s = i * 3
                let d = i * 4
                dst[d] = src[s]
                dst[d + 1] = src[s + 1]
                dst[d + 2] = src[s + 2]
                dst[d + 3] = 255
            }
        }
    }
    guard let provider = CGDataProvider(data: rgba as CFData) else { return nil }
    return CGImage(
        width: width,
        height: height,
        bitsPerComponent: 8,
        bitsPerPixel: 32,
        bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
        provider: provider,
        decode: nil,
        shouldInterpolate: true,
        intent: .defaultIntent
    )
}
