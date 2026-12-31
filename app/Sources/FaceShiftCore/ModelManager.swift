import CryptoKit
import Foundation
import Observation

public enum ModelRole: String, Sendable, Codable, CaseIterable {
    case detector = "Detector"
    case recognizer = "Recognizer"
    case swapper = "Swapper"
    case occluder = "Occlusion Mask"
    case enhancer = "Face Enhancer"
}

public struct ModelDescriptor: Identifiable, Sendable, Hashable {
    public let id: String
    public let displayName: String
    public let filename: String
    public let role: ModelRole
    public let required: Bool
    public let sizeBytes: Int64
    public let sha256: String
    public let downloadURL: URL
    public let summary: String

    public static let catalog: [ModelDescriptor] = [
        ModelDescriptor(
            id: "scrfd_2.5g",
            displayName: "SCRFD 2.5G Detector",
            filename: "scrfd_2.5g.onnx",
            role: .detector,
            required: true,
            sizeBytes: 3_301_547,
            sha256: "2c07342347cef21a619c49dd5664fb8c09570ae9eda5bff3e385c11eafc45ada",
            downloadURL: URL(string: "https://huggingface.co/facefusion/models-3.0.0/resolve/main/scrfd_2.5g.onnx")!,
            summary: "Ultra-fast 5-point face detector for live webcam and video."
        ),
        ModelDescriptor(
            id: "arcface_w600k_r50",
            displayName: "ArcFace ResNet-50",
            filename: "arcface_w600k_r50.onnx",
            role: .recognizer,
            required: true,
            sizeBytes: 174_385_860,
            sha256: "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1",
            downloadURL: URL(string: "https://huggingface.co/facefusion/models-3.0.0/resolve/main/arcface_w600k_r50.onnx")!,
            summary: "512-D facial identity embeddings and video person clustering."
        ),
        ModelDescriptor(
            id: "inswapper_128_fp16",
            displayName: "InSwapper 128 (FP16 Fast)",
            filename: "inswapper_128_fp16.onnx",
            role: .swapper,
            required: true,
            sizeBytes: 277_678_058,
            sha256: "c4eccca86ad177586c85c28bf1a64a9d9ed237e283a15818d831f7facfd3f420",
            downloadURL: URL(string: "https://huggingface.co/facefusion/models-3.0.0/resolve/main/inswapper_128_fp16.onnx")!,
            summary: "Real-time face swapper optimized for Apple Silicon CoreML."
        ),
        ModelDescriptor(
            id: "xseg_3",
            displayName: "XSeg v3 Occlusion Mask",
            filename: "xseg_3.onnx",
            role: .occluder,
            required: false,
            sizeBytes: 70_330_000,
            sha256: "48ccd7e8541e159a5a754ec9e62df2f12065f7df8f9af842c1750342c6533559",
            downloadURL: URL(string: "https://huggingface.co/facefusion/models-3.2.0/resolve/main/xseg_3.onnx")!,
            summary: "Keeps glasses, hands, microphones, and hair naturally in front."
        ),
        ModelDescriptor(
            id: "gpen_bfr_256",
            displayName: "GPEN-BFR 256 Enhancer",
            filename: "gpen_bfr_256.onnx",
            role: .enhancer,
            required: false,
            sizeBytes: 75_790_000,
            sha256: "bad8bf0426873828df2dbf4e3b3d9ababba9da7965b8b72426569486f7ae5c25",
            downloadURL: URL(string: "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_256.onnx")!,
            summary: "Fast 256px face restorer for sharp live and video swaps."
        ),
        ModelDescriptor(
            id: "gfpgan_1.4",
            displayName: "GFPGAN 1.4 Cinema Enhancer",
            filename: "gfpgan_1.4.onnx",
            role: .enhancer,
            required: false,
            sizeBytes: 340_300_000,
            sha256: "accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385",
            downloadURL: URL(string: "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx")!,
            summary: "High-detail 512px face restorer for cinema video exports."
        ),
        ModelDescriptor(
            id: "hyperswap_1a_256",
            displayName: "HyperSwap 1A (256px)",
            filename: "hyperswap_1a_256.onnx",
            role: .swapper,
            required: false,
            sizeBytes: 402_740_000,
            sha256: "c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add",
            downloadURL: URL(string: "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx")!,
            summary: "High-resolution 256px swapper for crisp video output."
        ),
        ModelDescriptor(
            id: "inswapper_128",
            displayName: "InSwapper 128 (FP32)",
            filename: "inswapper_128.onnx",
            role: .swapper,
            required: false,
            sizeBytes: 555_300_000,
            sha256: "a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7",
            downloadURL: URL(string: "https://huggingface.co/facefusion/models-3.0.0/resolve/main/inswapper_128.onnx")!,
            summary: "Full-precision FP32 InSwapper fallback."
        ),
    ]
}

public enum ModelInstallState: Equatable, Sendable {
    case notInstalled
    case downloading(progress: Double, written: Int64, total: Int64)
    case verifying
    case installed
    case failed(String)
}

public struct ActiveModelPaths: Sendable, Equatable {
    public let detector: URL
    public let recognizer: URL
    public let swapper: URL
    public let occluder: URL?
    public let enhancer: URL?
    public let cacheDir: URL
}

@MainActor
@Observable
public final class ModelManager {
    public let modelsDir: URL
    public let cacheDir: URL
    public private(set) var states: [String: ModelInstallState] = [:]
    public var selectedSwapperID: String = "inswapper_128_fp16"
    public var selectedEnhancerID: String = "gpen_bfr_256"
    public private(set) var customModels: [ModelRole: URL] = [:]
    public private(set) var isDownloadingCorePack = false

    private var activeTasks: [String: URLSessionDownloadTask] = [:]
    private var activeDelegates: [String: DownloadDelegate] = [:]

    public init(modelsDir: URL? = nil, cacheDir: URL? = nil) {
        let home = FileManager.default.homeDirectoryForCurrentUser
        self.modelsDir = modelsDir ?? home.appendingPathComponent("Library/Application Support/FaceShift/models", isDirectory: true)
        self.cacheDir = cacheDir ?? home.appendingPathComponent("Library/Caches/dev.faceshift.app/coreml-cache", isDirectory: true)
        try? FileManager.default.createDirectory(at: self.modelsDir, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: self.cacheDir, withIntermediateDirectories: true)
        refreshInstalledStates()
    }

    public var isCorePackInstalled: Bool {
        resolvedModelURL(for: .detector) != nil
            && resolvedModelURL(for: .recognizer) != nil
            && resolvedModelURL(for: .swapper) != nil
    }

    public func refreshInstalledStates() {
        for model in ModelDescriptor.catalog {
            if activeTasks[model.id] != nil { continue }
            let url = modelsDir.appendingPathComponent(model.filename)
            states[model.id] = FileManager.default.fileExists(atPath: url.path) ? .installed : .notInstalled
        }
        // Auto-select an installed swapper/enhancer if the preferred one is absent.
        if !isInstalled(selectedSwapperID),
           let fallback = ModelDescriptor.catalog.first(where: { $0.role == .swapper && isInstalled($0.id) }) {
            selectedSwapperID = fallback.id
        }
        if !isInstalled(selectedEnhancerID),
           let fallback = ModelDescriptor.catalog.first(where: { $0.role == .enhancer && isInstalled($0.id) }) {
            selectedEnhancerID = fallback.id
        }
    }

    public func isInstalled(_ id: String) -> Bool {
        states[id] == .installed
    }

    public func resolvedModelURL(for role: ModelRole) -> URL? {
        if let custom = customModels[role], FileManager.default.fileExists(atPath: custom.path) {
            return custom
        }
        switch role {
        case .swapper:
            if let spec = ModelDescriptor.catalog.first(where: { $0.id == selectedSwapperID }), isInstalled(spec.id) {
                return modelsDir.appendingPathComponent(spec.filename)
            }
        case .enhancer:
            if let spec = ModelDescriptor.catalog.first(where: { $0.id == selectedEnhancerID }), isInstalled(spec.id) {
                return modelsDir.appendingPathComponent(spec.filename)
            }
        default:
            break
        }
        for spec in ModelDescriptor.catalog where spec.role == role {
            let p = modelsDir.appendingPathComponent(spec.filename)
            if FileManager.default.fileExists(atPath: p.path) {
                return p
            }
        }
        return nil
    }

    public func activeModelPaths() -> ActiveModelPaths? {
        guard let det = resolvedModelURL(for: .detector),
              let rec = resolvedModelURL(for: .recognizer),
              let swp = resolvedModelURL(for: .swapper) else {
            return nil
        }
        return ActiveModelPaths(
            detector: det,
            recognizer: rec,
            swapper: swp,
            occluder: resolvedModelURL(for: .occluder),
            enhancer: resolvedModelURL(for: .enhancer),
            cacheDir: cacheDir
        )
    }

    public func downloadCorePack() async {
        isDownloadingCorePack = true
        defer { isDownloadingCorePack = false }
        let core = ModelDescriptor.catalog.filter(\.required)
        for model in core where !isInstalled(model.id) {
            await download(model: model)
        }
    }

    public func download(model: ModelDescriptor) async {
        if isInstalled(model.id) { return }
        states[model.id] = .downloading(progress: 0, written: 0, total: model.sizeBytes)

        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            let delegate = DownloadDelegate(
                expectedSHA256: model.sha256,
                destinationURL: modelsDir.appendingPathComponent(model.filename),
                fallbackTotalBytes: model.sizeBytes,
                onProgress: { [weak self] progress, written, total in
                    Task { @MainActor [weak self] in
                        self?.states[model.id] = .downloading(progress: progress, written: written, total: total)
                    }
                },
                onVerifying: { [weak self] in
                    Task { @MainActor [weak self] in
                        self?.states[model.id] = .verifying
                    }
                },
                onFinish: { [weak self] result in
                    Task { @MainActor [weak self] in
                        self?.activeTasks[model.id] = nil
                        self?.activeDelegates[model.id] = nil
                        switch result {
                        case .success:
                            self?.states[model.id] = .installed
                            self?.refreshInstalledStates()
                        case .failure(let err):
                            self?.states[model.id] = .failed(err.localizedDescription)
                        }
                        continuation.resume()
                    }
                }
            )
            let config = URLSessionConfiguration.default
            config.timeoutIntervalForResource = 3600
            let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
            var request = URLRequest(url: model.downloadURL)
            request.setValue("FaceShift/0.1", forHTTPHeaderField: "User-Agent")
            let task = session.downloadTask(with: request)
            activeDelegates[model.id] = delegate
            activeTasks[model.id] = task
            task.resume()
        }
    }

    public func cancelDownload(modelID: String) {
        activeTasks[modelID]?.cancel()
        activeTasks[modelID] = nil
        activeDelegates[modelID] = nil
        states[modelID] = .notInstalled
    }

    public func deleteModel(_ model: ModelDescriptor) {
        let url = modelsDir.appendingPathComponent(model.filename)
        try? FileManager.default.removeItem(at: url)
        states[model.id] = .notInstalled
        refreshInstalledStates()
    }

    public func importCustomModel(from sourceURL: URL, role: ModelRole) throws {
        guard sourceURL.pathExtension.lowercased() == "onnx" else {
            throw NSError(domain: "FaceShift", code: 1, userInfo: [NSLocalizedDescriptionKey: "Select a valid .onnx file."])
        }
        let dst = modelsDir.appendingPathComponent("custom_\(role.rawValue.lowercased().replacingOccurrences(of: " ", with: "_"))_\(sourceURL.lastPathComponent)")
        if FileManager.default.fileExists(atPath: dst.path) {
            try FileManager.default.removeItem(at: dst)
        }
        try FileManager.default.copyItem(at: sourceURL, to: dst)
        customModels[role] = dst
    }

    public func clearCustomModel(for role: ModelRole) {
        if let url = customModels.removeValue(forKey: role) {
            try? FileManager.default.removeItem(at: url)
        }
    }
}

private final class DownloadDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    let expectedSHA256: String
    let destinationURL: URL
    let fallbackTotalBytes: Int64
    let onProgress: @Sendable (Double, Int64, Int64) -> Void
    let onVerifying: @Sendable () -> Void
    let onFinish: @Sendable (Result<URL, Error>) -> Void
    private var finished = false

    init(
        expectedSHA256: String,
        destinationURL: URL,
        fallbackTotalBytes: Int64,
        onProgress: @escaping @Sendable (Double, Int64, Int64) -> Void,
        onVerifying: @escaping @Sendable () -> Void,
        onFinish: @escaping @Sendable (Result<URL, Error>) -> Void
    ) {
        self.expectedSHA256 = expectedSHA256
        self.destinationURL = destinationURL
        self.fallbackTotalBytes = fallbackTotalBytes
        self.onProgress = onProgress
        self.onVerifying = onVerifying
        self.onFinish = onFinish
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let total = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : fallbackTotalBytes
        let pct = total > 0 ? min(1.0, Double(totalBytesWritten) / Double(total)) : 0
        onProgress(pct, totalBytesWritten, total)
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        defer { session.finishTasksAndInvalidate() }
        if let resp = downloadTask.response as? HTTPURLResponse, !(200...299).contains(resp.statusCode) {
            complete(.failure(NSError(domain: "FaceShift", code: resp.statusCode, userInfo: [
                NSLocalizedDescriptionKey: "HTTP \(resp.statusCode) downloading model"
            ])))
            return
        }
        onVerifying()
        do {
            let actualHash = try sha256Hex(fileURL: location)
            if !expectedSHA256.isEmpty && actualHash != expectedSHA256 {
                throw NSError(domain: "FaceShift", code: 2, userInfo: [
                    NSLocalizedDescriptionKey: "SHA-256 verification failed for \(destinationURL.lastPathComponent)"
                ])
            }
            let dir = destinationURL.deletingLastPathComponent()
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            if FileManager.default.fileExists(atPath: destinationURL.path) {
                try FileManager.default.removeItem(at: destinationURL)
            }
            try FileManager.default.moveItem(at: location, to: destinationURL)
            complete(.success(destinationURL))
        } catch {
            complete(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        defer { session.finishTasksAndInvalidate() }
        if let error {
            complete(.failure(error))
        }
    }

    private func complete(_ result: Result<URL, Error>) {
        guard !finished else { return }
        finished = true
        onFinish(result)
    }
}

private func sha256Hex(fileURL: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: fileURL)
    defer { try? handle.close() }
    var hasher = SHA256()
    while true {
        let chunk = try handle.read(upToCount: 512 * 1024) ?? Data()
        if chunk.isEmpty { break }
        hasher.update(data: chunk)
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}
