import CSyphon
import CoreVideo
import Foundation
import Metal
import os

/// Zero-copy Metal Syphon server that publishes live swapped frames directly from `FrameBroadcaster`
/// to OBS Studio (via OBS's built-in Syphon Client source) and any other Syphon-compatible macOS app,
/// even when FaceShift is minimized or behind other windows.
public final class SyphonPublisher: @unchecked Sendable {
    public let serverName: String
    public var onClientStatusChanged: (@Sendable (Bool) -> Void)?

    private struct State {
        var server: SyphonMetalServer?
        var subscriptionID: UUID?
        var lastHasClients: Bool = false
        var isRunning: Bool = false
    }

    private let broadcaster: FrameBroadcaster
    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private var textureCache: CVMetalTextureCache?
    private let queue = DispatchQueue(label: "dev.faceshift.syphon", qos: .userInteractive)
    private let lock = OSAllocatedUnfairLock(uncheckedState: State())

    public init(broadcaster: FrameBroadcaster, serverName: String = "FaceShift Live") {
        self.broadcaster = broadcaster
        self.serverName = serverName
        self.device = MTLCreateSystemDefaultDevice()
        self.commandQueue = device?.makeCommandQueue()
        if let device {
            CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &textureCache)
        }
    }

    deinit {
        stop()
    }

    public var isRunning: Bool {
        lock.withLockUnchecked { $0.isRunning }
    }

    public var hasClients: Bool {
        lock.withLockUnchecked { $0.server?.hasClients ?? false }
    }

    @discardableResult
    public func start() -> Bool {
        guard let device, commandQueue != nil, textureCache != nil else {
            return false
        }
        let alreadyRunning = lock.withLockUnchecked { $0.isRunning }
        if alreadyRunning { return true }

        let server = SyphonMetalServer(name: serverName, device: device, options: nil)

        let subID = broadcaster.subscribe { [weak self] box in
            guard let self else { return }
            self.queue.async { [weak self] in
                self?.publish(box.buffer)
            }
        }

        lock.withLockUnchecked { state in
            state.server = server
            state.subscriptionID = subID
            state.lastHasClients = false
            state.isRunning = true
        }
        return true
    }

    public func stop() {
        let old = lock.withLockUnchecked { state -> State in
            let prev = state
            state = State()
            return prev
        }
        if let subID = old.subscriptionID {
            broadcaster.unsubscribe(subID)
        }
        if let server = old.server {
            queue.sync {
                server.stop()
            }
        }
        if old.lastHasClients {
            onClientStatusChanged?(false)
        }
    }

    private func publish(_ pixelBuffer: CVPixelBuffer) {
        let (server, prevClients) = lock.withLockUnchecked { state -> (SyphonMetalServer?, Bool) in
            guard state.isRunning else { return (nil, false) }
            return (state.server, state.lastHasClients)
        }
        guard let server,
              let commandQueue,
              let textureCache else {
            return
        }

        let clientsNow = server.hasClients
        if clientsNow != prevClients {
            lock.withLockUnchecked { $0.lastHasClients = clientsNow }
            onClientStatusChanged?(clientsNow)
        }

        // Skip GPU work when no Syphon client (e.g. OBS) is listening.
        guard clientsNow else { return }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        guard width > 0, height > 0 else { return }

        var cvTexture: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            textureCache,
            pixelBuffer,
            nil,
            .bgra8Unorm,
            width,
            height,
            0,
            &cvTexture
        )
        guard status == kCVReturnSuccess,
              let cvTexture,
              let texture = CVMetalTextureGetTexture(cvTexture),
              let cmd = commandQueue.makeCommandBuffer() else {
            return
        }

        let region = NSRect(x: 0, y: 0, width: width, height: height)
        server.publishFrameTexture(texture, on: cmd, imageRegion: region, flipped: true)
        cmd.commit()
    }
}
