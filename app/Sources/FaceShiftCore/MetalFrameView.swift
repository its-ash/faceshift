import CoreVideo
import Metal
import MetalKit
import SwiftUI
import os

/// Thread-safe zero-copy frame hub broadcasting the latest `CVPixelBuffer` to any number of `MetalFrameView`s
/// (for example: Live Studio preview + borderless Clean-Feed pop-out window simultaneously).
public final class FrameBroadcaster: @unchecked Sendable {
    private struct State {
        var latestBuffer: CVPixelBuffer?
        var subscribers: [UUID: @Sendable (PixelBufferBox) -> Void] = [:]
    }

    private let lock = OSAllocatedUnfairLock(uncheckedState: State())

    public init() {}

    public func publish(_ pixelBuffer: CVPixelBuffer) {
        let box = PixelBufferBox(pixelBuffer)
        let callbacks = lock.withLockUnchecked { state -> [@Sendable (PixelBufferBox) -> Void] in
            state.latestBuffer = pixelBuffer
            return Array(state.subscribers.values)
        }
        for cb in callbacks {
            cb(box)
        }
    }

    public func latestPixelBuffer() -> CVPixelBuffer? {
        lock.withLockUnchecked { $0.latestBuffer }
    }

    public func clear() {
        lock.withLockUnchecked { $0.latestBuffer = nil }
    }

    func subscribe(_ callback: @escaping @Sendable (PixelBufferBox) -> Void) -> UUID {
        let id = UUID()
        let existing = lock.withLockUnchecked { state -> PixelBufferBox? in
            state.subscribers[id] = callback
            return state.latestBuffer.map(PixelBufferBox.init)
        }
        if let existing {
            callback(existing)
        }
        return id
    }

    func unsubscribe(_ id: UUID) {
        lock.withLockUnchecked { _ = $0.subscribers.removeValue(forKey: id) }
    }
}

/// Hardware-accelerated Metal view rendering `CVPixelBuffer` textures with zero CPU copies.
public struct MetalFrameView: NSViewRepresentable {
    public let broadcaster: FrameBroadcaster
    public var mirrored: Bool

    public init(broadcaster: FrameBroadcaster, mirrored: Bool = false) {
        self.broadcaster = broadcaster
        self.mirrored = mirrored
    }

    public func makeCoordinator() -> MetalFrameRenderer {
        MetalFrameRenderer(broadcaster: broadcaster, mirrored: mirrored)
    }

    public func makeNSView(context: Context) -> MTKView {
        let view = MTKView()
        view.device = context.coordinator.device
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = true
        view.enableSetNeedsDisplay = true
        view.isPaused = true
        view.clearColor = MTLClearColor(red: 0.05, green: 0.05, blue: 0.07, alpha: 1.0)
        view.delegate = context.coordinator
        context.coordinator.attach(view: view)
        return view
    }

    public func updateNSView(_ nsView: MTKView, context: Context) {
        context.coordinator.mirrored = mirrored
        nsView.setNeedsDisplay(nsView.bounds)
    }

    public static func dismantleNSView(_ nsView: MTKView, coordinator: MetalFrameRenderer) {
        coordinator.detach()
    }
}

public final class MetalFrameRenderer: NSObject, MTKViewDelegate, @unchecked Sendable {
    let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let pipelineState: MTLRenderPipelineState?
    private var textureCache: CVMetalTextureCache?
    private weak var mtkView: MTKView?
    private let broadcaster: FrameBroadcaster
    private var subscriptionID: UUID?
    private let frameLock = OSAllocatedUnfairLock<CVPixelBuffer?>(uncheckedState: nil)
    var mirrored: Bool

    private struct RenderUniforms {
        var scaleX: Float
        var scaleY: Float
        var mirrored: Float
        var pad: Float
    }

    init(broadcaster: FrameBroadcaster, mirrored: Bool) {
        self.broadcaster = broadcaster
        self.mirrored = mirrored
        self.device = MTLCreateSystemDefaultDevice()
        self.commandQueue = device?.makeCommandQueue()

        if let device {
            CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &textureCache)
            self.pipelineState = Self.makePipeline(device: device)
        } else {
            self.pipelineState = nil
        }
        super.init()
    }

    func attach(view: MTKView) {
        self.mtkView = view
        subscriptionID = broadcaster.subscribe { [weak self] box in
            guard let self else { return }
            self.frameLock.withLockUnchecked { $0 = box.buffer }
            DispatchQueue.main.async { [weak self] in
                guard let view = self?.mtkView else { return }
                view.setNeedsDisplay(view.bounds)
            }
        }
    }

    func detach() {
        if let id = subscriptionID {
            broadcaster.unsubscribe(id)
            subscriptionID = nil
        }
        mtkView = nil
    }

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        view.setNeedsDisplay(view.bounds)
    }

    public func draw(in view: MTKView) {
        guard let pipelineState,
              let commandQueue,
              let textureCache,
              let drawable = view.currentDrawable,
              let passDesc = view.currentRenderPassDescriptor else {
            return
        }

        guard let buffer = frameLock.withLockUnchecked({ $0 }) else {
            // Clear to subtle dark backdrop when idle.
            if let cmd = commandQueue.makeCommandBuffer(),
               let enc = cmd.makeRenderCommandEncoder(descriptor: passDesc) {
                enc.endEncoding()
                cmd.present(drawable)
                cmd.commit()
            }
            return
        }

        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        guard width > 0, height > 0 else { return }

        var cvTexture: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            textureCache,
            buffer,
            nil,
            .bgra8Unorm,
            width,
            height,
            0,
            &cvTexture
        )
        guard status == kCVReturnSuccess,
              let cvTexture,
              let texture = CVMetalTextureGetTexture(cvTexture) else {
            return
        }

        let viewAspect = Float(view.drawableSize.width / max(view.drawableSize.height, 1))
        let imgAspect = Float(width) / Float(height)
        let scaleX: Float = imgAspect > viewAspect ? 1.0 : (imgAspect / viewAspect)
        let scaleY: Float = imgAspect > viewAspect ? (viewAspect / imgAspect) : 1.0
        var uniforms = RenderUniforms(scaleX: scaleX, scaleY: scaleY, mirrored: mirrored ? 1.0 : 0.0, pad: 0)

        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeRenderCommandEncoder(descriptor: passDesc) else {
            return
        }
        enc.setRenderPipelineState(pipelineState)
        enc.setVertexBytes(&uniforms, length: MemoryLayout<RenderUniforms>.stride, index: 0)
        enc.setFragmentTexture(texture, index: 0)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        enc.endEncoding()
        cmd.present(drawable)
        cmd.commit()
    }

    private static func makePipeline(device: MTLDevice) -> MTLRenderPipelineState? {
        let source = """
        #include <metal_stdlib>
        using namespace metal;

        struct Uniforms {
            float scaleX;
            float scaleY;
            float mirrored;
            float pad;
        };

        struct VertexOut {
            float4 pos [[position]];
            float2 uv;
        };

        vertex VertexOut fs_vertex(uint vid [[vertex_id]], constant Uniforms &u [[buffer(0)]]) {
            const float2 pos[4] = {
                float2(-1.0, -1.0),
                float2( 1.0, -1.0),
                float2(-1.0,  1.0),
                float2( 1.0,  1.0)
            };
            const float2 uv[4] = {
                float2(0.0, 1.0),
                float2(1.0, 1.0),
                float2(0.0, 0.0),
                float2(1.0, 0.0)
            };
            VertexOut out;
            out.pos = float4(pos[vid].x * u.scaleX, pos[vid].y * u.scaleY, 0.0, 1.0);
            float2 coord = uv[vid];
            if (u.mirrored > 0.5) {
                coord.x = 1.0 - coord.x;
            }
            out.uv = coord;
            return out;
        }

        fragment float4 fs_fragment(VertexOut in [[stage_in]], texture2d<float> tex [[texture(0)]]) {
            constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
            return tex.sample(s, in.uv);
        }
        """
        guard let lib = try? device.makeLibrary(source: source, options: nil),
              let vf = lib.makeFunction(name: "fs_vertex"),
              let ff = lib.makeFunction(name: "fs_fragment") else {
            return nil
        }
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = vf
        desc.fragmentFunction = ff
        desc.colorAttachments[0].pixelFormat = .bgra8Unorm
        return try? device.makeRenderPipelineState(descriptor: desc)
    }
}
