import CoreGraphics
import CoreVideo
import FaceShiftCore
import Foundation
import Testing

@Suite("FaceShift Core & Rust FFI")
struct FaceShiftCoreTests {
    @Test func rustEngineVersionMatchesCrate() {
        #expect(FaceShiftEngine.rustVersion == "0.1.0")
    }

    @Test func missingModelReturnsTypedErrorWithoutCrash() {
        let missing = URL(fileURLWithPath: "/tmp/faceshift_nonexistent_\(UUID().uuidString).onnx")
        #expect(throws: FaceShiftEngineError.self) {
            _ = try FaceShiftEngine(
                detectorPath: missing,
                recognizerPath: missing,
                swapperPath: missing
            )
        }
    }

    @Test func clusterFacesAcrossFFI() {
        var embA = [Float](repeating: 0, count: 512)
        embA[0] = 1.0
        var embA2 = [Float](repeating: 0, count: 512)
        embA2[0] = 0.97
        embA2[1] = 0.24
        var embB = [Float](repeating: 0, count: 512)
        embB[5] = 1.0

        let thumb = Data(repeating: 180, count: 4 * 4 * 3)
        let samples = [
            ScannedFaceSample(
                embedding: embA, score: 0.91, x1: 0, y1: 0, x2: 100, y2: 100,
                timestampSec: 1.0, thumbnailRGB: thumb, thumbnailSize: 4
            ),
            ScannedFaceSample(
                embedding: embB, score: 0.95, x1: 0, y1: 0, x2: 100, y2: 100,
                timestampSec: 2.0, thumbnailRGB: thumb, thumbnailSize: 4
            ),
            ScannedFaceSample(
                embedding: embA2, score: 0.98, x1: 0, y1: 0, x2: 100, y2: 100,
                timestampSec: 3.0, thumbnailRGB: thumb, thumbnailSize: 4
            ),
        ]

        let people = FaceShiftEngine.clusterFaces(samples, similarityThreshold: 0.5)
        #expect(people.count == 2)
        #expect(people[0].appearances == 2)
        #expect(people[1].appearances == 1)
        #expect(people[0].thumbnailRGB.count == 4 * 4 * 3)
    }

    @Test func swapSettingsPresetsConfigureExpectedModes() {
        var cfg = SwapSettings()
        cfg.apply(preset: .fast)
        #expect(!cfg.enableEnhancer)
        #expect(!cfg.enableOccluder)

        cfg.apply(preset: .cinema)
        #expect(cfg.enableEnhancer)
        #expect(cfg.enableOccluder)
    }

    @Test func modelCatalogHasValidChecksumsAndUniqueIDs() {
        let ids = Set(ModelDescriptor.catalog.map(\.id))
        #expect(ids.count == ModelDescriptor.catalog.count)
        for model in ModelDescriptor.catalog {
            #expect(model.sha256.count == 64)
            #expect(model.downloadURL.scheme == "https")
            #expect(model.sizeBytes > 1_000_000)
        }
    }

    @Test func pixelBufferAndCGImageRoundtrip() throws {
        let rgb = Data([255, 64, 32]).repeated(count: 16 * 16)
        let cg = try #require(rgbDataToCGImage(rgb, width: 16, height: 16))
        #expect(cg.width == 16)
        #expect(cg.height == 16)

        let pb = try #require(cgImageToBGRAPixelBuffer(cg))
        let cloned = try #require(cloneBGRA(pb))
        #expect(CVPixelBufferGetWidth(cloned) == 16)
        #expect(CVPixelBufferGetHeight(cloned) == 16)
    }

    @Test func cameraPipelineStartStopCommitsBeforeStartRunning() async throws {
        // Regression test: start() must commit AVCaptureSession configuration before startRunning().
        let pipeline = CameraPipeline()
        pipeline.start(deviceID: nil, resolution: .hd720)
        try await Task.sleep(for: .milliseconds(350))
        pipeline.stop()
        try await Task.sleep(for: .milliseconds(150))
    }

    @Test func videoTransformOrientationDetectionAndNormalization() {
        #expect(!VideoPipeline.transformNeedsUprightRender(.identity))
        let portrait90 = CGAffineTransform(rotationAngle: .pi / 2)
        #expect(VideoPipeline.transformNeedsUprightRender(portrait90))

        let natural = CGSize(width: 1920, height: 1080)
        let norm = VideoPipeline.normalizedUprightTransform(portrait90, naturalSize: natural)
        let rect = CGRect(origin: .zero, size: natural).applying(norm)
        #expect(abs(rect.origin.x) < 0.01)
        #expect(abs(rect.origin.y) < 0.01)
        #expect(abs(rect.width - 1080) < 0.5)
        #expect(abs(rect.height - 1920) < 0.5)
    }

    @Test func videoMetadataTempCleanupRemovesOnlyRemuxedFile() throws {
        let orig = FileManager.default.temporaryDirectory.appendingPathComponent("fs_orig_\(UUID().uuidString).mkv")
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("fs_tmp_\(UUID().uuidString).mp4")
        try Data("orig".utf8).write(to: orig)
        try Data("tmp".utf8).write(to: tmp)
        defer { try? FileManager.default.removeItem(at: orig) }

        let meta = VideoMetadata(
            originalURL: orig,
            readableURL: tmp,
            durationSeconds: 5,
            width: 1280,
            height: 720,
            nominalFPS: 30,
            estimatedFrameCount: 150,
            hasAudio: true
        )
        #expect(meta.hasTempRemuxFile)
        meta.cleanupTempIfNeeded()
        #expect(!FileManager.default.fileExists(atPath: tmp.path))
        #expect(FileManager.default.fileExists(atPath: orig.path))
    }

    @Test func syphonPublisherStartsPublishesAndStopsCleanly() throws {
        let broadcaster = FrameBroadcaster()
        let publisher = SyphonPublisher(broadcaster: broadcaster, serverName: "FaceShift Test")
        #expect(publisher.start())
        #expect(publisher.isRunning)

        let rgb = Data([120, 180, 220]).repeated(count: 16 * 16)
        let cg = try #require(rgbDataToCGImage(rgb, width: 16, height: 16))
        let pb = try #require(cgImageToBGRAPixelBuffer(cg))
        broadcaster.publish(pb)

        publisher.stop()
        #expect(!publisher.isRunning)
    }
}

private extension Data {
    func repeated(count: Int) -> Data {
        var out = Data()
        out.reserveCapacity(self.count * count)
        for _ in 0..<count {
            out.append(self)
        }
        return out
    }
}
