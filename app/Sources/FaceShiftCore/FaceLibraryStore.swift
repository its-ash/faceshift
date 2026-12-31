import AppKit
import CoreGraphics
import CoreVideo
import Foundation
import Observation

public struct SavedFace: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public var name: String
    public let embedding: [Float]
    public let score: Float
    public let createdAt: Date

    public init(id: UUID = UUID(), name: String, embedding: [Float], score: Float, createdAt: Date = Date()) {
        self.id = id
        self.name = name
        self.embedding = embedding
        self.score = score
        self.createdAt = createdAt
    }
}

@MainActor
@Observable
public final class FaceLibraryStore {
    public let storageDir: URL
    public private(set) var faces: [SavedFace] = []
    public var selectedFaceID: UUID?

    private let metadataURL: URL
    private var thumbnailCache: [UUID: NSImage] = [:]

    public init(storageDir: URL? = nil) {
        let home = FileManager.default.homeDirectoryForCurrentUser
        self.storageDir = storageDir ?? home.appendingPathComponent("Library/Application Support/FaceShift/faces", isDirectory: true)
        self.metadataURL = self.storageDir.appendingPathComponent("faces.json")
        try? FileManager.default.createDirectory(at: self.storageDir, withIntermediateDirectories: true)
        load()
    }

    public var selectedFace: SavedFace? {
        faces.first(where: { $0.id == selectedFaceID }) ?? faces.first
    }

    public func thumbnail(for face: SavedFace) -> NSImage? {
        if let cached = thumbnailCache[face.id] { return cached }
        let url = thumbnailURL(for: face.id)
        guard let img = NSImage(contentsOf: url) else { return nil }
        thumbnailCache[face.id] = img
        return img
    }

    @discardableResult
    public func addFace(fromImageURL url: URL, name: String? = nil, engine: FaceShiftEngine) async throws -> SavedFace {
        let extracted = try await Task.detached(priority: .userInitiated) {
            try engine.extractSourceFace(fromFile: url)
        }.value
        let label = name ?? url.deletingPathExtension().lastPathComponent
        return try saveExtracted(extracted, name: label)
    }

    @discardableResult
    public func addFace(fromPixelBuffer buffer: CVPixelBuffer, name: String, engine: FaceShiftEngine) async throws -> SavedFace {
        nonisolated(unsafe) let pb = buffer
        let extracted = try await Task.detached(priority: .userInitiated) {
            try engine.extractSourceFace(fromPixelBuffer: pb)
        }.value
        return try saveExtracted(extracted, name: name)
    }

    public func rename(faceID: UUID, to newName: String) {
        let trimmed = newName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let idx = faces.firstIndex(where: { $0.id == faceID }) else { return }
        faces[idx].name = trimmed
        persist()
    }

    public func delete(faceID: UUID) {
        faces.removeAll { $0.id == faceID }
        thumbnailCache[faceID] = nil
        try? FileManager.default.removeItem(at: thumbnailURL(for: faceID))
        if selectedFaceID == faceID {
            selectedFaceID = faces.first?.id
        }
        persist()
    }

    private func saveExtracted(_ extracted: ExtractedFace, name: String) throws -> SavedFace {
        let face = SavedFace(name: name, embedding: extracted.embedding, score: extracted.score)
        if let cg = extracted.cgImage {
            let rep = NSBitmapImageRep(cgImage: cg)
            if let png = rep.representation(using: .png, properties: [:]) {
                try png.write(to: thumbnailURL(for: face.id), options: .atomic)
            }
            thumbnailCache[face.id] = NSImage(cgImage: cg, size: NSSize(width: extracted.thumbnailSize, height: extracted.thumbnailSize))
        }
        faces.insert(face, at: 0)
        selectedFaceID = face.id
        persist()
        return face
    }

    private func thumbnailURL(for id: UUID) -> URL {
        storageDir.appendingPathComponent("\(id.uuidString).png")
    }

    private func load() {
        guard let data = try? Data(contentsOf: metadataURL),
              let decoded = try? JSONDecoder().decode([SavedFace].self, from: data) else {
            return
        }
        faces = decoded
        selectedFaceID = faces.first?.id
    }

    private func persist() {
        guard let data = try? JSONEncoder().encode(faces) else { return }
        try? data.write(to: metadataURL, options: .atomic)
    }
}
