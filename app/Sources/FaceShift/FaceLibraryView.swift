import FaceShiftCore
import SwiftUI
import UniformTypeIdentifiers

struct FaceLibraryView: View {
    @Bindable var model: AppModel
    @State private var isDropTargeted = false
    @State private var renamingFaceID: UUID?
    @State private var renameDraft = ""

    var body: some View {
        VStack(spacing: 0) {
            header
                .padding(20)
            Divider()

            if model.faceLibrary.faces.isEmpty {
                emptyState
            } else {
                ScrollView {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 170, maximum: 220), spacing: 16)], spacing: 16) {
                        ForEach(model.faceLibrary.faces) { face in
                            faceCard(face)
                        }
                    }
                    .padding(20)
                }
            }
        }
        .overlay {
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 16)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [8]))
                    .background(Color.accentColor.opacity(0.06), in: RoundedRectangle(cornerRadius: 16))
                    .padding(12)
            }
        }
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            handleImageDrop(providers)
        }
    }

    private var header: some View {
        HStack {
            VStack(alignment: .leading, spacing: 4) {
                Text("Face Library")
                    .font(.title2.weight(.semibold))
                Text("Stored locally on your Mac with cached 512-D ArcFace identity embeddings.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Button {
                model.importSourceFaceFromPanel()
            } label: {
                Label("Import Face Photo", systemImage: "plus")
            }
            .buttonStyle(.borderedProminent)
            .disabled(!model.engineState.isReady)
        }
    }

    private var emptyState: some View {
        VStack(spacing: 14) {
            Spacer()
            Image(systemName: "person.crop.rectangle.stack")
                .font(.system(size: 48))
                .foregroundStyle(.secondary)
            Text("No Source Faces Yet")
                .font(.title3.weight(.semibold))
            Text("Drop a clear front-facing photo (PNG, JPEG, WebP, HEIC) anywhere here, or click Import.")
                .font(.callout)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 380)
            Button {
                model.importSourceFaceFromPanel()
            } label: {
                Label("Import Face Photo", systemImage: "person.badge.plus")
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .disabled(!model.engineState.isReady)
            Spacer()
        }
    }

    private func faceCard(_ face: SavedFace) -> some View {
        let isSelected = model.faceLibrary.selectedFace?.id == face.id
        return VStack(alignment: .leading, spacing: 10) {
            ZStack(alignment: .topTrailing) {
                if let img = model.faceLibrary.thumbnail(for: face) {
                    Image(nsImage: img)
                        .resizable()
                        .scaledToFill()
                        .frame(height: 155)
                        .frame(maxWidth: .infinity)
                        .clipped()
                } else {
                    Rectangle()
                        .fill(.quaternary)
                        .frame(height: 155)
                }

                Text("\(Int(face.score * 100))%")
                    .font(.caption2.monospacedDigit().weight(.semibold))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3)
                    .background(.black.opacity(0.6), in: Capsule())
                    .padding(8)
            }
            .clipShape(RoundedRectangle(cornerRadius: 10))

            if renamingFaceID == face.id {
                HStack(spacing: 4) {
                    TextField("Name", text: $renameDraft)
                        .textFieldStyle(.roundedBorder)
                        .controlSize(.small)
                        .onSubmit {
                            model.faceLibrary.rename(faceID: face.id, to: renameDraft)
                            renamingFaceID = nil
                        }
                    Button("Save") {
                        model.faceLibrary.rename(faceID: face.id, to: renameDraft)
                        renamingFaceID = nil
                    }
                    .controlSize(.small)
                }
            } else {
                Text(face.name)
                    .font(.headline)
                    .lineLimit(1)
            }

            HStack(spacing: 6) {
                Button(isSelected ? "Active" : "Use Live") {
                    model.faceLibrary.selectedFaceID = face.id
                    model.syncLiveConfig()
                    model.selectedTab = .live
                }
                .buttonStyle(.bordered)
                .tint(isSelected ? .accentColor : nil)
                .controlSize(.small)

                Spacer()

                Button {
                    renameDraft = face.name
                    renamingFaceID = face.id
                } label: {
                    Image(systemName: "pencil")
                }
                .buttonStyle(.borderless)
                .help("Rename")

                Button(role: .destructive) {
                    model.faceLibrary.delete(faceID: face.id)
                    model.syncLiveConfig()
                } label: {
                    Image(systemName: "trash")
                }
                .buttonStyle(.borderless)
                .help("Delete")
            }
        }
        .padding(12)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 14))
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .strokeBorder(isSelected ? Color.accentColor : Color.secondary.opacity(0.15), lineWidth: isSelected ? 2 : 1)
        )
    }

    private func handleImageDrop(_ providers: [NSItemProvider]) -> Bool {
        for provider in providers {
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                guard let data = item as? Data,
                      let url = URL(dataRepresentation: data, relativeTo: nil) else { return }
                Task { @MainActor in
                    await model.importSourceFace(url: url)
                }
            }
        }
        return !providers.isEmpty
    }
}
