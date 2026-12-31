import AppKit
import FaceShiftCore
import SwiftUI
import UniformTypeIdentifiers

struct ModelsView: View {
    @Bindable var model: AppModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                headerBanner
                runtimeSection
                modelGroup(title: "Core Pack (Required)", models: ModelDescriptor.catalog.filter(\.required))
                modelGroup(title: "Optional Quality Upgrades", models: ModelDescriptor.catalog.filter { !$0.required })
                customDropInSection
            }
            .padding(24)
        }
    }

    private var headerBanner: some View {
        HStack(spacing: 16) {
            VStack(alignment: .leading, spacing: 6) {
                Text("ONNX Model Pack")
                    .font(.title2.weight(.semibold))
                Text("All models run 100% locally on your Mac via ONNX Runtime + Apple CoreML. Every download is SHA-256 verified.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if !model.modelManager.isCorePackInstalled {
                Button {
                    Task { await model.downloadCorePackAndLoad() }
                } label: {
                    Label(
                        model.modelManager.isDownloadingCorePack ? "Downloading Core Pack…" : "Download Core Pack (455 MB)",
                        systemImage: "arrow.down.circle.fill"
                    )
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(model.modelManager.isDownloadingCorePack)
            } else {
                Button {
                    Task { await model.reloadEngine() }
                } label: {
                    Label("Reload Engine", systemImage: "arrow.clockwise")
                }
                .buttonStyle(.bordered)
            }
        }
        .padding(16)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 14))
    }

    private var runtimeSection: some View {
        HStack(spacing: 16) {
            Picker("Accelerator", selection: $model.provider) {
                ForEach(EngineProvider.allCases) { p in
                    Text(p.label).tag(p)
                }
            }
            .frame(maxWidth: 360)
            .onChange(of: model.provider) { _, _ in
                model.persistPreferences()
                Task { await model.reloadEngine() }
            }

            Spacer()

            Button {
                NSWorkspace.shared.open(model.modelManager.modelsDir)
            } label: {
                Label("Open Models Folder", systemImage: "folder")
            }
            .buttonStyle(.bordered)
        }
    }

    private func modelGroup(title: String, models: [ModelDescriptor]) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title)
                .font(.headline)

            VStack(spacing: 8) {
                ForEach(models) { item in
                    modelRow(item)
                }
            }
        }
    }

    private func modelRow(_ item: ModelDescriptor) -> some View {
        let state = model.modelManager.states[item.id] ?? .notInstalled
        let isActiveSwapper = item.role == .swapper && model.modelManager.selectedSwapperID == item.id && state == .installed
        let isActiveEnhancer = item.role == .enhancer && model.modelManager.selectedEnhancerID == item.id && state == .installed

        return HStack(spacing: 14) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 8) {
                    Text(item.displayName)
                        .font(.subheadline.weight(.semibold))
                    Text(item.role.rawValue)
                        .font(.caption2)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(.quaternary, in: Capsule())
                    Text(ByteCountFormatter.string(fromByteCount: item.sizeBytes, countStyle: .file))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                    if isActiveSwapper || isActiveEnhancer {
                        Text("Active")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.green)
                    }
                }
                Text(item.summary)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Spacer()

            switch state {
            case .notInstalled:
                Button {
                    Task {
                        await model.modelManager.download(model: item)
                        if model.modelManager.isCorePackInstalled {
                            await model.reloadEngine()
                        }
                    }
                } label: {
                    Label("Download", systemImage: "arrow.down.circle")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

            case .downloading(let progress, let written, let total):
                HStack(spacing: 8) {
                    VStack(alignment: .trailing, spacing: 2) {
                        ProgressView(value: progress)
                            .frame(width: 130)
                        Text("\(ByteCountFormatter.string(fromByteCount: written, countStyle: .file)) / \(ByteCountFormatter.string(fromByteCount: total, countStyle: .file))")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                    Button {
                        model.modelManager.cancelDownload(modelID: item.id)
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                    }
                    .buttonStyle(.borderless)
                }

            case .verifying:
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text("Verifying SHA-256…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

            case .installed:
                HStack(spacing: 8) {
                    if item.role == .swapper && !isActiveSwapper {
                        Button("Use") {
                            model.modelManager.selectedSwapperID = item.id
                            Task { await model.reloadEngine() }
                        }
                        .controlSize(.small)
                    } else if item.role == .enhancer && !isActiveEnhancer {
                        Button("Use") {
                            model.modelManager.selectedEnhancerID = item.id
                            Task { await model.reloadEngine() }
                        }
                        .controlSize(.small)
                    }

                    Label("Verified", systemImage: "checkmark.seal.fill")
                        .font(.caption)
                        .foregroundStyle(.green)

                    Button(role: .destructive) {
                        model.modelManager.deleteModel(item)
                        Task { await model.reloadEngine() }
                    } label: {
                        Image(systemName: "trash")
                    }
                    .buttonStyle(.borderless)
                    .help("Remove model file")
                }

            case .failed(let msg):
                HStack(spacing: 8) {
                    Text(msg)
                        .font(.caption2)
                        .foregroundStyle(.red)
                        .lineLimit(1)
                        .frame(maxWidth: 180)
                    Button("Retry") {
                        Task { await model.modelManager.download(model: item) }
                    }
                    .controlSize(.small)
                }
            }
        }
        .padding(12)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 10))
    }

    private var customDropInSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Custom .onnx Overrides")
                .font(.headline)
            Text("Drop in your own compatible ONNX weights for any pipeline stage.")
                .font(.caption)
                .foregroundStyle(.secondary)

            HStack(spacing: 8) {
                ForEach(ModelRole.allCases, id: \.self) { role in
                    let hasCustom = model.modelManager.customModels[role] != nil
                    Menu {
                        Button("Choose .onnx File…") { pickCustomModel(role: role) }
                        if hasCustom {
                            Button("Reset to Built-In", role: .destructive) {
                                model.modelManager.clearCustomModel(for: role)
                                Task { await model.reloadEngine() }
                            }
                        }
                    } label: {
                        Label(
                            hasCustom ? "\(role.rawValue) (Custom)" : role.rawValue,
                            systemImage: hasCustom ? "checkmark.circle.fill" : "doc.badge.plus"
                        )
                    }
                    .controlSize(.small)
                }
            }
        }
        .padding(14)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 12))
    }

    private func pickCustomModel(role: ModelRole) {
        let panel = NSOpenPanel()
        panel.title = "Select Custom \(role.rawValue) ONNX Model"
        panel.allowedContentTypes = [UTType(filenameExtension: "onnx") ?? .data]
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try model.modelManager.importCustomModel(from: url, role: role)
            Task { await model.reloadEngine() }
        } catch {
            model.alertMessage = error.localizedDescription
        }
    }
}
