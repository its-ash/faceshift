import FaceShiftCore
import SwiftUI

struct ContentView: View {
    @Bindable var model: AppModel

    var body: some View {
        NavigationSplitView {
            sidebar
        } detail: {
            Group {
                switch model.selectedTab {
                case .live:
                    LiveStudioView(model: model)
                case .video:
                    VideoStudioView(model: model)
                case .faces:
                    FaceLibraryView(model: model)
                case .models:
                    ModelsView(model: model)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .alert("FaceShift", isPresented: Binding(
            get: { model.alertMessage != nil },
            set: { if !$0 { model.alertMessage = nil } }
        )) {
            Button("OK", role: .cancel) { model.alertMessage = nil }
        } message: {
            Text(model.alertMessage ?? "")
        }
    }

    private var sidebar: some View {
        VStack(spacing: 0) {
            List(StudioTab.allCases, selection: $model.selectedTab) { tab in
                HStack(spacing: 10) {
                    Image(systemName: tab.symbol)
                        .frame(width: 18)
                    Text(tab.rawValue)
                    Spacer()
                    if tab == .faces && !model.faceLibrary.faces.isEmpty {
                        Text("\(model.faceLibrary.faces.count)")
                            .font(.caption2.monospacedDigit())
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(.quaternary, in: Capsule())
                    } else if tab == .models && !model.modelManager.isCorePackInstalled {
                        Circle()
                            .fill(.orange)
                            .frame(width: 8, height: 8)
                    }
                }
                .tag(tab)
            }
            .listStyle(.sidebar)

            Divider()

            engineStatusCard
                .padding(12)
        }
        .navigationSplitViewColumnWidth(min: 205, ideal: 220, max: 250)
    }

    private var engineStatusCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Circle()
                    .fill(statusColor)
                    .frame(width: 9, height: 9)
                Text(statusTitle)
                    .font(.caption.weight(.semibold))
                Spacer()
                Text("v\(FaceShiftEngine.rustVersion)")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }

            if let msg = model.statusMessage {
                Text(msg)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }

            switch model.engineState {
            case .needsModels:
                Button {
                    model.selectedTab = .models
                    Task { await model.downloadCorePackAndLoad() }
                } label: {
                    Label("Download Core Models", systemImage: "arrow.down.circle.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .disabled(model.modelManager.isDownloadingCorePack)
            case .loading:
                HStack(spacing: 6) {
                    ProgressView().controlSize(.mini)
                    Text("Compiling CoreML graph…")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            case .ready(let caps):
                HStack(spacing: 6) {
                    capabilityPill("Swap \(caps.swapperCropSize)", active: true)
                    capabilityPill("XSeg", active: caps.hasOccluder)
                    capabilityPill("Enhance", active: caps.hasEnhancer)
                }
            case .failed:
                Button("Retry Load") {
                    Task { await model.reloadEngine() }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
        }
        .padding(10)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 10))
    }

    private func capabilityPill(_ label: String, active: Bool) -> some View {
        Text(label)
            .font(.system(size: 10, weight: .medium))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(active ? Color.accentColor.opacity(0.18) : Color.secondary.opacity(0.12), in: Capsule())
            .foregroundStyle(active ? Color.accentColor : Color.secondary)
    }

    private var statusColor: Color {
        switch model.engineState {
        case .ready: .green
        case .loading: .blue
        case .needsModels: .orange
        case .failed: .red
        }
    }

    private var statusTitle: String {
        switch model.engineState {
        case .ready: model.provider == .coreML ? "CoreML Ready" : "CPU Ready"
        case .loading: "Loading Engine"
        case .needsModels: "Models Needed"
        case .failed: "Engine Error"
        }
    }
}
