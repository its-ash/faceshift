import AppKit
import FaceShiftCore
import SwiftUI

@main
struct FaceShiftApp: App {
    @State private var model = AppModel()

    var body: some Scene {
        WindowGroup("FaceShift") {
            ContentView(model: model)
                .frame(minWidth: 980, minHeight: 640)
                .task {
                    await model.bootstrap()
                }
        }
        .defaultSize(width: 1220, height: 780)
        .commands {
            CommandGroup(after: .newItem) {
                Button("Open Video…") {
                    model.selectedTab = .video
                    model.openVideoFromPanel()
                }
                .keyboardShortcut("o", modifiers: [.command])

                Button("Import Face Photo…") {
                    model.importSourceFaceFromPanel()
                }
                .keyboardShortcut("f", modifiers: [.command, .shift])

                Divider()

                Button(model.isCameraRunning ? "Stop Live Camera" : "Start Live Camera") {
                    Task { await model.toggleCamera() }
                }
                .keyboardShortcut("l", modifiers: [.command])
            }
        }

        Window("Clean Feed", id: "clean-feed") {
            CleanFeedWindowView(model: model)
                .frame(minWidth: 480, minHeight: 270)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 960, height: 540)
    }
}

private struct CleanFeedWindowView: View {
    @Bindable var model: AppModel
    @State private var hovering = false
    @State private var alwaysOnTop = false

    var body: some View {
        ZStack(alignment: .topTrailing) {
            Color.black
            MetalFrameView(broadcaster: model.liveBroadcaster, mirrored: model.liveMirror)
                .ignoresSafeArea()

            if !model.isCameraRunning {
                VStack(spacing: 10) {
                    Image(systemName: "video.slash")
                        .font(.system(size: 32))
                        .foregroundStyle(.secondary)
                    Text("Clean Feed Ready for OBS / Zoom")
                        .font(.headline)
                        .foregroundStyle(.white)
                    Text("Start Live Camera in the main FaceShift window.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            if hovering {
                HStack(spacing: 8) {
                    Button {
                        model.liveMirror.toggle()
                    } label: {
                        Image(systemName: "arrow.left.and.right.righttriangle.left.righttriangle.right")
                    }
                    .help("Toggle horizontal mirror")

                    Button {
                        alwaysOnTop.toggle()
                        setWindowFloating(alwaysOnTop)
                    } label: {
                        Image(systemName: alwaysOnTop ? "pin.fill" : "pin")
                    }
                    .help("Keep Clean Feed window floating on top")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .padding(12)
                .background(.ultraThinMaterial, in: Capsule())
                .padding(14)
            }
        }
        .onHover { hovering = $0 }
    }

    private func setWindowFloating(_ floating: Bool) {
        if let win = NSApp.windows.first(where: { $0.title == "Clean Feed" || $0.identifier?.rawValue == "clean-feed" }) {
            win.level = floating ? .floating : .normal
        }
    }
}
