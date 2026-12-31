// swift-tools-version: 6.0
import Foundation
import PackageDescription

let packageDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let ffiDir = packageDir.deletingLastPathComponent().appendingPathComponent("target/ffi").path

let package = Package(
    name: "FaceShift",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "FaceShiftCore", targets: ["FaceShiftCore"]),
        .executable(name: "FaceShift", targets: ["FaceShift"]),
    ],
    targets: [
        .target(
            name: "CFaceShift",
            path: "Sources/CFaceShift",
            publicHeadersPath: "include"
        ),
        .target(
            name: "CSyphon",
            path: "Sources/CSyphon",
            exclude: ["License.txt"],
            publicHeadersPath: "include",
            cSettings: [
                .headerSearchPath("."),
                .define("SYPHONLOG(...)", to: "do {} while (0)"),
            ],
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("IOSurface"),
                .linkedFramework("Foundation"),
                .linkedFramework("CoreFoundation"),
            ]
        ),
        .target(
            name: "FaceShiftCore",
            dependencies: ["CFaceShift", "CSyphon"],
            path: "Sources/FaceShiftCore",
            linkerSettings: [
                .unsafeFlags([
                    "-L\(ffiDir)",
                    "-lfaceshift_engine",
                    "-Xlinker", "-rpath", "-Xlinker", "@executable_path/../Frameworks",
                    "-Xlinker", "-rpath", "-Xlinker", ffiDir,
                ]),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalKit"),
                .linkedFramework("AppKit"),
            ]
        ),
        .executableTarget(
            name: "FaceShift",
            dependencies: ["FaceShiftCore"],
            path: "Sources/FaceShift"
        ),
        .testTarget(
            name: "FaceShiftTests",
            dependencies: ["FaceShiftCore"],
            path: "Tests/FaceShiftTests"
        ),
    ]
)
