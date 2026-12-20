// swift-tools-version: 6.0
import PackageDescription

// Swift 6 language mode enables complete strict concurrency checking.
let package = Package(
    name: "fMRIPipeline",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "fMRIPipeline", targets: ["fMRIPipeline"]),
    ],
    targets: [
        .executableTarget(
            name: "fMRIPipeline",
            path: "Sources/fMRIPipeline"
        ),
        .testTarget(
            name: "fMRIPipelineTests",
            dependencies: ["fMRIPipeline"],
            path: "Tests/fMRIPipelineTests"
        ),
    ]
)
