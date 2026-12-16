// swift-tools-version: 6.0
import PackageDescription

// Swift 6 language mode enables complete strict concurrency checking.
let package = Package(
    name: "fMRIViewer",
    platforms: [.macOS(.v14)],
    products: [.executable(name: "fMRIViewer", targets: ["fMRIViewer"])],
    targets: [.executableTarget(name: "fMRIViewer")]
)
