import AppKit
import Foundation

func expect(_ condition: Bool, _ message: String) throws {
    if !condition { throw PlanningError("Check failed: \(message)") }
}

func bytes<T>(_ values: [T]) -> Data { values.withUnsafeBytes { Data($0) } }

@main
struct CheckMain {
    @MainActor
    static func main() async {
        do {
            _ = NSApplication.shared
            NSApp.setActivationPolicy(.prohibited)
            let root = FileManager.default.temporaryDirectory.appendingPathComponent("fMRIViewerCheck-\(UUID())", isDirectory: true)
            try AppState.makePrivateDirectory(root)
            defer { try? FileManager.default.removeItem(at: root) }
            let descriptor = MeshDescriptor(path: root.appendingPathComponent("mesh_L.bin").path, nVerts: 3, nFaces: 1)
            var data = bytes([UInt32(3), 1])
            data += bytes([Float(-1), -1, 0, 1, -1, 0, 0, 1, 0])
            data += bytes([Float(0), 0, 1, 0, 0, 1, 0, 0, 1])
            data += bytes([Int32(0), 1, 2])
            let meshURL = URL(fileURLWithPath: descriptor.path)
            try data.write(to: meshURL)
            _ = try BinaryMesh.load(descriptor, center: .zero, skin: true)
            data += bytes([Float(0.5), 0.5, 0.5])
            data += bytes([Int32(1), 2, 3])
            try data.write(to: meshURL)
            _ = try BinaryMesh.load(descriptor, center: .zero, skin: true)
            let mesh = try BinaryMesh.load(descriptor, center: .zero)
            let ov = root.appendingPathComponent("overlay.bin")
            try bytes([Float(5), 5, 5]).write(to: ov)
            let texcoords = try mesh.texcoords(overlayPath: ov.path)
            try checkContracts(root, mesh: mesh, descriptor: descriptor)
            try checkExportOptions()
            try checkLandmarkFeedback()
            try checkGyrusAlignment(root)
            try checkSurfaceBoundaries(root, mesh: mesh, descriptor: descriptor)
            try await checkStaleRequests()
            try await checkPlanState(root)
            try await checkWorker(root)
            try checkRendering(mesh, overlay: texcoords, root: root)
            if CommandLine.arguments.contains("--integration") { try await checkIntegration(root) }
            print("All Swift checks passed.")
        } catch {
            print(error.localizedDescription)
            exit(1)
        }
    }
}
