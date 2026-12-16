// Compiled against the actual app models by test_worker.py. No SwiftUI or navigator required.
import Foundation

private struct Fixture: Decodable {
    let load: LoadResponse
    let overlay: OverlayResponse
    let pick: PickResponse
    let base: PickResponse
    let landmarks: LandmarksResponse
    let check: LandmarkCheck
    let slices: SlicesResponse
}

@main
struct ContractCheck {
    static func main() async throws {
        let bytes = FileHandle.standardInput.readDataToEndOfFile()
        let fixture = try JSONDecoder().decode(Fixture.self, from: bytes)
        let mesh = try await MeshBundle.load(fixture.load)
        precondition(mesh.skin != nil && mesh.cortex.count == 2)
        let overlay = try await OverlayBuffers.load(fixture.overlay, meshes: mesh)
        let pick = fixture.pick
        try pick.validate(key: fixture.overlay.key, size: 5, threshold: 0.3)
        precondition(pick.unit == "r" && pick.runZ?.isEmpty == true)
        let active = overlay.value(hemisphere: pick.hemisphere!, vertex: pick.vertex!)
        precondition(active == pick.value)
        let grid = GridSettings(size: 5, spacing: 6, angle: 37)
        let axes = grid.rotatedAxes(fixture.base.axes, from: 0, angleSign: fixture.base.angleSign!)
        let points = grid.points(center: pick.ras, axes: axes)
        for (actual, expected) in zip(points, pick.gridPoints) {
            for (a, b) in zip(actual.ras, expected.ras) { precondition(abs(a-b) < 1e-6) }
        }
        precondition(fixture.slices.planes.count == 3)
        precondition(fixture.slices.ijk == pick.ijk)
        let names = fixture.load.landmarkNames!
        precondition(LandmarkEntry.defaultNames == names)
        precondition(fixture.landmarks.landmarks.map(\.name) == names)
        var rows = fixture.landmarks.landmarks
        for index in rows.indices {
            precondition(rows[index].verified == false && rows[index].status == "proposed")
            precondition(rows[index].ras?.count == 3)
            rows[index].verified = true
        }
        try fixture.check.validate()
        let target = TargetPlan(name: "Swift FC", key: fixture.overlay.key, threshold: 0.3, pick: pick,
                                allowBelowThreshold: false, grid: grid, validatedGrid: grid)
        let request = ExportRequestPayload(t1_sha256: fixture.load.t1Sha256,
                                           targets: [target.payload], landmarks: rows)
        FileHandle.standardOutput.write(try JSONEncoder().encode(request))
    }
}
