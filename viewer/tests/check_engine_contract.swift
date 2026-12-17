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
        precondition(fixture.slices.planes.map(\.flipX) == [true, true, false])
        let decoder = JSONDecoder()
        let plane = #"{"path":"test","box":[],"axes":[0,1],"labels":["R","L"]}"#
        let inferred = try decoder.decode(SlicePlaneInfo.self, from: Data(plane.utf8))
        precondition(inferred.flipX)
        for invalid in [#"{"path":"test","box":[],"axes":[0,1]}"#,
                        #"{"path":"test","box":[],"axes":[0,1],"labels":["R","L"],"flip_x":false}"#] {
            precondition((try? decoder.decode(SlicePlaneInfo.self, from: Data(invalid.utf8))) == nil)
        }
        let legacy = try JSONSerialization.jsonObject(with: bytes) as! [String: Any]
        var slices = legacy["slices"] as! [String: Any]
        var views = [String: [String: Any]]()
        for key in ["axial", "coronal", "sagittal"] {
            var meta = slices[key] as! [String: Any]
            slices[key] = meta.removeValue(forKey: "path")
            let axes = meta.removeValue(forKey: "axes") as! [Int]
            meta["x_axis"] = axes[0]
            meta["y_axis"] = axes[1]
            meta["flip_x"] = nil
            views[key] = meta
        }
        slices["views"] = views
        let old = try decoder.decode(SlicesResponse.self, from: JSONSerialization.data(withJSONObject: slices))
        precondition(old.planes == fixture.slices.planes)
        let reading = #"{"hemisphere":"L","vertex":2,"ras":[0,0,0],"medial_wall":false,"weak_signal":false,"values":[],"rest_no_data":false,"surface_runs":1,"runs":3}"#
        let inspection = try decoder.decode(Inspection.self, from: Data(reading.utf8))
        precondition(inspection.surfaceRuns == 1 && inspection.runs == 3)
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
