import Foundation
import simd

private func expectFailure<T>(_ operation: () throws -> T, _ message: String) throws {
    do { _ = try operation() } catch { return }
    throw PlanningError("Expected rejection: \(message)")
}

func checkContracts(_ root: URL, mesh: BinaryMesh, descriptor: MeshDescriptor) throws {
    try expect(mesh.nearestVertex(face: 0, position: [-0.95, -0.95, 0]) == 0, "Nearest triangle vertex")
    try expect(mesh.nearestVertex(face: 1, position: .zero) == nil, "Out-of-range face")
    let short = root.appendingPathComponent("short.bin")
    try Data(count: 11).write(to: short)
    try expectFailure({ try mesh.texcoords(overlayPath: short.path) }, "truncated overlay")
    let badMesh = MeshDescriptor(path: short.path, nVerts: 3, nFaces: 1)
    try expectFailure({ try BinaryMesh.load(badMesh, center: .zero) }, "truncated geometry")
    var badDigest = descriptor
    badDigest.sha256 = "wrong"
    try expectFailure({ try BinaryMesh.load(badDigest, center: .zero) }, "checksum")
    let names = LandmarkEntry.defaultNames
    try expect(names == ["Nasion", "Nose tip", "Left notch above tragus", "Right notch above tragus"], "Canonical landmarks")
    let response = try JSONDecoder().decode(LandmarksResponse.self, from: Data("""
    {"landmarks":[{"name":"Nasion","ras":[0,1,2]},{"name":"Nose tip","ras":null,"status":"unavailable"},
    {"name":"Left tragus","ras":[-60,2,3],"verified":true},{"name":"Right notch above tragus"}]}
    """.utf8))
    var rows = LandmarkEntry.rows()
    rows[0].ras = [10, 20, 30]
    for i in rows.indices { rows[i].propose(from: response.landmarks) }
    try expect(rows[0].ras == [10, 20, 30] && rows[1].ras == nil && rows[2].ras == [-60, 2, 3] &&
               !rows[2].verified && rows[3].ras == nil, "Safe landmark merging")
    let json = Data("""
    {"ras":[-1,2,3],"ijk":[4,5,6],"region":"custom","z":3.9,"in_roi":true,"run_z":{"a":null,"b":2.0},
    "axes":[[1,0,0],[0,1,0],[0,0,1]],"grid_points":[{"i":0,"j":0,"ras":[-1,2,3],"in_roi":true}]}
    """.utf8)
    let task = try JSONDecoder().decode(PickResponse.self, from: json)
    try task.validate(key: "production/test", size: 1, threshold: 3.1)
    try expect(task.runZ?["a"] == .some(nil), "Nullable run value")
    try expectFailure({ try task.validate(key: "rest/legacy", size: 1, threshold: 0.3) }, "task value under a rest key")
    try expect(TargetPlan.uniqueName("  IFG (op) ", region: "custom", existing: ["IFG_op"]) == "IFG_op_2", "Unique safe name")
    try expect(TargetPlan.uniqueName(" ___ ", region: "L-test", existing: []) == "L-test", "Empty name fallback")
    let long = String(repeating: "a", count: 80)
    let other = TargetPlan.uniqueName(long, region: "custom", existing: [long])
    try expect(other != long && other.count == 80, "Unique truncated name")
    let session = StudyContext(root: root, id: StudyID(subject: "D", session: "ses-02"), cache: root)
    let cli = try EngineRequest(id: 5, cmd: "load", args: session.arguments).cli()
    try expect(cli.contains("--anat-session") && cli.contains("ses-02"), "Session in CLI fallback")
    try expect(engineMessage(stderr: Data("noise\nError: reason\nwarning".utf8), fallback: "") == "reason", "Isolate Error line")
    try expect(engineMessage(stderr: Data(), stdout: Data("fallback".utf8), fallback: "") == "fallback", "Read stdout errors")
    try FileManager.default.createDirectory(at: root.appendingPathComponent("draft"), withIntermediateDirectories: false)
    try Data().write(to: root.appendingPathComponent("draft_2.zip"))
    try expect(AppState.availableDirectory(parent: root, base: "draft").lastPathComponent == "draft_3", "No clobber export path")

    let shape = [192, 244, 232]
    let space = try VoxelSpace(shape: shape, affine: [[1, 0, 0, -96], [0, 1, 0, -114], [0, 0, 1, -112], [0, 0, 0, 1]])
    // Hand-check both outer margins, the internal box, flips and all three fixed axes.
    for pane in [CGSize(width: 720, height: 300), CGSize(width: 270, height: 800)] {
        for (x, y, flip) in [(0, 1, true), (0, 2, true), (1, 2, false)] {
            let plane = SlicePlaneInfo(path: "", box: [32, 12, 320, 360], xAxis: x, yAxis: y, flipX: flip)
            let projection = SliceProjection(plane: plane, shape: shape, pixels: CGSize(width: 384, height: 384), pane: pane)!
            let fit = projection.fitRect
            let center = [96, 122, 116]
            try expect(projection.voxel(at: CGPoint(x: 1, y: 1), current: center) == nil, "Outer letterbox")
            try expect(projection.voxel(at: CGPoint(x: fit.minX + 1, y: fit.midY), current: center) == nil, "Inner letterbox")
            let upperLeft = CGPoint(x: fit.minX + fit.width * 32.5 / 384, y: fit.minY + fit.height * 12.5 / 384)
            let first = projection.voxel(at: upperLeft, current: center)!
            try expect(first[x] == (flip ? shape[x] - 1 : 0) && first[y] == shape[y] - 1, "Radiological upper-left")
            for vx in [0, 5, shape[x] / 2, shape[x] - 1] {
                for vy in [0, 7, shape[y] / 2, shape[y] - 1] {
                    var voxel = center
                    voxel[x] = vx
                    voxel[y] = vy
                    let tap = projection.point(for: voxel)!
                    try expect(projection.voxel(at: tap, current: center) == voxel, "Slice round trip")
                    try expect(space.voxel(for: space.ras(for: voxel)!) == voxel, "Scanner affine round trip")
                }
            }
        }
    }
    print("Schema, mesh integrity, threshold provenance, naming and letterboxed slice checks passed")
}

@MainActor
func checkStaleRequests() async throws {
    let state = AppState()
    // Simulate a noncooperative older operation that returns a value even after cancellation.
    state.request(.study, operation: {
        try? await Task.sleep(for: .milliseconds(200))
        return "stale"
    }) { state.selectedTaskID = $0 }
    await Task.yield()
    state.request(.study, operation: { "current" }) { state.selectedTaskID = $0 }
    try await settle(state, "study race")
    try expect(state.selectedTaskID == "current", "Old subject result applied")
    state.request(.preview, operation: {
        try? await Task.sleep(for: .milliseconds(200))
        throw PlanningError("stale error")
    }) { (_: String) in }
    await Task.yield()
    state.cancel(.preview)
    try await Task.sleep(for: .milliseconds(5))
    try expect(state.issues.isEmpty && state.running.isEmpty, "Canceled error leaked into the UI")
}

@MainActor
func checkSurfaceBoundaries(_ root: URL, mesh: BinaryMesh, descriptor: MeshDescriptor) throws {
    // A stack of squares shares its diagonal edge and four corners. Reversed
    // input order plus >8 faces exercises multiple BVH leaves and axial slabs.
    var vertices = [Float](), indices = [UInt32]()
    for z in 0..<9 {
        let first = UInt32(vertices.count / 3)
        let depth = Float(z)
        vertices += [-1, -1, depth, 1, -1, depth, 1, 1, depth, -1, 1, depth]
        indices += [first, first+1, first+2, first, first+2, first+3]
    }
    let bvh = try MeshBVH(vertices: bytes(vertices), indices: bytes(indices),
                          bounds: MeshBVH.Bounds(low: [-1,-1,0], high: [1,1,8]))
    var checks = 0
    for eye: SIMD3<Double> in [[0,0,12], [3,-4,14], [-8.5,7,11.25]] {
        for i in -100...100 {
            let x = Double(i) / 100
            let p = SIMD3<Double>(x, x, 8)
            let ray = SurfaceRay(origin: eye, direction: p - eye)
            guard let hit = bvh.intersect(ray) else { throw PlanningError("Shared-edge hole at \(p)") }
            try expect(hit.face >= 16 && simd_distance(hit.point, p) < 1e-10, "Ray leaked through a seam")
            checks += 1
        }
    }
    let axial = SurfaceRay(origin: [0,0,10], direction: [0,0,-1], minimum: 2.5, maximum: 4)
    let miss = SurfaceRay(origin: [1.01,0,10], direction: [0,0,-1])
    try expect(bvh.intersect(axial)?.point.z == 7 && bvh.intersect(miss) == nil, "Ray clipping or parallel slabs")
    try expect(bvh.intersect(axial, until: 2.75) == nil, "More distant mesh eclipsed an existing hit")
    let mask = root.appendingPathComponent("truncated-mask.bin")
    try Data([1,2]).write(to: mask)
    var bad = descriptor
    bad.flagsPath = mask.path
    try expectFailure({ try BinaryMesh.load(bad, center: .zero) }, "truncated per-vertex flags")
    let overlay = root.appendingPathComponent("overlay.bin")
    try expectFailure({ try mesh.texcoords(overlayPath: overlay.path, noDataPath: mask.path) }, "truncated no-data mask")
    try Data([0,2,0]).write(to: mask)
    let wall = try BinaryMesh.load(bad, center: .zero)
    let state = AppState()
    state.meshes = MeshBundle(cortex: ["L": wall], skin: nil, center: [0,0,0], skinError: nil)
    state.setMeasuring(true)
    let endpoint = MeshIntersection(t: 1, face: 0, point: [0.85,-0.96,0], vertex: 1)
    state.measure(endpoint, side: "L")
    try expect(state.endpoints.isEmpty, "Medial wall cannot be a measurement endpoint")
    state.measure(MeshIntersection(t: 1, face: 0, point: [-0.85,-0.96,0], vertex: 0), side: "L")
    try expect(state.endpoints.count == 1, "Non-medial measurement rejected")
    state.setMeasuring(false)
    try expect(state.endpoints.isEmpty, "Incomplete measurement survived cancellation")
    print("\(checks) seam and corner hits, clipping, malformed masks and medial-wall rejection passed")
}
