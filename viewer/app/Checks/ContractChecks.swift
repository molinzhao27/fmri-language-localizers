import Foundation
import simd

private func expectFailure<T>(_ operation: () throws -> T, _ message: String) throws {
    do { _ = try operation() } catch { return }
    throw PlanningError("Expected rejection: \(message)")
}

@MainActor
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
    try expect(task.curved == nil && task.trajectory == nil && task.scalpRAS == nil && task.gridPoints[0].axes == nil,
               "Legacy picks may omit all trajectory fields")
    try expect(task.inLesion == nil && task.gridPoints[0].distanceToLesionMm == nil, "Legacy lesion fields")
    let load = try JSONDecoder().decode(LoadResponse.self, from: Data("""
    {"subject":"D","t1_sha256":"hash","t1_shape":[3,3,3],"affine":[],"center_ras":[0,0,0],
     "meshes":{"L":{"path":"test","n_verts":3,"n_faces":1,"lesion_path":"mask.bin"}},
     "tasks":[],"has_v21_template":false,"has_lesion":true,"lesion":{"source":"reviewed","volume_cm3":9.5,
     "small_lesion_lt20cm3":true,"very_small_lesion_lt10cm3":true,"caution_flags":["review"]}}
    """.utf8))
    try expect(load.hasLesion == true && load.lesion?.source == "reviewed" && load.lesion?.volumeCm3 == 9.5 &&
               load.lesion?.verySmallLesion == true && load.meshes["L"]?.lesionPath == "mask.bin", "Lesion metadata")
    // InspectResponse / Inspection decodes optional lesion fields and stays compatible when absent or null.
    let inspectInside = try JSONDecoder().decode(InspectResponse.self, from: Data("""
    {"hemisphere":"L","vertex":0,"ras":[-1,-1,0],"region":"L-IFG","medial_wall":false,"weak_signal":false,
     "values":[{"version":"block","label":"Block GLS · surface","value":4.5,"no_data":false}],
     "rest_r":null,"rest_no_data":false,"myelin":null,"in_lesion":true,"distance_to_lesion_mm":0.0}
    """.utf8))
    let inspectNear = try JSONDecoder().decode(InspectResponse.self, from: Data("""
    {"hemisphere":"L","vertex":0,"ras":[-1,-1,0],"region":"L-IFG","medial_wall":false,"weak_signal":false,
     "values":[],"rest_r":null,"rest_no_data":false,"myelin":null,"in_lesion":false,"distance_to_lesion_mm":3.75}
    """.utf8))
    let inspectNull = try JSONDecoder().decode(InspectResponse.self, from: Data("""
    {"hemisphere":"L","vertex":0,"ras":[-1,-1,0],"region":null,"medial_wall":false,"weak_signal":false,
     "values":[],"rest_r":null,"rest_no_data":false,"myelin":null,"in_lesion":null,"distance_to_lesion_mm":null}
    """.utf8))
    let inspectLegacy = try JSONDecoder().decode(InspectResponse.self, from: Data("""
    {"hemisphere":"L","vertex":0,"ras":[-1,-1,0],"region":null,"medial_wall":false,"weak_signal":false,
     "values":[],"rest_r":null,"rest_no_data":false,"myelin":null}
    """.utf8))
    try expect(inspectInside.inLesion == true && inspectInside.distanceToLesionMm == 0.0 &&
               inspectNear.inLesion == false && inspectNear.distanceToLesionMm == 3.75 &&
               inspectNull.inLesion == nil && inspectNull.distanceToLesionMm == nil &&
               inspectLegacy.inLesion == nil && inspectLegacy.distanceToLesionMm == nil,
               "InspectResponse optional in_lesion and distance_to_lesion_mm decoding")
    let readoutState = AppState()
    readoutState.meshes = MeshBundle(cortex: ["L": mesh], skin: nil, center: [0, 0, 0], skinError: nil)
    readoutState.selection = SurfaceSelection(hemisphere: "L", vertex: 0, point: [-1, -1, 0])
    readoutState.inspection = inspectInside
    readoutState.inspectionSign = -1
    try expect(readoutState.readout?.inLesion == true && readoutState.readout?.distanceToLesionMm == 0.0 &&
               readoutState.readout?.values.first?.value == -4.5,
               "AppState.readout sign flip must preserve lesion inspection metadata")
    // flags and lesionMask are copied into owned Data rather than retaining mmap'd descriptors into study.cache.
    let ownedFlags = root.appendingPathComponent("owned-flags.bin")
    let ownedLesion = root.appendingPathComponent("owned-lesion.bin")
    try Data([0, 2, 1]).write(to: ownedFlags)
    try Data([1, 0, 1]).write(to: ownedLesion)
    var ownedDesc = descriptor
    ownedDesc.flagsPath = ownedFlags.path
    ownedDesc.lesionPath = ownedLesion.path
    let ownedMesh = try BinaryMesh.load(ownedDesc, center: .zero)
    try Data([0, 0, 0]).write(to: ownedFlags)
    try Data([0, 0, 0]).write(to: ownedLesion)
    try FileManager.default.removeItem(at: ownedFlags)
    try FileManager.default.removeItem(at: ownedLesion)
    try expect(Array(ownedMesh.flags) == [0, 2, 1] && Array(ownedMesh.lesionMask ?? Data()) == [1, 0, 1],
               "BinaryMesh flags and lesionMask must be owned copies independent of study.cache files")
    try expect(try EngineArgument.flag(false).cli(key: "show_lesion") == ["--no-show-lesion"], "Hide lesion in CLI")
    var invalidMask = descriptor
    invalidMask.lesionPath = short.path
    try expectFailure({ try BinaryMesh.load(invalidMask, center: .zero) }, "truncated lesion mask")
    try Data([1,0,2]).write(to: short)
    try expectFailure({ try BinaryMesh.load(invalidMask, center: .zero) }, "nonbinary lesion mask")
    try checkTrajectoryContracts(legacy: task)
    try checkLesionPreviewContracts(root, mesh: mesh)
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
private func checkTrajectoryContracts(legacy: PickResponse) throws {
    let key = "production/test"
    let grid = GridSettings(size: 5)
    let center = SIMD3<Double>(-1, 2, 3)
    let basis: [[Double]] = [[1,0,0], [0,1,0], [0,0,1]]
    var nodes = [[String: Any]]()
    for j in -2...2 {
        for i in -2...2 {
            let point = center + SIMD3(Double(i * 10), Double(j * 10), -0.6 * Double(i * i + j * j))
            let normal = simd_normalize(SIMD3(Double(i) / 10, Double(j) / 10, 1))
            let x = simd_normalize(simd_cross(SIMD3(0, 1, 0), normal))
            let axes = [x.array, simd_cross(normal, x).array, normal.array]
            nodes.append(["i": i, "j": j, "ras": point.array, "axes": axes, "in_roi": i == 0,
                          "scalp_ras": (point + 18.5 * normal).array, "depth_mm": 18.5])
        }
    }
    nodes[0]["distance_to_lesion_mm"] = 5.0
    nodes[0]["in_lesion"] = false
    // Use noncanonical wire order to exercise adjacency by index.
    let object: [String: Any] = ["in_lesion": false, "distance_to_lesion_mm": 12, "ras": center.array, "ijk": [4,5,6], "region": "custom", "z": 3.9,
                                 "in_roi": true, "axes": basis, "axes_method": "scalp_normal",
                                 "curved": true, "trajectory": true, "trajectory_method": "scalp_normal",
                                 "scalp_ras": [-1,2,21.5], "depth_mm": 18.5, "grid_points": Array(nodes.reversed())]
    let pick = try JSONDecoder().decode(PickResponse.self, from: JSONSerialization.data(withJSONObject: object))
    try pick.validate(key: key, size: grid.size, threshold: 3.1)
    var incomplete = object
    nodes[0]["axes"] = [[0,0,1]]
    incomplete["grid_points"] = nodes
    let invalid = try JSONDecoder().decode(PickResponse.self, from: JSONSerialization.data(withJSONObject: incomplete))
    try expectFailure({ try invalid.validate(key: key, size: 5, threshold: 3.1) }, "incomplete per-node frame")
    nodes[0].removeValue(forKey: "axes")
    incomplete["grid_points"] = nodes
    let missing = try JSONDecoder().decode(PickResponse.self, from: JSONSerialization.data(withJSONObject: incomplete))
    try missing.validate(key: key, size: 5, threshold: 3.1)
    try expect(missing.gridPoints[0].axes == nil, "Optional per-node frame")
    nodes[0] = nodes[1]
    incomplete["grid_points"] = nodes
    let duplicate = try JSONDecoder().decode(PickResponse.self, from: JSONSerialization.data(withJSONObject: incomplete))
    try expectFailure({ try duplicate.validate(key: key, size: 5, threshold: 3.1) }, "duplicate grid index")
    let corner = pick.gridPoints[0]
    try expect(pick.curved == true && pick.trajectory == true && pick.trajectoryMethod == "scalp_normal" &&
               pick.scalpRAS == [-1,2,21.5] && pick.validDepthMM == 18.5 && corner.depthMM == 18.5 &&
               corner.axes?.isFrame == true && corner.scalpRAS?.isPoint == true &&
               corner.axes?[2] != pick.axes[2], "Center and per-node trajectory schema")
    var target = TargetPlan(name: "Test", key: key, threshold: 3.1, pick: pick, allowBelowThreshold: false,
                            grid: grid, validatedGrid: grid, surfaceAnchor: [-1, 2, 4])
    try expect(pick.inLesion == false && pick.distanceToLesionMm == 12 &&
               pick.gridPoints.last?.distanceToLesionMm == 5 && target.lesionWarning == "Grid within 5 mm of lesion",
               "Perilesional grid badge at inclusive boundary")
    let payload = try JSONSerialization.jsonObject(with: JSONEncoder().encode(target.payload)) as? [String: Any]
    try expect(payload?["curved"] as? Bool == true && payload?["trajectory"] as? Bool == true &&
               payload?["ras"] as? [Double] == center.array, "Curved trajectory export uses the validated target")
    try checkTrajectoryScene(target, legacy: legacy)
    target.grid.angle = 90
    let rotated = target.points[0]
    try expect(simd_distance(target.axes[1].vector, [-1, 0, 0]) < 1e-10 && target.axes[2] == basis[2] &&
               simd_distance(rotated.ras.vector - center, [-20, 20, -4.8]) < 1e-10 &&
               abs(rotated.axes![2][0] + corner.axes![2][1]) < 1e-10 && rotated.inROI == nil, "Local curved rotation")
    target.grid.spacing = 5
    try expect(simd_distance(target.points[0].ras.vector - center, [-10, 10, -2.4]) < 1e-10 &&
               target.pick.gridPoints[0] == corner, "Local spacing preview preserves the validated nodes")
    target.grid.curved = false
    try expect(target.points.allSatisfy { $0.ras[2] == center.z } && !target.payload.curved, "Flat local preview")
    let marker = try JSONDecoder().decode(PickResponse.self, from: Data("""
    {"ras":[-1,2,3],"ijk":[4,5,6],"region":"custom","z":3.9,"in_roi":true,"axes_method":"unoriented_marker",
    "axes":[[1,0,0],[0,1,0],[0,0,1]],"grid_points":[{"i":0,"j":0,"ras":[-1,2,3]}]}
    """.utf8))
    target.pick = marker
    target.grid = GridSettings(size: 1)
    target.validatedGrid = target.grid
    try expect(!marker.isOriented && !target.payload.curved && !target.payload.trajectory, "Unoriented marker export")
    let flat = EngineRequest(id: 1, cmd: "pick", args: ["curved": .flag(false), "trajectory": .flag(true)])
    let wire = try JSONSerialization.jsonObject(with: flat.line()) as? [String: Any]
    let flags = wire?["args"] as? [String: Bool]
    try expect(try flat.cli() == ["pick", "--trajectory"] && flags == ["curved": false, "trajectory": true],
               "CLI omits a false flag while worker JSON preserves it")
    try expect(try EngineArgument.flag(true).cli(key: "curved") == ["--curved"], "Curved CLI flag")
}

@MainActor
private func checkLesionPreviewContracts(_ root: URL, mesh: BinaryMesh) throws {
    let key = "production/test"
    let ovPath = root.appendingPathComponent("lesion-preview-overlay.bin")
    try bytes([Float(5), 5, 5]).write(to: ovPath)
    let ovInfo = try JSONDecoder().decode(OverlayResponse.self, from: Data("""
    {"key":"\(key)","kind":"task","unit":"z","default_threshold":3.1,"max":10,"overlay_L":"\(ovPath.path)"}
    """.utf8))
    let meshes = MeshBundle(cortex: ["L": mesh], skin: nil, center: [0, 0, 0], skinError: nil)
    let overlay = OverlayBuffers(info: ovInfo, texcoords: ["L": try mesh.texcoords(overlayPath: ovPath.path)])

    func makePick(z: Double = 4.2, inROI: Bool = true, inLesion: Bool? = false, distance: Any? = 12.0,
                  decoder: JSONDecoder = JSONDecoder()) throws -> PickResponse {
        var node: [String: Any] = ["i": 0, "j": 0, "ras": [-1, 2, 3], "in_roi": inROI]
        var obj: [String: Any] = [
            "ras": [-1, 2, 3], "ijk": [95, 116, 115], "region": "L-IFG", "z": z, "in_roi": inROI,
            "axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "curved": false, "trajectory": true,
        ]
        if let inLesion {
            obj["in_lesion"] = inLesion
            node["in_lesion"] = inLesion
        }
        if let distance {
            obj["distance_to_lesion_mm"] = distance
            node["distance_to_lesion_mm"] = distance
        }
        obj["grid_points"] = [node]
        return try decoder.decode(PickResponse.self, from: JSONSerialization.data(withJSONObject: obj))
    }

    // Distance boundary and NaN checks on PickResponse helpers.
    let lenient = JSONDecoder()
    lenient.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "Infinity",
                                                                    negativeInfinity: "-Infinity", nan: "NaN")
    let legacy = try makePick(inLesion: nil, distance: nil)
    let safe = try makePick(inLesion: false, distance: 5.01)
    let boundary = try makePick(inLesion: false, distance: 5.0)
    let inside = try makePick(inLesion: true, distance: 0.0)
    let insideNilDist = try makePick(inLesion: true, distance: nil)
    let zeroDist = try makePick(inLesion: false, distance: 0.0)
    let nanDist = try makePick(inLesion: false, distance: "NaN", decoder: lenient)
    try expect(!legacy.hasLesionProximity && !safe.hasLesionProximity && !nanDist.hasLesionProximity &&
               nanDist.minLesionDistanceMm == nil && legacy.lesionWarning == nil && safe.lesionWarning == nil,
               "Legacy, >5 mm and NaN distances must not trigger lesion confirmation")
    try expect(boundary.hasLesionProximity && boundary.needsLesionConfirmation && !boundary.intersectsLesion &&
               boundary.lesionWarning == "Target within 5 mm of lesion (5.0 mm)",
               "Inclusive 5.0 mm boundary must require lesion confirmation")
    try expect(inside.isCenterInsideLesion && inside.intersectsLesion && inside.needsLesionConfirmation &&
               inside.lesionWarning == "Target inside lesion" &&
               insideNilDist.isCenterInsideLesion && insideNilDist.needsLesionConfirmation &&
               zeroDist.isCenterInsideLesion && zeroDist.needsLesionConfirmation,
               "Targets inside lesion must require lesion confirmation")

    // AppState.addPreviewTarget confirmation gates: safe, lesion-only, and combined control+lesion.
    let state = AppState()
    state.loaded = try JSONDecoder().decode(LoadResponse.self, from: Data("""
    {"subject":"D","t1_sha256":"hash","t1_shape":[192,244,232],
     "affine":[[1,0,0,-96],[0,1,0,-114],[0,0,1,-112],[0,0,0,1]],"center_ras":[0,0,0],"meshes":{},
     "tasks":[],"has_v21_template":false}
    """.utf8))
    state.study = StudyContext(root: root, id: StudyID(subject: "D", session: nil), cache: root)
    state.meshes = meshes
    state.overlay = overlay
    state.selectedContrastKey = key
    state.threshold = 3.1
    state.setTMSMode(true)

    let hit = SurfaceHit(ras: [-1, 2, 3], hemisphere: "L", vertex: 0, value: 4.2)

    // 1) Safe point adds directly without confirmation.
    state.preview = PickPreview(hit: hit, key: key, threshold: 3.1, pick: safe)
    state.addPreviewTarget(size: 1)
    try expect(state.targets.count == 1 && state.overrideSize == nil &&
               !state.targets[0].confirmedLesion && !state.targets[0].allowBelowThreshold &&
               state.targets[0].payload.allow_lesion_proximity == nil,
               "Safe target should add directly without lesion confirmation")

    // 2) Lesion-only point requires explicit confirmedLesion.
    state.preview = PickPreview(hit: hit, key: key, threshold: 3.1, pick: inside)
    try expect(state.preview?.lesionWarning == "Target inside lesion" &&
               state.preview?.needsLesionConfirmation == true && state.preview?.isInsideLesion == true,
               "PreviewHUD metadata for lesion-overlapping pick")
    state.addPreviewTarget(size: 1)
    try expect(state.targets.count == 1 && state.overrideSize == 1,
               "Lesion-overlapping target must not be added without confirmation")
    state.addPreviewTarget(size: 1, confirmedControl: true)
    try expect(state.targets.count == 1 && state.overrideSize == 1,
               "confirmedControl alone must not bypass lesion confirmation")
    state.addPreviewTarget(size: 1, confirmedLesion: true)
    try expect(state.targets.count == 2 && state.overrideSize == nil &&
               state.targets[1].confirmedLesion && !state.targets[1].allowBelowThreshold &&
               state.targets[1].payload.allow_lesion_proximity == true,
               "Confirming lesion proximity adds the target and sets allow_lesion_proximity")

    // 3) Combined below-threshold control + perilesional target requires BOTH confirmations.
    let both = try makePick(z: 1.5, inROI: false, inLesion: false, distance: 2.4)
    state.preview = PickPreview(hit: hit, key: key, threshold: 3.1, pick: both)
    state.addPreviewTarget(size: 1)
    try expect(state.targets.count == 2 && state.overrideSize == 1,
               "Combined control+lesion target must open confirmation")
    state.addPreviewTarget(size: 1, confirmedControl: true)
    try expect(state.targets.count == 2 && state.overrideSize == 1,
               "Control confirmation alone must not add a combined control+lesion target")
    state.addPreviewTarget(size: 1, confirmedLesion: true)
    try expect(state.targets.count == 2 && state.overrideSize == 1,
               "Lesion confirmation alone must not add a combined control+lesion target")
    state.addPreviewTarget(size: 1, confirmedControl: true, confirmedLesion: true)
    try expect(state.targets.count == 3 && state.overrideSize == nil &&
               state.targets[2].allowBelowThreshold && state.targets[2].confirmedLesion &&
               state.targets[2].payload.allow_below_threshold &&
               state.targets[2].payload.allow_lesion_proximity == true,
               "Confirming both control and lesion adds the target with both flags set")
    print("Lesion preview confirmation, distance boundaries and combined control+lesion checks passed")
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
