import AppKit
import Foundation
import simd

private struct ExportedPlan: Decodable {
    struct Target: Decodable, Equatable {
        let annotation_type: String
        let ras: [Double]
        let axes: [[Double]]
        let scalp_ras: [Double]?
        let depth_mm: Double?
    }
    struct Grid: Decodable, Equatable {
        let curved: Bool
        let nodes: [GridPoint]
    }
    struct Overlay: Decodable, Equatable {
        let file, name, kind: String
        let min, max: Double
    }
    struct Landmark: Decodable {
        let name: String
        let ras: [Double]
        let verified: Bool
    }
    struct Reconstruction: Decodable {
        let name, kind, frame, geometry_sha256, rrmesh_sha256: String
        let should_blend: Bool
    }
    let images: [String: String]
    let reconstructions: [Reconstruction]?
    let overlays: [Overlay]
    let landmarks: [Landmark]
    let warnings: [String]
    let targets: [Target]
    let grids: [Grid]
}

// The pose groups of one exported trajectory target in plan.json. They are kept apart from
// ExportedPlan.Target, whose equality compares the native export with the images-only export.
private struct ExportedGyrusPlan: Decodable {
    struct Target: Decodable {
        let ras: [Double]
        let axes: [[Double]]
        let scalp_ras: [Double]?
        let depth_mm: Double?
        let trajectory_method: String?
        let trajectory_version: String?
        let contact_status: String?
        let tilt_deg: Double?
        let angle_mode: String?
        let input_coil_angle: Double?
        let coil_angle: Double?
        let gyrus_angle: Double?
        let alignment_method: String?
        let alignment_status: String?
        let hemisphere: String?
        let surface_vertex: Int?
    }
    let targets: [Target]
    let warnings: [String]
}

// The engine writes every digest as 64 lowercase hexadecimal characters.
private func isSHA256(_ value: String) -> Bool {
    value.utf8.count == 64 && value.utf8.allSatisfy { (0x30...0x39).contains($0) || (0x61...0x66).contains($0) }
}

// Each export must keep the reviewed landmarks in request order, verified and at the coordinates that were sent.
private func checkLandmarks(_ saved: [ExportedPlan.Landmark], expected: [LandmarkDTO], _ label: String) throws {
    try expect(saved.map(\.name) == expected.map(\.name), "\(label) plan.json landmark names or count differ from the request")
    for (mark, sent) in zip(saved, expected) {
        let ras = sent.ras ?? []
        try expect(mark.verified && mark.ras.isPoint && ras.isPoint && simd_distance(mark.ras.vector, ras.vector) < 1e-6,
                   "\(label) plan.json moved landmark \(mark.name) or dropped its verification")
    }
}

// The demo provides both hemispheres, measured midthickness and a full-head T1.
private func checkNativeExport(_ project: ExportResponse, matching imagesOnly: ExportedPlan,
                               landmarks expected: [LandmarkDTO]) throws {
    try expect(AppState.exportModeIssue(project, imagesOnly: false) == nil &&
               AppState.exportModeIssue(project, imagesOnly: true) != nil,
               "Export mode check must accept the native result and reject it as images only")
    let folder = URL(fileURLWithPath: project.folder)
    let draft = folder.appendingPathComponent("DRAFT.bsproj")
    let file = try draft.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
    try expect(project.hasBsproj && file.isRegularFile == true && (file.fileSize ?? 0) > 0,
               "Missing or empty Brainsight 2.5 draft")
    let data = try Data(contentsOf: folder.appendingPathComponent("plan.json"))
    let plan = try JSONDecoder().decode(ExportedPlan.self, from: data)
    try expect(plan.targets == imagesOnly.targets && plan.grids == imagesOnly.grids &&
               !plan.images.isEmpty && plan.images == imagesOnly.images &&
               plan.images.keys.allSatisfy { $0.hasSuffix(".nii") },
               "Native export changed target poses, grid nodes or NIfTI images")
    try expect(plan.overlays == imagesOnly.overlays, "Native export changed overlay files, kinds or display ranges")
    try expect(project.summary.landmarks == expected.count, "Native export summary landmark count")
    try checkLandmarks(plan.landmarks, expected: expected, "Native")
    // Native plans append reconstruction availability warnings after the warnings both formats share.
    try expect(plan.warnings.starts(with: imagesOnly.warnings) && project.warnings == plan.warnings,
               "Native warnings differ from the images-only export or from their plan.json")
    let kinds = ["FreeSurfer Midthickness": "cortex_midthickness", "FreeSurfer Pial": "cortex_pial", "Skin": "skin"]
    let surfaces = plan.reconstructions ?? []
    let names = surfaces.map(\.name).sorted()
    try expect(names == kinds.keys.sorted(), "Incomplete demo reconstructions in plan.json")
    for surface in surfaces {
        try expect(surface.kind == kinds[surface.name] && surface.frame == "scanner_ras" &&
                   surface.should_blend == (surface.kind != "skin") && isSHA256(surface.geometry_sha256) &&
                   isSHA256(surface.rrmesh_sha256) && surface.geometry_sha256 != surface.rrmesh_sha256,
                   "Invalid reconstruction metadata or digests for \(surface.name)")
    }
    if let reported = project.reconstructions {
        try expect(reported.sorted() == names, "Exported reconstruction names differ from plan.json")
    }
}

@MainActor
func settle(_ state: AppState, _ name: String, allowIssue: Bool = false) async throws {
    let clock = ContinuousClock()
    let end = clock.now + .seconds(90)
    while !state.running.isEmpty {
        try expect(clock.now < end, "\(name) timed out \(state.running)")
        try await Task.sleep(for: .milliseconds(8))
    }
    if let error = state.panelError { throw PlanningError("\(name) · \(error.message)") }
    if !allowIssue, let issue = state.issues.last { throw PlanningError("\(name) · \(issue.text)") }
}

func elapsedMS(_ duration: Duration) -> Double {
    let parts = duration.components
    return 1000 * Double(parts.seconds) + Double(parts.attoseconds) / 1e15
}

@MainActor
func checkIntegration(_ root: URL) async throws {
    let install: EngineInstallation
    if let path = ProcessInfo.processInfo.environment["CHECK_BUNDLE"] {
        let bundle = URL(fileURLWithPath: path)
        let info = try Data(contentsOf: bundle.appendingPathComponent("Contents/Info.plist"))
        let plist = try PropertyListSerialization.propertyList(from: info, options: [], format: nil) as! [String: Any]
        guard let python = (plist["FMRIViewerPythonPath"] ?? plist["BSPythonPath"]) as? String,
              plist["FMRIViewerDefaultDerivatives"] as? String != nil,
              plist["CFBundleIdentifier"] as? String == "com.molinzhao.fmri-viewer",
              plist["CFBundleExecutable"] as? String == "fMRIViewer",
              plist["CFBundleDisplayName"] as? String == "fMRIViewer" else {
            throw PlanningError("Invalid fMRIViewer bundle metadata")
        }
        install = EngineInstallation(python: URL(fileURLWithPath: python),
                                     script: bundle.appendingPathComponent("Contents/Resources/engine/brainsight_surface.py"))
    } else {
        install = try EngineInstallation.resolve()
    }
    print("Engine", install.script.path)
    let bridge = EngineBridge(installation: install)
    let state = AppState(bridge: bridge, cache: root)
    defer { state.closeStudy() }
    let empty = root.appendingPathComponent("empty/derivatives")
    try AppState.makePrivateDirectory(empty)
    state.warmUp(defaultRoots: [empty])
    try await settle(state, "startup")
    try expect(state.loaded == nil && state.subjects.isEmpty && !state.tmsMode, "Missing default study fallback")
    state.discover()
    try await settle(state, "demo")
    guard let study = state.study, let meshes = state.meshes, let overlay = state.overlay, let space = state.space else {
        throw PlanningError("Missing demo geometry or overlay")
    }
    print("Demo", study.id.label, "skin vertices", meshes.skin?.vertexCount ?? 0, "proposals", state.placedCount)
    try expect(study.id.session == "ses-01", "Anatomical session")
    try expect(meshes.cortex.count == 2 && meshes.skin != nil, "Demo skin or hemisphere missing")
    try expect(!state.tmsMode && state.placedCount == 0 && !state.canExport, "Planning must be dormant on launch")
    try expect(state.thresholdRange == 0...8 && state.threshold == 3.1 && state.vmax == 10, "Task defaults")
    try expect(state.conditionA == "sprod" && state.conditionB == "evsem", "Default condition pair")
    if state.loaded?.viewer != nil {
        try expect(state.selectedVersion == "smoothed" && overlay.info.version == "smoothed", "Selected model")
    }
    try checkBVH(meshes)
    try await checkScene(state)
    try expect(state.tmsMode && state.landmarks.map(\.name) == LandmarkEntry.defaultNames && state.placedCount == 4 &&
               state.verifiedCount == 0, "Demo landmark schema · \(state.landmarkNote ?? "")")
    let key = overlay.info.key
    let hit = SurfaceHit(ras: [-48, -2, 26])
    let warm = try await bridge.pick(study, key: key, hit: hit, threshold: 3.1)
    print("Demo pick", warm.region, warm.formattedValue, warm.ras)
    try expect(warm.curved == false && warm.trajectory == true && warm.trajectoryMethod == "scalp_normal" &&
               warm.validDepthMM != nil && warm.scalpRAS?.isPoint == true && warm.isOriented &&
               warm.gridPoints[0].axes == warm.axes && warm.gridPoints[0].scalpRAS == warm.scalpRAS &&
               warm.gridPoints[0].depthMM == warm.depthMM, "Oriented scalp-normal point")
    let clock = ContinuousClock()
    var times = [Double]()
    for _ in 0..<12 {
        let start = clock.now
        _ = try await bridge.pick(study, key: key, hit: hit, threshold: 3.1)
        times.append(elapsedMS(start.duration(to: clock.now)))
    }
    print(String(format: "Warm task pick median %.2f ms, maximum %.2f ms", times.sorted()[6], times.max()!))
    try expect(times.sorted()[6] < 50, "Warm worker missed the 50 ms median target")

    // The checks below turn a manual 0° point to 90° and compare it with the 0° pick above. Auto-align
    // would start the point at the gyrus angle, so keep it off here. checkLiveGyrusAlignment covers it.
    state.autoAlignToGyrus = false
    state.pickCortex(hit)
    try expect(state.preview?.hit == hit && state.preview?.pick == nil, "Immediate feedback")
    try await settle(state, "first click")
    try expect(state.preview?.pick?.inROI == true, "Active task location")
    state.addPreviewTarget(size: 1)
    try expect(state.targets.count == 1 && !state.targets[0].allowBelowThreshold, "Direct point")
    let point = state.targets[0]
    state.setGridEditing(true, id: point.id)
    state.editGrid(point.id, angle: 90)
    let pointAxes = state.targets[0].axes
    try expect(state.running.isEmpty && state.targets[0].isEditing && state.targets[0].grid.angle == 90 &&
               simd_distance(pointAxes[0].vector, warm.axes[1].vector) < 1e-8 && pointAxes[2] == warm.axes[2],
               "Local point rotation around +Z")
    state.setGridEditing(false, id: point.id)
    try await settle(state, "point synchronization")
    try expect(state.targets[0].grid.angle == 90 && !state.targets[0].isEditing &&
               simd_distance(pointAxes[1].vector, state.targets[0].pick.axes[1].vector) < 1e-8 &&
               state.targets[0].pick.scalpRAS == warm.scalpRAS && state.targets[0].payload.trajectory &&
               !state.targets[0].payload.curved, "Point angle persisted through engine validation")
    state.pickCortex(hit)
    try await settle(state, "grid click")
    state.addPreviewTarget(size: 3)
    state.addPreviewTarget(size: 3)
    try await settle(state, "grid add")
    try expect(state.targets.count == 2 && state.targets.last?.points.count == 9, "Exactly one 3x3 grid")
    let id = state.selectedTargetID!
    try expect(state.selectedTarget?.pick.curved == true && state.selectedTarget?.payload.curved == true &&
               state.selectedTarget?.pick.trajectory == true, "3×3 defaults to curved trajectories")
    state.editGrid(id, curved: false)
    try expect(state.running.contains(.grid(id)), "Curvature toggle must synchronize immediately")
    try await settle(state, "switch to flat")
    try expect(state.selectedTarget?.pick.curved == false && state.selectedTarget?.payload.trajectory == true,
               "Flat grid keeps trajectories")
    state.setGridEditing(true, id: id)
    for n in 0...72 { state.editGrid(id, spacing: 9, angle: Double(n * 5)) }
    state.editGrid(id, angle: 65)
    try expect(state.running.isEmpty, "Slider queued engine requests")
    let previewPoints = state.selectedTarget!.points
    state.setGridEditing(false, id: id)
    try await settle(state, "grid synchronization")
    try comparePoints(previewPoints, state.selectedTarget!.points)
    state.editGrid(id, curved: true)
    try await settle(state, "restore curved grid")
    state.setGridEditing(true, id: id)
    state.editGrid(id, angle: 105)
    try expect(state.selectedTarget!.points.allSatisfy { $0.axes?.isFrame == true && $0.inROI == nil } &&
               state.running.isEmpty, "Curved drag must retain local frames without resampling")
    state.setGridEditing(false, id: id)
    try await settle(state, "curved grid synchronization")
    let exact = try await bridge.pick(study, key: key, hit: hit, threshold: 3.1,
                                      grid: GridSettings(size: 3, spacing: 9, angle: 105))
    try expect(state.selectedTarget?.points == exact.gridPoints && exact.curved == true &&
               exact.gridPoints.allSatisfy { $0.axes?.isFrame == true && $0.scalpRAS?.isPoint == true && $0.depthMM != nil },
               "Mouse-up must replace local estimates with exact per-node trajectories")

    state.setViewMode(.split)
    try await settle(state, "slices")
    guard let frame = state.sliceFrame else { throw PlanningError("No cached slice frame") }
    try expect(frame.images.count == 3 && frame.images[0].size.width > 0, "Slice decode")
    let name = state.landmarks[0].name
    let proposed = state.landmarks[0].ras!
    state.armLandmark(name)
    try await settle(state, "focus")
    state.stepSlice(axis: 2, delta: 1)
    try expect(!state.canCommitSliceLandmark, "Unseen slice cannot be committed")
    try await settle(state, "step")
    try expect(state.canCommitSliceLandmark, "Reviewed slice may be committed")
    try expect(state.landmarks[0].ras == proposed && state.landmarkCursor != nil, "Wheel cannot commit a landmark")
    state.moveCrosshair(to: space.ras(for: space.voxel(for: proposed)!)!)
    try await settle(state, "refinement")
    try expect(state.landmarks[0].ras == proposed, "Slice click cannot commit")
    state.placeLandmark(at: proposed)
    state.cancelLandmark()
    try await settle(state, "manual placement")
    try expect(!state.landmarks[0].verified && !state.canExport, "Manual point must be reviewed")
    for mark in state.landmarks { state.verifyLandmark(mark.name) }
    try await settle(state, "verify")
    try expect(state.canExport, "Verification · \(state.landmarkIssue ?? state.checkError ?? "unknown")")
    state.setSurface(.cortex)
    state.setViewMode(.surface3D)
    try await checkLiveGyrusAlignment(state, bridge: bridge, study: study, key: key, hit: hit, manual: warm, root: root)
    state.pickCortex(hit)
    state.setThreshold(8)
    try await settle(state, "stale click")
    try expect(state.preview == nil && state.threshold == 8, "Threshold cleared pending click")
    state.pickCortex(SurfaceHit(ras: [-46, 18, 12]))
    try await settle(state, "below threshold")
    let before = state.targets.count
    state.addPreviewTarget(size: 1)
    try expect(state.overrideSize == 1 && state.targets.count == before, "No silent override")
    state.addPreviewTarget(size: 1, confirmedControl: true)
    try expect(state.targets.last?.allowBelowThreshold == true, "Explicit override")
    let control = state.targets.last!
    let undo = UndoManager()
    undo.groupsByEvent = false
    state.undoManager = undo
    undo.beginUndoGrouping()
    state.deleteTarget(control.id)
    undo.endUndoGrouping()
    try expect(state.targets.count == before, "Delete target")
    undo.undo()
    try expect(state.targets.last == control, "Undo restores the full target and override")
    undo.redo()
    try expect(state.targets.count == before, "Redo deletion")
    state.setViewMode(.slices)
    try await settle(state, "fresh slices")
    try expect(state.sliceFrame?.key.threshold == 8 && state.sliceFrame !== frame, "Stale slices on view switch")
    let scale = state.vmax
    try expect(state.sliceFrame?.info.vmax == scale, "Slices must use the colour-scale maximum of the legend")
    state.setVmax(scale + 2)
    try await settle(state, "slices follow the colour scale")
    try expect(state.sliceFrame?.info.vmax == scale + 2 && state.vmax == scale + 2, "Slices kept the old colour scale")
    state.setVmax(scale)
    try await settle(state, "restore the colour scale")
    state.setViewMode(.surface3D)

    state.selectContrast("rest/55b_L")
    state.selectContrast(key)
    state.selectContrast("rest/55b_L")
    try await settle(state, "contrast race")
    try expect(state.overlay?.info.key == "rest/55b_L" && state.thresholdRange == 0...0.9 && state.threshold == 0.25 && state.vmax == 0.8, "Rest overlay")
    let rest = try await bridge.pick(study, key: "rest/55b_L", peakInRegion: "L-precentral", threshold: 0.3)
    guard let vertex = rest.vertex, let side = rest.hemisphere else { throw PlanningError("Rest peak omitted vertex") }
    let restHit = SurfaceHit(ras: rest.ras, hemisphere: side, vertex: vertex)
    times.removeAll()
    for _ in 0..<12 {
        let start = clock.now
        _ = try await bridge.pick(study, key: "rest/55b_L", hit: restHit, threshold: 0.3,
                                  grid: GridSettings(size: 5, spacing: 10, angle: 35))
        times.append(elapsedMS(start.duration(to: clock.now)))
    }
    print(String(format: "Warm rest 5×5 pick median %.2f ms, maximum %.2f ms", times.sorted()[6], times.max()!))
    try expect(times.sorted()[6] < 50, "Warm rest pick latency")
    state.pickCortex(restHit)
    try await settle(state, "rest click")
    try expect(state.preview?.pick?.unit == "r", "Correlation unit")
    state.inspect(side: side, vertex: vertex)
    try await settle(state, "rest inspection")
    try expect(state.readout?.restR != nil && state.readout?.values.isEmpty == true, "Rest readout")
    state.addPreviewTarget(size: 5)
    try await settle(state, "5x5 add")
    try expect(state.targets.count == 3 && state.targets.last?.points.count == 25, "Direct 5×5 placement")
    let restID = state.selectedTargetID!
    state.syncGrid(restID, snap: true)
    state.editGrid(restID, angle: 35)
    try await settle(state, "concurrent snap and resize")
    try expect(state.selectedTarget?.grid.angle == 35 && state.selectedTarget?.pick.vertex == vertex, "Latest geometry wins")
    for region in ["L-precentral", "R-precentral"] {
        let base = try await bridge.pick(study, key: key, peakInRegion: region, threshold: 3.1)
        let settings = GridSettings(size: 5, spacing: 8, angle: 60, curved: false)
        let axes = settings.rotatedAxes(base.axes, from: 0, angleSign: base.angleSign ?? 1)
        let actual = try await bridge.pick(study, key: key, peakInRegion: region, threshold: 3.1, grid: settings)
        try comparePoints(settings.points(center: base.ras, axes: axes), actual.gridPoints)
        var curved = settings
        curved.curved = true
        let bent = try await bridge.pick(study, key: key, peakInRegion: region, threshold: 3.1, grid: curved)
        try expect(bent.curved == true && bent.gridPoints[12].ras == base.ras &&
                   bent.gridPoints.contains { abs(simd_dot($0.ras.vector - base.ras.vector, axes[2].vector)) > 0.1 } &&
                   bent.gridPoints.contains { $0.axes?[2] != bent.axes[2] }, "Curved 5×5 shape and diverging normals")
    }
    // The demo has one functional map that no target uses. Target, unknown and
    // leftover keys in the selection must reduce to exactly that map.
    let leftover = state.exportableOverlays.map(\.key).filter { !state.targetOverlayKeys.contains($0) }
    try expect(leftover == ["almsemanticvisual/language_gt_control"], "Demo map that no target uses · \(leftover)")
    let exportable = state.exportableOverlays.count
    state.selectedExtraOverlays = Set(leftover + [key, "rest/55b_L", "missing/map"])
    let payload = try state.makePayload()
    try expect(payload.extra_overlays == leftover && !payload.include_all_overlays,
               "Target or unknown keys reached the export request · \(payload.extra_overlays)")
    state.exportAllOverlays = true
    let everything = try state.makePayload()
    state.exportAllOverlays = false
    try expect(everything.include_all_overlays && everything.extra_overlays.isEmpty &&
               everything.targets.map(\.name) == payload.targets.map(\.name), "Export all must send no explicit keys")
    try expect(payload.landmarks.count == 4 && payload.targets.last?.vertex == vertex &&
               payload.targets.allSatisfy { $0.map_hash != nil }, "Export provenance")
    try expect(payload.targets.map(\.curved) == [false, true, true] && payload.targets.allSatisfy(\.trajectory) &&
               payload.targets.map(\.angle) == [90, 105, 35], "Export geometry and coil angles")
    let result = try await bridge.exportProject(study, payload: payload, out: root.appendingPathComponent("export"), imagesOnly: true)
    try expect(!result.hasBsproj && result.reconstructions?.isEmpty != false &&
               result.summary.landmarks == 4 && result.summary.grids == 2 &&
               result.summary.targets == 3 && FileManager.default.fileExists(atPath: result.zip), "Images-only export")
    try expect(AppState.exportModeIssue(result, imagesOnly: true) == nil &&
               AppState.exportModeIssue(result, imagesOnly: false) != nil,
               "Export mode check must accept the images-only result and reject it as a native draft")
    let planURL = URL(fileURLWithPath: result.folder).appendingPathComponent("plan.json")
    let plan = try JSONDecoder().decode(ExportedPlan.self, from: Data(contentsOf: planURL))
    try expect(plan.reconstructions?.isEmpty == true, "Images-only plan.json needs an empty reconstructions array")
    try checkLandmarks(plan.landmarks, expected: payload.landmarks, "Images-only")
    try expect(result.warnings == plan.warnings, "Images-only export warnings differ from plan.json")
    try expect(Set(plan.overlays.map(\.kind)).isSuperset(of: ["z", "r"]), "Task and rest overlays in the exported plan")
    try expect(plan.targets.count == 3 && plan.targets.allSatisfy { $0.annotation_type == "trajectory" },
               "Expected three oriented target annotations")
    try expect(plan.grids.count == 2 && plan.grids.allSatisfy(\.curved), "Expected two curved grids")
    for (saved, target) in zip(plan.targets, state.targets) {
        try expect(saved.ras == target.pick.ras && saved.axes == target.pick.axes, "Exported center pose differs for \(target.name)")
        try expect(saved.scalp_ras == target.pick.scalpRAS && saved.depth_mm == target.pick.depthMM,
                   "Exported scalp contact or depth differs for \(target.name)")
    }
    for (grid, target) in zip(plan.grids, state.targets.dropFirst()) {
        try comparePoints(grid.nodes, target.pick.gridPoints)
        try expect(grid.nodes.map(\.axes) == target.pick.gridPoints.map(\.axes) &&
                   grid.nodes.map(\.scalpRAS) == target.pick.gridPoints.map(\.scalpRAS) &&
                   grid.nodes.map(\.depthMM) == target.pick.gridPoints.map(\.depthMM), "Exported node trajectories changed")
    }
    print("Images-only export", result.summary.targets, "targets,", result.summary.grids, "grids,", result.summary.landmarks, "verified landmarks")
    var native: ExportResponse?
    if state.loaded?.nativeExport == true {
        // The same request as the images-only export, so their overlays must match.
        let project = try await bridge.exportProject(study, payload: payload, out: root.appendingPathComponent("native"), imagesOnly: false)
        try checkNativeExport(project, matching: plan, landmarks: payload.landmarks)
        native = project
        print("Brainsight 2.5 draft and three embedded demo reconstructions passed")
    } else {
        print("Brainsight 2.5 native export unavailable (v20) · verified images-only fallback")
    }
    // Export while this study's cache still holds the request file. Checked with the other extra map assertions below.
    let all = try await bridge.exportProject(study, payload: everything, out: root.appendingPathComponent("all-overlays"), imagesOnly: true)
    state.setTMSMode(false)
    try expect(!state.canExport && state.targets.count == 3 && state.surface == .cortex && state.viewMode == .surface3D,
               "Viewer mode hid planning without losing the plan")
    let viewer = SceneSnapshot(state, meshes: meshes)
    try expect(viewer.targets.isEmpty && viewer.preview == nil && viewer.selectedTarget == nil && viewer.landmarks.isEmpty,
               "Saved trajectories or landmarks leaked into Viewer mode")
    state.setTMSMode(true)
    try expect(state.canExport && state.verifiedCount == 4, "Toggle preserved reviewed landmarks")
    state.clearLandmarks()
    try expect(try state.makePayload().landmarks.isEmpty, "Zero landmarks allowed")
    state.armLandmark(name)
    state.placeLandmark(at: proposed)
    try expect(!state.canExport, "Partial landmarks refused")
    // Loading a study drops the extra map choice. "Export all" stays as a preference.
    try expect(!state.selectedExtraOverlays.isEmpty, "Selection before reload")
    state.exportAllOverlays = true
    state.load(StudySelection(root: study.root, options: state.subjects, id: study.id))
    try await settle(state, "study reload")
    try expect(state.selectedExtraOverlays.isEmpty && state.exportAllOverlays && state.targets.isEmpty &&
               !state.showExportOptionsSheet, "The extra map choice survived a study load")
    state.exportAllOverlays = false
    let auto = AppState(bridge: bridge, cache: root.appendingPathComponent("automatic"))
    auto.warmUp(defaultRoots: [empty, study.root])
    try await settle(auto, "automatic default loading")
    try expect(auto.study?.id == study.id && auto.overlay != nil && !auto.tmsMode && auto.placedCount == 0,
               "Startup did not skip empty roots and load the demo")
    auto.closeStudy()
    print("Automatic discovery and clean empty state passed")
    // Everything above also passes with an engine that ignores the extra map fields.
    try checkFunctionalOverlays(explicit: payload, result: result, plan: plan, native: native, all: all, exportable: exportable)
    await bridge.worker.stop()
    if state.loaded?.viewer != nil { try await checkExtendedViewer(root, source: study.root, install: install) }
}

// Needs an engine that reads extra_overlays and include_all_overlays and reports summary.functional_overlays.
// Functional maps are the z and r overlays in plan.json. The atlas and ROI masks are not counted.
private func checkFunctionalOverlays(explicit: ExportRequestPayload, result: ExportResponse, plan: ExportedPlan,
                                     native: ExportResponse?, all: ExportResponse, exportable: Int) throws {
    func functional(_ plan: ExportedPlan) -> [ExportedPlan.Overlay] {
        plan.overlays.filter { $0.kind == "z" || $0.kind == "r" }.sorted { $0.file < $1.file }
    }
    let maps = functional(plan)
    let reported = result.summary.functionalOverlays.map(String.init) ?? "missing"
    try expect(result.summary.functionalOverlays == maps.count,
               "Images-only summary.functional_overlays is \(reported), but plan.json has \(maps.count) z and r overlays")
    let targetMaps = Set(explicit.targets.map { "\($0.key) \($0.threshold)" }).count
    try expect(maps.count == targetMaps + explicit.extra_overlays.count,
               "Expected \(targetMaps) target maps and \(explicit.extra_overlays.count) extra map, found \(maps.map(\.name))")
    if let native {
        try expect(native.summary.functionalOverlays == maps.count, "Native summary.functional_overlays differs from images only")
    }
    let saved = URL(fileURLWithPath: all.folder).appendingPathComponent("plan.json")
    let allPlan = try JSONDecoder().decode(ExportedPlan.self, from: Data(contentsOf: saved))
    try expect(all.summary.functionalOverlays == functional(allPlan).count && functional(allPlan).count == exportable,
               "Export all must write each of the \(exportable) demo maps once · \(functional(allPlan).map(\.name))")
    // The explicit extra is the only demo map no target uses, so both requests describe the same bundle.
    try expect(functional(allPlan) == maps && allPlan.images == plan.images,
               "Export all and the explicit extra map produced different overlays or images")
    print("Extra functional maps passed ·", maps.count, "maps with one explicit extra and the same with export all")
}

// The automatic coil angle against the live engine. With auto-align on, a click previews the coil at the
// gyrus angle with a flush scalp contact. A committed point keeps gyrus mode. Flip 180° and a manual angle
// make it manual, and Align to gyrus restores the automatic pose. The aligned point then exports with its
// reviewed angle and surface vertex, and the engine refuses a stale angle or vertex. `manual` is the
// engine's 0° pick of the same click. The earlier targets and selection stay as they were, and auto-align
// is off again at the end.
@MainActor
private func checkLiveGyrusAlignment(_ state: AppState, bridge: EngineBridge, study: StudyContext, key: String,
                                     hit: SurfaceHit, manual: PickResponse, root: URL) async throws {
    try expect(state.loaded?.supportsGyrusAlignment == true && state.supportsGyrusAlignment,
               "The live engine must report supports_gyrus_alignment")
    let earlier = state.targets.map(\.id)
    let selected = state.selectedTargetID
    state.autoAlignToGyrus = true
    state.pickCortex(hit)
    try await settle(state, "gyrus preview")
    guard let preview = state.preview, let pick = preview.pick, let coil = pick.resolvedCoilAngle,
          let gyrus = pick.validGyrusAngle, let coherence = pick.validGyrusCoherence, let status = pick.alignmentStatus,
          let tilt = pick.validTiltDeg, let depth = pick.validDepthMM, let scalp = pick.scalpRAS,
          let nearest = pick.minSkinDistanceMm, let rise = pick.validDiskRiseMm else {
        throw PlanningError("The gyrus preview lacks its angle, fit, contact or depth · " +
                            (state.preview?.pick?.alignmentStatus ?? "no pick"))
    }
    print("Live gyrus pick ·", status, String(format: "coil %.6f°, coherence %.3f, tilt %.4f°, depth %.2f mm, " +
                                               "nearest skin %.2f mm, disk rise %.2f mm", coil, coherence, tilt, depth, nearest, rise))
    try expect(pick.angleMode == "gyrus" && pick.isGyrusMode && preview.angleMode == .gyrus && preview.coilAngle == coil,
               "The preview must keep the exact gyrus-mode angle of the engine")
    try expect(["ok", "ambiguous_sign"].contains(status) && CoilAngle.isSame(coil, gyrus) && coherence >= 0.30 &&
               ["mid_normal_tensor_v1", "pial_normal_tensor_v1"].contains(pick.alignmentMethod ?? ""),
               "The demo click needs an accepted gyrus fit · \(status), method \(pick.alignmentMethod ?? "none")")
    try expect(pick.trajectoryVersion == "skin_ray_v2" && pick.contactStatus == "ok" && pick.trajectoryMethod == "scalp_normal" &&
               tilt < 0.05 && nearest <= depth + 1e-9 && depth - nearest <= 1.0 + 1e-9,
               "The gyrus preview needs a flush skin_ray_v2 contact within 1 mm of the nearest skin")
    try expect(simd_distance(scalp.vector, pick.ras.vector + depth * pick.axes[2].vector) < 1e-4,
               "scalp_ras must lie on the coil axis at depth_mm")
    // The coil angle turns the frame about the coil axis only, so the contact is the one of the 0° pick.
    let turned = GridSettings(angle: coil).rotatedAxes(manual.axes, from: 0, angleSign: manual.angleSign ?? 1)
    try expect(pick.ras == manual.ras && manual.scalpRAS.map { simd_distance($0.vector, scalp.vector) < 1e-6 } == true &&
               zip(pick.axes, turned).allSatisfy { simd_distance($0.vector, $1.vector) < 1e-6 },
               "The gyrus pick must turn the 0° frame about the same axis and keep its contact")

    state.addPreviewTarget(size: 1)
    guard state.targets.count == earlier.count + 1, let target = state.selectedTarget, target.id == state.targets.last?.id else {
        throw PlanningError("The gyrus point was not added directly")
    }
    try expect(target.grid.angleMode == .gyrus && target.grid.angle == coil && !target.isEditing && target.pick.isGyrusMode &&
               target.canAlignToGyrus && target.gyrusGuide?.isPerpendicular == true,
               "A committed point must keep the gyrus angle and mode of the preview")
    let sent = target.payload
    try expect(sent.angle_mode == "gyrus" && sent.angle == coil && sent.expected_coil_angle == coil &&
               sent.surface_vertex != nil && sent.surface_vertex == target.pick.surfaceVertex && sent.trajectory && !sent.curved,
               "The gyrus point payload must carry angle_mode, the reviewed angle and the surface vertex")
    let alignedAxes = target.pick.axes

    state.flipCoil(target.id)
    try expect(state.running.contains(.grid(target.id)), "Flip 180° must validate the point")
    try await settle(state, "flip the gyrus point")
    guard let flipped = state.targets.first(where: { $0.id == target.id }) else { throw PlanningError("Flip 180° lost the point") }
    try expect(flipped.grid.angleMode == .manual && flipped.grid.angle == CoilAngle.flipped(coil) && !flipped.isEditing &&
               !flipped.pick.isGyrusMode && flipped.pick.resolvedCoilAngle.map { CoilAngle.isSame($0, flipped.grid.angle) } == true,
               "Flip 180° must make the point manual at the opposite angle")
    try expect(simd_distance(flipped.pick.axes[0].vector, -alignedAxes[0].vector) < 1e-6 &&
               simd_distance(flipped.pick.axes[1].vector, -alignedAxes[1].vector) < 1e-6 &&
               simd_distance(flipped.pick.axes[2].vector, alignedAxes[2].vector) < 1e-9 &&
               flipped.pick.scalpRAS == target.pick.scalpRAS && flipped.gyrusGuide?.isPerpendicular == true &&
               flipped.payload.angle_mode == nil && flipped.payload.expected_coil_angle == nil && flipped.payload.surface_vertex == nil,
               "Flip 180° must reverse the handle about the same axis and contact and export as a manual angle")

    state.editGrid(target.id, angle: 45)
    try expect(state.running.contains(.grid(target.id)), "A manual angle must validate the point")
    try await settle(state, "manual angle on the gyrus point")
    guard let turnedPoint = state.targets.first(where: { $0.id == target.id }) else { throw PlanningError("The manual angle lost the point") }
    try expect(turnedPoint.grid.angleMode == .manual && turnedPoint.grid.angle == 45 && !turnedPoint.isEditing &&
               turnedPoint.pick.angleMode == "manual" && turnedPoint.pick.resolvedCoilAngle == 45 &&
               turnedPoint.pick.validGyrusAngle.map { CoilAngle.isSame($0, gyrus) } == true && turnedPoint.canAlignToGyrus,
               "A manual angle must make the point manual and keep the engine's gyrus fit")

    state.alignCoilToGyrus(target.id)
    try expect(state.targets.first(where: { $0.id == target.id })?.grid.angleMode == .gyrus &&
               state.running.contains(.grid(target.id)), "Align to gyrus must show gyrus mode at once and validate it")
    try await settle(state, "align the point to the gyrus")
    guard let realigned = state.targets.first(where: { $0.id == target.id }) else { throw PlanningError("Align to gyrus lost the point") }
    try expect(realigned.grid.angleMode == .gyrus && realigned.pick.isGyrusMode && !realigned.isEditing &&
               realigned.pick.resolvedCoilAngle == realigned.grid.angle && CoilAngle.isSame(realigned.grid.angle, coil) &&
               zip(realigned.pick.axes, alignedAxes).allSatisfy { simd_distance($0.vector, $1.vector) < 1e-6 } &&
               realigned.payload.angle_mode == "gyrus" && realigned.payload.expected_coil_angle == realigned.grid.angle,
               "Align to gyrus must restore the automatic angle and frame of the point")

    let full = try state.makePayload()
    guard full.targets.count == earlier.count + 1, let entry = full.targets.first(where: { $0.name == realigned.name }) else {
        throw PlanningError("The export request lacks the gyrus point")
    }
    try expect(entry.angle_mode == "gyrus" && entry.angle == realigned.grid.angle &&
               entry.expected_coil_angle == realigned.grid.angle && entry.surface_vertex == realigned.pick.surfaceVertex &&
               full.targets.filter { $0.angle_mode != nil }.count == 1,
               "Only the gyrus point may carry angle_mode, with its reviewed angle and surface vertex")
    let native = state.loaded?.nativeExport == true
    let single = ExportRequestPayload(t1_sha256: full.t1_sha256, targets: [entry], landmarks: full.landmarks)
    let result = try await bridge.exportProject(study, payload: single, out: root.appendingPathComponent("gyrus-export"),
                                                imagesOnly: !native)
    try expect(AppState.exportModeIssue(result, imagesOnly: !native) == nil && result.summary.targets == 1 &&
               result.summary.landmarks == full.landmarks.count, "Gyrus point export mode or summary")
    let folder = URL(fileURLWithPath: result.folder)
    let saved = try JSONDecoder().decode(ExportedGyrusPlan.self, from: Data(contentsOf: folder.appendingPathComponent("plan.json")))
    guard saved.targets.count == 1, let pose = saved.targets.first, let savedScalp = pose.scalp_ras,
          let savedDepth = pose.depth_mm, pose.axes.count == 3 else {
        throw PlanningError("plan.json lacks the exported gyrus pose")
    }
    try expect(pose.angle_mode == "gyrus" && pose.input_coil_angle == 0 &&
               pose.coil_angle.map { CoilAngle.isSame($0, realigned.grid.angle) } == true &&
               pose.gyrus_angle.map { CoilAngle.isSame($0, realigned.grid.angle) } == true &&
               pose.alignment_status == realigned.pick.alignmentStatus && pose.alignment_method == realigned.pick.alignmentMethod,
               "plan.json must record gyrus mode, a zero input angle and the reviewed coil angle")
    try expect(pose.trajectory_version == "skin_ray_v2" && pose.contact_status == "ok" && pose.trajectory_method == "scalp_normal" &&
               (pose.tilt_deg ?? .infinity) < 0.05 &&
               simd_distance(savedScalp.vector, pose.ras.vector + savedDepth * pose.axes[2].vector) < 1e-4,
               "plan.json must record a flush skin_ray_v2 contact on the coil axis")
    try expect(simd_distance(pose.ras.vector, realigned.pick.ras.vector) < 1e-6 &&
               zip(pose.axes, realigned.pick.axes).allSatisfy { simd_distance($0.vector, $1.vector) < 1e-6 } &&
               realigned.pick.scalpRAS.map { simd_distance($0.vector, savedScalp.vector) < 1e-6 } == true &&
               pose.hemisphere == realigned.pick.hemisphere && pose.surface_vertex == realigned.pick.surfaceVertex,
               "plan.json must hold the reviewed pose and surface vertex")
    // Each alignment and contact sentence of the point reaches the plan warnings, prefixed with its target.
    let sentences = (realigned.pick.alignmentWarnings ?? []) + (realigned.pick.contactWarnings ?? [])
    for sentence in sentences {
        try expect(saved.warnings.contains { $0.hasPrefix("Target 1 (") && $0.hasSuffix("): \(sentence)") },
                   "plan.json warnings omit “\(sentence)”")
    }
    if native {
        let file = try folder.appendingPathComponent("DRAFT.bsproj").resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        try expect(result.hasBsproj && file.isRegularFile == true && (file.fileSize ?? 0) > 0, "Missing or empty gyrus point draft")
    }
    print("Gyrus point export ·", native ? "Brainsight 2.5 draft" : "images only",
          "· plan.json keeps gyrus mode, the reviewed angle and \(sentences.count) prefixed alignment or contact warnings")

    // The engine fits the handle again at export and refuses an angle or a vertex that nobody reviewed.
    var staleAngle = entry
    staleAngle.expected_coil_angle = CoilAngle.normalized(entry.angle + 0.01)
    var staleVertex = entry
    staleVertex.surface_vertex = (entry.surface_vertex ?? 0) + 1
    let wrongAngle = ExportTargetPayload(name: entry.name, key: entry.key, region: entry.region, ras: entry.ras,
                                         threshold: entry.threshold, size: entry.size, spacing: entry.spacing,
                                         angle: CoilAngle.normalized(entry.angle + 0.01), curved: entry.curved,
                                         trajectory: entry.trajectory, allow_below_threshold: entry.allow_below_threshold,
                                         map_hash: entry.map_hash, hemisphere: entry.hemisphere, vertex: entry.vertex,
                                         angle_mode: entry.angle_mode, surface_vertex: entry.surface_vertex)
    let refusals = [(staleAngle, "Stale expected_coil_angle. Review the automatic angle again."),
                    (staleVertex, "Surface vertex changed during export. Re-pick the target."),
                    (wrongAngle, "For angle_mode 'gyrus', angle must be zero or match the resolved coil_angle.")]
    for (n, (stale, text)) in refusals.enumerated() {
        let request = ExportRequestPayload(t1_sha256: full.t1_sha256, targets: [stale], landmarks: full.landmarks)
        var refusal: String?
        do {
            _ = try await bridge.exportProject(study, payload: request, out: root.appendingPathComponent("gyrus-stale-\(n + 1)"),
                                               imagesOnly: true)
        } catch {
            refusal = error.localizedDescription
        }
        try expect(refusal?.contains(text) == true, "The engine must refuse a stale gyrus target with “\(text)” · \(refusal ?? "it exported")")
    }

    state.deleteTarget(target.id)
    state.undoManager?.removeAllActions(withTarget: state)
    state.clearPreview()
    state.autoAlignToGyrus = false
    state.selectTarget(selected)
    try await settle(state, "remove the gyrus point")
    try expect(state.targets.map(\.id) == earlier && state.selectedTargetID == selected && state.preview == nil &&
               !state.autoAlignToGyrus, "The gyrus checks must leave the earlier plan unchanged")
    print("Live gyrus alignment passed · preview, point, Flip 180°, manual angle, Align to gyrus, export and three stale refusals")
}

func comparePoints(_ local: [GridPoint], _ remote: [GridPoint]) throws {
    try expect(local.count == remote.count, "Grid size")
    for (a, b) in zip(local, remote) {
        try expect(a.i == b.i && a.j == b.j && simd_distance(a.ras.vector, b.ras.vector) < 0.0001, "Grid rotation or node order")
    }
}
