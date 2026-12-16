import AppKit
import Foundation
import simd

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
    let clock = ContinuousClock()
    var times = [Double]()
    for _ in 0..<12 {
        let start = clock.now
        _ = try await bridge.pick(study, key: key, hit: hit, threshold: 3.1)
        times.append(elapsedMS(start.duration(to: clock.now)))
    }
    print(String(format: "Warm task pick median %.2f ms, maximum %.2f ms", times.sorted()[6], times.max()!))
    try expect(times.sorted()[6] < 50, "Warm worker missed the 50 ms median target")

    state.pickCortex(hit)
    try expect(state.preview?.hit == hit && state.preview?.pick == nil, "Immediate feedback")
    try await settle(state, "first click")
    try expect(state.preview?.pick?.inROI == true, "Active task location")
    state.addPreviewTarget(size: 1)
    try expect(state.targets.count == 1 && !state.targets[0].allowBelowThreshold, "Direct point")
    state.pickCortex(hit)
    try await settle(state, "grid click")
    state.addPreviewTarget(size: 3)
    state.addPreviewTarget(size: 3)
    try await settle(state, "grid add")
    try expect(state.targets.count == 2 && state.targets.last?.points.count == 9, "Exactly one 3x3 grid")
    let id = state.selectedTargetID!
    state.setGridEditing(true, id: id)
    for n in 0...72 { state.editGrid(id, spacing: 9, angle: Double(n * 5)) }
    state.editGrid(id, angle: 65)
    try expect(state.running.isEmpty, "Slider queued engine requests")
    let previewPoints = state.selectedTarget!.points
    state.setGridEditing(false, id: id)
    try await settle(state, "grid synchronization")
    try comparePoints(previewPoints, state.selectedTarget!.points)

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
        let settings = GridSettings(size: 5, spacing: 8, angle: 60)
        let axes = settings.rotatedAxes(base.axes, from: 0, angleSign: base.angleSign ?? 1)
        let actual = try await bridge.pick(study, key: key, peakInRegion: region, threshold: 3.1, grid: settings)
        try comparePoints(settings.points(center: base.ras, axes: axes), actual.gridPoints)
    }
    let payload = try state.makePayload()
    try expect(payload.landmarks.count == 4 && payload.targets.last?.vertex == vertex &&
               payload.targets.allSatisfy { $0.map_hash != nil }, "Export provenance")
    let result = try await bridge.exportProject(study, payload: payload, out: root.appendingPathComponent("export"), imagesOnly: true)
    try expect(!result.hasBsproj && result.summary.landmarks == 4 && result.summary.grids == 2 &&
               result.summary.targets == 3 && FileManager.default.fileExists(atPath: result.zip), "Images-only export")
    let plan = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: result.folder).appendingPathComponent("plan.json"))) as! [String: Any]
    let overlays = plan["overlays"] as! [[String: Any]]
    try expect(overlays.contains { ($0["kind"] as? String) == "r" }, "Rest provenance in the exported plan")
    print("Images-only export", result.summary.targets, "targets,", result.summary.grids, "grids,", result.summary.landmarks, "verified landmarks")
    if state.loaded?.nativeExport == true {
        let project = try await bridge.exportProject(study, payload: payload, out: root.appendingPathComponent("native"), imagesOnly: false)
        let folder = URL(fileURLWithPath: project.folder)
        let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        try expect(project.hasBsproj && files.contains { $0.pathExtension == "bsproj" }, "Native project export")
        print("Native Brainsight .bsproj draft passed")
    } else {
        print("No native v17 template · verified images-only fallback")
    }
    state.setTMSMode(false)
    try expect(!state.canExport && state.targets.count == 3 && state.surface == .cortex && state.viewMode == .surface3D,
               "Viewer mode hid planning without losing the plan")
    state.setTMSMode(true)
    try expect(state.canExport && state.verifiedCount == 4, "Toggle preserved reviewed landmarks")
    state.clearLandmarks()
    try expect(try state.makePayload().landmarks.isEmpty, "Zero landmarks allowed")
    state.armLandmark(name)
    state.placeLandmark(at: proposed)
    try expect(!state.canExport, "Partial landmarks refused")
    let auto = AppState(bridge: bridge, cache: root.appendingPathComponent("automatic"))
    auto.warmUp(defaultRoots: [empty, study.root])
    try await settle(auto, "automatic default loading")
    try expect(auto.study?.id == study.id && auto.overlay != nil && !auto.tmsMode && auto.placedCount == 0,
               "Startup did not skip empty roots and load the demo")
    auto.closeStudy()
    print("Automatic discovery and clean empty state passed")
    await bridge.worker.stop()
    if state.loaded?.viewer != nil { try await checkExtendedViewer(root, source: study.root, install: install) }
}

func comparePoints(_ local: [GridPoint], _ remote: [GridPoint]) throws {
    try expect(local.count == remote.count, "Grid size")
    for (a, b) in zip(local, remote) {
        try expect(a.i == b.i && a.j == b.j && simd_distance(a.ras.vector, b.ras.vector) < 0.0001, "Grid rotation or node order")
    }
}
