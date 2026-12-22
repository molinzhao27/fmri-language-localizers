import Foundation

// Contrast direction, unsaved work, undo and slice scrolling, against a small fake engine.
@MainActor
func checkPlanState(_ root: URL) async throws {
    try checkContrastDirections()
    try await checkUnsavedWorkAndBlockedUndo()
    try await checkSliceScrolling(root)
}

// One task whose stored contrasts are the given (A, B) directions.
private func planLoad(_ pairs: [(String, String)] = [("a", "b")]) throws -> LoadResponse {
    let rows = pairs.map { a, b in
        #"{"a":"\#(a)","b":"\#(b)","contrast":"\#(a)_gt_\#(b)","map_key":"task/\#(a)_gt_\#(b)","versions":["block"]}"#
    }.joined(separator: ",")
    return try JSONDecoder().decode(LoadResponse.self, from: Data("""
    {"subject":"PLAN","t1_sha256":"\(String(repeating: "a", count: 64))","t1_shape":[192,244,232],
     "affine":[[1,0,0,-96],[0,1,0,-114],[0,0,1,-112],[0,0,0,1]],"center_ras":[0,0,0],"meshes":{},
     "has_v20_template":false,"tasks":[],"viewer":{"tasks":[
      {"id":"task","title":"Task","levels":[["a","A"],["b","B"],["c","C"]],"first":["a","b"],"pairs":[\(rows)]}]}}
    """.utf8))
}

private func planSpace() throws -> VoxelSpace {
    try VoxelSpace(shape: [192, 244, 232], affine: [[1, 0, 0, -96], [0, 1, 0, -114], [0, 0, 1, -112], [0, 0, 0, 1]])
}

@MainActor
private func checkContrastDirections() throws {
    let loaded = try planLoad([("a", "b"), ("b", "a"), ("c", "a")])
    let catalog = OverlayCatalog(loaded)
    guard let both = catalog.tasks.first else { throw PlanningError("Missing contrasts") }
    try expect(both.pair("a", "b")?.mapKey == "task/a_gt_b" && both.pair("b", "a")?.mapKey == "task/b_gt_a",
               "Each direction must use its own map when both exist")
    try expect(both.pair("a", "c")?.mapKey == "task/c_gt_a", "A lone map must still serve the reversed direction")

    let state = AppState()
    state.loaded = loaded
    state.catalog = catalog
    state.selectedTaskID = "task"
    state.conditionA = "a"
    state.conditionB = "b"
    try expect(state.pair?.mapKey == "task/a_gt_b" && state.sign == 1, "Stored direction")
    state.swapConditions()
    try expect(state.conditionA == "b" && state.pair?.mapKey == "task/b_gt_a" && state.sign == 1,
               "Swapping must switch to the stored opposite map instead of negating this one")
    state.conditionA = "a"
    state.conditionB = "c"
    try expect(state.pair?.mapKey == "task/c_gt_a" && state.sign == -1, "Only a lone reversed map is negated")
}

@MainActor
private func checkUnsavedWorkAndBlockedUndo() async throws {
    let state = AppState()
    state.loaded = try planLoad()
    state.space = try planSpace()
    state.setTMSMode(true)
    let name = state.landmarks[0].name
    state.landmarks[0].ras = [0, 80, 0]
    state.landmarks[0].source = "auto"
    try expect(!state.hasUnsavedWork, "An automatic proposal is not the operator's work")
    state.placingLandmark = name
    state.placeLandmark(at: [1, 81, 2])
    try expect(state.targets.isEmpty && state.hasUnsavedWork, "A placed landmark without targets counts as unsaved")
    state.dirty = false
    try expect(!state.hasUnsavedWork, "Exported landmarks are saved")
    state.landmarks[0].source = "auto"
    state.verifyLandmark(name)
    try expect(state.hasUnsavedWork, "A verified landmark counts as unsaved")
    state.clearLandmarks()
    try expect(!state.hasUnsavedWork, "Nothing is left to lose after clearing every landmark")

    let undo = UndoManager()
    undo.groupsByEvent = false
    state.undoManager = undo
    let pick = try JSONDecoder().decode(PickResponse.self, from: Data("""
    {"ras":[-1,2,3],"ijk":[95,116,115],"region":"L-IFG","z":4.2,"in_roi":true,
     "axes":[[1,0,0],[0,1,0],[0,0,1]],"grid_points":[{"i":0,"j":0,"ras":[-1,2,3],"in_roi":true}]}
    """.utf8))
    let target = TargetPlan(name: "T", key: "task/a_gt_b", threshold: 3.1, pick: pick, allowBelowThreshold: false,
                            grid: GridSettings(), validatedGrid: GridSettings())
    let blocks: [(String, () -> Void, () -> Void)] = [
        ("TMS mode is off", { state.setTMSMode(false) }, { state.setTMSMode(true) }),
        ("the export options are open", { state.showExportOptionsSheet = true }, { state.showExportOptionsSheet = false }),
        ("an export is running", {
            state.request(.export, operation: { try await Task.sleep(for: .seconds(60)) }) { _ in }
        }, { state.cancel(.export) }),
    ]
    for (reason, block, unblock) in blocks {
        state.targets = [target]
        undo.beginUndoGrouping()
        state.deleteTarget(target.id)
        undo.endUndoGrouping()
        block()
        undo.undo()
        try expect(state.targets.isEmpty, "Undo must stay blocked while \(reason)")
        // The entry returns once the current undo has finished.
        try await Task.sleep(for: .milliseconds(20))
        try expect(undo.canUndo, "A blocked undo was used up while \(reason)")
        try expect(state.issues.contains { $0.text.hasPrefix("Cannot restore T") }, "Say why undo did nothing while \(reason)")
        unblock()
        undo.undo()
        try expect(state.targets.map(\.id) == [target.id], "Undo must restore the target after \(reason)")
        undo.redo()
        try expect(state.targets.isEmpty, "Redo after a blocked undo")
        undo.removeAllActions()
    }
}

@MainActor
private func checkSliceScrolling(_ root: URL) async throws {
    let folder = root.appendingPathComponent("scrolling", isDirectory: true)
    try AppState.makePrivateDirectory(folder)
    let script = folder.appendingPathComponent("engine.py")
    try #"""
    import json, os, struct, sys, time, zlib
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress((b"\0" + bytes(24)) * 8)) + chunk(b"IEND", b""))
    print('{"ready":true,"version":1}', flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        reply, args = {"id": request["id"], "ok": False, "error": "not available"}, request["args"]
        if request["cmd"] == "ping":
            reply = {"id": request["id"], "ok": True, "result": {}}
        if request["cmd"] == "slices":
            time.sleep(.04)
            os.makedirs(args["out"], exist_ok=True)
            with open(os.path.join(os.path.dirname(__file__), "calls"), "a") as log:
                log.write(json.dumps(args) + "\n")
            result = dict(ijk=[round(x + o) for x, o in zip(args["ras"], (96, 114, 112))], ras=args["ras"],
                          shape=[192, 244, 232], affine=[[1, 0, 0, -96], [0, 1, 0, -114], [0, 0, 1, -112], [0, 0, 0, 1]],
                          key=args.get("map"), threshold=args.get("threshold"), vmax=args.get("vmax"), warnings=[])
            for name, axes, flip in (("axial", [0, 1, 2], True), ("coronal", [0, 2, 1], True), ("sagittal", [1, 2, 0], False)):
                path = os.path.join(args["out"], name + ".png")
                open(path, "wb").write(png)
                result[name] = dict(path=path, box=[0, 0, 8, 8], axes=axes, flip_x=flip,
                                    labels=["R", "L", "A", "P"] if flip else ["P", "A", "S", "I"])
            reply = {"id": request["id"], "ok": True, "result": result}
        print(json.dumps(reply), flush=True)
    """#.write(to: script, atomically: true, encoding: .utf8)
    let bridge = EngineBridge(installation: try EngineInstallation(python: EngineInstallation.resolve().python, script: script))
    let state = AppState(bridge: bridge, cache: folder)
    defer { state.closeStudy() }
    state.loaded = try planLoad()
    let space = try planSpace()
    state.space = space
    state.study = StudyContext(root: folder, id: StudyID(subject: "PLAN", session: nil), cache: folder)
    state.crosshair = space.ras(for: [96, 114, 40])
    state.setTMSMode(true)
    try await settle(state, "first slices", allowIssue: true)
    try expect(state.sliceFrame?.info.ijk == [96, 114, 40], "First slice")

    // Sixty wheel steps in about half a second, each shorter than one render.
    state.placingLandmark = state.landmarks[0].name
    var shown = [Int]()
    for _ in 0..<60 {
        state.stepSlice(axis: 2, delta: 1)
        try expect(state.requestedSlice != nil && !state.canCommitSliceLandmark, "A slice still loading could be committed")
        try await Task.sleep(for: .milliseconds(8))
        if let z = state.sliceFrame?.info.ijk[2], z != shown.last { shown.append(z) }
        try expect(state.canCommitSliceLandmark == false || state.sliceFrame?.info.ijk == space.voxel(for: state.crosshair!),
                   "A slice from an earlier step could be committed")
    }
    try expect(shown.count >= 5, "Slices froze while scrolling, showing only \(shown)")
    try expect(shown == shown.sorted(), "Slices ran backwards \(shown)")
    try await settle(state, "end of scrolling", allowIssue: true)
    try expect(state.sliceFrame?.info.ijk == [96, 114, 100] && state.requestedSlice == nil && state.canCommitSliceLandmark,
               "Scrolling must end on the newest slice")
    let calls = try String(contentsOf: folder.appendingPathComponent("calls"), encoding: .utf8).split(separator: "\n")
    try expect(calls.count < 40, "Scrolling queued \(calls.count) renders")
    // A click or slider change during scrolling replaces the running render instead of waiting for it.
    state.stepSlice(axis: 2, delta: 1)
    state.moveCrosshair(to: space.ras(for: [100, 120, 50])!)
    try await settle(state, "click while scrolling", allowIssue: true)
    try expect(state.sliceFrame?.info.ijk == [100, 120, 50] && state.requestedSlice == nil, "Click while scrolling")
    print("Slice scrolling showed \(shown.count) positions in \(calls.count) renders")
}
