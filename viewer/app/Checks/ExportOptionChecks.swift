import Foundation

private func encodedObject(_ payload: ExportRequestPayload) throws -> (object: [String: Any], text: String) {
    let encoder = JSONEncoder()
    encoder.outputFormatting = .sortedKeys
    let data = try encoder.encode(payload)
    guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
        throw PlanningError("Export request is not a JSON object")
    }
    return (object, String(decoding: data, as: UTF8.self))
}

private func study(_ subject: String, groups: String) throws -> LoadResponse {
    try JSONDecoder().decode(LoadResponse.self, from: Data("""
    {"subject":"\(subject)","t1_sha256":"\(String(repeating: "a", count: 64))","t1_shape":[192,244,232],
     "affine":[[1,0,0,-96],[0,1,0,-114],[0,0,1,-112],[0,0,0,1]],"center_ras":[0,0,0],"meshes":{},
     "has_v20_template":false,"tasks":[\(groups)]}
    """.utf8))
}

private func contrast(_ key: String, kind: String = "task", volume: Bool = true) -> String {
    #"{"key":"\#(key)","label":"\#(key)","kind":"\#(kind)","has_volume":\#(volume),"model":"\#(kind == "rest" ? "rest_fc" : "temporal_gls")"}"#
}

private func response(summary: String) throws -> ExportResponse {
    try JSONDecoder().decode(ExportResponse.self, from: Data("""
    {"folder":"/private/draft","zip":"/private/draft.zip","has_bsproj":false,"reconstructions":[],"warnings":[],
     "summary":{"subject":"DEMO",\(summary)}}
    """.utf8))
}

// Request encoding, overlay filtering, per-study reset, response decoding and summary text for export options.
@MainActor
func checkExportOptions() throws {
    let mark = LandmarkDTO(name: "Nasion", ras: [1, 2, 3], verified: true)
    let plain = try encodedObject(ExportRequestPayload(t1_sha256: "t1", targets: [], landmarks: [mark]))
    try expect(plain.object["extra_overlays"] as? [String] == [] && plain.text.contains(#""include_all_overlays":false"#) &&
               plain.object["t1_sha256"] as? String == "t1" && (plain.object["landmarks"] as? [Any])?.count == 1,
               "The three-argument request must send no extra maps and include_all_overlays false")
    let all = try encodedObject(ExportRequestPayload(t1_sha256: "t1", targets: [], landmarks: [],
                                                     extra_overlays: ["b/2", "a/1"], include_all_overlays: true))
    try expect(all.object["extra_overlays"] as? [String] == ["b/2", "a/1"] && all.text.contains(#""include_all_overlays":true"#),
               "Extra map keys must keep their order and include_all_overlays must encode as a JSON boolean")

    let state = AppState()
    state.loaded = try study("A", groups: """
    {"id":"production","label":"Production","contrasts":[\(contrast("production/sprod_gt_evsem")),
     \(contrast("production/surface_only", volume: false))]},
    {"id":"semantic","label":"Semantic","contrasts":[\(contrast("semantic/language_gt_control"))]},
    {"id":"rest","label":"Rest FC","contrasts":[\(contrast("rest/55b_L", kind: "rest", volume: false))]}
    """)
    let pick = try JSONDecoder().decode(PickResponse.self, from: Data("""
    {"ras":[-1,2,3],"ijk":[4,5,6],"region":"custom","z":3.9,"in_roi":true,
     "axes":[[1,0,0],[0,1,0],[0,0,1]],"grid_points":[{"i":0,"j":0,"ras":[-1,2,3],"in_roi":true}]}
    """.utf8))
    state.targets = [TargetPlan(name: "Task", key: "production/sprod_gt_evsem", threshold: 3.1, pick: pick,
                                allowBelowThreshold: false, grid: GridSettings(), validatedGrid: GridSettings())]
    try expect(state.exportableOverlays.map(\.key) == ["production/sprod_gt_evsem", "semantic/language_gt_control", "rest/55b_L"],
               "Rest maps are exportable and task maps without a native volume are not")
    state.selectedExtraOverlays = ["rest/55b_L", "production/sprod_gt_evsem", "production/surface_only",
                                   "missing/map", "semantic/language_gt_control"]
    try expect(state.extraOverlayKeys == ["semantic/language_gt_control", "rest/55b_L"],
               "Extra keys must follow load order without target, surface-only or unknown keys")
    try expect(AppState.extraOverlayKeys(["x", "y"], available: ["y", "x", "y"], targets: []) == ["y", "x"],
               "Extra keys must not repeat")
    try expect(state.exportOverlayCountText == "3 functional maps selected (1 target + 2 extra)" &&
               state.exportExtraMapCount == 2 && state.exportFootprintText?.contains("2 extra maps add about") == true,
               "Selected overlay count and footprint")
    state.selectedExtraOverlays = []
    try expect(state.extraOverlayKeys.isEmpty && state.exportFootprintText == nil &&
               state.exportOverlayCountText == "1 functional map selected (1 target + 0 extra)", "Target maps only")
    state.selectAllOverlays(kind: "rest")
    try expect(state.extraOverlayKeys == ["rest/55b_L"], "All rest")
    state.selectAllOverlays(kind: "task")
    try expect(state.selectedExtraOverlays == ["rest/55b_L", "semantic/language_gt_control"],
               "All task must add only exportable maps that no target uses")
    state.setExtraOverlay("rest/55b_L", selected: false)
    try expect(state.extraOverlayKeys == ["semantic/language_gt_control"], "Unchecking one map")
    state.exportAllOverlays = true
    try expect(state.exportOverlayCountText == "All 3 functional maps will be exported" && state.exportExtraMapCount == 2,
               "Export all counts every exportable map")
    state.exportAllOverlays = false

    // Keys from one study never reach a request for another. The filter drops
    // unknown keys, and loading a study clears the whole choice.
    state.loaded = try study("B", groups: """
    {"id":"production","label":"Production","contrasts":[\(contrast("production/other_gt_rest"))]}
    """)
    state.targets = []
    try expect(state.extraOverlayKeys.isEmpty && state.exportableOverlays.map(\.key) == ["production/other_gt_rest"],
               "Selection from another study passed the filter")
    state.exportAllOverlays = true
    state.pendingExportImagesOnly = true
    state.showExportOptionsSheet = true
    state.exportOptionsConfirmed = true
    state.selectedExtraOverlays = ["production/other_gt_rest"]
    state.resetExportOptions()
    try expect(state.selectedExtraOverlays.isEmpty && !state.pendingExportImagesOnly && !state.showExportOptionsSheet &&
               !state.exportOptionsConfirmed && state.exportAllOverlays, "A new study must clear the map choice but keep export all")
    state.exportAllOverlays = false
    state.showExportOptionsSheet = true
    state.exportOptionsDismissed()
    try expect(!state.exportOptionsConfirmed, "Cancel must not open the folder prompt")
    state.confirmExportOptions()
    try expect(!state.showExportOptionsSheet && state.exportOptionsConfirmed, "Confirming closes the sheet")
    state.exportOptionsDismissed()
    try expect(!state.exportOptionsConfirmed, "Dismissal consumes the confirmation")

    let full = try response(summary: #""targets":3,"grids":2,"landmarks":4,"overlays":9,"functional_overlays":5,"overrides":[],"lesion_overrides":["IFG","Grid_1"]"#)
    let older = try response(summary: #""targets":3,"grids":2,"landmarks":4,"overlays":9,"overrides":[]"#)
    let empty = try response(summary: #""targets":1,"grids":1,"landmarks":0,"overlays":4,"functional_overlays":null,"lesion_overrides":null"#)
    let emptyLesion = try response(summary: #""targets":1,"grids":1,"landmarks":0,"overlays":4,"lesion_overrides":[]"#)
    try expect(full.summary.functionalOverlays == 5 && older.summary.functionalOverlays == nil &&
               empty.summary.functionalOverlays == nil && full.summary.overlays == 9, "functional_overlays decoding")
    try expect(full.summary.lesionOverrides == ["IFG", "Grid_1"] && older.summary.lesionOverrides == [] &&
               empty.summary.lesionOverrides == [] && emptyLesion.summary.lesionOverrides == [],
               "lesion_overrides must decode present arrays and default to [] when absent or null")
    try expect(AppState.resultSummaryText(full.summary) ==
               "3 targets · 2 grids · 4 landmarks\n5 functional maps · 9 overlays in total with the atlas and ROI masks",
               "Result summary with functional maps")
    try expect(AppState.resultSummaryText(older.summary) == "3 targets · 2 grids · 4 landmarks · 9 overlays" &&
               AppState.resultSummaryText(empty.summary) == "1 target · 1 grid · 0 landmarks · 4 overlays",
               "Result summary from an engine without functional_overlays")
    try expect(AppState.overlayCountText(all: false, available: 34, targets: 1, extra: 3) ==
               "4 functional maps selected (1 target + 3 extra)" &&
               AppState.overlayCountText(all: true, available: 34, targets: 1, extra: 3) ==
               "All 34 functional maps will be exported", "Overlay count text")
    try expect(AppState.mapBytes(shape: [192, 244, 232]) == 352 + 4 * 192 * 244 * 232 &&
               AppState.mapBytes(shape: [10, 10]) == nil && AppState.mapBytes(shape: [0, 4, 4]) == nil,
               "Float32 NIfTI footprint")
    try expect(AppState.footprintText(mapBytes: 43_000_000, extra: 1).contains("1 extra map adds about"), "Footprint wording")
    try checkLesionExportGate()
    try checkStateMachineHygiene()
    print("Export request fields, overlay filtering, study reset, lesion export gate, state hygiene and result summaries passed")
}

@MainActor
private func checkLesionExportGate() throws {
    let state = AppState()
    state.loaded = try study("LESION", groups: """
    {"id":"production","label":"Production","contrasts":[\(contrast("production/sprod_gt_evsem"))]}
    """)
    state.space = try VoxelSpace(shape: [192, 244, 232],
                                 affine: [[1, 0, 0, -96], [0, 1, 0, -114], [0, 0, 1, -112], [0, 0, 0, 1]])
    state.setTMSMode(true)

    let safePick = try JSONDecoder().decode(PickResponse.self, from: Data("""
    {"ras":[-1,2,3],"ijk":[95,116,115],"region":"L-IFG","z":4.2,"in_roi":true,"in_lesion":false,"distance_to_lesion_mm":12.0,
     "axes":[[1,0,0],[0,1,0],[0,0,1]],"curved":false,"trajectory":true,
     "grid_points":[{"i":0,"j":0,"ras":[-1,2,3],"in_roi":true,"in_lesion":false,"distance_to_lesion_mm":12.0}]}
    """.utf8))
    var gridNodes = [[String: Any]]()
    for j in -1...1 {
        for i in -1...1 {
            let near = (i == 1 && j == 0)
            gridNodes.append(["i": i, "j": j, "ras": [-1 + Double(i * 10), 2 + Double(j * 10), 3],
                              "in_roi": true, "in_lesion": false, "distance_to_lesion_mm": near ? 3.5 : 12.0])
        }
    }
    let gridObject: [String: Any] = [
        "ras": [-1, 2, 3], "ijk": [95, 116, 115], "region": "L-STG", "z": 4.4, "in_roi": true,
        "in_lesion": false, "distance_to_lesion_mm": 12.0, "axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "curved": true, "trajectory": true, "grid_points": gridNodes,
    ]
    let gridPick = try JSONDecoder().decode(PickResponse.self, from: JSONSerialization.data(withJSONObject: gridObject))
    let gridSettings = GridSettings(size: 3, spacing: 10, angle: 0, curved: true)

    let safeTarget = TargetPlan(name: "Safe", key: "production/sprod_gt_evsem", threshold: 3.1, pick: safePick,
                                allowBelowThreshold: false, grid: GridSettings(), validatedGrid: GridSettings())
    var safeConfirmed = safeTarget
    safeConfirmed.confirmedLesion = true
    let unconfirmedGrid = TargetPlan(name: "GridLesion", key: "production/sprod_gt_evsem", threshold: 3.1, pick: gridPick,
                                     allowBelowThreshold: false, grid: gridSettings, validatedGrid: gridSettings)

    // Payload encoding: allow_lesion_proximity is emitted as true ONLY when lesion-proximate AND confirmed.
    func targetJSON(_ payload: ExportTargetPayload) throws -> [String: Any] {
        guard let obj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(payload)) as? [String: Any] else {
            throw PlanningError("Target payload is not a JSON object")
        }
        return obj
    }
    try expect(targetJSON(safeTarget.payload)["allow_lesion_proximity"] == nil &&
               targetJSON(safeConfirmed.payload)["allow_lesion_proximity"] == nil &&
               targetJSON(unconfirmedGrid.payload)["allow_lesion_proximity"] == nil,
               "allow_lesion_proximity must be omitted for non-lesion or unconfirmed targets")
    var confirmedGrid = unconfirmedGrid
    confirmedGrid.confirmedLesion = true
    try expect(targetJSON(confirmedGrid.payload)["allow_lesion_proximity"] as? Bool == true,
               "allow_lesion_proximity must encode true for a confirmed lesion-proximate target")

    // AppState surfaces exportLesionTargets and refuses direct makePayload() until confirmed.
    state.targets = [safeTarget, unconfirmedGrid]
    try expect(state.exportLesionTargets.map(\.name) == ["GridLesion"] &&
               state.exportDetails.contains("Lesion proximity · GridLesion") &&
               unconfirmedGrid.needsLesionConfirmation &&
               unconfirmedGrid.lesionStatusDetail == "Grid within 5 mm of lesion (min 3.5 mm)",
               "AppState must surface lesion-proximate targets with distance detail")
    var blockedMessage: String?
    do { _ = try state.makePayload() } catch { blockedMessage = error.localizedDescription }
    try expect(blockedMessage?.contains("Confirm lesion proximity before exporting") == true,
               "makePayload must reject unconfirmed lesion-proximate targets · \(blockedMessage ?? "succeeded")")

    // exportProject opens ExportOptionsSheet even for an unconfirmed grid target so the user can review & acknowledge.
    state.exportProject()
    try expect(state.showExportOptionsSheet && state.panelError == nil &&
               !state.exportLesionAcknowledged && !state.canConfirmExportOptions,
               "exportProject must open ExportOptionsSheet with lesion acknowledgment required")

    // confirmExportOptions is blocked while exportLesionAcknowledged is false.
    state.confirmExportOptions()
    try expect(state.showExportOptionsSheet && !state.exportOptionsConfirmed && !state.targets[1].confirmedLesion,
               "confirmExportOptions must not proceed without explicit lesion acknowledgment")

    // Canceling after toggling resets acknowledgment without confirming targets.
    state.exportLesionAcknowledged = true
    state.showExportOptionsSheet = false
    state.exportOptionsDismissed()
    try expect(!state.exportLesionAcknowledged && !state.exportOptionsConfirmed && !state.targets[1].confirmedLesion,
               "Canceling ExportOptionsSheet must reset acknowledgment without confirming lesion targets")

    // Reopen, acknowledge, confirm: targets become confirmed and makePayload encodes allow_lesion_proximity: true.
    state.exportProject()
    try expect(state.showExportOptionsSheet && !state.exportLesionAcknowledged && !state.canConfirmExportOptions,
               "Reopening ExportOptionsSheet resets acknowledgment")
    state.exportLesionAcknowledged = true
    try expect(state.canConfirmExportOptions, "Acknowledging lesion proximity enables export confirmation")
    state.confirmExportOptions()
    try expect(!state.showExportOptionsSheet && state.exportOptionsConfirmed &&
               !state.targets[0].confirmedLesion && state.targets[1].confirmedLesion,
               "confirmExportOptions marks lesion-proximate targets confirmed and closes the sheet")

    let payload = try state.makePayload()
    let wire = try encodedObject(payload)
    guard let wireTargets = wire.object["targets"] as? [[String: Any]], wireTargets.count == 2 else {
        throw PlanningError("Expected two encoded export targets")
    }
    try expect(wireTargets[0]["allow_lesion_proximity"] == nil &&
               wireTargets[1]["allow_lesion_proximity"] as? Bool == true,
               "makePayload must omit allow_lesion_proximity for safe targets and send true for confirmed lesion targets")

    // Even for already-confirmed lesion targets, opening ExportOptionsSheet still requires re-acknowledgment.
    state.exportOptionsConfirmed = false
    state.exportProject()
    try expect(state.showExportOptionsSheet && !state.exportLesionAcknowledged && !state.canConfirmExportOptions,
               "ExportOptionsSheet must still require explicit acknowledgment when lesion targets are present")
    state.exportLesionAcknowledged = true
    state.resetExportOptions()
    try expect(!state.exportLesionAcknowledged && !state.showExportOptionsSheet,
               "resetExportOptions must clear lesion acknowledgment")
}

@MainActor
private func checkStateMachineHygiene() throws {
    let state = AppState()
    state.loaded = try study("HYGIENE", groups: """
    {"id":"production","label":"Production","contrasts":[\(contrast("production/sprod_gt_evsem"))]}
    """)
    state.space = try VoxelSpace(shape: [192, 244, 232],
                                 affine: [[1, 0, 0, -96], [0, 1, 0, -114], [0, 0, 1, -112], [0, 0, 0, 1]])
    state.setTMSMode(true)
    let undo = UndoManager()
    undo.groupsByEvent = false
    state.undoManager = undo

    let pick = try JSONDecoder().decode(PickResponse.self, from: Data("""
    {"ras":[-1,2,3],"ijk":[95,116,115],"region":"L-IFG","z":4.2,"in_roi":true,
     "axes":[[1,0,0],[0,1,0],[0,0,1]],"curved":false,"trajectory":true,
     "grid_points":[{"i":0,"j":0,"ras":[-1,2,3],"in_roi":true}]}
    """.utf8))
    func makeTarget(_ name: String) -> TargetPlan {
        TargetPlan(name: name, key: "production/sprod_gt_evsem", threshold: 3.1, pick: pick,
                   allowBelowThreshold: false, grid: GridSettings(), validatedGrid: GridSettings())
    }

    // 1) Cmd+Z (restoreTarget) is blocked when !tmsMode, showExportOptionsSheet, or isBusy.
    let t1 = makeTarget("T1")
    state.targets = [t1]
    undo.beginUndoGrouping()
    state.deleteTarget(t1.id)
    undo.endUndoGrouping()
    try expect(state.targets.isEmpty, "Target deleted in TMS mode")
    state.setTMSMode(false)
    undo.undo()
    try expect(state.targets.isEmpty, "restoreTarget must be blocked when !tmsMode")

    state.setTMSMode(true)
    let t2 = makeTarget("T2")
    state.targets = [t2]
    state.showExportOptionsSheet = true
    state.deleteTarget(t2.id)
    try expect(state.targets.count == 1, "deleteTarget must be blocked while showExportOptionsSheet is open")
    state.showExportOptionsSheet = false
    undo.beginUndoGrouping()
    state.deleteTarget(t2.id)
    undo.endUndoGrouping()
    state.showExportOptionsSheet = true
    undo.undo()
    try expect(state.targets.isEmpty, "restoreTarget must be blocked while showExportOptionsSheet is open")
    state.showExportOptionsSheet = false

    let t3 = makeTarget("T3")
    state.targets = [t3]
    undo.beginUndoGrouping()
    state.deleteTarget(t3.id)
    undo.endUndoGrouping()
    state.request(.export, operation: {
        try await Task.sleep(for: .seconds(60))
        return true
    }) { _ in }
    try expect(state.isBusy, "Pending export channel must mark state busy")
    undo.undo()
    try expect(state.targets.isEmpty, "restoreTarget must be blocked while isBusy")
    state.cancel(.export)
    try expect(!state.isBusy, "Canceled export clears busy state")

    let t4 = makeTarget("T4")
    state.targets = [t4]
    undo.beginUndoGrouping()
    state.deleteTarget(t4.id)
    undo.endUndoGrouping()
    undo.undo()
    try expect(state.targets.map(\.id) == [t4.id], "restoreTarget must still succeed in TMS mode when idle and no options sheet is open")

    // 2) dirtyGeneration prevents clearing dirty when edits occur mid-export.
    state.dirty = false
    let gen0 = state.dirtyGeneration
    state.renameTarget(t4.id, name: "T4_edit1")
    try expect(state.dirty && state.dirtyGeneration == gen0 + 1, "Target edit must set dirty and increment dirtyGeneration")
    let startGen = state.dirtyGeneration
    state.renameTarget(t4.id, name: "T4_edit2")
    try expect(state.dirty && state.dirtyGeneration == startGen + 1, "Edits while already dirty must still increment dirtyGeneration")
    let exportReply = try response(summary: #""targets":1,"grids":0,"landmarks":0,"overlays":4,"functional_overlays":1,"overrides":[]"#)
    state.applyExportResult(exportReply, imagesOnly: true, startGeneration: startGen)
    try expect(state.dirty, "Export completion must NOT clear dirty when edits occurred mid-export")
    let settledGen = state.dirtyGeneration
    state.applyExportResult(exportReply, imagesOnly: true, startGeneration: settledGen)
    try expect(!state.dirty, "Export completion must clear dirty when dirtyGeneration is unchanged")

    // 3) draggingGrid is flushed at the start of selectTarget and armLandmark.
    var editedA = makeTarget("A")
    editedA.grid.angle = 45
    let targetB = makeTarget("B")
    state.targets = [editedA, targetB]
    state.study = StudyContext(root: FileManager.default.temporaryDirectory,
                               id: StudyID(subject: "HYGIENE", session: nil),
                               cache: FileManager.default.temporaryDirectory)
    state.setGridEditing(true, id: editedA.id)
    try expect(state.draggingGrid == editedA.id, "Dragging grid set")
    state.selectTarget(targetB.id)
    try expect(state.draggingGrid == nil && state.running.contains(.grid(editedA.id)),
               "selectTarget must flush pending draggingGrid and trigger syncGrid")
    state.cancel(.grid(editedA.id))

    state.setGridEditing(true, id: editedA.id)
    try expect(state.draggingGrid == editedA.id, "Dragging grid set before armLandmark")
    state.armLandmark(state.landmarks[0].name)
    try expect(state.draggingGrid == nil && state.running.contains(.grid(editedA.id)),
               "armLandmark must flush pending draggingGrid and trigger syncGrid")
    state.cancel(.grid(editedA.id))
    state.study = nil
}
