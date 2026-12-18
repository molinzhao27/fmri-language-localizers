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
     "has_v21_template":false,"tasks":[\(groups)]}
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

    let full = try response(summary: #""targets":3,"grids":2,"landmarks":4,"overlays":9,"functional_overlays":5,"overrides":[]"#)
    let older = try response(summary: #""targets":3,"grids":2,"landmarks":4,"overlays":9,"overrides":[]"#)
    let empty = try response(summary: #""targets":1,"grids":1,"landmarks":0,"overlays":4,"functional_overlays":null"#)
    try expect(full.summary.functionalOverlays == 5 && older.summary.functionalOverlays == nil &&
               empty.summary.functionalOverlays == nil && full.summary.overlays == 9, "functional_overlays decoding")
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
    print("Export request fields, overlay filtering, study reset and result summaries passed")
}
