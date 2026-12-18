import Foundation

// Engine landmark text as the check returns it: hard errors, soft warnings with the landmark name in
// front, the bookkeeping notes, and the image-support sentences for the T1 signal, the scan edge,
// the T1 edge against the Skin and the mirrored ears.
private let weakTip = "Nose tip: Weak local T1 signal (peak 4.9% of median brain intensity within 3 mm inward). " +
    "Verify this landmark carefully on 2D T1 slices."
private let edgeTip = "nose TIP: Near the acquired scan edge (1.19 mm margin). This landmark may be cropped. " +
    "Check the 2D T1 slices."
private let skinEdge = "Nose tip: T1 air–skin transition is 3.10 mm from the landmark and 3.05 mm from Skin " +
    "along the local normal. Inspect the orthogonal 2D T1 slices."
private let mirrored = "Left notch above tragus: Mirrored ear landmarks differ by 11.07 mm total, including " +
    "10.45 mm anterior–posterior (A–P). Check the notch just above each tragus on 2D T1 slices. " +
    "Earplugs can shift the tragus itself."

// Sorting, labels and review steps for landmark messages, plus the AppState bookkeeping around them.
@MainActor
func checkLandmarkFeedback() throws {
    let names = LandmarkEntry.defaultNames

    // Codes become plain words in a single pass, so a label is never rewritten by a shorter code,
    // and a code inside a longer word or file name stays as it is.
    try expect(LandmarkEntry.humanize("Nose tip: defaced_or_flat_profile") == "Nose tip: flat or defaced nasal profile" &&
               LandmarkEntry.humanize("Nasion: fov_clipped.") == "Nasion: near scan edge." &&
               LandmarkEntry.humanize("defaced") == "defaced T1" &&
               LandmarkEntry.humanize("sub-DEMO_extra_01_defaced.nii") == "sub-DEMO_extra_01_defaced.nii",
               "Landmark codes must be replaced once, as whole words")
    try expect(LandmarkFeedback.plainLists("Mark all four landmarks or omit them. missing=['Nose tip'] unexpected=[]") ==
               "Mark all four landmarks or omit them. Missing: Nose tip." &&
               LandmarkFeedback.plainLists("Unexpected landmarks. missing=['Nasion', 'Nose tip'] unexpected=['Chin']") ==
               "Unexpected landmarks. Missing: Nasion, Nose tip. Unexpected: Chin.",
               "Python lists from the engine must read as plain text")

    let feedback = LandmarkFeedback(
        names: names,
        errors: ["Nasion: not_on_skin"],
        warnings: ["Mark all four landmarks or omit them. missing=['Nose tip'] unexpected=[]", "Nasion: not_on_skin",
                   weakTip, "Left notch above tragus: notch_asymmetry", mirrored, "Right notch above tragus: notch_asymmetry",
                   edgeTip, skinEdge, "Unverified landmarks require explicit confirmation: Nasion, Nose tip.",
                   "A new general engine warning.", weakTip],
        notes: ["Nose tip: no_nose_peak"])
    let shown = feedback.lines.map { "\($0.kind)|\($0.landmark ?? "-")|\($0.text)" }
    let expected = [
        "error|Nasion|Not on skin surface",
        "warning|Nose tip|" + weakTip.dropFirst("Nose tip: ".count),
        "warning|Nose tip|" + edgeTip.dropFirst("nose TIP: ".count),
        "warning|Nose tip|" + skinEdge.dropFirst("Nose tip: ".count),
        "warning|Left notch above tragus|Asymmetric ear notches",
        "warning|Left notch above tragus|" + mirrored.dropFirst("Left notch above tragus: ".count),
        "warning|Right notch above tragus|Asymmetric ear notches",
        "warning|-|A new general engine warning.",
        "status|Nose tip|Nose tip not found",
        "status|-|Mark all four landmarks or omit them. Missing: Nose tip.",
        "status|-|Unverified landmarks require explicit confirmation: Nasion, Nose tip.",
    ]
    try expect(shown == expected, "Landmark messages lost, duplicated, misplaced or out of order: \(shown)")
    try expect(Set(feedback.lines.map(\.id)).count == feedback.lines.count, "Landmark message IDs must be unique")
    try expect(feedback.severity() == .error && feedback.severity(for: names[0]) == .error &&
               feedback.severity(for: names[1]) == .warning && feedback.severity(for: names[3]) == .warning &&
               feedback.problems(for: names[1]).count == 3 && feedback.problems(for: names[1]).allSatisfy { $0.kind == .warning },
               "Row severity must ignore progress notes and count every error and warning")
    let quiet = LandmarkFeedback(warnings: ["Unverified landmarks require explicit confirmation: Nasion."])
    try expect(quiet.severity() == nil && quiet.lines.count == 1 && quiet.lines[0].landmark == nil &&
               LandmarkFeedback().lines.isEmpty && LandmarkFeedback(warnings: ["Nasion:", "  "]).lines.map(\.text) == ["Nasion:"],
               "Progress notes, empty messages and a bare name must not become landmark problems")

    // The check keeps its warnings next to its hard errors, and blockingErrors matches validate().
    for json in [#"{"valid":true,"can_export":true,"errors":[],"warnings":["Nasion: fov_clipped"]}"#,
                 #"{"valid":false,"errors":["Nasion: not_on_skin","Nose tip: off_midline"],"warnings":["Nose tip: x"]}"#,
                 #"{"error":"Worker failed","warnings":[]}"#, #"{"valid":false,"note":"Check sides."}"#, #"{"ok":false}"#,
                 #"{"valid":true,"can_export":false}"#] {
        let check = try JSONDecoder().decode(LandmarkCheck.self, from: Data(json.utf8))
        var thrown: String?
        do { try check.validate() } catch { thrown = error.localizedDescription }
        try expect(thrown == (check.blockingErrors.isEmpty ? nil : check.blockingErrors.joined(separator: " · ")),
                   "blockingErrors disagrees with validate() for \(json)")
    }

    // A saved point is reviewed, which centers the views on it, before it can be verified.
    try expect(LandmarkStep(placed: true, verified: false, active: false) == .review &&
               LandmarkStep(placed: true, verified: false, active: true) == .verify &&
               LandmarkStep(placed: true, verified: true, active: false) == .verified &&
               LandmarkStep(placed: true, verified: true, active: true) == .verified &&
               LandmarkStep(placed: false, verified: false, active: false) == .verify &&
               LandmarkStep(placed: false, verified: false, active: true) == .verify &&
               [LandmarkStep.review, .verify, .verified].map(\.title) == ["Review", "Verify", "Verified"],
               "Landmark review steps")

    let state = AppState()
    state.loaded = try JSONDecoder().decode(LoadResponse.self, from: Data("""
    {"subject":"DEMO","t1_sha256":"\(String(repeating: "b", count: 64))","t1_shape":[192,244,232],
     "affine":[[1,0,0,-96],[0,1,0,-114],[0,0,1,-112],[0,0,0,1]],"center_ras":[0,0,0],"meshes":{},
     "has_v21_template":false,"tasks":[]}
    """.utf8))
    state.setTMSMode(true)
    try expect(state.tmsMode && state.viewMode == .slices, "Planning without surfaces opens the slices")
    for i in state.landmarks.indices.dropFirst() { state.landmarks[i].ras = [Double(i), 2, 3] }
    state.landmarkNotes = ["Nasion: no_nasion_saddle"]
    state.checkWarnings = [weakTip, "Unverified landmarks require explicit confirmation: Nose tip."]
    state.checkErrors = ["Nasion: not_on_skin", "Nose tip: off_midline"]
    try expect(state.landmarkFeedback.lines(.status).map(\.text).contains("Nasion saddle not found") &&
               state.checkError == "Nasion: not on skin surface · Nose tip: off midline" &&
               state.landmarkNote == "Nasion: nasion saddle not found" && state.landmarkIssue == "Place all four landmarks or clear them for export.",
               "Missing landmarks show the detector notes and keep every error")
    state.landmarks[0].ras = [0, 2, 3]
    try expect(!state.landmarkFeedback.lines(.status).map(\.text).contains("Nasion saddle not found") &&
               state.landmarkIssue == state.checkError, "Detector notes end once all four landmarks are placed")

    // Back to the saved point: an unconfirmed slice cursor is dropped and the crosshair returns.
    state.armLandmark(names[1])
    try expect(state.placingLandmark == names[1] && state.crosshair == [1, 2, 3], "Review centers the crosshair on the point")
    state.landmarkCursor = [9, 9, 9]
    state.crosshair = [9, 9, 9]
    state.showSavedLandmark()
    try expect(state.landmarkCursor == nil && state.crosshair == [1, 2, 3] && state.placingLandmark == names[1],
               "Saved point returns the slices to the stored landmark without moving it")

    // Without a study there is nothing to check, so no message stays behind.
    state.checkLandmarks()
    try expect(state.checkErrors.isEmpty && state.checkWarnings.isEmpty && !state.landmarksChecked,
               "A check without a study must clear its messages")
    state.checkWarnings = [weakTip]
    state.checkErrors = ["Nasion: not_on_skin"]
    state.clearLandmarks()
    try expect(state.landmarkFeedback.lines.isEmpty && state.checkError == nil && state.placedCount == 0,
               "Clearing landmarks clears every message")
    print("Landmark messages, code labels, check errors with warnings, review steps and saved-point return passed")
}
