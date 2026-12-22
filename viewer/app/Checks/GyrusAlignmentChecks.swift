import AppKit
import Foundation
import SceneKit
import SwiftUI
import simd

// Offline checks for the gyrus-perpendicular coil alignment (mid_normal_tensor_v1) and the scalp-flush
// contact (skin_ray_v2): response decoding, pick requests, angle arithmetic, the coil readout, export
// payloads, the coil angle slider and the 3D gyrus guide. None of them starts the Python engine.

// The engine's own sentences, word for word as brainsight_cortex.py and brainsight_trajectory.py write them.
private let ambiguousSentence = "Gyrus handle polarity is ambiguous. Review the direction or flip by 180°."
private let anteriorSentence = "The suggested handle points anteriorly. Review face and coil access."
private let lowCoherenceSentence = "Gyrus alignment unavailable. Low coherence of the gyrus direction (< 0.30)."
private let noSurfaceSentence = "Gyrus alignment unavailable. No native L cortical surface."
private let zeroFallbackSentence = "Using the 0° fallback angle. Review handle direction."
private let brainNormalSentence = "The scalp normal differs from the brain normal by more than 40°. " +
    "Using the brain-normal fallback. Depth is estimated from the head mask."
private let diskSentence = "Skin rises 3.40 mm above the 28 mm tangent disk. Review coil access."
private let steepSentence = "Steep scalp angle (>30°). Review coil access near the ear or face."
private let checkKey = "production/sprod_gt_evsem"
private let identityFrame: [[Double]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
// Every pick field that an engine from before the gyrus alignment and skin_ray_v2 contact omits.
private let alignmentFields = [
    "angle_mode", "input_coil_angle", "coil_angle", "gyrus_angle", "gyrus_coherence", "gyrus_trace",
    "gyrus_sign_score", "alignment_method", "alignment_status", "alignment_source", "alignment_vertex",
    "alignment_hemisphere", "alignment_warnings", "trajectory_version", "contact_status", "tilt_deg",
    "angle_from_brain_deg", "min_skin_distance_mm", "disk_rise_mm", "contact_warnings",
]

// A one-node trajectory pick from the current engine in gyrus mode, with every alignment and contact field:
// an accepted fit at 31.25° and a flush contact 18.5 mm out along Z. `changes` replaces fields (NSNull for a
// JSON null) and `removing` drops them, as an older engine would. Extra keys the viewer does not read stay in,
// because clients must ignore them.
@MainActor
private func alignedPick(_ changes: [String: Any] = [:], removing: [String] = [], axes: [[Double]] = identityFrame,
                         decoder: JSONDecoder = JSONDecoder()) throws -> PickResponse {
    let z = axes[2]
    var object: [String: Any] = [
        "ras": [-1, 2, 3], "ijk": [95, 116, 115], "region": "L-precentral", "z": 3.9, "in_roi": true,
        "hemisphere": "L", "surface_vertex": 1234, "map_hash": "hash", "axes": axes, "axes_method": "scalp_normal",
        "curved": false, "trajectory": true, "trajectory_method": "scalp_normal", "depth_mm": 18.5, "angle_sign": 1,
        "scalp_ras": [-1 + 18.5 * z[0], 2 + 18.5 * z[1], 3 + 18.5 * z[2]],
        "grid_points": [["i": 0, "j": 0, "ras": [-1, 2, 3], "in_roi": true]], "warnings": [String](),
        "angle_mode": "gyrus", "input_coil_angle": 0, "coil_angle": 31.25, "gyrus_angle": 31.25,
        "gyrus_coherence": 0.67, "gyrus_trace": 0.41, "gyrus_sign_score": 0.42,
        "alignment_method": "mid_normal_tensor_v1", "alignment_status": "ok", "alignment_source": "midthickness",
        "alignment_vertex": 1234, "alignment_hemisphere": "L", "alignment_warnings": [String](),
        "trajectory_version": "skin_ray_v2", "contact_status": "ok", "tilt_deg": 0.004, "angle_from_brain_deg": 6.5,
        "min_skin_distance_mm": 18.2, "disk_rise_mm": 1.2, "contact_warnings": [String](),
    ]
    object.merge(changes) { $1 }
    for key in removing { object.removeValue(forKey: key) }
    return try decoder.decode(PickResponse.self, from: JSONSerialization.data(withJSONObject: object))
}

@MainActor
private func markerPick() throws -> PickResponse {
    try alignedPick(["axes_method": "unoriented_marker", "trajectory": false, "trajectory_method": "unoriented_marker",
                     "scalp_ras": NSNull(), "depth_mm": NSNull()], removing: alignmentFields)
}

private func capabilityLoad(_ capability: String) throws -> LoadResponse {
    try JSONDecoder().decode(LoadResponse.self, from: Data("""
    {"subject":"DEMO","t1_sha256":"\(String(repeating: "c", count: 64))","t1_shape":[192,244,232],
     "affine":[[1,0,0,-96],[0,1,0,-114],[0,0,1,-112],[0,0,0,1]],"center_ras":[0,0,0],"meshes":{},
     "has_v20_template":false,"tasks":[]\(capability)}
    """.utf8))
}

// Expects `operation` to throw an error whose message contains `text`.
@MainActor
private func expectRejection(_ operation: () throws -> Void, _ text: String, _ message: String) throws {
    do {
        try operation()
    } catch {
        try expect(error.localizedDescription.contains(text), "\(message) · unexpected error: \(error.localizedDescription)")
        return
    }
    throw PlanningError("Check failed: expected a rejection · \(message)")
}

// Each readout line as "tone|text", or ["none"] when there is no readout.
private func readoutLines(_ readout: CoilReadout?) -> [String] {
    readout.map { $0.lines.map { "\($0.tone)|\($0.text)" } } ?? ["none"]
}

// The worker JSON arguments and the CLI words of one pick request.
private func pickWire(_ args: EngineArguments) throws -> (json: [String: Any], cli: [String]) {
    let request = EngineRequest(id: 7, cmd: "pick", args: args)
    guard let line = try JSONSerialization.jsonObject(with: request.line()) as? [String: Any],
          let json = line["args"] as? [String: Any] else {
        throw PlanningError("Check failed: pick request without args")
    }
    return (json, try request.cli())
}

private func option(_ cli: [String], _ flag: String) -> String? {
    guard let index = cli.firstIndex(of: flag), index + 1 < cli.count else { return nil }
    return cli[index + 1]
}

private func encodedTarget(_ payload: ExportTargetPayload) throws -> [String: Any] {
    guard let object = try JSONSerialization.jsonObject(with: JSONEncoder().encode(payload)) as? [String: Any] else {
        throw PlanningError("Check failed: export target is not a JSON object")
    }
    return object
}

// A right-handed frame whose Z leans away from every scanner axis.
private func tiltedFrame() -> [[Double]] {
    let z = simd_normalize(SIMD3<Double>(-0.6, 0.2, 0.77))
    let x = simd_normalize(simd_cross(SIMD3(0, 1, 0), z))
    return [x.array, simd_cross(z, x).array, z.array]
}

@MainActor
func checkGyrusAlignment(_ root: URL) throws {
    try checkAlignmentDecoding()
    try checkPickRequests(root)
    try checkCoilAngleMath()
    try checkCoilReadouts()
    try checkAlignmentPayloads()
    try checkGyrusGuideScene()
    print("Gyrus alignment decoding, pick requests, angle arithmetic, coil readouts, export payloads, slider steps and the 3D guide passed")
}

// load.supports_gyrus_alignment, the auto-align preference and every new pick field, from current and older engines.
@MainActor
private func checkAlignmentDecoding() throws {
    let capable = try capabilityLoad(#","supports_gyrus_alignment":true"#)
    let incapable = try capabilityLoad(#","supports_gyrus_alignment":false"#)
    let legacyLoad = try capabilityLoad("")
    let nullLoad = try capabilityLoad(#","supports_gyrus_alignment":null"#)
    try expect(capable.supportsGyrusAlignment == true && incapable.supportsGyrusAlignment == false &&
               legacyLoad.supportsGyrusAlignment == nil && nullLoad.supportsGyrusAlignment == nil,
               "load.supports_gyrus_alignment must decode as true, false or missing")
    let state = AppState()
    try expect(state.autoAlignToGyrus && !state.supportsGyrusAlignment && !state.autoAlignsNewTargets,
               "Auto-align starts on, but asks for nothing before an engine is loaded")
    for (response, supported) in [(capable, true), (incapable, false), (legacyLoad, false), (nullLoad, false)] {
        state.loaded = response
        try expect(state.supportsGyrusAlignment == supported && state.autoAlignsNewTargets == supported,
                   "Only an engine that reports supports_gyrus_alignment true may get automatic angles")
    }
    state.loaded = capable
    state.setAutoAlignToGyrus(false)
    try expect(!state.autoAlignToGyrus && !state.autoAlignsNewTargets && state.running.isEmpty && state.preview == nil,
               "Turning auto-align off without a preview changes only the preference")
    state.setAutoAlignToGyrus(true)
    try expect(state.autoAlignToGyrus && state.autoAlignsNewTargets && state.running.isEmpty,
               "Turning auto-align back on")

    let full = try alignedPick()
    try full.validate(key: checkKey, size: 1, threshold: 3.1)
    try full.validateGyrusReply()
    let words: [String?] = [full.angleMode, full.alignmentMethod, full.alignmentStatus, full.trajectoryVersion, full.contactStatus]
    let numbers: [Double?] = [full.coilAngle, full.gyrusAngle, full.gyrusCoherence, full.gyrusSignScore,
                              full.tiltDeg, full.minSkinDistanceMm, full.diskRiseMm]
    try expect(words == ["gyrus", "mid_normal_tensor_v1", "ok", "skin_ray_v2", "ok"] &&
               numbers == [31.25, 31.25, 0.67, 0.42, 0.004, 18.2, 1.2] &&
               full.alignmentWarnings == [] && full.contactWarnings == [] && full.surfaceVertex == 1234,
               "Every alignment and contact field of a gyrus pick must decode")
    let derived: [Double?] = [full.resolvedCoilAngle, full.validGyrusAngle, full.validGyrusCoherence,
                              full.validTiltDeg, full.validDiskRiseMm]
    try expect(full.isOriented && full.isGyrusMode && derived == [31.25, 31.25, 0.67, 0.004, 1.2] &&
               !full.hasAmbiguousHandleSide && !full.hasLowGyrusCoherence, "Derived alignment and contact values")

    // A trajectory pick from the engine before this change, and the oldest pick without axes_method.
    // Both still validate, but neither may stand in for a gyrus reply, because neither says which angle produced axes.
    let before = try alignedPick(removing: alignmentFields)
    let oldest = try JSONDecoder().decode(PickResponse.self, from: Data("""
    {"ras":[-1,2,3],"ijk":[95,116,115],"region":"custom","z":3.9,"in_roi":true,
     "axes":[[1,0,0],[0,1,0],[0,0,1]],"grid_points":[{"i":0,"j":0,"ras":[-1,2,3],"in_roi":true}]}
    """.utf8))
    for legacy in [before, oldest] {
        try legacy.validate(key: checkKey, size: 1, threshold: 3.1)
        let missingWords: [String?] = [legacy.angleMode, legacy.alignmentMethod, legacy.alignmentStatus,
                                       legacy.trajectoryVersion, legacy.contactStatus]
        let missingNumbers: [Double?] = [legacy.coilAngle, legacy.gyrusAngle, legacy.gyrusCoherence, legacy.gyrusSignScore,
                                         legacy.tiltDeg, legacy.minSkinDistanceMm, legacy.diskRiseMm, legacy.resolvedCoilAngle,
                                         legacy.validGyrusAngle, legacy.validGyrusCoherence, legacy.validTiltDeg,
                                         legacy.validDiskRiseMm]
        try expect(missingWords.allSatisfy { $0 == nil } && missingNumbers.allSatisfy { $0 == nil } &&
                   legacy.alignmentWarnings == nil && legacy.contactWarnings == nil,
                   "A legacy pick must decode with every alignment and contact field missing")
        try expect(legacy.isOriented && !legacy.isGyrusMode && !legacy.hasAmbiguousHandleSide && !legacy.hasLowGyrusCoherence,
                   "A legacy pick is an oriented manual pose")
        try expectRejection({ try legacy.validateGyrusReply() }, "did not report the gyrus-aligned coil angle",
                            "A gyrus request answered by an engine without coil_angle")
    }
    for (changes, removing, label) in [(["angle_mode": "manual"] as [String: Any], [String](), "a manual reply"),
                                       (["coil_angle": NSNull()], [], "a null coil_angle"),
                                       ([:], ["coil_angle"], "a missing coil_angle"),
                                       ([:], ["angle_mode"], "a missing angle_mode")] {
        let reply = try alignedPick(changes, removing: removing)
        try expectRejection({ try reply.validateGyrusReply() }, "Reload with an updated engine",
                            "A gyrus request answered with \(label)")
    }
    // The bridge decodes NaN and infinities from strings. None of them is an angle, a tilt, a rise or a coherence.
    let lenient = JSONDecoder()
    lenient.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "Infinity",
                                                                    negativeInfinity: "-Infinity", nan: "NaN")
    let infinite = try alignedPick(["coil_angle": "NaN", "gyrus_angle": "Infinity", "gyrus_coherence": "NaN",
                                    "tilt_deg": "NaN", "disk_rise_mm": "-Infinity"], decoder: lenient)
    try expect(infinite.coilAngle?.isNaN == true && infinite.gyrusAngle == .infinity && infinite.resolvedCoilAngle == nil &&
               infinite.validGyrusAngle == nil && infinite.validGyrusCoherence == nil && infinite.validTiltDeg == nil &&
               infinite.validDiskRiseMm == nil, "Non-finite engine numbers must not become angles or contact values")
    try expectRejection({ try infinite.validateGyrusReply() }, "Reload with an updated engine",
                        "A gyrus reply with a non-finite coil_angle")

    // An unoriented marker has no coil angle, so a gyrus request has nothing to confirm.
    let marker = try markerPick()
    try marker.validateGyrusReply()
    let stray = try alignedPick(["axes_method": "unoriented_marker", "trajectory_method": "unoriented_marker"])
    try stray.validateGyrusReply()
    try expect(!stray.isOriented && !stray.isGyrusMode && stray.resolvedCoilAngle == nil && stray.validGyrusAngle == nil &&
               stray.validTiltDeg == nil && stray.validDiskRiseMm == nil,
               "An unoriented marker ignores any coil angle, gyrus angle or contact numbers")

    // In gyrus mode a rejected fit keeps the 0° fallback, which is still a resolved angle.
    let low = try alignedPick(["gyrus_angle": NSNull(), "coil_angle": 0, "gyrus_coherence": 0.12, "gyrus_sign_score": NSNull(),
                               "alignment_status": "low_coherence", "alignment_warnings": [lowCoherenceSentence, zeroFallbackSentence]])
    try low.validateGyrusReply()
    try expect(low.isGyrusMode && low.resolvedCoilAngle == 0 && low.validGyrusAngle == nil && low.validGyrusCoherence == 0.12 &&
               low.hasLowGyrusCoherence && !low.hasAmbiguousHandleSide, "A low-coherence gyrus reply")
    // Status words are an open set read by meaning, in any case.
    try expect(try alignedPick(["alignment_status": "AMBIGUOUS_SIGN"]).hasAmbiguousHandleSide &&
               !(try alignedPick(["alignment_status": "unavailable"]).hasLowGyrusCoherence) &&
               !(try alignedPick(["alignment_status": "unavailable"]).hasAmbiguousHandleSide),
               "Alignment status words")
    let clamped: [Double?] = [try alignedPick(["gyrus_coherence": 1.4]).validGyrusCoherence,
                              try alignedPick(["gyrus_coherence": -0.2]).validGyrusCoherence,
                              try alignedPick(["tilt_deg": -0.1]).validTiltDeg,
                              try alignedPick(["disk_rise_mm": -1]).validDiskRiseMm,
                              try alignedPick(["tilt_deg": 0, "disk_rise_mm": 0]).validTiltDeg,
                              try alignedPick(["tilt_deg": 0, "disk_rise_mm": 0]).validDiskRiseMm]
    try expect(clamped == [1, 0, nil, nil, 0, 0], "Coherence clamps to 0...1, and a negative tilt or rise is invalid · \(clamped)")
}

// The arguments of one pick on both transports: only a supporting engine in gyrus mode gets angle_mode, with angle 0.
@MainActor
private func checkPickRequests(_ root: URL) throws {
    let legacy = StudyContext(root: root, id: StudyID(subject: "DEMO", session: "ses-01"), cache: root)
    var capable = legacy
    capable.supportsGyrusAlignment = true
    try expect(!legacy.supportsGyrusAlignment, "A study is manual-only until its engine reports supports_gyrus_alignment")
    try expect(EngineBridge.requestsGyrusAngle(capable, angleMode: "gyrus") &&
               !EngineBridge.requestsGyrusAngle(capable, angleMode: "manual") &&
               !EngineBridge.requestsGyrusAngle(legacy, angleMode: "gyrus") &&
               !EngineBridge.requestsGyrusAngle(legacy, angleMode: "manual"),
               "Only a gyrus pick to a supporting engine asks for the automatic angle")

    let hit = SurfaceHit(ras: [-48, -2, 26], hemisphere: "L", vertex: 812)
    let grid = GridSettings(size: 3, spacing: 8, angle: 47.5, curved: true, angleMode: .gyrus)
    let gyrus = try pickWire(EngineBridge.pickArguments(capable, key: checkKey, hit: hit, threshold: 3.1,
                                                        grid: grid, angleMode: "gyrus"))
    try expect(gyrus.json["angle_mode"] as? String == "gyrus" && gyrus.json["angle"] as? Double == 0,
               "A gyrus pick must send angle_mode gyrus with angle 0, not the grid's 47.5°")
    try expect(gyrus.json["map"] as? String == checkKey && gyrus.json["ras"] as? [Double] == [-48, -2, 26] &&
               gyrus.json["hemisphere"] as? String == "L" && gyrus.json["vertex"] as? Int == 812 &&
               gyrus.json["size"] as? Int == 3 && gyrus.json["spacing"] as? Double == 8 &&
               gyrus.json["threshold"] as? Double == 3.1 && gyrus.json["curved"] as? Bool == true &&
               gyrus.json["trajectory"] as? Bool == true && gyrus.json["anat_session"] as? String == "ses-01",
               "A gyrus pick keeps the site, grid and trajectory arguments")
    let expectedCLI = ["pick", "--anat-session", "ses-01", "--angle", "0", "--angle-mode", "gyrus", "--curved",
                       "--hemisphere", "L", "--map", checkKey, "--ras", "-48", "-2", "26", "--root", root.path,
                       "--size", "3", "--spacing", "8", "--subject", "DEMO", "--threshold", "3.1", "--trajectory",
                       "--vertex", "812"]
    try expect(gyrus.cli == expectedCLI, "The CLI fallback must send --angle-mode gyrus and --angle 0 · \(gyrus.cli)")

    // Manual picks, and any pick for an engine without the capability, look exactly as before.
    for (study, mode) in [(capable, "manual"), (legacy, "gyrus"), (legacy, "manual")] {
        let wire = try pickWire(EngineBridge.pickArguments(study, key: checkKey, hit: hit, threshold: 3.1,
                                                           grid: grid, angleMode: mode))
        try expect(!wire.json.keys.contains("angle_mode") && wire.json["angle"] as? Double == 47.5 &&
                   !wire.cli.contains("--angle-mode") && option(wire.cli, "--angle") == "47.5" &&
                   Array(wire.cli.filter { $0 != "--angle-mode" && $0 != "gyrus" }) == wire.cli,
                   "A \(mode) pick for a \(study.supportsGyrusAlignment ? "supporting" : "legacy") engine must omit angle_mode")
    }
    let defaults = try pickWire(EngineBridge.pickArguments(capable, key: checkKey, hit: hit, threshold: 3.1))
    try expect(!defaults.json.keys.contains("angle_mode") && defaults.json["angle"] as? Double == 0 &&
               option(defaults.cli, "--angle") == "0" && defaults.json["curved"] as? Bool == false &&
               !defaults.cli.contains("--curved"), "The default pick is a manual 0° point")
    let peak = try pickWire(EngineBridge.pickArguments(capable, key: "rest/55b_L", peakInRegion: "L-precentral", threshold: 0.3,
                                                       grid: GridSettings(size: 5, angle: 35, angleMode: .gyrus),
                                                       angleMode: "gyrus"))
    try expect(peak.json["peak_in_region"] as? String == "L-precentral" && !peak.json.keys.contains("ras") &&
               peak.json["angle_mode"] as? String == "gyrus" && peak.json["angle"] as? Double == 0 &&
               option(peak.cli, "--angle-mode") == "gyrus", "A gyrus peak pick")
    try expectRejection({ _ = try EngineBridge.pickArguments(capable, key: checkKey, threshold: 3.1, angleMode: "gyrus") },
                        "No point selected", "A pick without a point or a region")
    try expectRejection({ _ = try EngineBridge.pickArguments(capable, key: checkKey, hit: SurfaceHit(ras: [.nan, 0, 0]),
                                                             threshold: 3.1, angleMode: "gyrus") },
                        "No point selected", "A pick at a non-finite point")
}

// Wrapping, flipping and comparing coil angles, slider steps, and the guide angle derived from them.
@MainActor
private func checkCoilAngleMath() throws {
    try expect(CoilAngle.perpendicularTolerance == 0.05 && CoilAngle.diskRiseLimit == 2 &&
               CoilAngle.sliderBounds == 0...360 && CoilAngle.sliderStep == 5 && CoilAngle.sameAngleTolerance == 1e-5,
               "Coil angle limits")
    let wrapped: [(Double, Double)] = [(0, 0), (31.25, 31.25), (360, 0), (-30, 330), (725, 5), (-360, 0), (359.75, 359.75)]
    try expect(wrapped.allSatisfy { CoilAngle.normalized($0.0) == $0.1 }, "normalized wraps into 0..<360")
    let flips: [(Double, Double)] = [(0, 180), (10, 190), (190, 10), (180, 0), (360, 180), (-10, 170), (359.5, 179.5),
                                     (80.2079047554698, 260.2079047554698)]
    try expect(flips.allSatisfy { abs(CoilAngle.flipped($0.0) - $0.1) < 1e-12 } &&
               flips.allSatisfy { abs(CoilAngle.flipped(CoilAngle.flipped($0.0)) - CoilAngle.normalized($0.0)) < 1e-12 },
               "flipped adds half a turn and stays inside 0..<360")
    let deviations: [(Double, Double, Double)] = [(31.25, 31.25, 0), (211.25, 31.25, 0), (391.25, 31.25, 0), (41.25, 31.25, 10),
                                                  (21.25, 31.25, 10), (121.25, 31.25, 90), (301.25, 31.25, 90), (0, 350, 10),
                                                  (170, 350, 0)]
    try expect(deviations.allSatisfy { abs(CoilAngle.deviation($0.0, fromGyrus: $0.1) - $0.2) < 1e-9 },
               "deviation is 0...90° from the nearer of the two perpendicular angles")
    let reversals: [(Double, Double, Bool)] = [(31.25, 31.25, false), (211.25, 31.25, true), (391.25, 31.25, false),
                                               (120.25, 31.25, false), (122.25, 31.25, true), (5, 355, false),
                                               (175, 355, true), (-148.75, 31.25, true)]
    try expect(reversals.allSatisfy { CoilAngle.isReversed($0.0, gyrus: $0.1) == $0.2 },
               "isReversed tells which end of the perpendicular line the handle is on")
    let ticks: [(Double, Double)] = [(31.25, 30), (32.4, 30), (32.5, 35), (2.4, 0), (-3, 0), (357.5, 360), (362, 360),
                                     (80.2079047554698, 80), (90, 90)]
    try expect(ticks.allSatisfy { CoilAngle.tick($0.0) == $0.1 } && CoilAngle.tick(7.5, in: 5...20, step: 1) == 8 &&
               CoilAngle.tick(4, in: 5...20, step: 1) == 5 && CoilAngle.tick(13.2, in: 5...20, step: 1) == 13,
               "tick is the nearest slider step inside the bounds")
    try expect(CoilAngle.isSame(31.25, 391.25) && CoilAngle.isSame(0, 360) && CoilAngle.isSame(359.999995, 0) &&
               CoilAngle.isSame(10, 10 + 9e-6) && !CoilAngle.isSame(10, 10.0001) && !CoilAngle.isSame(31.25, 211.25) &&
               !CoilAngle.isSame(.nan, 31.25), "isSame compares around the full turn within 1e-5°")
    try expect(CoilAngle.label(31.25) == "31°" && CoilAngle.label(31.5) == "32°" && CoilAngle.label(359.6) == "360°" &&
               CoilAngle.label(0) == "0°", "Angle labels")

    try expect(GyrusGuide(pick: nil, coilAngle: 0) == nil &&
               GyrusGuide(pick: try alignedPick(["gyrus_angle": NSNull(), "alignment_status": "low_coherence"]), coilAngle: 0) == nil &&
               GyrusGuide(pick: try alignedPick(["axes_method": "unoriented_marker", "gyrus_angle": 30]), coilAngle: 0) == nil,
               "No guide without a gyrus direction or for an unoriented marker")
    // Degrees from the drawn wing axis to the gyrus, toward forward +Y, and whether the handle crosses it at 90°.
    let guides: [(coil: Double, sign: Double, angle: Double, perpendicular: Bool)] = [
        (0, 1, 30, false), (30, 1, 0, true), (210, 1, -180, true), (30.04, 1, -0.04, true), (30.06, 1, -0.06, false),
        (120, 1, -90, false), (0, -1, -30, false), (210, -1, 180, true)]
    for item in guides {
        let source = try alignedPick(["angle_mode": "manual", "coil_angle": item.coil, "gyrus_angle": 30, "angle_sign": item.sign])
        guard let guide = GyrusGuide(pick: source, coilAngle: item.coil) else {
            throw PlanningError("Check failed: no gyrus guide at coil angle \(item.coil)°")
        }
        try expect(abs(guide.angle - item.angle) < 1e-9 && guide.isPerpendicular == item.perpendicular,
                   "Gyrus guide at coil \(item.coil)° and sign \(item.sign) · \(guide.angle)° \(guide.isPerpendicular)")
    }

    // The angle the engine applied, never the requested one. A manual angle keeps its own value, so 360 stays 360.
    let marker = try markerPick()
    let resolved = try alignedPick(["coil_angle": 80.2079047554698, "gyrus_angle": 80.2079047554698])
    let gyrusGrid = GridSettings(size: 1, angle: 0, angleMode: .gyrus)
    let manualReply = try alignedPick(["angle_mode": "manual", "coil_angle": 0])
    let fallback = try alignedPick(["gyrus_angle": NSNull(), "coil_angle": 0, "alignment_status": "low_coherence"])
    let applied = [gyrusGrid.confirmed(by: resolved), GridSettings(size: 1, angle: 360).confirmed(by: manualReply),
                   gyrusGrid.confirmed(by: manualReply), gyrusGrid.confirmed(by: fallback),
                   GridSettings(size: 1, angle: 45, angleMode: .gyrus).confirmed(by: marker)]
    try expect(applied.map(\.angle) == [80.2079047554698, 360, 0, 0, 0] &&
               applied.map(\.angleMode) == [.gyrus, .manual, .manual, .gyrus, .manual],
               "confirmed(by:) keeps the exact engine angle and mode · \(applied.map(\.angle)) \(applied.map(\.angleMode))")
}

// The sidebar and HUD text for each alignment status and contact state, with the engine's real sentences.
@MainActor
private func checkCoilReadouts() throws {
    let flush = "good|Flush (0.0° tilt)"
    let auto = "Auto · Gyrus (31° · coherence 0.67)"
    let side = "caution|Ambiguous handle side — check direction"
    let ok = try alignedPick()
    guard let settled = CoilReadout(pick: ok, angle: 31.25, mode: .gyrus) else {
        throw PlanningError("Check failed: no readout for an oriented pick")
    }
    try expect(readoutLines(settled) == ["good|" + auto, flush] && settled.badge == auto && settled.relation == nil &&
               settled.notices.isEmpty && !settled.needsReview,
               "An accepted fit with a flush contact reads as settled · \(readoutLines(settled))")
    try expect(settled.detail == "Coil angle 31.25° · gyrus-perpendicular angle 31.25° · coherence 0.67 · " +
               "handle side score 0.42 · alignment ok · method mid_normal_tensor_v1 · scalp tilt 0.00° · " +
               "nearest scalp 18.2 mm · scalp rise 1.2 mm · trajectory skin_ray_v2", "Readout detail · \(settled.detail)")
    let manual: [(Double, [String])] = [
        (31.25, ["note|Manual (31°)", "good|Perpendicular to the gyrus (coherence 0.67)", flush]),
        (31.29, ["note|Manual (31°)", "good|Perpendicular to the gyrus (coherence 0.67)", flush]),
        (211.25, ["note|Manual (211°)", "good|Perpendicular to the gyrus, handle reversed (coherence 0.67)", flush]),
        (31.5, ["note|Manual (32°)", "note|Under 1° from perpendicular to the gyrus (coherence 0.67)", flush]),
        (0, ["note|Manual (0°)", "note|31° from perpendicular to the gyrus (coherence 0.67)", flush]),
        (121.25, ["note|Manual (121°)", "note|90° from perpendicular to the gyrus (coherence 0.67)", flush]),
    ]
    for (angle, expected) in manual {
        let readout = CoilReadout(pick: ok, angle: angle, mode: .manual)
        try expect(readoutLines(readout) == expected && readout?.needsReview == false,
                   "Manual \(angle)° against an accepted fit · \(readoutLines(readout))")
    }

    // ambiguous_sign: a caution while the handle follows the suggestion, none once it is flipped away.
    let ambiguous = try alignedPick(["alignment_status": "ambiguous_sign", "gyrus_sign_score": 0.05,
                                     "alignment_warnings": [ambiguousSentence]])
    let ambiguousAuto = CoilReadout(pick: ambiguous, angle: 31.25, mode: .gyrus)
    try expect(readoutLines(ambiguousAuto) == ["note|" + auto, flush, side] && ambiguousAuto?.needsReview == true &&
               ambiguousAuto?.detail.hasSuffix("alignment ambiguous_sign · method mid_normal_tensor_v1 · scalp tilt 0.00° · " +
                                               "nearest scalp 18.2 mm · scalp rise 1.2 mm · trajectory skin_ray_v2 · " +
                                               ambiguousSentence) == true,
               "ambiguous_sign in gyrus mode · \(readoutLines(ambiguousAuto))")
    try expect(readoutLines(CoilReadout(pick: ambiguous, angle: 31.25, mode: .manual)) ==
               ["note|Manual (31°)", "note|Perpendicular to the gyrus (coherence 0.67)", flush, side] &&
               readoutLines(CoilReadout(pick: ambiguous, angle: 211.25, mode: .manual)) ==
               ["note|Manual (211°)", "good|Perpendicular to the gyrus, handle reversed (coherence 0.67)", flush] &&
               CoilReadout(pick: ambiguous, angle: 211.25, mode: .manual)?.needsReview == false,
               "ambiguous_sign with a manual angle on, and flipped away from, the suggested side")
    let anterior = try alignedPick(["alignment_warnings": [anteriorSentence]])
    let both = try alignedPick(["alignment_status": "ambiguous_sign", "alignment_warnings": [ambiguousSentence, anteriorSentence]])
    let repeated = try alignedPick(["alignment_warnings": [anteriorSentence], "contact_warnings": [anteriorSentence]])
    try expect(readoutLines(CoilReadout(pick: anterior, angle: 31.25, mode: .gyrus)) == ["note|" + auto, flush, "caution|" + anteriorSentence] &&
               readoutLines(CoilReadout(pick: anterior, angle: 211.25, mode: .manual)) ==
               ["note|Manual (211°)", "good|Perpendicular to the gyrus, handle reversed (coherence 0.67)", flush] &&
               readoutLines(CoilReadout(pick: both, angle: 31.25, mode: .gyrus)) == ["note|" + auto, flush, side, "caution|" + anteriorSentence] &&
               readoutLines(CoilReadout(pick: repeated, angle: 31.25, mode: .gyrus)) == ["note|" + auto, flush, "caution|" + anteriorSentence] &&
               CoilReadout(pick: repeated, angle: 31.25, mode: .gyrus)?.detail.components(separatedBy: anteriorSentence).count == 2,
               "An anterior handle needs review, and a repeated engine sentence is shown once")

    // low_coherence and unavailable: the fallback headline replaces the engine's fallback sentence.
    let low = try alignedPick(["gyrus_angle": NSNull(), "coil_angle": 0, "gyrus_coherence": 0.12, "gyrus_sign_score": NSNull(),
                               "alignment_status": "low_coherence", "alignment_warnings": [lowCoherenceSentence, zeroFallbackSentence]])
    let lowAuto = CoilReadout(pick: low, angle: 0, mode: .gyrus)
    try expect(readoutLines(lowAuto) == ["caution|Low coherence — using 0°", flush, "caution|" + lowCoherenceSentence] &&
               lowAuto?.detail == "Coil angle 0.00° · coherence 0.12 · alignment low_coherence · method mid_normal_tensor_v1 · " +
               "scalp tilt 0.00° · nearest scalp 18.2 mm · scalp rise 1.2 mm · trajectory skin_ray_v2 · " +
               lowCoherenceSentence + " · " + zeroFallbackSentence, "low_coherence in gyrus mode · \(readoutLines(lowAuto))")
    let lowManual = try alignedPick(["angle_mode": "manual", "coil_angle": 45, "gyrus_angle": NSNull(), "gyrus_coherence": 0.12,
                                     "gyrus_sign_score": NSNull(), "alignment_status": "low_coherence",
                                     "alignment_warnings": [lowCoherenceSentence]])
    try expect(readoutLines(CoilReadout(pick: lowManual, angle: 45, mode: .manual)) ==
               ["note|Manual (45°)", "note|Gyrus direction unclear here (coherence 0.12)", flush] &&
               CoilReadout(pick: lowManual, angle: 45, mode: .manual)?.needsReview == false, "low_coherence with a manual angle")
    let unavailable = try alignedPick(["gyrus_angle": NSNull(), "coil_angle": 0, "gyrus_coherence": NSNull(),
                                       "gyrus_sign_score": NSNull(), "alignment_status": "unavailable",
                                       "alignment_warnings": [noSurfaceSentence, zeroFallbackSentence]])
    let unavailableManual = try alignedPick(["angle_mode": "manual", "coil_angle": 45, "gyrus_angle": NSNull(),
                                             "gyrus_coherence": NSNull(), "gyrus_sign_score": NSNull(),
                                             "alignment_status": "unavailable", "alignment_warnings": [noSurfaceSentence]])
    try expect(readoutLines(CoilReadout(pick: unavailable, angle: 0, mode: .gyrus)) ==
               ["caution|No gyrus direction — using 0°", flush, "caution|" + noSurfaceSentence] &&
               readoutLines(CoilReadout(pick: unavailableManual, angle: 45, mode: .manual)) ==
               ["note|Manual (45°)", "note|No gyrus direction at this point", flush], "unavailable in gyrus and manual mode")

    // contact_status fallback: the engine's reason is the contact line. Without one the viewer names the fallback.
    let contactFallback: [String: Any] = ["trajectory_method": "brain_normal", "contact_status": "fallback", "scalp_ras": NSNull(),
                                          "tilt_deg": NSNull(), "min_skin_distance_mm": NSNull(), "disk_rise_mm": NSNull(),
                                          "angle_from_brain_deg": 0, "contact_warnings": [brainNormalSentence]]
    let fallback = try alignedPick(contactFallback)
    var silentFields = contactFallback
    silentFields["contact_warnings"] = [String]()
    let silent = try alignedPick(silentFields)
    let fallbackReadout = CoilReadout(pick: fallback, angle: 31.25, mode: .gyrus)
    try expect(readoutLines(fallbackReadout) == ["good|" + auto, "caution|" + brainNormalSentence] &&
               fallbackReadout?.needsReview == true && fallbackReadout?.notices.isEmpty == true &&
               fallbackReadout?.detail == "Coil angle 31.25° · gyrus-perpendicular angle 31.25° · coherence 0.67 · " +
               "handle side score 0.42 · alignment ok · method mid_normal_tensor_v1 · trajectory skin_ray_v2 · " + brainNormalSentence &&
               readoutLines(CoilReadout(pick: silent, angle: 31.25, mode: .gyrus)) ==
               ["good|" + auto, "caution|No scalp contact — coil axis follows the brain normal"],
               "A brain-normal fallback must never read as flush · \(readoutLines(fallbackReadout))")

    // disk_rise_mm above 2.0 asks for a coil access check in the viewer's words. Exactly 2.0 does not.
    let raised = CoilReadout(pick: try alignedPick(["disk_rise_mm": 3.4, "contact_warnings": [diskSentence]]),
                             angle: 31.25, mode: .gyrus)
    try expect(readoutLines(raised) == ["good|" + auto, flush,
                                        "caution|Scalp rises 3.4 mm above the 28 mm tangent disk — check coil access"] &&
               raised?.needsReview == true && raised?.detail.contains("scalp rise 3.4 mm") == true &&
               raised?.detail.hasSuffix(" · " + diskSentence) == true, "Disk rise above the limit · \(readoutLines(raised))")
    let limit = CoilReadout(pick: try alignedPick(["disk_rise_mm": 2.0]), angle: 31.25, mode: .gyrus)
    try expect(readoutLines(limit) == ["good|" + auto, flush] && limit?.needsReview == false, "A disk rise of exactly 2.0 mm")
    let steep = CoilReadout(pick: try alignedPick(["angle_from_brain_deg": 34, "contact_warnings": [steepSentence]]),
                            angle: 31.25, mode: .gyrus)
    let tilted = CoilReadout(pick: try alignedPick(["tilt_deg": 0.8]), angle: 31.25, mode: .gyrus)
    let unmeasured = CoilReadout(pick: try alignedPick(["tilt_deg": NSNull()]), angle: 31.25, mode: .gyrus)
    try expect(readoutLines(steep) == ["good|" + auto, flush, "caution|" + steepSentence] &&
               readoutLines(tilted) == ["good|" + auto, "caution|Tilted 0.8° off the scalp — check contact"] &&
               readoutLines(unmeasured) == ["good|" + auto, "good|Flush"], "Steep, tilted and unmeasured contacts")

    // A legacy engine and an unoriented marker.
    let legacy = CoilReadout(pick: try alignedPick(removing: alignmentFields), angle: 90, mode: .manual)
    try expect(readoutLines(legacy) == ["note|Manual (90°)"] && legacy?.detail == "Coil angle 90.00°" &&
               legacy?.needsReview == false && legacy?.contact == nil && legacy?.relation == nil,
               "A legacy pick shows only its manual angle · \(readoutLines(legacy))")
    try expect(CoilReadout(pick: try markerPick(), angle: 0, mode: .manual) == nil, "An unoriented marker has no coil readout")

    // The preview shows the coil readout apart from the site warnings, and the target keeps its own.
    var preview = PickPreview(hit: SurfaceHit(ras: [-1, 2, 3]), key: checkKey, threshold: 3.1)
    try expect(preview.coilReadout == nil && preview.gyrusGuide == nil && preview.siteWarnings.isEmpty &&
               preview.siteNotices.isEmpty && preview.coilAngle == 0 && preview.angleMode == .manual,
               "A preview before the engine replies has no coil readout")
    let site = "Surface and volume parcels differ."
    preview.pick = try alignedPick(["alignment_warnings": [anteriorSentence], "contact_warnings": [diskSentence],
                                    "disk_rise_mm": 3.4, "warnings": [site, anteriorSentence, diskSentence],
                                    "surface_label": "L-precentral", "volume_label": "L-postcentral"])
    preview.coilAngle = 31.25
    preview.angleMode = .gyrus
    try expect(preview.siteWarnings == [site] && preview.siteNotices == [site, "Surface L-precentral · volume L-postcentral"] &&
               preview.coilReadout == preview.pick.flatMap { CoilReadout(pick: $0, angle: 31.25, mode: .gyrus) } &&
               preview.gyrusGuide?.angle == 0 && preview.gyrusGuide?.isPerpendicular == true,
               "The HUD keeps alignment and contact sentences out of the site warnings · \(preview.siteNotices)")
    preview.pick = try alignedPick(["axes_method": "unoriented_marker", "warnings": [site, anteriorSentence],
                                    "alignment_warnings": [anteriorSentence]])
    try expect(preview.siteWarnings == [site, anteriorSentence] && preview.coilReadout == nil,
               "An unoriented marker shows every warning as a site warning")
    let grid = GridSettings(size: 1, angle: 31.25, angleMode: .gyrus)
    var target = TargetPlan(name: "Readout", key: checkKey, threshold: 3.1, pick: ok, allowBelowThreshold: false,
                            grid: grid, validatedGrid: grid)
    try expect(target.canAlignToGyrus && target.coilReadout == settled && target.gyrusGuide?.angle == 0,
               "A target reads its pose like the preview")
    target.pick = low
    try expect(!target.canAlignToGyrus && target.gyrusGuide == nil && target.coilReadout?.alignment.tone == .caution,
               "Align is unavailable without a gyrus angle")

    // Multi-node grids surface off-centre warnings before export, even when the centre is flush.
    let nodeFallback = "Grid node (1, -1) needs review. The ray has multiple Skin crossings. Using the brain-normal fallback."
    let offCenterDisk = "Skin rises more than 2 mm above the 28 mm tangent disk at 2 off-centre grid nodes. Maximum rise 4.10 mm at node (-1, 0). Review coil access."
    let twoNodes: [[String: Any]] = [
        ["i": 0, "j": 0, "ras": [-40, -10, 45], "z": 5.4, "in_roi": true],
        ["i": 1, "j": -1, "ras": [-34, -16, 45], "z": 4.9, "in_roi": true],
    ]
    let gridWithNodeWarnings = try alignedPick(["grid_points": twoNodes,
                                                "contact_warnings": [diskSentence], "disk_rise_mm": 3.4,
                                                "warnings": [diskSentence, nodeFallback, offCenterDisk]])
    let gridReadout = CoilReadout(pick: gridWithNodeWarnings, angle: 31.25, mode: .gyrus)
    try expect(readoutLines(gridReadout) == ["good|" + auto, flush,
                                             "caution|Scalp rises 3.4 mm above the 28 mm tangent disk — check coil access",
                                             "caution|" + nodeFallback,
                                             "caution|" + offCenterDisk] &&
               gridReadout?.needsReview == true &&
               gridReadout?.detail.contains(nodeFallback) == true,
               "Multi-node grid warnings surface before export · \(readoutLines(gridReadout))")
}

// Export target encoding, the stale-angle guard of makePayload, the slider setter, Align and Flip 180°, all offline.
@MainActor
private func checkAlignmentPayloads() throws {
    // An angle the demo engine resolved, deliberately off the 5° slider steps.
    let resolved = 80.2079047554698
    let aligned = try alignedPick(["coil_angle": resolved, "gyrus_angle": resolved])
    let gyrusGrid = GridSettings(size: 1, angle: resolved, angleMode: .gyrus)
    let target = TargetPlan(name: "Gyrus", key: checkKey, threshold: 3.1, pick: aligned, allowBelowThreshold: false,
                            grid: gyrusGrid, validatedGrid: gyrusGrid)
    let gyrusJSON = try encodedTarget(target.payload)
    try expect(gyrusJSON["angle_mode"] as? String == "gyrus" && gyrusJSON["angle"] as? Double == resolved &&
               gyrusJSON["expected_coil_angle"] as? Double == resolved && gyrusJSON["surface_vertex"] as? Int == 1234 &&
               !gyrusJSON.keys.contains("vertex") && gyrusJSON["trajectory"] as? Bool == true &&
               gyrusJSON["curved"] as? Bool == false && gyrusJSON["size"] as? Int == 1,
               "A gyrus target must send angle_mode gyrus, the exact resolved angle twice and the reviewed surface vertex")
    var manual = target
    manual.grid = GridSettings(size: 1, angle: 211.25)
    manual.validatedGrid = manual.grid
    let manualJSON = try encodedTarget(manual.payload)
    let legacyKeys: Set<String> = ["name", "key", "region", "ras", "threshold", "size", "spacing", "angle", "curved",
                                   "trajectory", "allow_below_threshold", "map_hash", "hemisphere"]
    try expect(Set(manualJSON.keys) == legacyKeys && manualJSON["angle"] as? Double == 211.25,
               "A manual target must omit angle_mode, expected_coil_angle and surface_vertex · \(manualJSON.keys.sorted())")
    var unanchored = target
    unanchored.pick = try alignedPick(["coil_angle": resolved, "gyrus_angle": resolved, "surface_vertex": NSNull()])
    let unanchoredJSON = try encodedTarget(unanchored.payload)
    var marker = target
    marker.pick = try markerPick()
    let markerJSON = try encodedTarget(marker.payload)
    try expect(unanchoredJSON["angle_mode"] as? String == "gyrus" && !unanchoredJSON.keys.contains("surface_vertex") &&
               !markerJSON.keys.contains("angle_mode") && !markerJSON.keys.contains("expected_coil_angle") &&
               markerJSON["trajectory"] as? Bool == false,
               "A gyrus target without a surface vertex omits it, and an unoriented marker is never sent in gyrus mode")

    let state = AppState()
    state.loaded = try capabilityLoad(#","supports_gyrus_alignment":true"#)
    state.space = try VoxelSpace(shape: [192, 244, 232], affine: [[1, 0, 0, -96], [0, 1, 0, -114], [0, 0, 1, -112], [0, 0, 0, 1]])
    state.setTMSMode(true)
    state.targets = [target]
    try expect(state.tmsMode && state.study == nil && state.canExport && state.running.isEmpty && !state.dirty,
               "Offline planning state")
    let request = try state.makePayload()
    try expect(request.targets.count == 1 && request.targets[0].angle_mode == "gyrus" && request.targets[0].angle == resolved &&
               request.targets[0].expected_coil_angle == resolved && request.targets[0].surface_vertex == 1234 &&
               request.landmarks.isEmpty, "makePayload sends the reviewed automatic angle")
    // A gyrus target must still carry the exact angle the engine resolved for the reviewed pick.
    var onStep = target
    onStep.grid.angle = CoilAngle.tick(resolved)
    onStep.validatedGrid = onStep.grid
    var manualReply = target
    manualReply.pick = try alignedPick(["angle_mode": "manual", "coil_angle": resolved, "gyrus_angle": resolved])
    var noAngle = target
    noAngle.pick = try alignedPick(removing: alignmentFields)
    var nearby = target
    nearby.grid.angle = resolved + 1e-4
    nearby.validatedGrid = nearby.grid
    for (stale, label) in [(onStep, "its slider step"), (manualReply, "a manual reply"), (noAngle, "a legacy reply"),
                           (nearby, "an angle 1e-4° away")] {
        state.targets = [stale]
        try expect(state.canExport, "The stale target is otherwise exportable")
        try expectRejection({ _ = try state.makePayload() }, "Target 1 (Gyrus) · Coil angle changed. Revalidate the target before exporting.",
                            "makePayload must refuse a gyrus target with \(label)")
    }
    state.targets = [manual]
    let manualRequest = try state.makePayload()
    try expect(manualRequest.targets.first?.angle == 211.25 && manualRequest.targets.first?.angle_mode == nil &&
               manualRequest.targets.first?.expected_coil_angle == nil && manualRequest.targets.first?.surface_vertex == nil,
               "A manual target exports its own angle")
    var editing = target
    editing.grid.angle = 85
    editing.grid.angleMode = .manual
    state.targets = [editing]
    try expectRejection({ _ = try state.makePayload() }, "Finish the pending edit", "A target with an unvalidated angle")

    // The knob rests on the step nearest the true angle. Its resting callbacks must not overwrite the resolved angle.
    state.targets = [target]
    let id = target.id
    for resting in [80.0, resolved, 77.6, 82.4] {
        state.setCoilAngle(id, fromSlider: resting)
        try expect(state.targets[0].grid == gyrusGrid && !state.targets[0].isEditing && !state.dirty && state.running.isEmpty,
                   "A slider callback at the resting step \(resting)° replaced the automatic angle")
    }
    state.setCoilAngle(id, fromSlider: 85)
    try expect(state.targets[0].grid.angle == 85 && state.targets[0].grid.angleMode == .manual && state.targets[0].isEditing &&
               state.dirty && state.running.isEmpty && state.targets[0].payload.angle_mode == nil &&
               state.targets[0].coilReadout?.badge == "Manual (85°)",
               "A move to another step must set a manual angle")
    state.setCoilAngle(id, fromSlider: 86)
    try expect(state.targets[0].grid.angle == 85, "A callback at the new resting step changes nothing")
    // Align shows the engine's last reported gyrus angle at once, which here is the validated pose again.
    state.alignCoilToGyrus(id)
    try expect(state.targets[0].grid == gyrusGrid && !state.targets[0].isEditing && state.running.isEmpty,
               "Align must restore the exact gyrus angle and mode")
    // Flip 180° acts on the selected target without an open preview, as a manual angle.
    state.selectedTargetID = id
    state.flipCoil()
    let flipped = state.targets[0]
    try expect(abs(flipped.grid.angle - CoilAngle.flipped(resolved)) < 1e-12 && flipped.grid.angleMode == .manual &&
               flipped.isEditing && simd_distance(flipped.axes[0].vector, -aligned.axes[0].vector) < 1e-12 &&
               simd_distance(flipped.axes[1].vector, -aligned.axes[1].vector) < 1e-12 && flipped.axes[2] == aligned.axes[2],
               "Flip 180° must turn the coil half a turn about +Z")
    try expect(readoutLines(flipped.coilReadout) == ["note|Manual (260°)",
                                                      "good|Perpendicular to the gyrus, handle reversed (coherence 0.67)",
                                                      "good|Flush (0.0° tilt)"] &&
               flipped.gyrusGuide?.isPerpendicular == true && flipped.payload.angle_mode == nil,
               "A flipped coil stays perpendicular with its handle reversed · \(readoutLines(flipped.coilReadout))")
    // Without a gyrus direction, or with an engine that lacks the capability, Align does nothing.
    var unclear = target
    unclear.pick = try alignedPick(["gyrus_angle": NSNull(), "coil_angle": 0, "alignment_status": "low_coherence"])
    unclear.grid = GridSettings(size: 1, angle: 0, angleMode: .gyrus)
    unclear.validatedGrid = unclear.grid
    var turned = unclear
    turned.grid = GridSettings(size: 1, angle: 45)
    state.targets = [turned]
    state.alignCoilToGyrus(id)
    try expect(state.targets[0].grid == turned.grid, "Align without a gyrus direction")
    state.targets = [manual]
    state.loaded = try capabilityLoad("")
    state.alignCoilToGyrus(id)
    try expect(state.targets[0].grid == manual.grid && !state.supportsGyrusAlignment, "Align with a legacy engine")
}

// The 3D gyrus guide: present, shown only with a gyrus angle on the selected target or the preview, and turned
// about +Z from the drawn coil frame to the frame of the gyrus-aligned coil, so it stays on the gyrus as the coil turns.
@MainActor
private func checkGyrusGuideScene() throws {
    let frame = tiltedFrame()
    let x = frame[0].vector, y = frame[1].vector
    let gyrus = 30.0
    let source = try alignedPick(["angle_mode": "manual", "coil_angle": 0, "gyrus_angle": gyrus], axes: frame)
    let zero = GridSettings(size: 1)
    var plan = TargetPlan(name: "Guide", key: checkKey, threshold: 3.1, pick: source, allowBelowThreshold: false,
                          grid: zero, validatedGrid: zero)
    let markers = SceneMarkers()
    markers.updateTargets([plan], selected: plan.id, surface: .cortex)
    guard let group = markers.targetRoot.childNode(withName: "target_\(plan.id)", recursively: false),
          let pose = group.childNode(withName: "trajectory", recursively: false),
          let guide = pose.childNode(withName: "gyrusGuide", recursively: false),
          let across = guide.childNode(withName: "gyrusPerpendicular", recursively: false),
          let along = guide.childNode(withName: "gyrusAxis", recursively: false) else {
        throw PlanningError("Check failed: the coil mark lacks its gyrus guide")
    }
    // Unit directions in scanner RAS. A line has no sign, so the along line is compared up to sign.
    func world(_ node: SCNNode, _ local: SIMD3<Float>) -> SIMD3<Double> {
        SIMD3<Double>(simd_normalize(node.simdConvertVector(local, to: nil)))
    }
    func turned(_ degrees: Double, sign: Double = 1) -> (x: SIMD3<Double>, y: SIMD3<Double>) {
        let radians = sign * degrees * .pi / 180
        return (cos(radians) * x + sin(radians) * y, -sin(radians) * x + cos(radians) * y)
    }
    let aligned = turned(gyrus)
    try expect(!pose.isHidden && !guide.isHidden && plan.gyrusGuide?.angle == gyrus && plan.gyrusGuide?.isPerpendicular == false,
               "A selected target with a gyrus angle shows the guide")
    try expect(simd_distance(world(guide, [1, 0, 0]), aligned.x) < 1e-5 && simd_distance(world(across, [0, 1, 0]), aligned.y) < 1e-5 &&
               abs(simd_dot(world(along, [0, 1, 0]), aligned.x)) > 1 - 1e-5,
               "The guide must turn +30° about +Z, from the wing axis toward forward +Y")
    let material = across.geometry?.firstMaterial
    let color = (material?.diffuse.contents as? NSColor)?.usingColorSpace(.sRGB)
    let legend = NSColor(ViewerStyle.gyrusGuide).usingColorSpace(.sRGB)
    try expect(across.geometry is SCNCylinder && along.geometry === across.geometry && material?.lightingModel == .constant &&
               material?.readsFromDepthBuffer == true && material?.writesToDepthBuffer == true,
               "Guide lines share one depth-tested cylinder")
    if let color, let legend {
        try expect(abs(color.redComponent - legend.redComponent) < 2e-3 && abs(color.greenComponent - legend.greenComponent) < 2e-3 &&
                   abs(color.blueComponent - legend.blueComponent) < 2e-3, "The 3D guide and its legend swatch differ in colour")
    } else {
        throw PlanningError("Check failed: the guide colour is not an sRGB colour")
    }

    // While the coil turns, the guide stays on the gyrus and only the coil frame moves.
    for angle in [30.0, 75, 210, 211.25, 330] {
        plan.grid.angle = angle
        markers.updateTargets([plan], selected: plan.id, surface: .cortex)
        let coil = turned(angle)
        try expect(!guide.isHidden && simd_distance(world(pose, [1, 0, 0]), coil.x) < 1e-5 &&
                   simd_distance(world(pose, [0, 1, 0]), coil.y) < 1e-5 &&
                   simd_distance(world(guide, [1, 0, 0]), aligned.x) < 1e-5 &&
                   simd_distance(world(across, [0, 1, 0]), aligned.y) < 1e-5 &&
                   plan.gyrusGuide?.isPerpendicular == (angle == 30 || angle == 210),
                   "The guide left the gyrus when the coil turned to \(angle)°")
    }
    // angle_sign −1 turns the other way.
    var mirrored = plan
    mirrored.pick = try alignedPick(["angle_mode": "manual", "coil_angle": 0, "gyrus_angle": gyrus, "angle_sign": -1], axes: frame)
    mirrored.grid = zero
    markers.updateTargets([mirrored], selected: mirrored.id, surface: .cortex)
    try expect(mirrored.gyrusGuide?.angle == -gyrus && simd_distance(world(guide, [1, 0, 0]), turned(gyrus, sign: -1).x) < 1e-5,
               "With angle_sign −1 the guide turns −30° about +Z")

    // Hidden for an unselected target and without a gyrus angle. Shown again once the angle returns.
    plan.grid = zero
    markers.updateTargets([plan], selected: nil, surface: .cortex)
    try expect(guide.isHidden && !pose.isHidden, "An unselected target draws no guide")
    var unclear = plan
    unclear.pick = try alignedPick(["angle_mode": "manual", "coil_angle": 0, "gyrus_angle": NSNull(),
                                    "alignment_status": "low_coherence"], axes: frame)
    markers.updateTargets([unclear], selected: unclear.id, surface: .cortex)
    try expect(guide.isHidden && !pose.isHidden && unclear.gyrusGuide == nil, "A coil without a gyrus angle draws no guide")
    markers.updateTargets([plan], selected: plan.id, surface: .both)
    try expect(!guide.isHidden && !pose.isHidden, "The guide returns with the gyrus angle, also at the scalp contact")

    // The preview draws the same guide. When aligned it lies on the coil's own axes and reaches past both ends of the mark.
    var preview = PickPreview(hit: SurfaceHit(ras: [-1, 2, 3]), key: checkKey, threshold: 3.1)
    markers.updatePreview(preview, surface: .cortex)
    guard let previewRoot = markers.targetRoot.childNode(withName: "preview", recursively: false) else {
        throw PlanningError("Check failed: no preview marker")
    }
    try expect(!previewRoot.isHidden && previewRoot.childNode(withName: "trajectory", recursively: false) == nil,
               "A preview without a reply draws no coil")
    preview.pick = try alignedPick(["coil_angle": gyrus, "gyrus_angle": gyrus], axes: frame)
    preview.coilAngle = gyrus
    preview.angleMode = .gyrus
    markers.updatePreview(preview, surface: .cortex)
    guard let previewPose = previewRoot.childNode(withName: "trajectory", recursively: false),
          let previewGuide = previewPose.childNode(withName: "gyrusGuide", recursively: false),
          let previewAcross = previewGuide.childNode(withName: "gyrusPerpendicular", recursively: false),
          let grip = previewPose.childNode(withName: "handleGrip", recursively: false),
          let tip = previewPose.childNode(withName: "fieldTip", recursively: false) else {
        throw PlanningError("Check failed: the preview coil lacks its gyrus guide")
    }
    let ends = [SIMD3<Float>(0, -0.5, 0), SIMD3<Float>(0, 0.5, 0)].map { previewAcross.simdConvertPosition($0, to: previewPose) }
    let gripEnd = grip.simdConvertPosition([0, -0.5, 0], to: previewPose).y
    let tipEnd = tip.simdConvertPosition([0, Float(tip.boundingBox.max.y), 0], to: previewPose).y
    try expect(!previewGuide.isHidden && preview.gyrusGuide?.angle == 0 &&
               simd_distance(world(previewGuide, [1, 0, 0]), world(previewPose, [1, 0, 0])) < 1e-6 &&
               ends.allSatisfy { abs($0.x) < 1e-4 && abs($0.z) < 1e-4 } &&
               ends.map(\.y).min()! < gripEnd && ends.map(\.y).max()! > tipEnd,
               "An aligned preview must draw the guide along the handle, past the grip and the tip")
    preview.pick = try alignedPick(["angle_mode": "manual", "coil_angle": 0, "gyrus_angle": NSNull(),
                                    "alignment_status": "unavailable"], axes: frame)
    preview.coilAngle = 0
    preview.angleMode = .manual
    markers.updatePreview(preview, surface: .cortex)
    try expect(previewGuide.isHidden && !previewPose.isHidden, "A preview without a gyrus angle draws no guide")
    markers.updatePreview(nil, surface: .cortex)
    try expect(previewRoot.isHidden, "Clearing the preview hides it")
}
