// Core value types for RAS geometry, display modes, TMS target grids, and landmarks.

import Foundation
import simd

extension Array where Element == Double {
    var isPoint: Bool { count == 3 && allSatisfy(\.isFinite) }
    var vector: SIMD3<Double> { SIMD3(self[0], self[1], self[2]) }
    var vectorF: SIMD3<Float> { SIMD3<Float>(vector) }
    var coordinates: String {
        guard isPoint else { return "—" }
        return String(format: "(%.0f, %.0f, %.0f)", self[0], self[1], self[2])
    }
}

extension SIMD3 where Scalar == Double {
    var array: [Double] { [x, y, z] }
}

extension Array where Element == [Double] {
    // Checks that three vectors form a right-handed orthonormal frame.
    var isFrame: Bool {
        guard count == 3, allSatisfy({ $0.isPoint && abs(simd_length_squared($0.vector) - 1) < 0.001 }) else {
            return false
        }
        return simd_distance(simd_cross(self[0].vector, self[1].vector), self[2].vector) < 0.001
    }
}

func formatStatistic(_ value: Double?, unit: String) -> String {
    guard let value, value.isFinite else { return "\(unit) —" }
    return unit + " " + String(format: unit == "r" ? "%.2f" : "%.1f", value)
}

struct Hemispheres: OptionSet, Sendable {
    let rawValue: Int
    static let left = Self(rawValue: 1)
    static let right = Self(rawValue: 2)
    static let both: Self = [.left, .right]

    func shows(_ side: String?) -> Bool {
        switch side {
        case "L": contains(.left)
        case "R": contains(.right)
        default: !isEmpty
        }
    }
}

struct SurfaceSelection: Equatable, Sendable {
    let hemisphere: String
    let vertex: Int
    let point: SIMD3<Double>
}

struct RulerEndpoint: Equatable, Sendable {
    let hemisphere: String
    let point: SIMD3<Double>
}

enum SurfaceMode: String, CaseIterable, Identifiable, Sendable {
    case cortex = "Cortex", skin = "Skin", both = "Both"
    var id: Self { self }
}

enum ViewMode: String, CaseIterable, Identifiable, Sendable {
    case surface3D = "3D", slices = "Slices", split = "Split"
    var id: Self { self }
}

enum CameraPreset: Sendable {
    case overview, face, leftEar, rightEar
}

struct CameraCommand: Equatable, Sendable {
    let preset: CameraPreset
    let focus: [Double]?
    let token: Int
}

// A clicked point in native RAS space, optionally tied to a cortical vertex.
struct SurfaceHit: Sendable, Equatable {
    let ras: [Double]
    var hemisphere: String?
    var vertex: Int?
    var value: Double?
}

// How a coil angle was chosen. `gyrus` means the engine resolved it, so that the coil handle crosses
// the local gyrus at 90°. `manual` means the user set it, with the slider or with Flip 180°.
// The raw values are the engine's angle_mode words.
enum CoilAngleMode: String, Equatable, Sendable {
    case manual, gyrus
}

// Arithmetic on coil angles in degrees. The handle lies along −Y and forward along +Y.
enum CoilAngle {
    // A coil within this many degrees of 90° to the gyrus counts as perpendicular.
    static let perpendicularTolerance = 0.05
    // Limit in mm for disk_rise_mm, the largest height of the scalp above the tangent plane at the
    // contact within 28 mm of the coil axis. Above it the readout asks for a check of coil access.
    // The value screens access only. It is not a model of the coil housing.
    static let diskRiseLimit = 2.0

    static func normalized(_ angle: Double) -> Double {
        let remainder = angle.truncatingRemainder(dividingBy: 360)
        return remainder < 0 ? remainder + 360 : remainder
    }

    // Half a turn, wrapped into 0..<360. The handle then points the opposite way along the same
    // line, so a coil that crossed the gyrus at 90° still does.
    static func flipped(_ angle: Double) -> Double {
        let start = normalized(angle)
        return start >= 180 ? start - 180 : start + 180
    }

    // Degrees in 0...90 between a coil angle and the nearer of the two gyrus-perpendicular angles.
    static func deviation(_ angle: Double, fromGyrus gyrus: Double) -> Double {
        abs((angle - gyrus).remainder(dividingBy: 180))
    }

    // True when the handle points to the side opposite the one the engine chose.
    static func isReversed(_ angle: Double, gyrus: Double) -> Bool {
        abs((angle - gyrus).remainder(dividingBy: 360)) > 90
    }

    // The range and step of the coil angle slider.
    static let sliderBounds = 0.0...360.0
    static let sliderStep = 5.0
    // Two angles closer than this, compared around the full turn, are the same coil angle.
    // The engine uses the same limit when it checks an exported angle.
    static let sameAngleTolerance = 1e-5

    // The slider position for a value: the nearest step inside the bounds.
    static func tick(_ value: Double, in bounds: ClosedRange<Double> = sliderBounds, step: Double = sliderStep) -> Double {
        let snapped = bounds.lowerBound + ((value - bounds.lowerBound) / step).rounded() * step
        return min(bounds.upperBound, max(bounds.lowerBound, snapped))
    }

    static func isSame(_ angle: Double, _ other: Double) -> Bool {
        abs((angle - other).remainder(dividingBy: 360)) <= sameAngleTolerance
    }

    static func label(_ angle: Double) -> String { "\(Int(angle.rounded()))°" }
}

// Where the local gyrus runs in the drawn coil frame, for the 3D guide.
struct GyrusGuide: Equatable, Sendable {
    // Degrees from the drawn wing axis (+X) to the long axis of the gyrus, turning toward forward +Y.
    let angle: Double
    // True when the handle crosses the gyrus at 90°, with the handle on either side.
    let isPerpendicular: Bool

    // Nil when the engine found no clear gyrus direction at this pick.
    init?(pick: PickResponse?, coilAngle: Double) {
        guard let pick, let gyrus = pick.validGyrusAngle else { return nil }
        angle = (gyrus - coilAngle) * (pick.angleSign ?? 1)
        isPerpendicular = CoilAngle.deviation(coilAngle, fromGyrus: gyrus) <= CoilAngle.perpendicularTolerance
    }
}

// The sidebar and preview text for one coil pose: how its angle was chosen, how the coil lies against
// the local gyrus, and how it rests on the scalp. The lines are built from the engine's structured
// pick fields. The engine's own sentences are added word for word where no field states the same thing.
struct CoilReadout: Equatable, Sendable {
    enum Tone: Equatable, Sendable {
        case good, note, caution
    }

    struct Line: Identifiable, Equatable, Sendable {
        let tone: Tone
        let text: String
        var id: String { text }
    }

    // "Auto · Gyrus (31° · coherence 0.67)", "Manual (211°)", "Low coherence — using 0°"
    // or "No gyrus direction — using 0°".
    let alignment: Line
    // For a manual angle: how far it is from perpendicular to the gyrus, or why no gyrus direction exists.
    let relation: Line?
    // "Flush (0.0° tilt)", or a caution when the coil has no measured scalp contact.
    // Nil when the engine does not report the contact.
    let contact: Line?
    // "Ambiguous handle side — check direction", the warning that the scalp rises above the tangent disk,
    // and the engine's remaining sentences about the automatic angle and the contact.
    let notices: [Line]
    // Every reported number and every engine sentence in one line, for a tooltip.
    let detail: String

    var badge: String { alignment.text }
    var lines: [Line] { [alignment] + [relation, contact].compactMap { $0 } + notices }
    // True when any line asks for a closer look before the pose is used.
    var needsReview: Bool { lines.contains { $0.tone == .caution } }

    // Nil for an unoriented marker, which has no coil angle.
    init?(pick: PickResponse, angle: Double, mode: CoilAngleMode) {
        guard pick.isOriented else { return nil }
        let degrees = CoilAngle.label(angle)
        let gyrus = pick.validGyrusAngle
        let coherence = pick.validGyrusCoherence.map { String(format: "coherence %.2f", $0) }
        let suffix = coherence.map { " (\($0))" } ?? ""
        let ambiguous = pick.hasAmbiguousHandleSide
        // True when the engine asks for a look at its suggested handle direction. A coil that
        // follows the suggestion is then not shown as settled.
        let flagged = ambiguous || !(pick.alignmentWarnings ?? []).isEmpty
        var cautions = [String]()
        // True when the handle points the way the engine suggested. Only then do the engine's
        // sentences about its suggested angle describe this coil.
        var followsGyrus = false

        switch mode {
        case .gyrus:
            if gyrus != nil {
                alignment = Line(tone: flagged ? .note : .good,
                                 text: "Auto · Gyrus (" + ([degrees] + [coherence].compactMap { $0 }).joined(separator: " · ") + ")")
                followsGyrus = true
            } else {
                let reason = pick.hasLowGyrusCoherence ? "Low coherence" : "No gyrus direction"
                alignment = Line(tone: .caution, text: "\(reason) — using \(degrees)")
                // The headline already says that the fallback angle is in use.
                cautions += (pick.alignmentWarnings ?? []).filter { !$0.lowercased().contains("fallback") }
            }
            relation = nil
        case .manual:
            alignment = Line(tone: .note, text: "Manual (\(degrees))")
            if let gyrus {
                let off = CoilAngle.deviation(angle, fromGyrus: gyrus)
                if off <= CoilAngle.perpendicularTolerance {
                    let reversed = CoilAngle.isReversed(angle, gyrus: gyrus)
                    followsGyrus = !reversed
                    relation = Line(tone: followsGyrus && flagged ? .note : .good,
                                    text: "Perpendicular to the gyrus\(reversed ? ", handle reversed" : "")\(suffix)")
                } else {
                    let amount = off < 0.5 ? "Under 1°" : CoilAngle.label(off)
                    relation = Line(tone: .note, text: "\(amount) from perpendicular to the gyrus\(suffix)")
                }
            } else if pick.hasLowGyrusCoherence {
                relation = Line(tone: .note, text: "Gyrus direction unclear here\(suffix)")
            } else if pick.alignmentStatus != nil {
                relation = Line(tone: .note, text: "No gyrus direction at this point")
            } else {
                relation = nil
            }
        }
        if followsGyrus {
            if ambiguous { cautions.append("Ambiguous handle side — check direction") }
            // The sentence above replaces the engine's own sentence about the ambiguous side.
            cautions += (pick.alignmentWarnings ?? []).filter { !(ambiguous && $0.lowercased().contains("ambiguous")) }
        }

        let rise = pick.validDiskRiseMm.flatMap { $0 > CoilAngle.diskRiseLimit ? $0 : nil }
        if let status = pick.contactStatus {
            if status != "ok" {
                // The engine's sentence names the reason, so it is used whole when there is one.
                let reason = (pick.contactWarnings ?? []).joined(separator: " ")
                contact = Line(tone: .caution,
                               text: reason.isEmpty ? "No scalp contact — coil axis follows the brain normal" : reason)
            } else if let tilt = pick.validTiltDeg, tilt > 0.5 {
                contact = Line(tone: .caution, text: String(format: "Tilted %.1f° off the scalp — check contact", tilt))
            } else {
                contact = Line(tone: .good, text: pick.validTiltDeg.map { String(format: "Flush (%.1f° tilt)", $0) } ?? "Flush")
            }
        } else {
            contact = nil
        }
        if let rise {
            cautions.append(String(format: "Scalp rises %.1f mm above the 28 mm tangent disk — check coil access", rise))
        }
        if pick.contactStatus == "ok" {
            // The sentence above replaces the engine's own sentence about the rising scalp.
            cautions += (pick.contactWarnings ?? []).filter { !(rise != nil && $0.lowercased().contains("rises")) }
        }
        if pick.gridPoints.count > 1, let allWarnings = pick.warnings, !allWarnings.isEmpty {
            // Surface off-centre node fallbacks, step limits and disk-rise summaries in the grid
            // editor before export, while keeping centre warnings owned by the lines above.
            let centerHandled = Set((pick.alignmentWarnings ?? []) + (pick.contactWarnings ?? []))
            cautions += allWarnings.filter { !centerHandled.contains($0) }
        }
        var seen = Set([alignment.text, relation?.text, contact?.text].compactMap { $0 })
        notices = cautions.filter { seen.insert($0).inserted }.map { Line(tone: .caution, text: $0) }

        var parts = [String(format: "Coil angle %.2f°", angle)]
        if let gyrus { parts.append(String(format: "gyrus-perpendicular angle %.2f°", gyrus)) }
        if let coherence { parts.append(coherence) }
        if let score = pick.gyrusSignScore, score.isFinite { parts.append(String(format: "handle side score %.2f", score)) }
        if let status = pick.alignmentStatus { parts.append("alignment \(status)") }
        if let method = pick.alignmentMethod { parts.append("method \(method)") }
        if let tilt = pick.validTiltDeg { parts.append(String(format: "scalp tilt %.2f°", tilt)) }
        if let distance = pick.minSkinDistanceMm, distance.isFinite {
            parts.append(String(format: "nearest scalp %.1f mm", distance))
        }
        if let rise = pick.validDiskRiseMm { parts.append(String(format: "scalp rise %.1f mm", rise)) }
        if let version = pick.trajectoryVersion { parts.append("trajectory \(version)") }
        var sentences = Set<String>()
        let extraGrid = pick.gridPoints.count > 1 ? (pick.warnings ?? []) : []
        parts += ((pick.alignmentWarnings ?? []) + (pick.contactWarnings ?? []) + extraGrid).filter { sentences.insert($0).inserted }
        detail = parts.joined(separator: " · ")
    }
}

// Uncommitted target click while waiting for or displaying engine pick details.
struct PickPreview: Sendable, Equatable {
    let hit: SurfaceHit
    let key: String
    let threshold: Double
    var pick: PickResponse?
    var addingSize: Int?
    var surfaceAnchor: [Double]?
    // The coil angle and mode that produced pick.axes. Point, 3×3 and 5×5 start from them.
    var coilAngle: Double = 0
    var angleMode: CoilAngleMode = .manual
    var markerRAS: [Double] { surfaceAnchor ?? hit.ras }
    var coilReadout: CoilReadout? { pick.flatMap { CoilReadout(pick: $0, angle: coilAngle, mode: angleMode) } }
    var gyrusGuide: GyrusGuide? { GyrusGuide(pick: pick, coilAngle: coilAngle) }
    var lesionWarning: String? { pick?.lesionWarning }
    var needsLesionConfirmation: Bool { pick?.needsLesionConfirmation ?? false }
    var isInsideLesion: Bool { pick?.intersectsLesion ?? false }

    // The engine's warnings about the site itself. The sentences about the gyrus fit and the scalp
    // contact of the centre pose are left out, because the coil readout presents those.
    var siteWarnings: [String] {
        guard let pick, let warnings = pick.warnings else { return [] }
        guard pick.isOriented else { return warnings }
        let shown = Set((pick.alignmentWarnings ?? []) + (pick.contactWarnings ?? []))
        return warnings.filter { !shown.contains($0) }
    }
    // siteWarnings followed by the surface and volume comparison notes of the pick.
    var siteNotices: [String] {
        guard let pick else { return [] }
        let extra = pick.notices(at: threshold, clickedValue: hit.value).dropFirst(pick.warnings?.count ?? 0)
        return siteWarnings + extra
    }
}

// Target grid dimensions, spacing (mm), in-plane angle (deg), and cortical curvature toggle.
struct GridSettings: Equatable, Sendable {
    var size: Int = 1
    var spacing: Double = 10
    var angle: Double = 0
    var curved: Bool = true
    // How `angle` was chosen. In gyrus mode `angle` is the exact coil_angle the engine resolved,
    // which need not be a multiple of the slider's 5° step.
    var angleMode: CoilAngleMode = .manual
    var usesCurvature: Bool { size > 1 && curved }

    static func label(_ size: Int) -> String { size == 1 ? "Point" : "\(size)×\(size)" }

    // The settings the engine actually evaluated for a pick made from these settings.
    // The result's angle is always the angle that produced pick.axes.
    func confirmed(by pick: PickResponse) -> Self {
        var result = self
        // Legacy engines return only flat nodes. Keep the checkbox and export in
        // sync with what was actually evaluated, including after Snap to Peak.
        if size > 1 { result.curved = pick.curved == true }
        if !pick.isOriented {
            result.angle = 0
            result.angleMode = .manual
        } else if pick.isGyrusMode {
            // The engine chose the angle. Keep it exact, because export sends it back for comparison.
            result.angle = pick.resolvedCoilAngle ?? 0
            result.angleMode = .gyrus
        } else {
            // The engine reports a manual angle modulo 360. Keep the requested one, so 360 stays 360.
            result.angleMode = .manual
        }
        return result
    }

    // Always rotate from the last validated frame, never from the previous slider tick.
    func rotation(around normal: [Double], from baseAngle: Double, angleSign: Double) -> simd_quatd {
        let radians = angleSign * (angle - baseAngle) * .pi / 180
        return simd_quatd(angle: radians, axis: simd_normalize(normal.vector))
    }

    func rotatedAxes(_ axes: [[Double]], from baseAngle: Double, angleSign: Double) -> [[Double]] {
        let transform = rotation(around: axes[2], from: baseAngle, angleSign: angleSign)
        return [transform.act(axes[0].vector).array, transform.act(axes[1].vector).array, axes[2]]
    }

    func points(center: [Double], axes: [[Double]]) -> [GridPoint] {
        let r = size / 2
        var result = [GridPoint]()
        result.reserveCapacity(size * size)
        let x = axes[0].vector * spacing, y = axes[1].vector * spacing
        for j in -r...r {
            for i in -r...r {
                let pos = center.vector + Double(i) * x + Double(j) * y
                result.append(GridPoint(i: i, j: j, ras: pos.array, region: nil, z: nil, inROI: nil))
            }
        }
        return result
    }
}

// A committed TMS target, tracking both live grid edits and the last engine-validated state.
struct TargetPlan: Identifiable, Equatable, Sendable {
    let id = UUID()
    var name: String
    let key: String
    let threshold: Double
    var pick: PickResponse
    var allowBelowThreshold: Bool
    var confirmedLesion: Bool = false
    var grid: GridSettings
    var validatedGrid: GridSettings
    var clickedValue: Double?
    // Display anchor only. The validated voxel and wire payload stay untouched.
    var surfaceAnchor: [Double]?
    var markerRAS: [Double] { surfaceAnchor ?? pick.ras }

    var hasLesionProximity: Bool { pick.hasLesionProximity }
    var intersectsLesion: Bool { pick.intersectsLesion }
    var needsLesionConfirmation: Bool { hasLesionProximity && !confirmedLesion }

    var lesionWarning: String? {
        if pick.isCenterInsideLesion { return "Target inside lesion" }
        if pick.isCenterNearLesion { return "Target within 5 mm of lesion" }
        if isEditing {
            return (pick.inLesion != nil && pick.distanceToLesionMm != nil) ? "Rechecking grid against lesion" : nil
        }
        if pick.gridIntersectsLesion { return "Grid intersects lesion" }
        if pick.gridNearLesion { return "Grid within 5 mm of lesion" }
        return nil
    }

    // Detailed lesion status with millimeter distance for the export confirmation gate.
    var lesionStatusDetail: String? {
        if pick.isCenterInsideLesion { return "Inside lesion" }
        if let mm = pick.distanceToLesionMm, mm.isFinite, mm <= PickResponse.lesionProximityLimitMm {
            return String(format: "%.1f mm from lesion (≤5 mm)", mm)
        }
        if pick.gridIntersectsLesion {
            let count = pick.gridPoints.filter(\.isInsideLesion).count
            return count > 1 ? "Grid intersects lesion (\(count) nodes)" : "Grid intersects lesion"
        }
        if pick.gridNearLesion {
            if let mm = pick.minLesionDistanceMm {
                return String(format: "Grid within 5 mm of lesion (min %.1f mm)", mm)
            }
            return "Grid within 5 mm of lesion"
        }
        return nil
    }

    var isEditing: Bool { grid != validatedGrid }
    var axes: [[Double]] {
        guard grid.angle != validatedGrid.angle else { return pick.axes }
        return grid.rotatedAxes(pick.axes, from: validatedGrid.angle, angleSign: pick.angleSign ?? 1)
    }
    var points: [GridPoint] {
        guard isEditing else { return pick.gridPoints }
        guard grid.usesCurvature, pick.curved == true, grid.size == validatedGrid.size else {
            return grid.points(center: pick.ras, axes: axes)
        }
        // Keep the measured shape and fan of normals while dragging. Membership,
        // contact and depth are unknown at the new nodes until the engine replies.
        let rotation = grid.rotation(around: pick.axes[2], from: validatedGrid.angle, angleSign: pick.angleSign ?? 1)
        let scale = grid.spacing / validatedGrid.spacing
        let center = pick.ras.vector
        return pick.gridPoints.map { point in
            let position = center + rotation.act(point.ras.vector - center) * scale
            let frame = point.axes?.map { rotation.act($0.vector).array }
            return GridPoint(i: point.i, j: point.j, ras: position.array, region: nil, z: nil, inROI: nil, axes: frame)
        }
    }
    // A gyrus-aligned target sends the exact angle the engine resolved, as both angle and
    // expected_coil_angle, together with angle_mode "gyrus" and the surface vertex of the reviewed
    // pick. A manual target sends only its angle, as before.
    var payload: ExportTargetPayload {
        let gyrus = pick.isOriented && grid.angleMode == .gyrus
        return ExportTargetPayload(name: name, key: key, region: pick.region, ras: pick.ras, threshold: threshold,
                                   size: grid.size, spacing: grid.spacing, angle: grid.angle,
                                   curved: grid.usesCurvature, trajectory: pick.isOriented,
                                   allow_below_threshold: allowBelowThreshold, map_hash: pick.mapHash,
                                   hemisphere: pick.hemisphere, vertex: pick.vertex,
                                   angle_mode: gyrus ? CoilAngleMode.gyrus.rawValue : nil,
                                   expected_coil_angle: gyrus ? grid.angle : nil,
                                   surface_vertex: gyrus ? pick.surfaceVertex : nil,
                                   allow_lesion_proximity: (hasLesionProximity && confirmedLesion) ? true : nil)
    }

    // How the live coil angle was chosen and how the coil sits. Nil for an unoriented marker.
    var coilReadout: CoilReadout? { CoilReadout(pick: pick, angle: grid.angle, mode: grid.angleMode) }
    // The gyrus direction in the drawn coil frame, which follows the live angle during an edit.
    var gyrusGuide: GyrusGuide? { GyrusGuide(pick: pick, coilAngle: grid.angle) }
    // True when the engine found a gyrus direction at the validated point, so Align has an angle to use.
    var canAlignToGyrus: Bool { pick.validGyrusAngle != nil }

    // Sanitizes a target name to ASCII tokens and appends _2, _3, ... if already taken.
    static func uniqueName(_ raw: String, region: String, existing: [String]) -> String {
        func clean(_ text: String) -> String {
            text.trimmingCharacters(in: .whitespacesAndNewlines)
                .folding(options: [.diacriticInsensitive, .widthInsensitive], locale: Locale(identifier: "en_US_POSIX"))
                .replacingOccurrences(of: "[^A-Za-z0-9_-]+", with: "_", options: .regularExpression)
                .trimmingCharacters(in: CharacterSet(charactersIn: "_-"))
        }
        let preferred = clean(raw)
        let base = String([preferred, clean(region), "Target"].first { !$0.isEmpty }!.prefix(80))
        let used = Set(existing.map { $0.lowercased() })
        var candidate = base, suffix = 2
        while used.contains(candidate.lowercased()) {
            let ending = "_\(suffix)"
            candidate = String(base.prefix(80 - ending.count)) + ending
            suffix += 1
        }
        return candidate
    }
}

// One of the four head fiducials (nasion, nose tip, left/right ear notches) used for registration.
struct LandmarkEntry: Identifiable, Equatable, Sendable {
    static let defaultNames = ["Nasion", "Nose tip", "Left notch above tragus", "Right notch above tragus"]
    let name: String
    var ras: [Double]?
    var verified = false
    var source: String?
    var reason: String?
    var normal: [Double]?

    var id: String { name }
    var shortName: String {
        name.replacingOccurrences(of: "Left notch above tragus", with: "L notch")
            .replacingOccurrences(of: "Right notch above tragus", with: "R notch")
    }
    var camera: CameraPreset {
        if name.lowercased().hasPrefix("left") { return .leftEar }
        if name.lowercased().hasPrefix("right") { return .rightEar }
        return .face
    }
    var payload: LandmarkDTO? {
        guard let ras, ras.isPoint else { return nil }
        return LandmarkDTO(name: name, ras: ras, verified: verified, source: source)
    }

    private static let codeLabels: [(String, String)] = [
        ("nasion_notch_asymmetry", "unequal nasion-to-ear distances"),
        ("insufficient_brain_clearance", "too close to brain"),
        ("defaced_or_flat_profile", "flat or defaced nasal profile"),
        ("facial_surface_mismatch", "facial surface mismatch"),
        ("poor_midline_symmetry", "asymmetric head midline"),
        ("notch_ahead_of_nasion", "ear notch ahead of nasion"),
        ("check_landmark_sides", "left/right side mismatch"),
        ("canal_axis_uncertain", "ear canal orientation unclear"),
        ("nasion_tip_distance", "unusual nasion-to-nose distance"),
        ("no_notch_candidates", "no ear notch found"),
        ("notch_not_distinct", "ear notch not distinct"),
        ("insufficient_scalp", "insufficient scalp coverage"),
        ("canal_not_visible", "ear canal not visible"),
        ("no_nasion_saddle", "nasion saddle not found"),
        ("nose_orientation", "nose orientation invalid"),
        ("notch_asymmetry", "asymmetric ear notches"),
        ("notch_spacing", "unusual ear-to-ear spacing"),
        ("no_nose_peak", "nose tip not found"),
        ("not_anterior", "not anterior to midline"),
        ("not_on_skin", "not on skin surface"),
        ("fov_clipped", "near scan edge"),
        ("off_midline", "off midline"),
        ("defaced", "defaced T1"),
    ]

    private static let labels = Dictionary(uniqueKeysWithValues: codeLabels)

    // Replaces whole engine codes (runs of lowercase letters, digits and underscores) in one pass
    // over the original text, so a label such as "flat or defaced nasal profile" is never rewritten
    // again by a shorter code such as "defaced". Apply it once to raw engine text.
    static func humanize(_ text: String) -> String {
        var result = ""
        var token = ""
        for character in text {
            if character.isASCII && (character.isLowercase || character.isNumber || character == "_") {
                token.append(character)
            } else {
                result += labels[token] ?? token
                token = ""
                result.append(character)
            }
        }
        return result + (labels[token] ?? token)
    }

    static func rows(names: [String]? = nil) -> [LandmarkEntry] {
        let names = names ?? defaultNames
        let valid = names.count == 4 && Set(names.map { $0.lowercased() }).count == 4 && !names.contains("")
        return (valid ? names : defaultNames).map { LandmarkEntry(name: $0) }
    }

    // Maps legacy detector names to the current four landmark labels.
    private static func canonical(_ name: String) -> String {
        switch name.lowercased() {
        case "left tragus": return defaultNames[2].lowercased()
        case "right tragus": return defaultNames[3].lowercased()
        case "tip of nose": return defaultNames[1].lowercased()
        default: return name.lowercased()
        }
    }

    // Fills an empty landmark from auto-detection without overwriting manual placements.
    mutating func propose(from candidates: [LandmarkDTO]) {
        guard ras == nil, let entry = candidates.first(where: { Self.canonical($0.name) == Self.canonical(name) }) else { return }
        reason = entry.reason
        guard entry.status != "unavailable", let point = entry.ras, point.isPoint else {
            reason = reason ?? "Unavailable"
            return
        }
        ras = point
        source = "auto"
        normal = entry.normal?.isPoint == true ? entry.normal : nil
        // A detector response can never attest to the operator's review.
        verified = false
    }
}
