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

// Uncommitted target click while waiting for or displaying engine pick details.
struct PickPreview: Sendable, Equatable {
    let hit: SurfaceHit
    let key: String
    let threshold: Double
    var pick: PickResponse?
    var addingSize: Int?
    var surfaceAnchor: [Double]?
    var markerRAS: [Double] { surfaceAnchor ?? hit.ras }
}

// Target grid dimensions, spacing (mm), in-plane angle (deg), and cortical curvature toggle.
struct GridSettings: Equatable, Sendable {
    var size: Int = 1
    var spacing: Double = 10
    var angle: Double = 0
    var curved: Bool = true
    var usesCurvature: Bool { size > 1 && curved }

    static func label(_ size: Int) -> String { size == 1 ? "Point" : "\(size)×\(size)" }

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
    var grid: GridSettings
    var validatedGrid: GridSettings
    var clickedValue: Double?
    // Display anchor only. The validated voxel and wire payload stay untouched.
    var surfaceAnchor: [Double]?
    var markerRAS: [Double] { surfaceAnchor ?? pick.ras }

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
    var payload: ExportTargetPayload {
        ExportTargetPayload(name: name, key: key, region: pick.region, ras: pick.ras, threshold: threshold,
                            size: grid.size, spacing: grid.spacing, angle: grid.angle,
                            curved: grid.usesCurvature, trajectory: pick.isOriented,
                            allow_below_threshold: allowBelowThreshold, map_hash: pick.mapHash,
                            hemisphere: pick.hemisphere, vertex: pick.vertex)
    }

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
