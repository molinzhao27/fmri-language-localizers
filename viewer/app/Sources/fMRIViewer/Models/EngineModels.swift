// JSON request/response models and validation rules for the Python engine.

import Foundation

struct PlanningError: LocalizedError, Sendable {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

struct DiscoverResponse: Decodable, Sendable {
    let derivativesRoot: String
    let subjects: [SubjectSummary]

    enum CodingKeys: String, CodingKey {
        case derivativesRoot = "derivatives_root"
        case subjects
    }
}

struct SubjectSummary: Decodable, Sendable {
    let id: String
    let anatSession: String?
    let anatSessions: [String]?
    let hasSurfaces: Bool
    let hasLesion: Bool?

    enum CodingKeys: String, CodingKey {
        case id
        case anatSession = "anat_session"
        case anatSessions = "anat_sessions"
        case hasSurfaces = "has_surfaces"
        case hasLesion = "has_lesion"
    }

    var options: [StudyID] {
        if let sessions = anatSessions, !sessions.isEmpty {
            return sessions.map { StudyID(subject: id, session: $0) }
        }
        return [StudyID(subject: id, session: anatSession)]
    }
}

struct StudyID: Sendable, Identifiable, Hashable {
    let subject: String
    let session: String?
    var id: Self { self }
    var label: String { [subject, session].compactMap { $0 }.joined(separator: " · ") }
}

struct StudyContext: Sendable {
    let root: URL
    let id: StudyID
    let cache: URL
    var t1Sha256: String?
    // True once the loaded engine reports supports_gyrus_alignment. Only such an engine accepts
    // --angle-mode, so EngineBridge.pick sends that flag for no other study.
    var supportsGyrusAlignment = false
}

struct MeshDescriptor: Decodable, Sendable {
    let path: String
    let nVerts: Int
    let nFaces: Int
    var flagsPath: String? = nil
    var lesionPath: String? = nil
    var native: Bool? = nil
    var sha256: String? = nil
    var t1Sha256: String? = nil

    enum CodingKeys: String, CodingKey {
        case path
        case flagsPath = "flags_path"
        case lesionPath = "lesion_path"
        case nVerts = "n_verts"
        case nFaces = "n_faces"
        case native, sha256
        case t1Sha256 = "t1_sha256"
    }
}

struct ContrastItem: Decodable, Identifiable, Sendable {
    let key: String
    let label: String
    let kind: String
    let hasVolume: Bool
    let model: String?

    var id: String { key }
    // A task map needs its native volume. A rest map is projected into the T1 grid at export.
    var exportsVolume: Bool { kind == "rest" || hasVolume }
    var displayName: String {
        guard let model, !model.isEmpty else { return label }
        let tag: String
        switch model {
        case "temporal_gls": tag = "GLS"
        case "legacy_ar1": tag = "AR(1)"
        case "rest_fc": tag = "FC"
        default: tag = model
        }
        return "\(label) (\(tag))"
    }

    enum CodingKeys: String, CodingKey {
        case key, label, kind, model
        case hasVolume = "has_volume"
    }
}

struct TaskGroup: Decodable, Identifiable, Sendable {
    let id: String
    let label: String
    let contrasts: [ContrastItem]
}

struct LesionSummary: Decodable, Sendable {
    let source: String
    let volumeCm3: Double
    let smallLesion: Bool?
    let verySmallLesion: Bool?
    let cautionFlags: [String]?
    let modelDataset: String?
    let maskPath: String?
    let maskSha256: String?
    let probsegPath: String?

    enum CodingKeys: String, CodingKey {
        case source
        case volumeCm3 = "volume_cm3"
        case smallLesion = "small_lesion_lt20cm3"
        case verySmallLesion = "very_small_lesion_lt10cm3"
        case cautionFlags = "caution_flags"
        case modelDataset = "model_dataset"
        case maskPath = "mask_path"
        case maskSha256 = "mask_sha256"
        case probsegPath = "probseg_path"
    }
}

struct LoadResponse: Decodable, Sendable {
    let hasLesion: Bool?
    let lesion: LesionSummary?
    let subject: String
    let anatSession: String?
    let t1Sha256: String
    let t1Shape: [Int]
    let affine: [[Double]]
    let centerRAS: [Double]
    let meshes: [String: MeshDescriptor]
    let skin: MeshDescriptor?
    let landmarkNames: [String]?
    let tasks: [TaskGroup]
    let viewer: ViewerMetadata?
    let parcelNames: [String: String]?
    let defaultMap: String?
    let hasV20Template: Bool
    let canBuildNative: Bool?
    // True from an engine that accepts angle_mode "gyrus" on pick and export. Older engines omit it.
    let supportsGyrusAlignment: Bool?
    let warnings: [String]?

    var nativeExport: Bool { hasV20Template && canBuildNative == true }

    enum CodingKeys: String, CodingKey {
        case subject, affine, meshes, skin, tasks, warnings, viewer, lesion
        case hasLesion = "has_lesion"
        case parcelNames = "parcel_names"
        case anatSession = "anat_session"
        case t1Sha256 = "t1_sha256"
        case t1Shape = "t1_shape"
        case centerRAS = "center_ras"
        case landmarkNames = "landmark_names"
        case defaultMap = "default_map"
        case hasV20Template = "has_v20_template"
        case canBuildNative = "can_build_native"
        case supportsGyrusAlignment = "supports_gyrus_alignment"
    }
}

struct OverlayResponse: Decodable, Sendable {
    let key: String
    let kind: String
    let unit: String
    let defaultThreshold: Double
    let max: Double
    let overlayL: String?
    let overlayR: String?
    let version: String?
    let defaultVmax: Double?
    let vmin: Double?
    let nodataL: String?
    let nodataR: String?
    let partialL: String?
    let partialR: String?
    let warnings: [String]?

    enum CodingKeys: String, CodingKey {
        case key, kind, unit, max, warnings, version, vmin
        case defaultVmax = "default_vmax"
        case nodataL = "nodata_L"
        case nodataR = "nodata_R"
        case partialL = "partial_L"
        case partialR = "partial_R"
        case defaultThreshold = "default_threshold"
        case overlayL = "overlay_L"
        case overlayR = "overlay_R"
    }
}

struct GridPoint: Decodable, Equatable, Sendable {
    let i: Int
    let j: Int
    let ras: [Double]
    let region: String?
    let z: Double?
    let inROI: Bool?
    var axes: [[Double]]? = nil
    var scalpRAS: [Double]? = nil
    var depthMM: Double? = nil
    var inLesion: Bool? = nil
    var distanceToLesionMm: Double? = nil

    enum CodingKeys: String, CodingKey {
        case i, j, ras, region, z, axes
        case inLesion = "in_lesion"
        case distanceToLesionMm = "distance_to_lesion_mm"
        case inROI = "in_roi"
        case scalpRAS = "scalp_ras"
        case depthMM = "depth_mm"
    }

    var isInsideLesion: Bool {
        inLesion == true || (distanceToLesionMm.map { $0.isFinite && $0 <= 0 } ?? false)
    }

    var isNearLesion: Bool {
        isInsideLesion || (distanceToLesionMm.map { $0.isFinite && $0 <= PickResponse.lesionProximityLimitMm } ?? false)
    }
}

// Engine evaluation of a target point and its surrounding TMS grid.
struct PickResponse: Decodable, Equatable, Sendable {
    let ras: [Double]
    let ijk: [Int]
    let region: String
    let unit: String?
    let mapKind: String?
    let key: String?
    let threshold: Double?
    let hemisphere: String?
    let vertex: Int?
    let requiresOverrideFlag: Bool?
    let volumeInROI: Bool?
    let z: Double?
    let value: Double?
    let restR: Double?
    let runZ: [String: Double?]?
    let inROI: Bool
    let curved: Bool?
    let trajectory: Bool?
    let trajectoryMethod: String?
    let scalpRAS: [Double]?
    let depthMM: Double?
    let axes: [[Double]]
    let gridPoints: [GridPoint]
    let inLesion: Bool?
    let distanceToLesionMm: Double?
    let gridInVolume: Bool?
    let nodesOutside: [[Int]]?
    let surfaceVertex: Int?
    let surfaceValue: Double?
    let volumeValue: Double?
    let zSurface: Double?
    let zVolume: Double?
    let surfaceLabel: String?
    let volumeLabel: String?
    let mismatch: Bool?
    let warnings: [String]?
    let error: String?
    let mapHash: String?
    let angleSign: Double?
    let t1Sha256: String?
    let axesMethod: String?
    // Coil alignment and scalp contact of the centre pose. Older engines omit every one of these.
    // angleMode is "manual" or "gyrus", and coilAngle is the angle the engine used for `axes`.
    // gyrusAngle is the coil angle that turns the handle across the local gyrus at 90°. The engine
    // reports it in both modes, and leaves it null where it finds no clear gyrus direction.
    let angleMode: String?
    let coilAngle: Double?
    let gyrusAngle: Double?
    let gyrusCoherence: Double?
    let gyrusSignScore: Double?
    let alignmentMethod: String?
    let alignmentStatus: String?
    let trajectoryVersion: String?
    let tiltDeg: Double?
    let minSkinDistanceMm: Double?
    let diskRiseMm: Double?
    let contactStatus: String?
    // The engine's own sentences about the gyrus fit and about the scalp contact of the centre pose.
    // The alignment sentences describe the automatic angle, whether or not that angle is in use.
    let alignmentWarnings: [String]?
    let contactWarnings: [String]?

    enum CodingKeys: String, CodingKey {
        case ras, ijk, region, z, unit, value, axes, warnings, error, mismatch
        case key, threshold, hemisphere, vertex, curved, trajectory
        case trajectoryMethod = "trajectory_method"
        case scalpRAS = "scalp_ras"
        case volumeInROI = "volume_in_roi"
        case requiresOverrideFlag = "requires_override"
        case mapKind = "map_kind"
        case restR = "rest_r"
        case runZ = "run_z"
        case inROI = "in_roi"
        case depthMM = "depth_mm"
        case gridPoints = "grid_points"
        case inLesion = "in_lesion"
        case distanceToLesionMm = "distance_to_lesion_mm"
        case gridInVolume = "grid_in_volume"
        case nodesOutside = "nodes_outside"
        case surfaceVertex = "surface_vertex"
        case surfaceValue = "surface_value"
        case volumeValue = "volume_value"
        case zSurface = "z_surface"
        case zVolume = "z_volume"
        case surfaceLabel = "surface_label"
        case volumeLabel = "volume_label"
        case mapHash = "map_hash"
        case angleSign = "angle_sign"
        case axesMethod = "axes_method"
        case t1Sha256 = "t1_sha256"
        case angleMode = "angle_mode"
        case coilAngle = "coil_angle"
        case gyrusAngle = "gyrus_angle"
        case gyrusCoherence = "gyrus_coherence"
        case gyrusSignScore = "gyrus_sign_score"
        case alignmentMethod = "alignment_method"
        case alignmentStatus = "alignment_status"
        case trajectoryVersion = "trajectory_version"
        case tiltDeg = "tilt_deg"
        case minSkinDistanceMm = "min_skin_distance_mm"
        case diskRiseMm = "disk_rise_mm"
        case contactStatus = "contact_status"
        case alignmentWarnings = "alignment_warnings"
        case contactWarnings = "contact_warnings"
    }

    var statistic: Double? {
        unit == "r" ? (value ?? restR ?? z) : (value ?? zVolume ?? volumeValue ?? z)
    }
    var formattedValue: String { formatStatistic(statistic, unit: unit ?? "z") }
    var isOriented: Bool { axesMethod != "unoriented_marker" }
    var validDepthMM: Double? {
        guard isOriented, let depthMM, depthMM.isFinite, depthMM > 0 else { return nil }
        return depthMM
    }

    // True when the engine chose the coil angle itself, so the handle crosses the local gyrus.
    var isGyrusMode: Bool { isOriented && angleMode == CoilAngleMode.gyrus.rawValue }
    // The angle the engine used for `axes`. Nil from older engines and for an unoriented marker.
    var resolvedCoilAngle: Double? {
        guard isOriented, let coilAngle, coilAngle.isFinite else { return nil }
        return coilAngle
    }
    // The gyrus-perpendicular coil angle, when the engine found a clear gyrus direction here.
    var validGyrusAngle: Double? {
        guard isOriented, let gyrusAngle, gyrusAngle.isFinite else { return nil }
        return gyrusAngle
    }
    var validGyrusCoherence: Double? {
        guard let gyrusCoherence, gyrusCoherence.isFinite else { return nil }
        return min(1, max(0, gyrusCoherence))
    }
    // Angle in degrees between the coil axis and the smoothed scalp normal at the contact. 0 is flush.
    var validTiltDeg: Double? {
        guard isOriented, let tiltDeg, tiltDeg.isFinite, tiltDeg >= 0 else { return nil }
        return tiltDeg
    }
    // Largest height in mm of the scalp above the tangent plane at the contact, within 28 mm of the coil axis.
    var validDiskRiseMm: Double? {
        guard isOriented, let diskRiseMm, diskRiseMm.isFinite, diskRiseMm >= 0 else { return nil }
        return diskRiseMm
    }
    // The engine's status words are open sets, so these read them by their meaning. Seen so far:
    // alignment_status "ok", "ambiguous_sign", "low_coherence" and "unavailable".
    var hasAmbiguousHandleSide: Bool { alignmentStatus?.lowercased().contains("ambiguous") == true }
    var hasLowGyrusCoherence: Bool { alignmentStatus?.lowercased().contains("coherence") == true }

    // A gyrus-mode request must come back with the angle the engine resolved. Without it the app
    // could not tell which angle produced `axes`.
    func validateGyrusReply() throws {
        guard !isOriented || (isGyrusMode && resolvedCoilAngle != nil) else {
            throw PlanningError("The engine did not report the gyrus-aligned coil angle. Reload with an updated engine.")
        }
    }

    // True when the point is outside the ROI or below threshold and needs explicit control confirmation.
    func requiresOverride(at threshold: Double) -> Bool {
        requiresOverrideFlag == true || volumeInROI == false || !inROI || (statistic ?? -.infinity) < threshold
            || (volumeValue ?? zVolume ?? statistic ?? -.infinity) < threshold
    }

    // Inclusive distance limit (mm) within which a target or grid node requires lesion confirmation.
    static let lesionProximityLimitMm = 5.0

    var isCenterInsideLesion: Bool {
        inLesion == true || (distanceToLesionMm.map { $0.isFinite && $0 <= 0 } ?? false)
    }

    var isCenterNearLesion: Bool {
        isCenterInsideLesion || (distanceToLesionMm.map { $0.isFinite && $0 <= Self.lesionProximityLimitMm } ?? false)
    }

    var gridIntersectsLesion: Bool {
        gridPoints.contains(where: \.isInsideLesion)
    }

    var gridNearLesion: Bool {
        gridPoints.contains(where: \.isNearLesion)
    }

    var intersectsLesion: Bool {
        isCenterInsideLesion || gridIntersectsLesion
    }

    // True when the target center or any evaluated grid node is inside or within 5 mm of the lesion.
    var hasLesionProximity: Bool {
        isCenterNearLesion || gridNearLesion
    }

    var needsLesionConfirmation: Bool {
        hasLesionProximity
    }

    // Shortest finite distance (mm) from the target center or any evaluated grid node to the lesion.
    var minLesionDistanceMm: Double? {
        if intersectsLesion { return 0 }
        var best: Double?
        if let mm = distanceToLesionMm, mm.isFinite, mm >= 0 { best = mm }
        for node in gridPoints {
            if let mm = node.distanceToLesionMm, mm.isFinite, mm >= 0 {
                best = best.map { min($0, mm) } ?? mm
            }
        }
        return best
    }

    // Prominent warning text describing lesion overlap or proximity for a pick preview.
    var lesionWarning: String? {
        if isCenterInsideLesion { return "Target inside lesion" }
        if let mm = distanceToLesionMm, mm.isFinite, mm <= Self.lesionProximityLimitMm {
            return String(format: "Target within 5 mm of lesion (%.1f mm)", mm)
        }
        if gridIntersectsLesion { return "Grid intersects lesion" }
        if gridNearLesion {
            if let mm = minLesionDistanceMm {
                return String(format: "Grid within 5 mm of lesion (%.1f mm)", mm)
            }
            return "Grid within 5 mm of lesion"
        }
        return nil
    }

    // Sorted (i, j, inside) tuples for nodes in/near the lesion, used to detect changed grid-lesion contact.
    var lesionProximityNodes: [SIMD3<Int>] {
        gridPoints.compactMap { node in
            guard node.isNearLesion else { return nil }
            return SIMD3(node.i, node.j, node.isInsideLesion ? 1 : 0)
        }.sorted { ($0.x, $0.y, $0.z) < ($1.x, $1.y, $1.z) }
    }

    // Flags mismatches between surface-projected and native-volume stats or region labels.
    func notices(at threshold: Double, clickedValue: Double? = nil) -> [String] {
        var result = warnings ?? []
        let surface = surfaceValue ?? zSurface ?? clickedValue
        let volume = volumeValue ?? zVolume ?? statistic
        if let surface, let volume, (surface >= threshold) != (volume >= threshold) ||
            formatStatistic(surface, unit: unit ?? "z") != formatStatistic(volume, unit: unit ?? "z") {
            let text = "Surface \(formatStatistic(surface, unit: unit ?? "z")) · volume \(formatStatistic(volume, unit: unit ?? "z"))"
            if (surface >= threshold) != (volume >= threshold) {
                result.append("Threshold disagreement · \(text)")
            } else {
                result.append(text)
            }
        }
        if let surfaceLabel, let volumeLabel, surfaceLabel != volumeLabel {
            result.append("Surface \(surfaceLabel) · volume \(volumeLabel)")
        } else if mismatch == true {
            result.append("Surface and volume differ")
        }
        return result
    }

    // Verifies the reply matches the requested map/threshold and has a complete in-volume grid.
    func validate(key: String, size: Int, threshold: Double) throws {
        if let error, !error.isEmpty { throw PlanningError(error) }
        guard (self.key ?? key) == key, abs((self.threshold ?? threshold) - threshold) < 1e-8 else {
            throw PlanningError("The engine returned another map or threshold.")
        }
        let rest = key.hasPrefix("rest/")
        guard (unit ?? "z") == (rest ? "r" : "z"), mapKind == nil || mapKind == (rest ? "rest" : "task") else {
            throw PlanningError("This engine cannot evaluate \(key) in the requested units. Reload with an updated engine.")
        }
        let range = -(size / 2)...(size / 2)
        guard ras.isPoint, ijk.count == 3, statistic?.isFinite == true, axes.isFrame,
              scalpRAS?.isPoint != false, gridPoints.count == size * size,
              Set(gridPoints.map { SIMD2($0.i, $0.j) }).count == gridPoints.count,
              gridPoints.allSatisfy({ range.contains($0.i) && range.contains($0.j) && $0.ras.isPoint &&
                  $0.axes?.isFrame != false && $0.scalpRAS?.isPoint != false }) else {
            throw PlanningError("The engine returned an incomplete point or grid.")
        }
        guard gridInVolume != false, nodesOutside?.isEmpty != false else {
            throw PlanningError("The grid extends outside the T1. Reduce its size or spacing.")
        }
    }
}

struct LandmarkDTO: Codable, Equatable, Sendable {
    let name: String
    var ras: [Double]?
    var verified: Bool?
    var normal: [Double]?
    var status: String?
    var reason: String?
    var source: String?
}

struct LandmarksResponse: Decodable, Sendable {
    let landmarks: [LandmarkDTO]
    let t1_sha256: String?
    let warnings: [String]?
    let note: String?
}

struct LandmarkCheck: Decodable, Sendable {
    let can_export: Bool?
    let valid: Bool?
    let ok: Bool?
    let error: String?
    let errors: [String]?
    let warnings: [String]?
    let note: String?

    func validate() throws {
        if let error, !error.isEmpty { throw PlanningError(error) }
        if let errors, !errors.isEmpty { throw PlanningError(errors.joined(separator: " · ")) }
        guard valid != false, ok != false else {
            throw PlanningError(note ?? "Check landmark positions and sides.")
        }
    }

    // The same messages that make validate() throw, one per line, so the viewer can show
    // them next to the soft warnings of the same response instead of losing the warnings.
    var blockingErrors: [String] {
        if let error, !error.isEmpty { return [error] }
        if let errors, !errors.isEmpty { return errors }
        return valid == false || ok == false ? [note ?? "Check landmark positions and sides."] : []
    }
}

// Geometry and axis orientation for one rendered orthogonal T1 slice PNG.
struct SlicePlaneInfo: Decodable, Equatable, Sendable {
    let path: String
    let box: [Double]
    let xAxis: Int
    let yAxis: Int
    let flipX: Bool
    var fixedAxis: Int { 3 - xAxis - yAxis }

    init(path: String, box: [Double], xAxis: Int, yAxis: Int, flipX: Bool) {
        self.path = path
        self.box = box
        self.xAxis = xAxis
        self.yAxis = yAxis
        self.flipX = flipX
    }

    private enum CodingKeys: String, CodingKey {
        case path, box, axes, labels
        case xAxis = "x_axis"
        case yAxis = "y_axis"
        case flipX = "flip_x"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(from: decoder, path: c.decode(String.self, forKey: .path))
    }

    // Legacy responses put the image path outside the plane metadata.
    fileprivate init(from decoder: Decoder, path: String) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.path = path
        box = try c.decode([Double].self, forKey: .box)
        let explicit = try c.decodeIfPresent(Bool.self, forKey: .flipX)
        let labels = try c.decodeIfPresent([String].self, forKey: .labels) ?? []
        // Cross-check flip_x against axis orientation labels (R->L or A->P means flipped).
        let inferred: Bool?
        switch Array(labels.prefix(2)) {
        case ["R", "L"], ["A", "P"]: inferred = true
        case ["L", "R"], ["P", "A"]: inferred = false
        default: inferred = nil
        }
        guard let flip = explicit ?? inferred, inferred == nil || inferred == flip else {
            throw DecodingError.dataCorruptedError(forKey: .flipX, in: c,
                debugDescription: "Missing or contradictory slice orientation")
        }
        flipX = flip
        if let axes = try c.decodeIfPresent([Int].self, forKey: .axes), axes.count >= 2 {
            xAxis = axes[0]
            yAxis = axes[1]
        } else {
            xAxis = try c.decode(Int.self, forKey: .xAxis)
            yAxis = try c.decode(Int.self, forKey: .yAxis)
        }
    }
}

// Axial, coronal, and sagittal slice images and metadata for a single T1 voxel.
struct SlicesResponse: Decodable, Sendable {
    let axial: SlicePlaneInfo
    let coronal: SlicePlaneInfo
    let sagittal: SlicePlaneInfo
    let ijk: [Int]
    let ras: [Double]
    let shape: [Int]
    let affine: [[Double]]

    let key: String?
    let threshold: Double?
    let vmax: Double?
    let warnings: [String]?
    var planes: [SlicePlaneInfo] { [axial, coronal, sagittal] }

    private enum CodingKeys: CodingKey { case axial, coronal, sagittal, ijk, ras, shape, affine, views, key, threshold, vmax, warnings }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        key = try c.decodeIfPresent(String.self, forKey: .key)
        threshold = try c.decodeIfPresent(Double.self, forKey: .threshold)
        vmax = try c.decodeIfPresent(Double.self, forKey: .vmax)
        warnings = try c.decodeIfPresent([String].self, forKey: .warnings)
        ijk = try c.decode([Int].self, forKey: .ijk)
        ras = try c.decode([Double].self, forKey: .ras)
        shape = try c.decode([Int].self, forKey: .shape)
        affine = try c.decode([[Double]].self, forKey: .affine)
        let views = c.contains(.views) ? try c.nestedContainer(keyedBy: CodingKeys.self, forKey: .views) : nil
        func plane(_ key: CodingKeys) throws -> SlicePlaneInfo {
            if let views, views.contains(key), let path = try? c.decode(String.self, forKey: key) {
                return try SlicePlaneInfo(from: views.superDecoder(forKey: key), path: path)
            }
            return try c.decode(SlicePlaneInfo.self, forKey: key)
        }
        axial = try plane(.axial)
        coronal = try plane(.coronal)
        sagittal = try plane(.sagittal)
    }
}

struct ExportTargetPayload: Encodable, Sendable {
    let name: String
    let key: String
    let region: String
    let ras: [Double]
    let threshold: Double
    let size: Int
    let spacing: Double
    let angle: Double
    let curved: Bool
    let trajectory: Bool
    let allow_below_threshold: Bool
    let map_hash: String?
    let hemisphere: String?
    let vertex: Int?
    // "gyrus" when the engine resolved `angle` in gyrus mode. `angle` is then that exact coil_angle,
    // which the engine checks against its own result at export. Omitted for manual angles, so a
    // request for a manual target is the same as before.
    var angle_mode: String? = nil
    // Sent only with angle_mode "gyrus": the reviewed coil_angle and the surface vertex of the
    // reviewed pick. The engine fits the handle again on fresh anatomy and refuses the export when
    // either differs, so it never applies an automatic angle that nobody reviewed.
    var expected_coil_angle: Double? = nil
    var surface_vertex: Int? = nil
    // Sent as true only when the target has lesion overlap/proximity and the user explicitly confirmed it.
    var allow_lesion_proximity: Bool? = nil
}

// extra_overlays lists the map keys to export beyond those the targets use. With
// include_all_overlays the list stays empty and the engine exports every available map.
struct ExportRequestPayload: Encodable, Sendable {
    let t1_sha256: String
    let targets: [ExportTargetPayload]
    let landmarks: [LandmarkDTO]
    let extra_overlays: [String]
    let include_all_overlays: Bool

    init(t1_sha256: String, targets: [ExportTargetPayload], landmarks: [LandmarkDTO],
         extra_overlays: [String] = [], include_all_overlays: Bool = false) {
        self.t1_sha256 = t1_sha256
        self.targets = targets
        self.landmarks = landmarks
        self.extra_overlays = extra_overlays
        self.include_all_overlays = include_all_overlays
    }
}

struct ExportResponse: Decodable, Sendable {
    let folder: String
    let zip: String
    let hasBsproj: Bool
    let reconstructions: [String]?
    let summary: Summary
    let warnings: [String]?

    // overlays counts every exported overlay, including the atlas and ROI masks.
    // functionalOverlays counts the task and rest maps alone. Older engines omit it.
    struct Summary: Decodable, Sendable {
        let targets: Int
        let grids: Int
        let landmarks: Int
        let overlays: Int?
        let functionalOverlays: Int?
        let overrides: [String]?
        let lesionOverrides: [String]

        enum CodingKeys: String, CodingKey {
            case targets, grids, landmarks, overlays, overrides
            case functionalOverlays = "functional_overlays"
            case lesionOverrides = "lesion_overrides"
        }

        init(targets: Int, grids: Int, landmarks: Int, overlays: Int? = nil, functionalOverlays: Int? = nil,
             overrides: [String]? = nil, lesionOverrides: [String] = []) {
            self.targets = targets
            self.grids = grids
            self.landmarks = landmarks
            self.overlays = overlays
            self.functionalOverlays = functionalOverlays
            self.overrides = overrides
            self.lesionOverrides = lesionOverrides
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            targets = try c.decode(Int.self, forKey: .targets)
            grids = try c.decode(Int.self, forKey: .grids)
            landmarks = try c.decode(Int.self, forKey: .landmarks)
            overlays = try c.decodeIfPresent(Int.self, forKey: .overlays)
            functionalOverlays = try c.decodeIfPresent(Int.self, forKey: .functionalOverlays)
            overrides = try c.decodeIfPresent([String].self, forKey: .overrides)
            lesionOverrides = try c.decodeIfPresent([String].self, forKey: .lesionOverrides) ?? []
        }
    }

    enum CodingKeys: String, CodingKey {
        case folder, zip, reconstructions, summary, warnings
        case hasBsproj = "has_bsproj"
    }
}

// Wire response model for cmd_inspect (defined in ViewerMetadata.swift).
typealias InspectResponse = Inspection

struct DemoResponse: Decodable, Sendable {
    let derivativesRoot: String
    let subject: String

    enum CodingKeys: String, CodingKey {
        case derivativesRoot = "derivatives_root"
        case subject
    }
}
