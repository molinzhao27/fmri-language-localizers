// Metadata describing available task contrasts, resting seeds, myelin maps, and vertex inspections.

import Foundation

struct ViewerMetadata: Decodable, Sendable {
    let threshold: Double?
    let vmax: Double?
    let restThreshold: Double?
    let restVmax: Double?
    let hatchMM: Double?
    let tasks: [ViewerTask]?
    let rest: Rest?
    let myelin: Myelin?

    enum CodingKeys: String, CodingKey {
        case threshold, vmax, tasks, rest, myelin
        case restThreshold = "rest_threshold", restVmax = "rest_vmax", hatchMM = "hatch_mm"
    }

    struct Rest: Decodable, Sendable {
        let threshold: Double?
        let vmax: Double?
        let seeds: [RestSeed]
    }

    struct Myelin: Decodable, Sendable {
        let available: Bool
        let range: [Double]?
        let mapKey: String?
        enum CodingKeys: String, CodingKey { case available, range, mapKey = "map_key" }
    }
}

struct RestSeed: Decodable, Identifiable, Sendable {
    let key: String
    let name: String
    let mapKey: String
    var id: String { key }
    enum CodingKeys: String, CodingKey { case key, name, mapKey = "map_key" }
}

struct ViewerTask: Decodable, Identifiable, Sendable {
    let id: String
    let title: String
    let levels: [[String]]
    let first: [String]
    let pairs: [Pair]

    struct Pair: Decodable, Sendable {
        let a: String
        let b: String
        let contrast: String
        let mapKey: String
        let versions: [String]
        enum CodingKeys: String, CodingKey { case a, b, contrast, versions, mapKey = "map_key" }

        // Orders model versions with preferred defaults first, keeping any unknown versions at the end.
        var models: [String] {
            ModelName.order.filter(versions.contains) + versions.filter { !ModelName.order.contains($0) }
        }
    }

    var conditions: [[String]] {
        levels.filter { level in
            level.count >= 2 && pairs.contains { $0.a == level[0] || $0.b == level[0] }
        }
    }

    // Prefer the map stored in this direction. The opposite map serves only when it is the only one.
    func pair(_ a: String, _ b: String) -> Pair? {
        pairs.first { $0.a == a && $0.b == b } ?? pairs.first { $0.a == b && $0.b == a }
    }

    // Older engines expose the directed map once, with no model selector.
    // Keep its exact key and omit "version" from requests to those engines.
    static func legacy(_ task: TaskGroup) -> Self? {
        guard task.id != "rest", !task.contrasts.isEmpty else { return nil }
        var levels = [[String]]()
        var pairs = [Pair]()
        for contrast in task.contrasts {
            let name = String(contrast.key.split(separator: "/").last ?? "")
            let sides = name.components(separatedBy: "_gt_")
            let labels = contrast.label.components(separatedBy: " > ")
            let a = sides[0], b = sides.count == 2 ? sides[1] : ""
            for (index, side) in [a, b].enumerated() where !side.isEmpty && !levels.contains(where: { $0[0] == side }) {
                levels.append([side, index < labels.count ? labels[index] : side])
            }
            pairs.append(.init(a: a, b: b, contrast: name, mapKey: contrast.key, versions: []))
        }
        return Self(id: task.id, title: task.label, levels: levels, first: [pairs[0].a, pairs[0].b], pairs: pairs)
    }
}

enum ModelName {
    static let order = ["block", "blockVolume", "runT", "smoothed", "surface", "unsmoothed"]
    static func label(_ key: String) -> String {
        switch key {
        case "block": "Block GLS · surface"
        case "blockVolume": "Block GLS · volume"
        case "runT": "Run t · surface"
        case "smoothed": "AR(1) · volume"
        case "surface": "AR(1) · surface"
        case "unsmoothed": "AR(1) · unsmoothed"
        default: key
        }
    }
}

// Normalized catalog of task contrasts, resting seeds, and myelin maps across new and legacy engines.
struct OverlayCatalog: Sendable {
    let tasks: [ViewerTask]
    let seeds: [RestSeed]
    let myelinKey: String?

    init(_ study: LoadResponse) {
        var groups = (study.viewer?.tasks ?? []).filter { !$0.pairs.isEmpty }
        for group in study.tasks where !groups.contains(where: { $0.id == group.id }) {
            if let legacy = ViewerTask.legacy(group) { groups.append(legacy) }
        }
        tasks = groups
        let rest = study.viewer?.rest?.seeds ?? []
        seeds = rest.isEmpty ? (study.tasks.first { $0.id == "rest" }?.contrasts ?? []).map {
            RestSeed(key: String($0.key.dropFirst(5)), name: $0.label, mapKey: $0.key)
        } : rest
        let myelin = study.viewer?.myelin
        myelinKey = myelin?.available == true ? (myelin?.mapKey ?? "myelin") : nil
    }
}

// Detailed per-vertex readout (parcel, signal flags, model z-scores, rest r, myelin).
struct Inspection: Decodable, Equatable, Sendable {
    struct Value: Decodable, Equatable, Sendable {
        let version: String
        let label: String
        let value: Double?
        let noData: Bool
        enum CodingKeys: String, CodingKey { case version, label, value, noData = "no_data" }
    }

    let hemisphere: String
    let vertex: Int
    let ras: [Double]
    let region: String?
    let medialWall: Bool
    let weakSignal: Bool
    let surfaceRuns: Int?
    let runs: Int?
    let values: [Value]
    let restR: Double?
    let restNoData: Bool
    let myelin: Double?
    var inLesion: Bool? = nil
    var distanceToLesionMm: Double? = nil

    enum CodingKeys: String, CodingKey {
        case hemisphere, vertex, ras, region, values, myelin
        case surfaceRuns = "surface_runs", runs
        case medialWall = "medial_wall", weakSignal = "weak_signal"
        case restR = "rest_r", restNoData = "rest_no_data"
        case inLesion = "in_lesion", distanceToLesionMm = "distance_to_lesion_mm"
    }
}
