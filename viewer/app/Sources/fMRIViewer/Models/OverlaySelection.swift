// Overlay mode, contrast/condition selection, color scale settings, and vertex inspection.

import Foundation

enum OverlayMode: Int, Equatable, Sendable {
    case task, rest, myelin
}

// Display parameters passed directly to the Metal surface shader.
struct OverlaySettings: Equatable, Sendable {
    var mode: OverlayMode = .task
    var threshold = 3.1
    var vmax = 10.0
    var vmin = -10.0
    var sign = 1
    var hatch = true
    var hatchMM = 4.0
}

extension AppState {
    var mode: OverlayMode {
        switch selectedTaskID {
        case "rest": .rest
        case "myelin": .myelin
        default: .task
        }
    }

    var unit: String { mode == .rest ? "r" : "z" }
    var thresholdRange: ClosedRange<Double> { mode == .rest ? 0...0.9 : 0...8 }
    var thresholdStep: Double { mode == .rest ? 0.05 : 0.1 }
    var scaleRange: ClosedRange<Double> { mode == .rest ? 0.3...1 : 4...20 }
    var scaleStep: Double { mode == .rest ? 0.05 : 0.5 }
    var task: ViewerTask? { catalog?.tasks.first { $0.id == selectedTaskID } }
    var pair: ViewerTask.Pair? { task?.pair(conditionA, conditionB) }
    var sign: Int { pair.map { $0.a == conditionA ? 1 : -1 } ?? 1 }

    var overlaySettings: OverlaySettings {
        let width = loaded?.viewer?.hatchMM ?? 4
        var result = OverlaySettings(mode: mode, threshold: threshold, vmax: vmax, vmin: -vmax,
                                     sign: sign, hatch: showHatch && mode != .myelin, hatchMM: width > 0 ? width : 4)
        if mode == .myelin {
            let range = loaded?.viewer?.myelin?.range ?? []
            let low = overlay?.info.vmin ?? range.first ?? 0.75
            let high = overlay?.info.defaultVmax ?? range.last ?? 1.35
            result.vmin = low
            result.vmax = max(high, low + 0.0001)
        }
        return result
    }

    // pick/slices/export only accept the stored direction and the planning
    // model of the map. Never silently assign a viewer-only statistic to a plan.
    var planningBlocker: String? {
        guard let key = selectedContrastKey else { return "Select a map to place targets." }
        if mode == .myelin { return "Myelin maps cannot be targeted." }
        if sign != 1 { return "Swap back to the positive contrast direction to place targets." }
        if threshold <= 0 { return "Set a threshold above 0 to place targets." }
        if mode == .rest { return nil }
        guard let entry = loaded?.tasks.flatMap(\.contrasts).first(where: { $0.key == key }), entry.hasVolume else {
            return "No native volume for this contrast."
        }
        if let version = selectedVersion {
            let valid = entry.model == "temporal_gls" ? ["block", "blockVolume"] : ["surface", "smoothed"]
            if !valid.contains(version) {
                return "Switch to \(valid.map(ModelName.label).joined(separator: " or ")) to place targets."
            }
        }
        return nil
    }

    var planningKey: String? {
        planningBlocker == nil ? selectedContrastKey : nil
    }

    func selectInitialOverlay() {
        guard let catalog else { return }
        if let key = loaded?.defaultMap { selectContrast(key) }
        guard selectedContrastKey == nil else { return }
        if let task = catalog.tasks.first { selectTask(task.id) }
        else if let seed = catalog.seeds.first { selectContrast(seed.mapKey) }
        else if let key = catalog.myelinKey { selectContrast(key) }
        else { refreshSlices() }
    }

    func selectTask(_ id: String) {
        guard let catalog else { return }
        if id == "rest", let seed = catalog.seeds.first {
            selectContrast(seed.mapKey)
        } else if id == "myelin", let key = catalog.myelinKey {
            selectContrast(key)
        } else if let task = catalog.tasks.first(where: { $0.id == id }) {
            if task.first.count == 2, let pair = task.pair(task.first[0], task.first[1]) {
                choose(task: task, pair: pair, a: task.first[0], b: task.first[1])
            } else if let first = task.pairs.first {
                choose(task: task, pair: first, a: first.a, b: first.b)
            }
        }
    }

    func selectContrast(_ key: String) {
        guard let catalog else { return }
        if key == catalog.myelinKey || catalog.seeds.contains(where: { $0.mapKey == key }) {
            let previous = mode
            selectedTaskID = key == catalog.myelinKey ? "myelin" : "rest"
            conditionA = ""
            conditionB = ""
            selectedVersion = nil
            loadOverlay(key, resetScale: previous != mode || selectedContrastKey == nil)
        } else if let task = catalog.tasks.first(where: { $0.pairs.contains(where: { $0.mapKey == key }) }),
                  let pair = task.pairs.first(where: { $0.mapKey == key }) {
            choose(task: task, pair: pair, a: pair.a, b: pair.b)
        }
    }

    // Picks a valid condition pair, falling back to another partner if the current pair has no map.
    func selectCondition(_ value: String, first: Bool) {
        guard let task else { return }
        let was = first ? conditionA : conditionB
        var other = first ? conditionB : conditionA
        if task.pair(value, other) == nil {
            other = task.pair(value, was) != nil ? was :
                (task.conditions.first { task.pair(value, $0[0]) != nil }?.first ?? "")
        }
        let a = first ? value : other, b = first ? other : value
        guard let match = task.pair(a, b) else { return }
        choose(task: task, pair: match, a: a, b: b)
    }

    func swapConditions() {
        guard let task, let pair = task.pair(conditionB, conditionA), !pair.b.isEmpty else { return }
        choose(task: task, pair: pair, a: conditionB, b: conditionA)
    }

    private func choose(task: ViewerTask, pair: ViewerTask.Pair, a: String, b: String) {
        let reset = mode != .task || selectedContrastKey == nil
        let same = selectedContrastKey == pair.mapKey
        selectedTaskID = task.id
        conditionA = a
        conditionB = b
        if !pair.models.contains(selectedVersion ?? "") { selectedVersion = pair.models.first }
        if same && (overlay != nil || running.contains(.overlay)) {
            // Both orientations share one buffer and one inspection. Only the
            // sign of each statistic and the GPU uniform change.
            clearPreview()
            refreshSlices()
        } else {
            loadOverlay(pair.mapKey, resetScale: reset)
        }
    }

    func selectVersion(_ version: String) {
        guard let pair, pair.versions.contains(version), version != selectedVersion else { return }
        selectedVersion = version
        loadOverlay(pair.mapKey, resetScale: false)
    }

    func retryOverlay() {
        if let key = selectedContrastKey { loadOverlay(key, resetScale: false) }
    }

    // Fetches per-vertex overlay binaries into a temp folder and drops replies if selection changed.
    private func loadOverlay(_ key: String, resetScale: Bool) {
        guard let study, let meshes else { return }
        clearPreview()
        cancel(.slices)
        sliceFrame = nil
        requestedSlice = nil
        let mapChanged = selectedContrastKey != key
        selectedContrastKey = key
        overlay = nil
        if resetScale {
            let viewer = loaded?.viewer
            if mode == .rest {
                threshold = viewer?.rest?.threshold ?? viewer?.restThreshold ?? 0.25
                vmax = viewer?.rest?.vmax ?? viewer?.restVmax ?? 0.8
            } else {
                threshold = viewer?.threshold ?? 3.1
                vmax = viewer?.vmax ?? 10
            }
        }
        let version = selectedVersion
        request(.overlay, operation: { [bridge] in
            let dir = study.cache.appendingPathComponent("overlay-\(UUID().uuidString)", isDirectory: true)
            try Self.makePrivateDirectory(dir)
            defer { try? FileManager.default.removeItem(at: dir) }
            let info = try await bridge.overlay(study, key: key, version: version, cache: dir)
            return try await OverlayBuffers.load(info, meshes: meshes)
        }) { [self] result in
            guard selectedContrastKey == result.info.key, selectedVersion == version else { return }
            overlay = result
            if let warnings = result.info.warnings, !warnings.isEmpty {
                report(warnings.joined(separator: " · "), in: .overlay)
            }
            refreshSlices()
        }
        if mapChanged { refreshInspection() }
    }

    func setThreshold(_ value: Double) {
        guard value.isFinite else { return }
        let rounded = (value / thresholdStep).rounded() * thresholdStep
        let next = min(max(rounded, thresholdRange.lowerBound), thresholdRange.upperBound)
        guard next != threshold else { return }
        threshold = next
        if preview != nil { clearPreview() }
        if viewMode != .surface3D { refreshSlices(delay: .milliseconds(145)) }
    }

    func setVmax(_ value: Double) {
        guard value.isFinite else { return }
        let rounded = (value / scaleStep).rounded() * scaleStep
        let next = min(max(rounded, scaleRange.lowerBound), scaleRange.upperBound)
        guard next != vmax else { return }
        vmax = next
        if viewMode != .surface3D, planningKey != nil { refreshSlices(delay: .milliseconds(145)) }
    }

    func inspect(side: String, vertex: Int, point: SIMD3<Double>? = nil) {
        guard let fallback = meshes?.cortex[side]?.position(at: vertex) else { return }
        selection = SurfaceSelection(hemisphere: side, vertex: vertex, point: point ?? fallback)
        refreshInspection()
    }

    // Queries the engine for full per-model and per-run stats at the clicked vertex.
    private func refreshInspection() {
        cancel(.inspect)
        dismissIssue(.inspect)
        inspection = nil
        guard let study, let selection, loaded?.viewer != nil else { return }
        let key = selectedContrastKey, requestedSign = sign
        request(.inspect, operation: { [bridge] in
            try await bridge.inspect(study, hemisphere: selection.hemisphere, vertex: selection.vertex,
                                     key: key, sign: requestedSign)
        }) { [self] result in
            inspectionSign = requestedSign
            inspection = result
        }
    }

    // Show the vertex and available local sample immediately, including when
    // connected to an older engine without the inspection command.
    var readout: Inspection? {
        guard let selection, let mesh = meshes?.cortex[selection.hemisphere] else { return nil }
        let side = selection.hemisphere, index = selection.vertex
        if let inspection {
            // Negate cached task values when the user swapped A > B to B > A.
            guard sign != inspectionSign else { return inspection }
            let rows = inspection.values.map {
                Inspection.Value(version: $0.version, label: $0.label, value: $0.value.map { -$0 }, noData: $0.noData)
            }
            return Inspection(hemisphere: side, vertex: index, ras: inspection.ras, region: inspection.region,
                              medialWall: inspection.medialWall, weakSignal: inspection.weakSignal,
                              surfaceRuns: inspection.surfaceRuns, runs: inspection.runs, values: rows,
                              restR: inspection.restR, restNoData: inspection.restNoData, myelin: inspection.myelin,
                              inLesion: inspection.inLesion, distanceToLesionMm: inspection.distanceToLesionMm)
        }
        let value = overlay?.value(hemisphere: side, vertex: index)
        let region = mesh.label(at: index).flatMap { loaded?.parcelNames?[String($0)] }
        let flags = mesh.flags[index]
        let rows: [Inspection.Value] = mode == .task && overlay != nil ? [
            .init(version: selectedVersion ?? "", label: selectedVersion.map(ModelName.label) ?? "z",
                  value: value.map { $0 * Double(sign) }, noData: value == nil)
        ] : []
        return Inspection(hemisphere: side, vertex: index, ras: selection.point.array, region: region,
                          medialWall: mesh.isMedial(index), weakSignal: mode != .myelin && flags & (mode == .rest ? 4 : 1) != 0,
                          surfaceRuns: nil, runs: nil, values: rows, restR: mode == .rest ? value : nil,
                          restNoData: mode == .rest && overlay != nil && value == nil,
                          myelin: mode == .myelin ? value : nil)
    }
}
