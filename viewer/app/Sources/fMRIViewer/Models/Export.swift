// Pre-export validation, export options and the Brainsight project export flow on AppState.

import AppKit

extension AppState {
    // Blocks export until all pending target edits, grid checks, and landmark checks settle.
    var canExport: Bool {
        tmsMode && !targets.isEmpty && !isBusy && landmarkIssue == nil && landmarkCursor == nil &&
        !running.contains(.landmarks) && !running.contains(.check) && preview?.addingSize == nil &&
        !targets.contains { $0.isEditing || running.contains(.grid($0.id)) }
    }

    var exportMode: String {
        guard let loaded, loaded.hasV21Template else { return "Images only · No Brainsight 2.6b template" }
        if loaded.nativeExport { return "Brainsight 2.6b draft and images" }
        return loaded.canBuildNative == false ? "Images only · Swift unavailable" : "Images only · Native export unavailable"
    }

    var exportPlanLine: String {
        Self.plural(targets.count, "target") + " · " + (verifiedCount == 4 ? "4 verified landmarks" : "No landmarks")
    }

    var exportControlTargets: [String] { targets.filter(\.allowBelowThreshold).map(\.name) }
    var exportLesionTargets: [TargetPlan] { targets.filter(\.hasLesionProximity) }
    var canConfirmExportOptions: Bool { exportLesionTargets.isEmpty || exportLesionAcknowledged }

    var exportDetails: String {
        var lines = [exportPlanLine]
        let controls = exportControlTargets
        if !controls.isEmpty {
            lines.append("Control targets · " + controls.joined(separator: ", "))
        }
        let lesions = exportLesionTargets
        if !lesions.isEmpty {
            lines.append("Lesion proximity · " + lesions.map(\.name).joined(separator: ", "))
        }
        return lines.joined(separator: "\n")
    }

    var exportSummary: String { "\(exportMode)\n\(exportDetails)" }

    // MARK: Functional overlays

    // Functional maps the loaded study can export, in the order the load response lists them.
    var exportableOverlays: [ContrastItem] {
        loaded?.tasks.flatMap(\.contrasts).filter(\.exportsVolume) ?? []
    }

    // Maps the placed targets use. The engine always exports these.
    var targetOverlayKeys: Set<String> { Set(targets.map(\.key)) }

    // The extra keys a request may carry: selected, available for this study and unused by any target.
    var extraOverlayKeys: [String] {
        Self.extraOverlayKeys(selectedExtraOverlays, available: exportableOverlays.map(\.key), targets: targetOverlayKeys)
    }

    // Keeps load order and drops unknown, duplicate and target keys, so a stale
    // selection from another study can never reach the engine.
    nonisolated static func extraOverlayKeys(_ selected: Set<String>, available: [String], targets: Set<String>) -> [String] {
        var seen = Set<String>()
        return available.filter { selected.contains($0) && !targets.contains($0) && seen.insert($0).inserted }
    }

    // Maps the export adds beyond the target maps under the current choice.
    var exportExtraMapCount: Int {
        exportAllOverlays ? exportableOverlays.filter { !targetOverlayKeys.contains($0.key) }.count : extraOverlayKeys.count
    }

    var exportOverlayCountText: String {
        Self.overlayCountText(all: exportAllOverlays, available: exportableOverlays.count,
                              targets: targetOverlayKeys.count, extra: extraOverlayKeys.count)
    }

    // For example "4 functional maps selected (1 target + 3 extra)" or "All 34 functional maps will be exported".
    nonisolated static func overlayCountText(all: Bool, available: Int, targets: Int, extra: Int) -> String {
        if all { return "All \(plural(available, "functional map")) will be exported" }
        return "\(plural(targets + extra, "functional map")) selected (\(targets) target + \(extra) extra)"
    }

    var exportFootprintText: String? {
        guard exportExtraMapCount > 0, let bytes = Self.mapBytes(shape: loaded?.t1Shape ?? []) else { return nil }
        return Self.footprintText(mapBytes: bytes, extra: exportExtraMapCount)
    }

    // One exported map is an uncompressed float32 NIfTI on the 1 mm working grid, after a 352-byte header.
    nonisolated static func mapBytes(shape: [Int]) -> Int64? {
        guard shape.count == 3, shape.allSatisfy({ $0 > 0 }) else { return nil }
        return 352 + 4 * shape.reduce(Int64(1)) { $0 * Int64($1) }
    }

    nonisolated static func footprintText(mapBytes: Int64, extra: Int) -> String {
        let each = ByteCountFormatter.string(fromByteCount: mapBytes, countStyle: .file)
        let total = ByteCountFormatter.string(fromByteCount: mapBytes * Int64(extra), countStyle: .file)
        let verb = extra == 1 ? "adds" : "add"
        return "About \(each) of uncompressed NIfTI per map. \(plural(extra, "extra map")) \(verb) about \(total) to the export folder."
    }

    // Two lines for the export result, for example
    // "3 targets · 2 grids · 4 landmarks" and "5 functional maps · 9 overlays in total with the atlas and ROI masks".
    nonisolated static func resultSummaryText(_ summary: ExportResponse.Summary) -> String {
        let plan = "\(plural(summary.targets, "target")) · \(plural(summary.grids, "grid")) · \(plural(summary.landmarks, "landmark"))"
        guard let functional = summary.functionalOverlays else {
            return "\(plan) · \(plural(summary.overlays ?? 0, "overlay"))"
        }
        let maps = plural(functional, "functional map")
        guard let total = summary.overlays else { return "\(plan)\n\(maps)" }
        return "\(plan)\n\(maps) · \(total) \(total == 1 ? "overlay" : "overlays") in total with the atlas and ROI masks"
    }

    private nonisolated static func plural(_ value: Int, _ noun: String) -> String {
        "\(value) \(noun)\(value == 1 ? "" : "s")"
    }

    func setExtraOverlay(_ key: String, selected: Bool) {
        if selected { selectedExtraOverlays.insert(key) } else { selectedExtraOverlays.remove(key) }
    }

    // Quick choice that adds every exportable map of one kind ("task" or "rest") as an extra.
    func selectAllOverlays(kind: String) {
        let keys = exportableOverlays.filter { $0.kind == kind && !targetOverlayKeys.contains($0.key) }.map(\.key)
        selectedExtraOverlays.formUnion(keys)
    }

    // Map keys belong to one study, so a newly loaded study starts with the target maps alone.
    func resetExportOptions() {
        selectedExtraOverlays = []
        pendingExportImagesOnly = false
        exportLesionAcknowledged = false
        exportOptionsConfirmed = false
        showExportOptionsSheet = false
    }

    // MARK: Export

    // Re-validates every target, grid bound, and landmark set before handing off to the engine.
    func makePayload(requireLesionConfirmation: Bool = true) throws -> ExportRequestPayload {
        guard let loaded, let space, !targets.isEmpty else { throw PlanningError("Choose a target before exporting.") }
        let marks = landmarks.compactMap(\.payload)
        guard marks.isEmpty || (marks.count == 4 && marks.allSatisfy({ $0.verified == true }) && landmarksChecked && checkError == nil)
        else { throw PlanningError(landmarkIssue ?? "Verify all four landmarks or clear them before export.") }
        guard canExport else { throw PlanningError("Finish the pending edit before exporting.") }
        var names = Set<String>()
        for (index, target) in targets.enumerated() {
            let prefix = "Target \(index + 1) (\(target.name))"
            guard !target.name.isEmpty, names.insert(target.name.lowercased()).inserted else {
                throw PlanningError("\(prefix) needs a unique name.")
            }
            do {
                try target.pick.validate(key: target.key, size: target.grid.size, threshold: target.threshold)
                guard target.grid.usesCurvature == (target.pick.curved == true),
                      target.pick.isOriented || (target.grid.size == 1 && target.grid.angle == 0) else {
                    throw PlanningError("Target geometry changed. Revalidate the target before exporting.")
                }
                // The engine compares a gyrus-aligned angle with its own fresh fit, so the target
                // must still carry the exact angle that the engine resolved for the reviewed pick.
                guard target.grid.angleMode == .manual ||
                        (target.pick.isGyrusMode && target.pick.resolvedCoilAngle == target.grid.angle) else {
                    throw PlanningError("Coil angle changed. Revalidate the target before exporting.")
                }
                guard space.contains(target.pick.gridPoints) else { throw PlanningError("Grid extends outside the T1.") }
                guard !target.pick.requiresOverride(at: target.threshold) || target.allowBelowThreshold else {
                    throw PlanningError("Outside the thresholded ROI. Add explicitly as a control.")
                }
                if requireLesionConfirmation && target.hasLesionProximity && !target.confirmedLesion {
                    throw PlanningError("Inside or within 5 mm of lesion. Confirm lesion proximity before exporting.")
                }
            } catch {
                throw PlanningError("\(prefix) · \(error.localizedDescription)")
            }
        }
        // With every map requested the engine decides the list, so no extra keys are sent.
        return ExportRequestPayload(t1_sha256: loaded.t1Sha256, targets: targets.map(\.payload), landmarks: marks,
                                    extra_overlays: exportAllOverlays ? [] : extraOverlayKeys,
                                    include_all_overlays: exportAllOverlays)
    }

    // Finds a free output folder name that avoids clobbering an existing folder or .zip.
    nonisolated static func availableDirectory(parent: URL, base: String) -> URL {
        var number = 1
        while true {
            let name = number == 1 ? base : "\(base)_\(number)"
            let candidate = parent.appendingPathComponent(name, isDirectory: true)
            if !FileManager.default.fileExists(atPath: candidate.path),
               !FileManager.default.fileExists(atPath: candidate.path + ".zip") { return candidate }
            number += 1
        }
    }

    // Returns an error message when the engine's has_bsproj flag disagrees with the requested export format.
    nonisolated static func exportModeIssue(_ result: ExportResponse, imagesOnly: Bool) -> String? {
        let expectsDraft = !imagesOnly
        if result.hasBsproj == expectsDraft { return nil }
        let mismatch = imagesOnly
            ? "Images only was requested, but the engine also reported a Brainsight draft (DRAFT.bsproj)."
            : "A Brainsight 2.6b draft was requested, but the engine reported no DRAFT.bsproj."
        return mismatch + " The targets still count as unexported. Check or delete the folder before using it: \(result.folder)"
    }

    // Validates the plan first, so a plan that cannot export fails before the options sheet opens.
    // Unconfirmed lesion-proximate targets (e.g. a grid node that entered a lesion after editing)
    // are allowed to open the sheet so the user can review and acknowledge them there.
    func exportProject() {
        guard tmsMode, let loaded, !isBusy, !showExportOptionsSheet else { return }
        do {
            _ = try makePayload(requireLesionConfirmation: false)
            pendingExportImagesOnly = !loaded.nativeExport
            exportLesionAcknowledged = false
            exportOptionsConfirmed = false
            showExportOptionsSheet = true
        } catch {
            panelError = PanelError(title: "Export failed", message: error.localizedDescription)
        }
    }

    // "Choose Folder & Export…" closes the options sheet. The folder prompt follows once it is gone.
    func confirmExportOptions() {
        guard canConfirmExportOptions else { return }
        for i in targets.indices where targets[i].hasLesionProximity {
            targets[i].confirmedLesion = true
        }
        exportOptionsConfirmed = true
        showExportOptionsSheet = false
    }

    // The sheet's onDismiss runs after both Cancel and confirmation.
    func exportOptionsDismissed() {
        exportLesionAcknowledged = false
        guard exportOptionsConfirmed else { return }
        exportOptionsConfirmed = false
        // Open the folder prompt from the main run loop after the sheet has closed. A modal panel started
        // inside a main-actor task holds the main dispatch queue, so main-actor work and the blocks AppKit
        // queues there would wait until the panel closed.
        RunLoop.main.perform(inModes: [.default]) { [weak self] in
            MainActor.assumeIsolated { self?.chooseFolderAndExport() }
        }
    }

    // Applies an export result, clearing `dirty` only if no target/landmark edits occurred mid-export.
    func applyExportResult(_ result: ExportResponse, imagesOnly: Bool, startGeneration: Int) {
        // Only a result in the requested format counts as exported.
        if let issue = Self.exportModeIssue(result, imagesOnly: imagesOnly) {
            panelError = PanelError(title: "Export failed", message: issue)
            return
        }
        if dirtyGeneration == startGeneration { dirty = false }
        exportResult = result
        showExportSheet = true
    }

    // Prompts for a destination folder and runs the export in a one-shot engine process.
    func chooseFolderAndExport() {
        guard tmsMode, let study, let loaded, !isBusy else { return }
        do {
            // Rebuild the request from the current plan and overlay choice.
            let payload = try makePayload()
            let imagesOnly = !loaded.nativeExport || pendingExportImagesOnly
            let panel = NSOpenPanel()
            panel.canChooseFiles = false
            panel.canChooseDirectories = true
            panel.canCreateDirectories = true
            panel.allowsMultipleSelection = false
            let format = imagesOnly && loaded.nativeExport ? "Images only" : exportMode
            panel.message = [format, exportDetails, exportOverlayCountText].joined(separator: "\n")
            panel.prompt = imagesOnly ? "Export Images Only" : "Export"
            guard panel.runModal() == .OK, let parent = panel.url else { return }
            let formatter = DateFormatter()
            formatter.locale = Locale(identifier: "en_US_POSIX")
            formatter.dateFormat = "yyyyMMdd_HHmmss"
            let base = "Brainsight_sub-\(study.id.subject)_\(formatter.string(from: Date()))"
            let startGen = dirtyGeneration
            request(.export, operation: { [bridge] in
                let out = Self.availableDirectory(parent: parent, base: base)
                return try await bridge.exportProject(study, payload: payload, out: out, imagesOnly: imagesOnly)
            }, failure: { [self] message in
                panelError = PanelError(title: "Export failed", message: message)
            }) { [self] result in
                applyExportResult(result, imagesOnly: imagesOnly, startGeneration: startGen)
            }
        } catch {
            panelError = PanelError(title: "Export failed", message: error.localizedDescription)
        }
    }
}
