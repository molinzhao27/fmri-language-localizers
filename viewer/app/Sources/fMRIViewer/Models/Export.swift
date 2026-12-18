// Pre-export validation and Brainsight project export flow on AppState.

import AppKit

extension AppState {
    // Blocks export until all pending target edits, grid checks, and landmark checks settle.
    var canExport: Bool {
        tmsMode && !targets.isEmpty && !isBusy && landmarkIssue == nil && landmarkCursor == nil &&
        !running.contains(.landmarks) && !running.contains(.check) && preview?.addingSize == nil &&
        !targets.contains { $0.isEditing || running.contains(.grid($0.id)) }
    }

    private var exportMode: String {
        guard let loaded, loaded.hasV21Template else { return "Images only · No Brainsight 2.6b template" }
        if loaded.nativeExport { return "Brainsight 2.6b draft and images" }
        return loaded.canBuildNative == false ? "Images only · Swift unavailable" : "Images only · Native export unavailable"
    }

    private var exportDetails: String {
        let controls = targets.filter(\.allowBelowThreshold).map(\.name)
        let status = verifiedCount == 4 ? "4 verified landmarks" : "No landmarks"
        let overridden = controls.isEmpty ? "" : "\nControl targets · " + controls.joined(separator: ", ")
        return "\(targets.count) targets · \(status)\(overridden)"
    }

    var exportSummary: String { "\(exportMode)\n\(exportDetails)" }

    // Re-validates every target, grid bound, and landmark set before handing off to the engine.
    func makePayload() throws -> ExportRequestPayload {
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
                guard space.contains(target.pick.gridPoints) else { throw PlanningError("Grid extends outside the T1.") }
                guard !target.pick.requiresOverride(at: target.threshold) || target.allowBelowThreshold else {
                    throw PlanningError("Outside the thresholded ROI. Add explicitly as a control.")
                }
            } catch {
                throw PlanningError("\(prefix) · \(error.localizedDescription)")
            }
        }
        return ExportRequestPayload(t1_sha256: loaded.t1Sha256, targets: targets.map(\.payload), landmarks: marks)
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

    // Prompts for a destination folder and runs the export in a one-shot engine process.
    func exportProject() {
        guard tmsMode, let study, let loaded, !isBusy else { return }
        do {
            let payload = try makePayload()
            let panel = NSOpenPanel()
            panel.canChooseFiles = false
            panel.canChooseDirectories = true
            panel.canCreateDirectories = true
            panel.allowsMultipleSelection = false
            let format = NSPopUpButton(frame: .zero, pullsDown: false)
            if loaded.nativeExport {
                format.addItems(withTitles: [exportMode, "Images only"])
                format.setAccessibilityLabel("Export format")
                format.sizeToFit()
                panel.accessoryView = format
                panel.isAccessoryViewDisclosed = true
                panel.message = exportDetails
                panel.prompt = "Export"
            } else {
                panel.message = exportSummary
                panel.prompt = "Export Images Only"
            }
            guard panel.runModal() == .OK, let parent = panel.url else { return }
            let imagesOnly = !loaded.nativeExport || format.indexOfSelectedItem == 1
            let formatter = DateFormatter()
            formatter.locale = Locale(identifier: "en_US_POSIX")
            formatter.dateFormat = "yyyyMMdd_HHmmss"
            let base = "Brainsight_sub-\(study.id.subject)_\(formatter.string(from: Date()))"
            request(.export, operation: { [bridge] in
                let out = Self.availableDirectory(parent: parent, base: base)
                return try await bridge.exportProject(study, payload: payload, out: out, imagesOnly: imagesOnly)
            }, failure: { [self] message in
                panelError = PanelError(title: "Export failed", message: message)
            }) { [self] result in
                // Only a result in the requested format counts as exported.
                if let issue = Self.exportModeIssue(result, imagesOnly: imagesOnly) {
                    panelError = PanelError(title: "Export failed", message: issue)
                    return
                }
                dirty = false
                exportResult = result
                showExportSheet = true
            }
        } catch {
            panelError = PanelError(title: "Export failed", message: error.localizedDescription)
        }
    }
}
