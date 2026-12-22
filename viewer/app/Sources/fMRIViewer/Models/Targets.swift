// Target picking, control confirmation, undoable deletion, coil alignment, and curved grid syncing.

import AppKit

extension AppState {
    var selectedTarget: TargetPlan? { targets.first { $0.id == selectedTargetID } }

    func clearPreview() {
        cancel(.preview)
        dismissIssue(.preview)
        preview = nil
        overrideSize = nil
    }

    // Previews a clicked cortical point by asking the engine for region, value, and orientation.
    // With auto-alignment on, the same pick also turns the coil handle across the local gyrus.
    func pickCortex(_ hit: SurfaceHit) {
        guard tmsMode, !measuring, study != nil, let key = planningKey, overlay?.info.key == key,
              !isBusy, hit.ras.isPoint, placingLandmark == nil else { return }
        clearPreview()
        preview = PickPreview(hit: hit, key: key, threshold: threshold)
        crosshair = hit.ras
        requestPreview(GridSettings(size: 1, angleMode: autoAlignsNewTargets ? .gyrus : .manual))
    }

    // One engine pick for the open preview. `grid` carries the coil angle and how it is chosen.
    // In gyrus mode the engine resolves the angle itself and reports it in the same reply.
    private func requestPreview(_ grid: GridSettings) {
        guard let study, let preview else { return }
        let hit = preview.hit, key = preview.key, threshold = preview.threshold
        request(.preview, operation: { [bridge] in
            try await bridge.pick(study, key: key, hit: hit, threshold: threshold, grid: grid,
                                  angleMode: grid.angleMode.rawValue)
        }, failure: { [self] error in
            // A first pick that fails leaves nothing to show. A failed re-pick keeps the reviewed pose.
            if self.preview?.pick == nil { self.preview = nil }
            report(error, in: .preview)
            refreshSlices()
        }) { [self] pick in
            guard key == selectedContrastKey, threshold == self.threshold else { return }
            // Keep the angle and mode that the engine applied to these axes, never the requested ones.
            let applied = grid.confirmed(by: pick)
            self.preview?.pick = pick
            self.preview?.coilAngle = applied.angle
            self.preview?.angleMode = applied.angleMode
            if hit.vertex == nil { self.preview?.surfaceAnchor = surfaceAnchor(for: pick) }
            crosshair = pick.ras
            refreshSlices()
        }
    }

    // Commits a previewed point or validates a 3x3/5x5 curved grid before adding it.
    func addPreviewTarget(size: Int, confirmedControl: Bool = false, confirmedLesion: Bool = false) {
        guard tmsMode, let study, let preview, let pick = preview.pick, preview.addingSize == nil,
              preview.key == selectedContrastKey, preview.key == overlay?.info.key,
              preview.threshold == threshold, [1, 3, 5].contains(size), !isBusy else { return }
        let needsControl = pick.requiresOverride(at: threshold)
        let needsLesion = pick.needsLesionConfirmation
        if (needsControl || needsLesion) &&
            ((needsControl && !confirmedControl) || (needsLesion && !confirmedLesion) || overrideSize != size) {
            overrideSize = size
            return
        }
        overrideSize = nil
        // Start from the coil angle and mode of the previewed pose, so the target keeps what was reviewed.
        let grid = GridSettings(size: size, spacing: 10, angle: preview.coilAngle, curved: size > 1,
                                angleMode: preview.angleMode)
        if size == 1 {
            commitTarget(pick, preview: preview, grid: grid, control: needsControl, lesionConfirmed: needsLesion)
            return
        }

        guard pick.isOriented else {
            report("No reliable grid orientation here. Choose a point or pick another location.", in: .preview)
            return
        }
        // Check the actual cortical nodes, since a flat approximation can leave
        // the T1 even when the curved grid fits. Lock the HUD until confirmation.
        self.preview?.addingSize = size
        request(.preview, operation: { [bridge, space] in
            let result = try await bridge.pick(study, key: preview.key, hit: preview.hit,
                                               threshold: preview.threshold, grid: grid,
                                               angleMode: grid.angleMode.rawValue)
            guard space?.contains(result.gridPoints) == true else {
                throw PlanningError("This \(GridSettings.label(size)) grid extends outside the T1.")
            }
            guard result.ijk == pick.ijk, result.region == pick.region, result.mapHash == pick.mapHash,
                  result.requiresOverride(at: preview.threshold) == needsControl else {
                throw PlanningError("The selected location changed. Pick the target again.")
            }
            // The grid must keep the automatic angle that the preview showed.
            guard !result.isGyrusMode || CoilAngle.isSame(result.resolvedCoilAngle ?? .nan, preview.coilAngle) else {
                throw PlanningError("The automatic coil angle changed. Pick the target again.")
            }
            return result
        }, failure: { [self] error in
            self.preview?.addingSize = nil
            report(error, in: .preview)
        }) { [self] result in
            // If off-center grid nodes newly enter/approach a lesion (or escalate from perilesional
            // to intralesional), keep confirmedLesion false so ExportOptionsSheet enforces review.
            let lesionConfirmed = needsLesion && !(result.gridIntersectsLesion && !pick.isCenterInsideLesion)
            commitTarget(result, preview: preview, grid: grid, control: needsControl, lesionConfirmed: lesionConfirmed)
        }
    }

    private func commitTarget(_ pick: PickResponse, preview: PickPreview, grid: GridSettings,
                              control: Bool, lesionConfirmed: Bool = false) {
        guard preview.key == selectedContrastKey, preview.threshold == threshold,
              control || !pick.requiresOverride(at: threshold) else { return }
        let grid = grid.confirmed(by: pick)
        let name = TargetPlan.uniqueName(pick.region, region: pick.region, existing: targets.map(\.name))
        let target = TargetPlan(name: name, key: preview.key, threshold: preview.threshold, pick: pick,
                                allowBelowThreshold: control, confirmedLesion: lesionConfirmed,
                                grid: grid, validatedGrid: grid,
                                clickedValue: preview.hit.value, surfaceAnchor: preview.markerRAS)
        targets.append(target)
        dirty = true
        selectTarget(target.id)
    }

    private func surfaceAnchor(for pick: PickResponse) -> [Double]? {
        guard let side = pick.hemisphere, let index = pick.surfaceVertex ?? pick.vertex else { return nil }
        return meshes?.cortex[side]?.position(at: index)?.array
    }

    func selectTarget(_ id: UUID?, focusSurface: Bool = true) {
        if let dragging = draggingGrid { setGridEditing(false, id: dragging) }
        clearPreview()
        cancelLandmark()
        if tmsMode { setMeasuring(false) }
        selectedTargetID = id
        guard let target = selectedTarget else { return }
        if tmsMode && focusSurface && surface == .skin { setSurface(.cortex) }
        crosshair = target.pick.ras
        refreshSlices()
    }

    // Removes a target and registers an undo action to restore its last validated state.
    func deleteTarget(_ id: UUID) {
        guard !isBusy, !showExportOptionsSheet, let index = targets.firstIndex(where: { $0.id == id }) else { return }
        cancel(.grid(id))
        dismissIssue(.grid(id))
        if draggingGrid == id { draggingGrid = nil }
        var target = targets.remove(at: index)
        target.grid = target.validatedGrid
        registerRestore(target, at: index)
        dirty = true
        if selectedTargetID == id { selectTarget(targets.first?.id, focusSurface: false) }
    }

    private func registerRestore(_ target: TargetPlan, at index: Int) {
        undoManager?.registerUndo(withTarget: self) { state in state.restoreTarget(target, at: index) }
        undoManager?.setActionName("Delete Target")
    }

    private func restoreTarget(_ target: TargetPlan, at index: Int) {
        guard tmsMode, !isBusy, !showExportOptionsSheet else {
            let reason = !tmsMode ? "Turn on TMS" : isBusy ? "Wait until the current task ends" : "Close the export options"
            report("Cannot restore \(target.name) now. \(reason), then undo again.", in: .preview)
            // Registering inside an undo would file this under Redo, so put it back once the undo has ended.
            let folder = study?.cache
            Task { [self] in
                guard study?.cache == folder, let undoManager else { return }
                undoManager.beginUndoGrouping()
                registerRestore(target, at: index)
                undoManager.endUndoGrouping()
            }
            return
        }
        var restored = target
        restored.name = TargetPlan.uniqueName(target.name, region: target.pick.region, existing: targets.map(\.name))
        targets.insert(restored, at: min(index, targets.count))
        undoManager?.registerUndo(withTarget: self) { state in state.deleteTarget(target.id) }
        dirty = true
        selectTarget(target.id)
    }

    func renameTarget(_ id: UUID, name: String) {
        guard let i = targets.firstIndex(where: { $0.id == id }) else { return }
        let unique = TargetPlan.uniqueName(name, region: targets[i].pick.region, existing: targets.filter { $0.id != id }.map(\.name))
        if unique != targets[i].name {
            targets[i].name = unique
            dirty = true
        }
    }

    // Pauses grid engine requests while dragging a slider and syncs once on release.
    func setGridEditing(_ editing: Bool, id: UUID) {
        if editing {
            draggingGrid = id
            cancel(.grid(id))
        } else {
            guard draggingGrid == id else { return }
            draggingGrid = nil
            syncGrid(id, snap: false)
        }
    }

    // An angle set here is a manual angle. Size, spacing and curvature keep the target's angle mode,
    // so a gyrus-aligned target stays aligned when its grid changes.
    func editGrid(_ id: UUID, size: Int? = nil, spacing: Double? = nil, angle: Double? = nil, curved: Bool? = nil) {
        guard tmsMode, let index = targets.firstIndex(where: { $0.id == id }),
              targets[index].pick.isOriented, !isBusy else { return }
        var grid = targets[index].grid
        if let size, [1, 3, 5].contains(size) {
            if grid.size == 1 && size > 1 { grid.curved = true }
            grid.size = size
        }
        if let spacing { grid.spacing = min(20, max(5, spacing)) }
        if let angle {
            grid.angle = min(360, max(0, angle))
            grid.angleMode = .manual
        }
        if let curved, grid.size > 1 { grid.curved = curved }
        applyGrid(grid, to: index, syncNow: size != nil || curved != nil)
    }

    // Stores an edited grid and starts its validation by the engine.
    private func applyGrid(_ grid: GridSettings, to index: Int, syncNow: Bool) {
        let id = targets[index].id
        guard grid != targets[index].grid else { return }
        cancel(.grid(id))
        dismissIssue(.grid(id))
        targets[index].grid = grid
        dirty = true
        // A drag sends nothing until mouse-up. The debounce also covers
        // accessibility and keyboard changes that have no editing callback.
        if syncNow { syncGrid(id, snap: false) }
        else if draggingGrid != id { syncGrid(id, snap: false, delay: .milliseconds(160)) }
    }

    // The setter of the coil angle slider. The knob rests on the 5° step nearest the true angle, so
    // only a move to a different step is an edit. Layout and redraws therefore never replace an
    // angle that the engine resolved, which is rarely a multiple of 5°.
    func setCoilAngle(_ id: UUID, fromSlider value: Double) {
        guard let target = targets.first(where: { $0.id == id }) else { return }
        let tick = CoilAngle.tick(value)
        guard tick != CoilAngle.tick(target.grid.angle) else { return }
        editGrid(id, angle: tick)
    }

    // Turns the coil handle across the local gyrus and lets the engine confirm the angle.
    // Without an id it acts on the open preview, or else on the selected target.
    // It does nothing where the engine found no clear gyrus direction.
    func alignCoilToGyrus(_ id: UUID? = nil) {
        guard tmsMode, supportsGyrusAlignment, !isBusy else { return }
        if id == nil, let preview {
            guard preview.addingSize == nil, preview.angleMode != .gyrus,
                  preview.pick?.validGyrusAngle != nil else { return }
            requestPreview(GridSettings(size: 1, angleMode: .gyrus))
            return
        }
        guard let index = targets.firstIndex(where: { $0.id == id ?? selectedTargetID }),
              let angle = targets[index].pick.validGyrusAngle else { return }
        var grid = targets[index].grid
        // Show the engine's last reported gyrus angle at once. Its reply then fixes the exact angle.
        grid.angle = angle
        grid.angleMode = .gyrus
        applyGrid(grid, to: index, syncNow: true)
    }

    // Turns the coil by half a turn, so the handle points the opposite way along the same line.
    // The result is a manual angle. Without an id it acts on the open preview, or else on the
    // selected target.
    func flipCoil(_ id: UUID? = nil) {
        guard tmsMode, !isBusy else { return }
        if id == nil, let preview {
            guard preview.addingSize == nil, preview.pick?.isOriented == true else { return }
            requestPreview(GridSettings(size: 1, angle: CoilAngle.flipped(preview.coilAngle), angleMode: .manual))
            return
        }
        guard let index = targets.firstIndex(where: { $0.id == id ?? selectedTargetID }),
              targets[index].pick.isOriented else { return }
        var grid = targets[index].grid
        grid.angle = CoilAngle.flipped(grid.angle)
        grid.angleMode = .manual
        applyGrid(grid, to: index, syncNow: true)
    }

    // Sets the session preference for new targets. An open preview is picked again in the new mode,
    // so the HUD shows the pose that Point, 3×3 and 5×5 will add. Existing targets keep their mode.
    func setAutoAlignToGyrus(_ enabled: Bool) {
        guard autoAlignToGyrus != enabled else { return }
        autoAlignToGyrus = enabled
        guard tmsMode, supportsGyrusAlignment, !isBusy, let preview, preview.addingSize == nil else { return }
        if let pick = preview.pick {
            guard pick.isOriented, (preview.angleMode == .gyrus) != enabled else { return }
        }
        requestPreview(GridSettings(size: 1, angleMode: enabled ? .gyrus : .manual))
    }

    // Re-evaluates a modified grid (or snaps to the ROI peak) and reverts to the last valid grid on failure.
    // The pick is made in the target's own angle mode. A gyrus-aligned target is therefore aligned
    // again in the same call, also at the new centre after Snap to Peak.
    func syncGrid(_ id: UUID, snap: Bool, delay: Duration = .zero) {
        guard let study, let target = targets.first(where: { $0.id == id }),
              snap ? target.pick.region != "custom" : target.isEditing else { return }
        request(.grid(id), delay: delay, operation: { [bridge, space] in
            let hit = SurfaceHit(ras: target.pick.ras, hemisphere: target.pick.hemisphere, vertex: target.pick.vertex)
            let result = try await bridge.pick(study, key: target.key, hit: snap ? nil : hit,
                                               peakInRegion: snap ? target.pick.region : nil,
                                               threshold: target.threshold, grid: target.grid,
                                               angleMode: target.grid.angleMode.rawValue)
            guard space?.contains(result.gridPoints) == true else { throw PlanningError("Grid extends outside the T1.") }
            guard result.mapHash == target.pick.mapHash else { throw PlanningError("Source files changed. Reload the subject.") }
            guard result.region == target.pick.region, snap || result.ijk == target.pick.ijk else {
                throw PlanningError("The engine returned a different location. Pick the target again.")
            }
            guard !result.requiresOverride(at: target.threshold) || (target.allowBelowThreshold && !snap) else {
                throw PlanningError("The result is outside the thresholded ROI. Select it explicitly as a control.")
            }
            return result
        }, failure: { [self] error in
            guard let i = targets.firstIndex(where: { $0.id == id }) else { return }
            targets[i].grid = targets[i].validatedGrid
            report("\(targets[i].name) · \(error)", in: .grid(id))
        }) { [self] result in
            guard let i = targets.firstIndex(where: { $0.id == id }),
                  targets[i].grid == target.grid, targets[i].pick.ijk == target.pick.ijk else { return }
            let previousPick = targets[i].pick
            let grid = target.grid.confirmed(by: result)
            targets[i].grid = grid
            targets[i].validatedGrid = grid
            targets[i].pick = result
            if snap {
                targets[i].surfaceAnchor = surfaceAnchor(for: result)
                targets[i].clickedValue = nil
                targets[i].allowBelowThreshold = false
                targets[i].confirmedLesion = false
                if selectedTargetID == id && preview == nil && placingLandmark == nil {
                    crosshair = result.ras
                    refreshSlices()
                }
            } else if !result.hasLesionProximity {
                targets[i].confirmedLesion = false
            } else if !previousPick.hasLesionProximity ||
                        (result.intersectsLesion && !previousPick.intersectsLesion) ||
                        (result.gridPoints.count > 1 && result.lesionProximityNodes != previousPick.lesionProximityNodes) {
                targets[i].confirmedLesion = false
            }
            dirty = true
        }
    }
}
