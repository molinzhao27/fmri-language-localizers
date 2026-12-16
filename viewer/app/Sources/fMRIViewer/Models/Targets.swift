import AppKit

extension AppState {
    var selectedTarget: TargetPlan? { targets.first { $0.id == selectedTargetID } }

    func clearPreview() {
        cancel(.preview)
        dismissIssue(.preview)
        preview = nil
        overrideSize = nil
    }

    func pickCortex(_ hit: SurfaceHit) {
        guard tmsMode, !measuring, let study, let key = planningKey, overlay?.info.key == key,
              !isBusy, hit.ras.isPoint, placingLandmark == nil else { return }
        clearPreview()
        let threshold = threshold
        preview = PickPreview(hit: hit, key: key, threshold: threshold)
        crosshair = hit.ras
        request(.preview, operation: { [bridge] in
            try await bridge.pick(study, key: key, hit: hit, threshold: threshold)
        }, failure: { [self] error in
            preview = nil
            report(error, in: .preview)
            refreshSlices()
        }) { [self] pick in
            guard key == selectedContrastKey, threshold == self.threshold else { return }
            preview?.pick = pick
            if hit.vertex == nil { preview?.surfaceAnchor = surfaceAnchor(for: pick) }
            crosshair = pick.ras
            refreshSlices()
        }
    }

    func addPreviewTarget(size: Int, confirmedControl: Bool = false) {
        guard tmsMode, let study, let preview, let pick = preview.pick, preview.addingSize == nil,
              preview.key == selectedContrastKey, preview.key == overlay?.info.key,
              preview.threshold == threshold, [1, 3, 5].contains(size), !isBusy else { return }
        let needsControl = pick.requiresOverride(at: threshold)
        if needsControl && (!confirmedControl || overrideSize != size) {
            overrideSize = size
            return
        }
        overrideSize = nil
        let grid = GridSettings(size: size)
        if size == 1 {
            commitTarget(pick, preview: preview, grid: grid, control: needsControl)
            return
        }

        guard pick.axesMethod != "unoriented_marker" else {
            report("No reliable grid orientation here. Choose a point or pick another location.", in: .preview)
            return
        }
        let localGrid = grid.points(center: pick.ras, axes: pick.axes)
        guard space?.contains(localGrid) == true else {
            report("This \(GridSettings.label(size)) grid extends outside the T1.", in: .preview)
            return
        }
        // Show the grid immediately. The HUD remains locked until the engine
        // confirms all nodes; a second press cannot create a duplicate target.
        self.preview?.addingSize = size
        request(.preview, operation: { [bridge] in
            let result = try await bridge.pick(study, key: preview.key, hit: preview.hit,
                                               threshold: preview.threshold, grid: grid)
            guard result.ijk == pick.ijk, result.region == pick.region, result.mapHash == pick.mapHash,
                  result.requiresOverride(at: preview.threshold) == needsControl else {
                throw PlanningError("The selected location changed. Pick the target again.")
            }
            return result
        }, failure: { [self] error in
            self.preview?.addingSize = nil
            report(error, in: .preview)
        }) { [self] result in
            commitTarget(result, preview: preview, grid: grid, control: needsControl)
        }
    }

    private func commitTarget(_ pick: PickResponse, preview: PickPreview, grid: GridSettings, control: Bool) {
        guard preview.key == selectedContrastKey, preview.threshold == threshold,
              control || !pick.requiresOverride(at: threshold) else { return }
        let name = TargetPlan.uniqueName(pick.region, region: pick.region, existing: targets.map(\.name))
        let target = TargetPlan(name: name, key: preview.key, threshold: preview.threshold, pick: pick,
                                allowBelowThreshold: control, grid: grid, validatedGrid: grid,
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
        clearPreview()
        cancelLandmark()
        if tmsMode { setMeasuring(false) }
        selectedTargetID = id
        guard let target = selectedTarget else { return }
        if tmsMode && focusSurface && surface == .skin { setSurface(.cortex) }
        crosshair = target.pick.ras
        refreshSlices()
    }

    func deleteTarget(_ id: UUID) {
        guard !isBusy, let index = targets.firstIndex(where: { $0.id == id }) else { return }
        cancel(.grid(id))
        dismissIssue(.grid(id))
        if draggingGrid == id { draggingGrid = nil }
        var target = targets.remove(at: index)
        target.grid = target.validatedGrid
        let removed = target
        undoManager?.registerUndo(withTarget: self) { state in
            state.restoreTarget(removed, at: index)
        }
        undoManager?.setActionName("Delete Target")
        dirty = true
        if selectedTargetID == id { selectTarget(targets.first?.id, focusSurface: false) }
    }

    private func restoreTarget(_ target: TargetPlan, at index: Int) {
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

    func editGrid(_ id: UUID, size: Int? = nil, spacing: Double? = nil, angle: Double? = nil) {
        guard tmsMode, let index = targets.firstIndex(where: { $0.id == id }), !isBusy else { return }
        var grid = targets[index].grid
        if let size, [1, 3, 5].contains(size) { grid.size = size }
        if let spacing { grid.spacing = min(20, max(5, spacing)) }
        if let angle { grid.angle = min(360, max(0, angle)) }
        if grid.size == 1 { grid.angle = 0 }
        guard grid != targets[index].grid else { return }
        cancel(.grid(id))
        dismissIssue(.grid(id))
        targets[index].grid = grid
        dirty = true
        // A drag sends nothing until mouse-up. The debounce also covers
        // accessibility and keyboard changes that have no editing callback.
        if draggingGrid != id { syncGrid(id, snap: false, delay: size == nil ? .milliseconds(160) : .zero) }
    }

    func syncGrid(_ id: UUID, snap: Bool, delay: Duration = .zero) {
        guard let study, let target = targets.first(where: { $0.id == id }),
              snap ? target.pick.region != "custom" : target.isEditing else { return }
        request(.grid(id), delay: delay, operation: { [bridge] in
            let hit = SurfaceHit(ras: target.pick.ras, hemisphere: target.pick.hemisphere, vertex: target.pick.vertex)
            let result = try await bridge.pick(study, key: target.key, hit: snap ? nil : hit,
                                               peakInRegion: snap ? target.pick.region : nil,
                                               threshold: target.threshold, grid: target.grid)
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
            targets[i].validatedGrid = target.grid
            targets[i].pick = result
            if snap {
                targets[i].surfaceAnchor = surfaceAnchor(for: result)
                targets[i].clickedValue = nil
                targets[i].allowBelowThreshold = false
                if selectedTargetID == id && preview == nil && placingLandmark == nil {
                    crosshair = result.ras
                    refreshSlices()
                }
            }
            dirty = true
        }
    }
}
