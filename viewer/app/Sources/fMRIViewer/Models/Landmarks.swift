// Landmark auto-detection, manual placement, verification, and orthogonal slice syncing.

import Foundation

extension AppState {
    var placedCount: Int { landmarks.filter { $0.ras != nil }.count }
    var verifiedCount: Int { landmarks.filter { $0.verified && $0.ras != nil }.count }
    var landmarkIssue: String? {
        if placedCount == 0 { return nil }
        if placedCount < 4 { return "Place all four landmarks or clear them for export." }
        if let checkError { return checkError }
        if verifiedCount < 4 { return "Verify all four landmarks or clear them for export." }
        if !landmarksChecked { return "Checking landmark positions…" }
        return nil
    }

    // Asks the engine to propose the four fiducials without overwriting manual placements.
    func autoDetectLandmarks() {
        guard tmsMode, let study else { return }
        landmarkNote = nil
        request(.landmarks, operation: { [bridge] in
            try await bridge.landmarks(study)
        }, failure: { [self] message in
            landmarkNote = message
        }) { [self] response in
            if let hash = response.t1_sha256, hash != loaded?.t1Sha256 {
                landmarkNote = "The source T1 changed. Reload the subject."
                return
            }
            for i in landmarks.indices {
                landmarks[i].propose(from: response.landmarks)
            }
            let notices = (response.warnings?.isEmpty == false ? (response.warnings ?? []) : [response.note].compactMap { $0 })
                .map(LandmarkEntry.humanize)
            landmarkNote = notices.isEmpty ? nil : notices.joined(separator: " · ")
            if placedCount == 0 && landmarkNote == nil { landmarkNote = "No landmarks could be proposed." }
            checkLandmarks()
        }
    }

    func clearLandmarks() {
        let hadPlaced = placedCount > 0
        cancel(.landmarks)
        cancel(.check)
        cancelLandmark()
        landmarks = LandmarkEntry.rows(names: loaded?.landmarkNames)
        landmarksChecked = false
        checkNote = nil
        landmarkNote = nil
        checkError = nil
        if hadPlaced { dirty = true }
    }

    // Enters placement mode for a landmark and swings the camera to the skin or slices.
    func armLandmark(_ name: String) {
        guard tmsMode else { return }
        setMeasuring(false)
        if placingLandmark == name { cancelLandmark(); return }
        guard let row = landmarks.first(where: { $0.name == name }) else { return }
        clearPreview()
        placingLandmark = name
        landmarkCursor = nil
        if let ras = row.ras { crosshair = ras }
        if meshes?.skin != nil {
            if surface == .cortex { surface = .skin }
            triggerCamera(row.camera, focus: row.ras)
        } else if viewMode == .surface3D {
            setViewMode(.slices)
        }
        refreshSlices()
    }

    func cancelLandmark() {
        placingLandmark = nil
        landmarkCursor = nil
    }

    // Requires the displayed slices to match the current cursor voxel before committing from slices.
    var canCommitSliceLandmark: Bool {
        guard viewMode != .surface3D, let landmarkCursor, let frame = sliceFrame,
              requestedSlice == nil, !running.contains(.slices), !running.contains(.overlay) else { return false }
        return space?.voxel(for: landmarkCursor) == frame.info.ijk && frame.key.map == (planningKey ?? "")
    }

    // Saves a clicked landmark (clamping slightly outside the T1 edge) and re-runs geometry checks.
    func placeLandmark(at ras: [Double]) {
        guard tmsMode, let name = placingLandmark, let i = landmarks.firstIndex(where: { $0.name == name }),
              !isBusy, ras.isPoint else { return }
        guard let validRAS = space?.voxel(for: ras) != nil ? ras : space?.clampNearBoundary(ras) else {
            report("Clicked point is outside the T1 volume.", in: .landmarks)
            return
        }
        landmarks[i] = LandmarkEntry(name: name, ras: validRAS, verified: false, source: "manual")
        crosshair = validRAS
        landmarkCursor = nil
        dirty = true
        checkLandmarks()
        refreshSlices()
    }

    func verifyLandmark(_ name: String) {
        guard tmsMode, let i = landmarks.firstIndex(where: { $0.name == name }), landmarks[i].ras != nil else { return }
        landmarks[i].verified.toggle()
        if placingLandmark == name, landmarks[i].verified { cancelLandmark() }
        dirty = true
        checkLandmarks()
    }

    // Debounced engine check for landmark symmetry, spacing, and export readiness.
    func checkLandmarks() {
        cancel(.check)
        checkError = nil
        checkNote = nil
        landmarksChecked = false
        let marks = landmarks.compactMap(\.payload)
        guard let study, !marks.isEmpty else { return }
        request(.check, delay: .milliseconds(65), operation: { [bridge] in
            try await bridge.checkLandmarks(study, marks: marks)
        }, failure: { [self] message in
            checkError = LandmarkEntry.humanize(message)
        }) { [self] result in
            let notes = ((result.warnings ?? []) + [result.note].compactMap { $0 }).map(LandmarkEntry.humanize)
            checkNote = notes.isEmpty ? nil : notes.joined(separator: " · ")
            if verifiedCount == 4 && result.can_export == false {
                checkError = checkNote ?? "The engine could not validate all four landmarks."
            } else {
                landmarksChecked = marks.count == 4
            }
        }
    }

    func moveCrosshair(to ras: [Double]) {
        guard !isBusy, ras.isPoint else { return }
        crosshair = ras
        if placingLandmark != nil {
            // A slice click is navigation, never a commitment at a guessed depth.
            landmarkCursor = ras
            refreshSlices()
        } else if overlay != nil && planningKey != nil && !measuring {
            pickCortex(SurfaceHit(ras: ras))
        } else {
            refreshSlices()
        }
    }

    func stepSlice(axis: Int, delta: Int) {
        guard (0...2).contains(axis), let space, let crosshair, var voxel = space.voxel(for: crosshair),
              !isBusy, delta != 0 else { return }
        let next = min(max(voxel[axis] + delta, 0), space.shape[axis] - 1)
        guard next != voxel[axis] else { return }
        voxel[axis] = next
        guard let nextRAS = space.ras(for: voxel) else { return }
        clearPreview()
        self.crosshair = nextRAS
        if placingLandmark != nil { landmarkCursor = nextRAS }
        refreshSlices(delay: .milliseconds(24))
    }

    // Fetches updated axial, coronal, and sagittal PNGs for the current crosshair voxel and map.
    func refreshSlices(delay: Duration = .zero) {
        guard tmsMode, viewMode != .surface3D, let study, let space, let crosshair,
              let voxel = space.voxel(for: crosshair), let ras = space.ras(for: voxel),
              !running.contains(.overlay) else { return }
        let key = SliceKey(map: planningKey ?? "", threshold: threshold, voxel: voxel)
        if sliceFrame?.key == key {
            cancel(.slices)
            requestedSlice = nil
            dismissIssue(.slices)
            return
        }
        guard key != requestedSlice else { return }
        requestedSlice = key
        request(.slices, delay: delay, operation: { [bridge] in
            let dir = study.cache.appendingPathComponent("slices-\(UUID().uuidString)", isDirectory: true)
            try Self.makePrivateDirectory(dir)
            defer { try? FileManager.default.removeItem(at: dir) }
            let info = try await bridge.slices(study, key: key.map, ras: ras, threshold: key.threshold, out: dir)
            guard info.shape == space.shape, space.voxel(for: info.ras) == voxel else {
                throw PlanningError("The slice does not match the selected anatomy.")
            }
            return try await DecodedSlices.load(info, expected: key)
        }, failure: { [self] message in
            requestedSlice = nil
            sliceFrame = nil
            report(message, in: .slices)
        }) { [self] decoded in
            requestedSlice = nil
            sliceFrame = SliceFrame(key: key, decoded: decoded)
            if let warnings = decoded.info.warnings, !warnings.isEmpty {
                report(warnings.joined(separator: " · "), in: .slices)
            }
        }
    }
}
