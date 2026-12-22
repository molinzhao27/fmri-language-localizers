// Landmark auto-detection, manual placement, verification, and orthogonal slice syncing.

import Foundation

extension AppState {
    var placedCount: Int { landmarks.filter { $0.ras != nil }.count }
    var verifiedCount: Int { landmarks.filter { $0.verified && $0.ras != nil }.count }
    // Hard check errors, humanized and joined for the export button and the payload check.
    var checkError: String? {
        checkErrors.isEmpty ? nil : checkErrors.map(LandmarkEntry.humanize).joined(separator: " · ")
    }
    var landmarkNote: String? {
        landmarkNotes.isEmpty ? nil : landmarkNotes.map(LandmarkEntry.humanize).joined(separator: " · ")
    }
    // Every message of the latest check, plus the auto-detection notes while a landmark is still missing.
    var landmarkFeedback: LandmarkFeedback {
        LandmarkFeedback(names: landmarks.map(\.name), errors: checkErrors, warnings: checkWarnings,
                         notes: placedCount < 4 ? landmarkNotes : [])
    }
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
        landmarkNotes = []
        request(.landmarks, operation: { [bridge] in
            try await bridge.landmarks(study)
        }, failure: { [self] message in
            landmarkNotes = [message]
        }) { [self] response in
            if let hash = response.t1_sha256, hash != loaded?.t1Sha256 {
                landmarkNotes = ["The source T1 changed. Reload the subject."]
                return
            }
            for i in landmarks.indices {
                landmarks[i].propose(from: response.landmarks)
            }
            landmarkNotes = response.warnings?.isEmpty == false ? (response.warnings ?? []) : [response.note].compactMap { $0 }
            if placedCount == 0 && landmarkNotes.isEmpty { landmarkNotes = ["No landmarks could be proposed."] }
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
        checkWarnings = []
        landmarkNotes = []
        checkErrors = []
        if hadPlaced { dirty = true }
    }

    // Enters placement mode for a landmark and swings the camera to the skin or slices.
    func armLandmark(_ name: String) {
        guard tmsMode else { return }
        if let id = draggingGrid { setGridEditing(false, id: id) }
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

    // Drops an unconfirmed slice cursor and centers the slices on the armed landmark's saved position again.
    func showSavedLandmark() {
        guard tmsMode, !isBusy, let name = placingLandmark,
              let ras = landmarks.first(where: { $0.name == name })?.ras else { return }
        landmarkCursor = nil
        crosshair = ras
        refreshSlices()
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

    // Debounced engine check for landmark symmetry, spacing, T1 image support, and export readiness.
    // The previous messages stay listed until the new answer replaces them, so the sidebar does not
    // jump on every verification. Export stays blocked meanwhile because the check is not finished.
    func checkLandmarks() {
        cancel(.check)
        landmarksChecked = false
        let marks = landmarks.compactMap(\.payload)
        guard let study, !marks.isEmpty else {
            checkErrors = []
            checkWarnings = []
            return
        }
        request(.check, delay: .milliseconds(65), operation: { [bridge] in
            try await bridge.checkLandmarks(study, marks: marks)
        }, failure: { [self] message in
            checkWarnings = []
            checkErrors = [message]
        }) { [self] result in
            checkWarnings = (result.warnings ?? []) + [result.note].compactMap { $0 }
            let errors = result.blockingErrors
            if !errors.isEmpty {
                checkErrors = errors
            } else if verifiedCount == 4 && result.can_export == false {
                // Only hard errors block export. The warnings stay listed separately.
                checkErrors = ["The engine could not validate all four landmarks."]
            } else {
                checkErrors = []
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
        refreshSlices(scrolling: true)
    }

    // Fetches updated axial, coronal, and sagittal PNGs for the current crosshair voxel and map.
    // Scrolling lets a running render finish and shows it, then renders only the newest position.
    // `requestedSlice` stays set until that one arrives, so a passing slice takes no click or landmark.
    func refreshSlices(delay: Duration = .zero, scrolling: Bool = false) {
        guard tmsMode, viewMode != .surface3D, let study, let space, let crosshair,
              let voxel = space.voxel(for: crosshair), let ras = space.ras(for: voxel),
              !running.contains(.overlay) else { return }
        let key = SliceKey(map: planningKey ?? "", threshold: threshold, vmax: vmax, voxel: voxel,
                           showLesion: showLesionOverlay)
        if sliceFrame?.key == key {
            cancel(.slices)
            requestedSlice = nil
            dismissIssue(.slices)
            return
        }
        guard key != requestedSlice else { return }
        let rendering = requestedSlice != nil && running.contains(.slices)
        requestedSlice = key
        if scrolling && rendering { return }
        request(.slices, delay: delay, operation: { [bridge] in
            let dir = study.cache.appendingPathComponent("slices-\(UUID().uuidString)", isDirectory: true)
            try Self.makePrivateDirectory(dir)
            defer { try? FileManager.default.removeItem(at: dir) }
            let info = try await bridge.slices(study, key: key.map, ras: ras, threshold: key.threshold, vmax: key.vmax,
                                               showLesion: key.showLesion, out: dir)
            guard info.shape == space.shape, space.voxel(for: info.ras) == voxel else {
                throw PlanningError("The slice does not match the selected anatomy.")
            }
            return try await DecodedSlices.load(info, expected: key)
        }, failure: { [self] message in
            let newest = requestedSlice == key
            requestedSlice = nil
            sliceFrame = nil
            if newest { report(message, in: .slices) } else { refreshSlices() }
        }) { [self] decoded in
            let newest = requestedSlice == key
            requestedSlice = nil
            sliceFrame = SliceFrame(key: key, decoded: decoded)
            guard newest else { return refreshSlices() }
            if let warnings = decoded.info.warnings, !warnings.isEmpty {
                report(warnings.joined(separator: " · "), in: .slices)
            }
        }
    }
}

// One step of a landmark row's review button. A saved point is first reviewed, which centers the
// 3D view and the T1 slices on it, and only then verified. A verified point can be cleared at any time.
enum LandmarkStep: Equatable, Sendable {
    case review, verify, verified

    init(placed: Bool, verified: Bool, active: Bool) {
        if placed && verified {
            self = .verified
        } else if placed && !active {
            self = .review
        } else {
            self = .verify
        }
    }

    var title: String {
        switch self {
        case .review: "Review"
        case .verify: "Verify"
        case .verified: "Verified"
        }
    }
}

// Sorts landmark messages for display without dropping any. A message that starts with a landmark
// name and a colon, for example "Nose tip: …", belongs to that landmark. Every other message is
// general. An exact repeat is shown once, and an error hides the same text given as a warning.
// Input is raw engine text. Codes are humanized here exactly once.
struct LandmarkFeedback: Equatable, Sendable {
    // Errors block export. Warnings ask for a closer look at the T1. Status notes report progress.
    enum Kind: Int, Comparable, Sendable {
        case error, warning, status

        static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }
    }

    struct Line: Identifiable, Equatable, Sendable {
        let kind: Kind
        let landmark: String?
        let text: String

        var id: String { "\(landmark ?? "")\n\(text)" }
    }

    let lines: [Line]

    init(names: [String] = LandmarkEntry.defaultNames, errors: [String] = [], warnings: [String] = [],
         notes: [String] = []) {
        let longestFirst = names.sorted { $0.count > $1.count }
        var seen = Set<String>()
        var found: [(rank: Int, line: Line)] = []
        func add(_ raw: String, _ kind: Kind) {
            let message = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !message.isEmpty else { return }
            var owner: String?
            var body = message
            for name in longestFirst {
                guard let range = message.range(of: name + ":", options: [.anchored, .caseInsensitive]) else { continue }
                let rest = message[range.upperBound...].trimmingCharacters(in: .whitespaces)
                if !rest.isEmpty {
                    owner = name
                    body = rest
                }
                break
            }
            let text = Self.sentence(LandmarkEntry.humanize(Self.plainLists(body)))
            let line = Line(kind: kind == .warning && Self.isProgress(text) ? .status : kind, landmark: owner, text: text)
            guard seen.insert(line.id).inserted else { return }
            found.append((owner.flatMap { names.firstIndex(of: $0) } ?? names.count, line))
        }
        errors.forEach { add($0, .error) }
        warnings.forEach { add($0, .warning) }
        notes.forEach { add($0, .status) }
        // Severity first, then landmark order with general messages last, then the engine's order.
        lines = found.enumerated().sorted {
            ($0.element.line.kind, $0.element.rank, $0.offset) < ($1.element.line.kind, $1.element.rank, $1.offset)
        }.map(\.element.line)
    }

    func lines(_ kind: Kind) -> [Line] { lines.filter { $0.kind == kind } }

    // Errors and warnings of one landmark. Status notes are left out.
    func problems(for name: String) -> [Line] { lines.filter { $0.landmark == name && $0.kind != .status } }

    // The most serious error or warning of one landmark, or of all of them when `name` is nil.
    func severity(for name: String? = nil) -> Kind? {
        lines.filter { $0.kind != .status && (name == nil || $0.landmark == name) }.map(\.kind).min()
    }

    // The engine's bookkeeping messages report verification progress rather than a problem with the anatomy.
    static func isProgress(_ text: String) -> Bool {
        text.hasPrefix("Unverified landmarks require explicit confirmation") ||
            text.hasPrefix("Mark all four landmarks or omit them")
    }

    // The engine writes Python lists, for example "missing=['Nose tip'] unexpected=[]".
    // They read as "Missing: Nose tip." here, and an empty list is left out.
    static func plainLists(_ text: String) -> String {
        var result = text
        for key in ["missing", "unexpected"] {
            guard let start = result.range(of: key + "=["),
                  let end = result[start.upperBound...].firstIndex(of: "]") else { continue }
            let items = result[start.upperBound..<end].split(separator: ",")
                .map { $0.trimmingCharacters(in: CharacterSet(charactersIn: " '\"")) }
                .filter { !$0.isEmpty }
            let label = key == "missing" ? "Missing" : "Unexpected"
            result.replaceSubrange(start.lowerBound...end,
                                   with: items.isEmpty ? "" : "\(label): \(items.joined(separator: ", ")).")
        }
        return result.split(separator: " ").joined(separator: " ")
    }

    // Starts a humanized code such as "near scan edge" with a capital letter.
    static func sentence(_ text: String) -> String {
        text.prefix(1).uppercased() + text.dropFirst()
    }
}
