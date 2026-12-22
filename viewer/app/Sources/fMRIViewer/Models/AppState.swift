// Main-actor observable state coordinating study loading, modes, and async engine requests.

import AppKit
import Observation

// Independent async slots so newer requests cancel only stale work on the same channel.
enum Channel: Hashable, Sendable {
    case startup, study, overlay, inspect, preview, grid(UUID), slices, landmarks, check, export
}

struct StudySelection: Sendable {
    let root: URL
    let options: [StudyID]
    let id: StudyID
}

private struct LoadedStudy: Sendable {
    let context: StudyContext
    let response: LoadResponse
    let options: [StudyID]
    let meshes: MeshBundle
    let space: VoxelSpace
}

struct PanelError: Identifiable {
    let id = UUID()
    let title: String
    let message: String
}

struct InlineIssue: Identifiable {
    let id = UUID()
    let channel: Channel
    let text: String
}

@MainActor @Observable
final class AppState {
    let bridge: EngineBridge
    let cacheRoot: URL
    var study: StudyContext?
    var subjects: [StudyID] = []
    var sessionChoices: [StudySelection] = []
    var loaded: LoadResponse?
    var meshes: MeshBundle?
    var space: VoxelSpace?
    var overlay: OverlayBuffers?
    var selectedTaskID: String?
    var selectedContrastKey: String?
    var catalog: OverlayCatalog?
    var conditionA = ""
    var conditionB = ""
    var selectedVersion: String?
    var threshold = 3.1
    var vmax = 10.0
    var showHatch = true
    var showLesionOverlay = true
    var hemisphere: Hemispheres = .both
    var selection: SurfaceSelection?
    var inspection: Inspection?
    var inspectionSign = 1
    var measuring = false
    var endpoints: [RulerEndpoint] = []
    private(set) var tmsMode = false
    private var started = false
    private var proposedLandmarks = false
    var surface: SurfaceMode = .cortex
    var viewMode: ViewMode = .surface3D
    var cameraCommand: CameraCommand?

    var preview: PickPreview?
    var overrideSize: Int?
    var targets: [TargetPlan] = []
    var selectedTargetID: UUID?
    var dirty = false {
        didSet {
            if dirty { dirtyGeneration += 1 }
        }
    }
    private(set) var dirtyGeneration: Int = 0
    var draggingGrid: UUID?
    // Session preference: a new target starts with its coil handle turned across the local gyrus.
    // It lives in memory only and starts on with every launch. Change it with setAutoAlignToGyrus.
    var autoAlignToGyrus = true
    @ObservationIgnored weak var undoManager: UndoManager?

    var landmarks = LandmarkEntry.rows()
    var placingLandmark: String?
    var landmarkCursor: [Double]?
    // Raw engine text, one message per entry. Views and `checkError` humanize it once.
    // Auto-detection notes, soft check warnings and hard check errors that block export.
    var landmarkNotes: [String] = []
    var checkWarnings: [String] = []
    var checkErrors: [String] = []
    var landmarksChecked = false

    var crosshair: [Double]?
    var sliceFrame: SliceFrame?
    var requestedSlice: SliceKey?
    var issues: [InlineIssue] = []
    var panelError: PanelError?
    var exportResult: ExportResponse?
    var showExportSheet = false
    // Export options sheet. The extra map choice belongs to the loaded study.
    // "Export all available overlays" persists across exports and studies.
    var showExportOptionsSheet = false
    var pendingExportImagesOnly = false
    var exportAllOverlays = false
    var selectedExtraOverlays = Set<String>()
    var exportLesionAcknowledged = false
    @ObservationIgnored var exportOptionsConfirmed = false

    private(set) var running = Set<Channel>()
    @ObservationIgnored private var counter = 0
    @ObservationIgnored private var requests: [Channel: (id: Int, task: Task<Void, Never>)] = [:]

    init(bridge: EngineBridge = EngineBridge(), cache: URL? = nil) {
        self.bridge = bridge
        self.cacheRoot = cache ?? URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent("Library/Caches/fMRIViewer", isDirectory: true)
    }

    var isBusy: Bool { running.contains(.study) || running.contains(.export) }
    // True when the loaded engine can resolve the coil angle itself (angle_mode "gyrus").
    var supportsGyrusAlignment: Bool { loaded?.supportsGyrusAlignment == true }
    // True when the next picked target asks the engine for the gyrus-aligned angle.
    var autoAlignsNewTargets: Bool { autoAlignToGyrus && supportsGyrusAlignment }
    // Automatic proposals can be made again. Placed, moved and verified landmarks are the operator's work.
    var hasUnsavedWork: Bool {
        dirty && (!targets.isEmpty || landmarks.contains { $0.ras != nil && ($0.verified || $0.source == "manual") })
    }

    func cancel(_ channel: Channel) {
        requests.removeValue(forKey: channel)?.task.cancel()
        if running.contains(channel) { running.remove(channel) }
    }

    func dismissIssue(_ channel: Channel) {
        if issues.contains(where: { $0.channel == channel }) { issues.removeAll { $0.channel == channel } }
    }

    func report(_ text: String, in channel: Channel) {
        dismissIssue(channel)
        if !text.isEmpty { issues.append(.init(channel: channel, text: text)) }
    }

    // Every async operation, including failures and pending-state cleanup,
    // passes through the same latest-request gate. Separate grid IDs prevent
    // editing one target from canceling validation of another.
    func request<T: Sendable>(
        _ channel: Channel, delay: Duration = .zero,
        operation: @escaping @Sendable () async throws -> T,
        failure: (@MainActor (String) -> Void)? = nil,
        apply: @escaping @MainActor (T) -> Void
    ) {
        requests.removeValue(forKey: channel)?.task.cancel()
        dismissIssue(channel)
        counter += 1
        let id = counter
        if !running.contains(channel) { running.insert(channel) }
        let task = Task { [weak self] in
            let result: Result<T, any Error>
            do {
                if delay > .zero { try await Task.sleep(for: delay) }
                try Task.checkCancellation()
                result = .success(try await operation())
            } catch { result = .failure(error) }
            // Drop stale replies if a newer request took over this channel.
            guard let self, !Task.isCancelled, requests[channel]?.id == id else { return }
            requests[channel] = nil
            running.remove(channel)
            switch result {
            case .success(let value): apply(value)
            case .failure(let error):
                let message = error.localizedDescription
                if let failure { failure(message) }
                else { report(message, in: channel) }
            }
        }
        requests[channel] = (id, task)
    }

    // Cleans up leftover temp folders from dead processes and auto-loads a default dataset if present.
    func warmUp(defaultRoots: [URL] = EngineInstallation.defaultRoots()) {
        guard !started else { return }
        started = true
        let root = cacheRoot
        Task.detached(priority: .utility) {
            let fm = FileManager.default
            guard let entries = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.contentModificationDateKey]) else { return }
            let cutoff = Date().addingTimeInterval(-600)
            for entry in entries {
                let name = entry.lastPathComponent
                guard name.hasPrefix("study-") else { continue }
                let parts = name.split(separator: "-", maxSplits: 2)
                if parts.count == 3, let pid = Int32(parts[1]), pid > 0 {
                    // Keep temp folders owned by live viewer processes; delete leftover ones.
                    if kill(pid, 0) == 0 || errno == EPERM { continue }
                } else if let mtime = (try? entry.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate,
                          mtime > cutoff {
                    continue
                }
                try? fm.removeItem(at: entry)
            }
        }
        request(.startup, operation: { [bridge] () async throws -> StudySelection? in
            try await bridge.warmUp()
            for candidate in defaultRoots {
                try Task.checkCancellation()
                var directory: ObjCBool = false
                guard FileManager.default.fileExists(atPath: candidate.path, isDirectory: &directory), directory.boolValue,
                      let listing = try? await bridge.discover(root: candidate),
                      let first = listing.subjects.first(where: \.hasSurfaces) ?? listing.subjects.first,
                      let id = first.options.first else { continue }
                return StudySelection(root: URL(fileURLWithPath: listing.derivativesRoot),
                                      options: listing.subjects.flatMap(\.options), id: id)
            }
            return nil
        }) { [self] selection in
            if let selection, study == nil && !isBusy { load(selection) }
        }
    }

    func triggerCamera(_ preset: CameraPreset, focus: [Double]? = nil) {
        cameraCommand = CameraCommand(preset: preset, focus: focus, token: (cameraCommand?.token ?? 0) + 1)
    }

    func confirmDiscard() -> Bool {
        if running.contains(.export) { return false }
        guard hasUnsavedWork else { return true }
        let alert = NSAlert()
        alert.messageText = "Discard unexported work?"
        alert.informativeText = "Targets and landmarks for \(study?.id.label ?? "this subject") that you have not exported will be lost."
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Discard").hasDestructiveAction = true
        return alert.runModal() == .alertSecondButtonReturn
    }

    func openImportPanel() {
        guard !isBusy, !showExportOptionsSheet else { return }
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Import"
        guard panel.runModal() == .OK, let url = panel.url, confirmDiscard() else { return }
        discover(root: url)
    }

    func discover(root: URL? = nil) {
        guard !running.contains(.export) else { return }
        cancel(.startup)
        let demoDir = cacheRoot.appendingPathComponent("demo", isDirectory: true)
        request(.study, operation: { [bridge] in
            let source: URL
            if let root {
                source = root
            } else {
                try Self.makePrivateDirectory(demoDir)
                let demo = try await bridge.demo(out: demoDir)
                source = URL(fileURLWithPath: demo.derivativesRoot)
            }
            let listing = try await bridge.discover(root: source)
            guard let first = listing.subjects.first(where: \.hasSurfaces) ?? listing.subjects.first else {
                throw PlanningError("No subjects found in the selected folder.")
            }
            let options = listing.subjects.flatMap(\.options)
            let path = URL(fileURLWithPath: listing.derivativesRoot)
            return first.options.map { StudySelection(root: path, options: options, id: $0) }
        }, failure: importFailed) { [self] choices in
            if choices.count == 1, let selection = choices.first { load(selection) }
            else { sessionChoices = choices }
        }
    }

    func selectSubject(_ id: StudyID) {
        guard let study, id != study.id, !running.contains(.export), confirmDiscard() else { return }
        load(StudySelection(root: study.root, options: subjects, id: id))
    }

    private func importFailed(_ message: String) {
        panelError = PanelError(title: "Import failed", message: message)
    }

    nonisolated static func makePrivateDirectory(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true,
                                               attributes: [.posixPermissions: 0o700])
    }

    // Loads a study into a fresh private temp folder, swapping state only after meshes and affine succeed.
    func load(_ selection: StudySelection) {
        cancel(.startup)
        sessionChoices = []
        let pid = ProcessInfo.processInfo.processIdentifier
        let context = StudyContext(root: selection.root, id: selection.id,
                                   cache: cacheRoot.appendingPathComponent("study-\(pid)-\(UUID().uuidString)", isDirectory: true))
        request(.study, operation: { [bridge] in
            try Self.makePrivateDirectory(context.cache)
            do {
                let response = try await bridge.load(context)
                let space = try VoxelSpace(shape: response.t1Shape, affine: response.affine)
                let meshes = try await MeshBundle.load(response)
                try Task.checkCancellation()
                return LoadedStudy(context: context, response: response, options: selection.options, meshes: meshes, space: space)
            } catch {
                try? FileManager.default.removeItem(at: context.cache)
                throw error
            }
        }, failure: importFailed) { [self] result in
            // Keep the old study intact until the entire replacement is ready.
            for channel in Array(requests.keys) { cancel(channel) }
            if let old = study?.cache {
                Task.detached(priority: .utility) { try? FileManager.default.removeItem(at: old) }
            }
            undoManager?.removeAllActions(withTarget: self)
            issues = []
            study = result.context
            study?.t1Sha256 = result.response.t1Sha256
            study?.supportsGyrusAlignment = result.response.supportsGyrusAlignment == true
            subjects = result.options
            loaded = result.response
            meshes = result.meshes
            space = result.space
            dirty = false
            targets = []
            selectedTargetID = nil
            draggingGrid = nil
            hemisphere = .both
            surface = tmsMode && result.meshes.cortex.isEmpty && result.meshes.skin != nil ? .skin : .cortex
            viewMode = tmsMode && !result.meshes.hasSurface ? .slices : .surface3D
            conditionA = ""
            conditionB = ""
            selectedVersion = nil
            catalog = OverlayCatalog(result.response)
            self.selection = nil
            inspection = nil
            showHatch = true
            showLesionOverlay = true
            measuring = false
            endpoints = []
            proposedLandmarks = false
            preview = nil
            overrideSize = nil
            overlay = nil
            selectedTaskID = nil
            selectedContrastKey = nil
            sliceFrame = nil
            requestedSlice = nil
            crosshair = result.response.centerRAS
            placingLandmark = nil
            landmarkCursor = nil
            landmarks = LandmarkEntry.rows(names: result.response.landmarkNames)
            landmarkNotes = []
            checkWarnings = []
            checkErrors = []
            landmarksChecked = false
            resetExportOptions()
            triggerCamera(.overview)
            let warnings = (result.response.warnings ?? []) + [result.meshes.skinError].compactMap { $0 }
            if !warnings.isEmpty { report(warnings.joined(separator: " · "), in: .study) }
            selectInitialOverlay()
            if tmsMode { beginPlanning() }
        }
    }

    // Toggles between plain surface viewing and TMS planning (slices, targets, landmarks).
    func setTMSMode(_ enabled: Bool) {
        guard tmsMode != enabled, loaded != nil, !isBusy else { return }
        tmsMode = enabled
        setMeasuring(false)
        clearPreview()
        cancelLandmark()
        if enabled {
            beginPlanning()
        } else {
            if let draggingGrid { setGridEditing(false, id: draggingGrid) }
            setViewMode(.surface3D)
            if surface != .cortex {
                surface = .cortex
                if cameraCommand?.focus != nil { triggerCamera(.overview) }
            }
            if running.contains(.landmarks) {
                cancel(.landmarks)
                proposedLandmarks = false
            }
            dismissIssue(.slices)
            dismissIssue(.landmarks)
        }
    }

    private func beginPlanning() {
        if meshes?.hasSurface != true { setViewMode(.slices) }
        else if meshes?.cortex.isEmpty == true { setSurface(.skin) }
        if !proposedLandmarks {
            proposedLandmarks = true
            autoDetectLandmarks()
        }
    }

    func setMeasuring(_ enabled: Bool) {
        if enabled {
            clearPreview()
            cancelLandmark()
            if surface == .skin { setSurface(.cortex) }
        } else if endpoints.count == 1 {
            endpoints.removeAll()
        }
        measuring = enabled
    }

    // Records up to two cortical endpoints for the straight-line ruler, skipping the medial wall.
    func measure(_ hit: MeshIntersection, side: String) {
        guard measuring, let mesh = meshes?.cortex[side] else { return }
        if mesh.isMedial(hit.vertex) {
            report("Pick outside the medial wall.", in: .preview)
            return
        }
        dismissIssue(.preview)
        if endpoints.count == 2 { endpoints.removeAll() }
        endpoints.append(.init(hemisphere: side, point: hit.point))
    }

    func setSurface(_ mode: SurfaceMode) {
        guard tmsMode, mode == .cortex || meshes?.skin != nil, mode == .skin || meshes?.cortex.isEmpty == false else { return }
        if mode == .cortex {
            cancelLandmark()
            // A close-up of the nose or ear otherwise leaves the cortex outside
            // the camera frustum. Layout changes alone never command the camera.
            if cameraCommand?.focus != nil { triggerCamera(.overview) }
        }
        if mode == .skin { clearPreview(); setMeasuring(false) }
        surface = mode
    }

    func setViewMode(_ mode: ViewMode) {
        guard mode == .surface3D || tmsMode, mode != .split || meshes?.hasSurface == true else { return }
        if mode == .slices { setMeasuring(false) }
        viewMode = mode
        if mode == .surface3D {
            cancel(.slices)
            requestedSlice = nil
            landmarkCursor = nil
        } else {
            refreshSlices()
        }
    }

    func closeStudy() {
        for channel in Array(requests.keys) { cancel(channel) }
        bridge.worker.terminateSync()
        if let cache = study?.cache { try? FileManager.default.removeItem(at: cache) }
        Task { await bridge.worker.stop() }
    }
}
