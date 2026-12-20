// MainActor Observable application state coordinating the ingest wizard, dashboard, profiles, and handoff.

import AppKit
import Foundation
import Observation

public enum SidebarSection: String, CaseIterable, Identifiable, Sendable {
    case ingest
    case dashboard
    case settings

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .ingest: "New Participant"
        case .dashboard: "Participants & Jobs"
        case .settings: "Settings & Profiles"
        }
    }

    public var systemImage: String {
        switch self {
        case .ingest: "plus.circle"
        case .dashboard: "list.bullet.rectangle.portrait"
        case .settings: "slider.horizontal.3"
        }
    }
}

public enum IngestInputMode: String, CaseIterable, Identifiable, Sendable {
    case rawDicom = "raw_dicom"
    case preBids = "bids"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .rawDicom: "Raw DICOM + Stim-PC"
        case .preBids: "Pre-BIDSified Folder"
        }
    }
}

public enum LesionMode: String, CaseIterable, Identifiable, Sendable {
    case auto = "auto"
    case reuse = "reuse"
    case none = "none"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .auto: "Auto nnU-Net (--lesion)"
        case .reuse: "Reuse Reviewed (--reuse-lesion)"
        case .none: "Off"
        }
    }
}

public enum StageState: Equatable, Sendable {
    case pending
    case active
    case done
    case skipped
    case failed
}

public struct LaunchStageItem: Identifiable, Equatable, Sendable {
    public let id: Int
    public let title: String
    public var state: StageState
    public var detail: String
}

@MainActor
@Observable
public final class AppState {
    public let worker = WorkerClient()

    // Navigation & profiles
    public var selectedSection: SidebarSection = .ingest
    public var profiles: [DatasetProfile] = []
    public var activeProfileId: String = ""
    public var knownTasks: [String] = PipelineConstants.knownTasks
    public var workerVersion: String = ""
    public var workerPython: String = ""

    // Connectivity
    public var connectivity: ConnectivityReport?
    public var isCheckingConnectivity: Bool = false

    // Global feedback & active work bar
    public var bannerMessage: String?
    public var bannerIsError: Bool = false
    public var activeOperationLabel: String?
    public var activeOperationProgress: Double?

    // Ingest Wizard state
    public var ingestStep: Int = 1
    public var ingestMode: IngestInputMode = .rawDicom
    public var dicomPaths: [String] = []
    public var behaviorPath: String = ""
    public var bidsPath: String = ""
    public var lesionMaskPath: String = ""
    public var subjectIdInput: String = ""
    public var sessionIdInput: String = ""
    public var populationInput: String = "stroke"
    public var acqDateInput: String = ""
    public var responseHandInput: String = "n/a"
    public var notesInput: String = ""
    public var populationUserEdited: Bool = false
    public var responseHandUserEdited: Bool = false

    public var ingestPlan: IngestPlan?
    public var isInspecting: Bool = false
    public var isRevalidating: Bool = false
    public var inspectLogs: [String] = []

    // Step 3 launch configuration & live execution
    public var lesionMode: LesionMode = .auto
    public var fastMode: Bool = false
    public var reusePreproc: Bool = false
    public var reuseQc: Bool = false
    public var useCustomResources: Bool = false
    public var customThreads: Int = 16
    public var customMemMb: Int = 28000

    public var launchStages: [LaunchStageItem] = AppState.initialLaunchStages()
    public var stagedBundle: StagedBundle?
    public var launchRemotePlan: RemotePlan?
    public var launchLogs: [String] = []
    public var isExecutingLaunch: Bool = false
    public var launchCompleted: Bool = false
    public var launchError: String?

    // Dashboard state
    public var subjects: [SubjectStatus] = []
    public var isLoadingSubjects: Bool = false
    public var subjectSearchText: String = ""
    public var selectedSubjectId: String?
    public var logLines: [String] = []
    public var logTotalBytes: Int = 0
    public var followLogTail: Bool = true
    public var isLoadingLog: Bool = false
    public var selectedRemotePlan: RemotePlan?
    public var isLoadingRemotePlan: Bool = false
    public var isSyncing: Bool = false
    public var isUploadingLesion: Bool = false
    public var isMutatingJob: Bool = false
    public var dashboardLogs: [String] = []

    // Sheets
    public var showRerunSheet: Bool = false
    public var showRemotePlanSheet: Bool = false

    // Background task handles
    private var pollTask: Task<Void, Never>?
    private var revalidateTask: Task<Void, Never>?
    private var revalidationGeneration: Int = 0
    private var launchTask: Task<Void, Never>?
    private var bannerClearTask: Task<Void, Never>?
    private var didBootstrap = false

    public init() {}

    public var activeProfile: DatasetProfile? {
        profiles.first(where: { $0.id == activeProfileId }) ?? profiles.first
    }

    public var selectedSubject: SubjectStatus? {
        guard let id = selectedSubjectId else { return nil }
        return subjects.first(where: { $0.subjectId == id })
    }

    public var filteredSubjects: [SubjectStatus] {
        let q = subjectSearchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return subjects }
        return subjects.filter {
            $0.subjectId.lowercased().contains(q)
                || $0.population.lowercased().contains(q)
                || $0.state.lowercased().contains(q)
                || $0.note.lowercased().contains(q)
        }
    }

    public var hasActiveCriticalWork: Bool {
        isExecutingLaunch || isSyncing || isUploadingLesion
    }

    public var taskPickerOptions: [String] {
        var combined = [""]
        for task in knownTasks where task != "hcprest" && !combined.contains(task) {
            combined.append(task)
        }
        return combined
    }

    // MARK: - Lifecycle

    public func bootstrap() {
        guard !didBootstrap else { return }
        didBootstrap = true
        Task {
            do {
                let ping = try await worker.ping()
                workerVersion = ping.version
                workerPython = ping.python
                if !ping.knownTasks.isEmpty {
                    knownTasks = ping.knownTasks
                }
            } catch {
                showBanner("Worker unavailable: \(error.localizedDescription)", isError: true)
            }
            await reloadProfiles()
            if let profile = activeProfile {
                applyProfileDefaultsToWizard(profile)
            }
            await refreshConnectivity()
            await refreshSubjects()
            startPollingLoop()
        }
    }

    public func shutdown() {
        pollTask?.cancel()
        revalidateTask?.cancel()
        launchTask?.cancel()
        bannerClearTask?.cancel()
        let client = worker
        Task.detached(priority: .userInitiated) {
            await client.shutdown()
        }
    }

    public func confirmQuit() -> Bool {
        guard hasActiveCriticalWork else { return true }
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "A transfer or staging operation is still running."
        alert.informativeText = "Quitting now will cancel the active local upload, relay, or sync step. Remote jobs already running on the processing PC will continue undisturbed."
        alert.addButton(withTitle: "Cancel Quit")
        alert.addButton(withTitle: "Quit Anyway")
        return alert.runModal() == .alertSecondButtonReturn
    }

    // MARK: - Banners

    public func showBanner(_ message: String, isError: Bool = false, autoDismiss: Bool = true) {
        bannerMessage = message
        bannerIsError = isError
        bannerClearTask?.cancel()
        if autoDismiss && !isError {
            bannerClearTask = Task {
                try? await Task.sleep(for: .seconds(5))
                guard !Task.isCancelled else { return }
                if self.bannerMessage == message {
                    self.bannerMessage = nil
                }
            }
        }
    }

    public func dismissBanner() {
        bannerClearTask?.cancel()
        bannerMessage = nil
    }

    // MARK: - Profiles & Connectivity

    public func reloadProfiles() async {
        do {
            let res = try await worker.listProfiles()
            profiles = res.profiles
            activeProfileId = res.activeProfileId
            if activeProfileId.isEmpty, let first = profiles.first {
                activeProfileId = first.id
            }
            if let profile = activeProfile {
                customThreads = profile.totalThreads
                customMemMb = profile.totalMemMb
            }
        } catch {
            showBanner("Failed to load profiles: \(error.localizedDescription)", isError: true)
        }
    }

    public func selectProfile(_ profileId: String) {
        guard let profile = profiles.first(where: { $0.id == profileId }) else { return }
        activeProfileId = profile.id
        applyProfileDefaultsToWizard(profile)
        Task {
            do {
                let res = try await worker.saveProfile(profile, setActive: true)
                profiles = res.profiles
                activeProfileId = res.activeProfileId
            } catch {
                showBanner("Failed to switch active profile: \(error.localizedDescription)", isError: true)
            }
            await refreshConnectivity()
            await refreshSubjects()
        }
    }

    public func saveProfile(_ profile: DatasetProfile, setActive: Bool = true) async -> Bool {
        do {
            let res = try await worker.saveProfile(profile, setActive: setActive)
            profiles = res.profiles
            activeProfileId = res.activeProfileId
            showBanner("Saved profile '\(profile.name)'.")
            await refreshConnectivity()
            await refreshSubjects()
            return true
        } catch {
            showBanner("Failed to save profile: \(error.localizedDescription)", isError: true)
            return false
        }
    }

    public func deleteProfile(profileId: String) async {
        do {
            let res = try await worker.deleteProfile(profileId: profileId)
            profiles = res.profiles
            activeProfileId = res.activeProfileId
            showBanner("Deleted profile.")
            await refreshConnectivity()
            await refreshSubjects()
        } catch {
            showBanner("Failed to delete profile: \(error.localizedDescription)", isError: true)
        }
    }

    public func refreshConnectivity() async {
        guard !activeProfileId.isEmpty else { return }
        isCheckingConnectivity = true
        defer { isCheckingConnectivity = false }
        do {
            connectivity = try await worker.checkConnectivity(profileId: activeProfileId)
        } catch {
            showBanner("Connectivity check failed: \(error.localizedDescription)", isError: true)
        }
    }

    // MARK: - Ingest Wizard

    public func applyProfileDefaultsToWizard(_ profile: DatasetProfile) {
        populationInput = profile.defaultPopulation
        populationUserEdited = false
        lesionMode = profile.defaultLesion ? .auto : .none
        customThreads = profile.totalThreads
        customMemMb = profile.totalMemMb
    }

    public func resetWizard() {
        launchTask?.cancel()
        revalidateTask?.cancel()
        revalidationGeneration += 1
        ingestStep = 1
        dicomPaths = []
        behaviorPath = ""
        bidsPath = ""
        lesionMaskPath = ""
        subjectIdInput = ""
        sessionIdInput = ""
        acqDateInput = ""
        responseHandInput = "n/a"
        notesInput = ""
        populationUserEdited = false
        responseHandUserEdited = false
        ingestPlan = nil
        inspectLogs = []
        stagedBundle = nil
        launchRemotePlan = nil
        launchLogs = []
        launchStages = Self.initialLaunchStages()
        isExecutingLaunch = false
        launchCompleted = false
        launchError = nil
        fastMode = false
        reusePreproc = false
        reuseQc = false
        useCustomResources = false
        if let profile = activeProfile {
            applyProfileDefaultsToWizard(profile)
        }
        selectedSection = .ingest
    }

    public func addDicomPaths(_ urls: [URL]) {
        for url in urls {
            let path = url.standardizedFileURL.path
            if !dicomPaths.contains(path) {
                dicomPaths.append(path)
            }
        }
    }

    public func inspectInputs() {
        guard !isInspecting else { return }
        isInspecting = true
        inspectLogs = []
        activeOperationLabel = ingestMode == .rawDicom ? "Inspecting DICOMs & Stim-PC…" : "Inspecting BIDS folder…"
        activeOperationProgress = 0.05

        let mode = ingestMode
        let dicoms = dicomPaths
        let behavior = behaviorPath
        let bids = bidsPath
        let subj = subjectIdInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let ses = sessionIdInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let pop = populationInput
        let hand = responseHandInput
        let acq = acqDateInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let notes = notesInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let lesion = lesionMaskPath.trimmingCharacters(in: .whitespacesAndNewlines)
        let popOverridden = populationUserEdited
        let handOverridden = responseHandUserEdited
        let dcm2niix = activeProfile?.dcm2niixPath ?? ""

        Task {
            defer {
                isInspecting = false
                activeOperationLabel = nil
                activeOperationProgress = nil
            }
            do {
                let onEvent: @Sendable (WorkerEvent) -> Void = { [weak state = self] event in
                    Task { @MainActor [weak state] in
                        guard let state else { return }
                        switch event {
                        case .progress(_, _, let frac, let msg):
                            state.activeOperationLabel = msg
                            state.activeOperationProgress = frac
                            state.inspectLogs.append(msg)
                        case .log(_, let line):
                            state.inspectLogs.append(line)
                        }
                    }
                }

                var plan: IngestPlan
                if mode == .rawDicom {
                    plan = try await worker.inspectRaw(
                        dicomPaths: dicoms,
                        behaviorPath: behavior,
                        subjectId: subj,
                        sessionId: ses,
                        population: pop,
                        responseHand: hand,
                        dcm2niixPath: dcm2niix,
                        onEvent: onEvent
                    )
                } else {
                    plan = try await worker.inspectBids(
                        bidsPath: bids,
                        subjectId: subj,
                        sessionId: ses,
                        population: pop,
                        responseHand: hand,
                        onEvent: onEvent
                    )
                }

                var needsRevalidate = false

                // Preserve discovered DICOM/BIDS metadata unless explicitly overridden in Step 1.
                if !subj.isEmpty && plan.subjectId != subj {
                    plan.subjectId = subj
                    needsRevalidate = true
                }
                if !ses.isEmpty && plan.sessionId != ses {
                    plan.sessionId = ses
                    needsRevalidate = true
                }
                if !acq.isEmpty {
                    plan.acqDate = acq
                }
                if !notes.isEmpty {
                    plan.notes = notes
                }
                if mode == .rawDicom {
                    plan.population = pop
                    plan.responseHand = hand
                } else {
                    if popOverridden {
                        plan.population = pop
                    }
                    if handOverridden {
                        plan.responseHand = hand
                    }
                }

                if !lesion.isEmpty {
                    plan.lesionMaskPath = lesion
                    needsRevalidate = true
                }

                if needsRevalidate {
                    activeOperationLabel = "Validating plan & lesion mask…"
                    plan = try await worker.revalidatePlan(plan)
                }

                // Sync Step 1/2 fields back from the discovered/validated plan.
                subjectIdInput = plan.subjectId
                sessionIdInput = plan.sessionId
                populationInput = plan.population
                responseHandInput = plan.responseHand
                acqDateInput = plan.acqDate
                notesInput = plan.notes

                // Default lesion mode for Step 3
                if !lesion.isEmpty {
                    lesionMode = .reuse
                } else if plan.population == "stroke" || (activeProfile?.defaultLesion == true && plan.population != "nnc") {
                    lesionMode = .auto
                } else {
                    lesionMode = .none
                }

                revalidateTask?.cancel()
                revalidationGeneration += 1
                ingestPlan = plan
                ingestStep = 2
            } catch {
                showBanner("Inspection failed: \(error.localizedDescription)", isError: true)
            }
        }
    }

    public func scheduleRevalidate() {
        revalidationGeneration += 1
        revalidateTask?.cancel()
        revalidateTask = Task {
            try? await Task.sleep(for: .milliseconds(300))
            guard !Task.isCancelled else { return }
            await revalidateCurrentPlan()
        }
    }

    public func revalidateCurrentPlan() async {
        guard var plan = ingestPlan else { return }
        revalidationGeneration += 1
        let gen = revalidationGeneration

        plan.subjectId = subjectIdInput.trimmingCharacters(in: .whitespacesAndNewlines)
        plan.sessionId = sessionIdInput.trimmingCharacters(in: .whitespacesAndNewlines)
        plan.population = populationInput
        plan.acqDate = acqDateInput.trimmingCharacters(in: .whitespacesAndNewlines)
        plan.responseHand = responseHandInput
        plan.notes = notesInput
        plan.lesionMaskPath = lesionMaskPath.trimmingCharacters(in: .whitespacesAndNewlines)

        isRevalidating = true
        defer {
            if revalidationGeneration == gen {
                isRevalidating = false
            }
        }
        do {
            let updated = try await worker.revalidatePlan(plan)
            guard gen == revalidationGeneration else { return }
            ingestPlan = updated
        } catch is CancellationError {
            return
        } catch {
            guard gen == revalidationGeneration else { return }
            showBanner("Revalidation failed: \(error.localizedDescription)", isError: true)
        }
    }

    public func executeStageRelayAndLaunch(launchPipeline: Bool) {
        guard !isExecutingLaunch, let plan = ingestPlan, let profile = activeProfile else { return }
        isExecutingLaunch = true
        launchCompleted = false
        launchError = nil
        stagedBundle = nil
        launchRemotePlan = nil
        launchLogs = []
        launchStages = Self.initialLaunchStages(
            isDirect: profile.transportMode == "direct",
            launchPipeline: launchPipeline
        )
        activeOperationLabel = "Staging BIDS locally…"
        activeOperationProgress = 0.05

        let profileId = profile.id
        let isDirect = profile.transportMode == "direct"
        let selectedLesionMode = lesionMode.rawValue
        let isFast = fastMode
        let reuseP = reusePreproc
        let reuseQ = reuseQc
        let threads: Int? = useCustomResources ? customThreads : nil
        let memMb: Int? = useCustomResources ? customMemMb : nil

        launchTask?.cancel()
        launchTask = Task {
            defer {
                isExecutingLaunch = false
                activeOperationLabel = nil
                activeOperationProgress = nil
            }

            let appendLog: @Sendable (String) -> Void = { [weak state = self] line in
                Task { @MainActor [weak state] in
                    state?.launchLogs.append(line)
                }
            }

            do {
                // Stage 1: Stage BIDS locally
                setLaunchStage(0, .active, detail: "Converting & validating local BIDS bundle…")
                let bundle = try await worker.stageBids(plan: plan, profileId: profileId) { [weak state = self] event in
                    Task { @MainActor [weak state] in
                        guard let state else { return }
                        switch event {
                        case .progress(_, _, let frac, let msg):
                            state.activeOperationLabel = msg
                            state.activeOperationProgress = frac * 0.25
                            state.setLaunchStage(0, .active, detail: msg)
                        case .log(_, let line):
                            state.launchLogs.append(line)
                        }
                    }
                }
                stagedBundle = bundle
                guard bundle.preflight.ok else {
                    let detail = bundle.preflight.errors.isEmpty
                        ? "Staged BIDS bundle failed local preflight validation."
                        : bundle.preflight.errors.joined(separator: "; ")
                    launchError = detail
                    setLaunchStage(0, .failed, detail: detail)
                    appendLog("PREFLIGHT ERROR: \(detail)")
                    showBanner("Preflight failed: \(detail)", isError: true)
                    return
                }
                setLaunchStage(0, .done, detail: "\(bundle.rawdataFiles.count) BIDS files staged")
                appendLog("Staged BIDS bundle at \(bundle.stagingDir)")

                // Stage 2 & 3: Upload to Mac mini + Relay to molinpc
                if isDirect {
                    setLaunchStage(1, .skipped, detail: "Direct-to-PC mode")
                    setLaunchStage(2, .active, detail: "Uploading directly to \(profile.pcDirectHost)…")
                } else {
                    setLaunchStage(1, .active, detail: "Uploading to Mac mini relay (\(profile.relayHost))…")
                }

                let pushRes = try await worker.pushStaged(profileId: profileId, bundle: bundle) { [weak state = self] event in
                    Task { @MainActor [weak state] in
                        guard let state else { return }
                        switch event {
                        case .progress(_, let stage, let frac, let msg):
                            state.activeOperationLabel = msg
                            state.activeOperationProgress = 0.25 + frac * 0.50
                            if stage.lowercased().contains("pc") || stage.lowercased().contains("relay_to_pc") {
                                if !isDirect {
                                    state.setLaunchStage(1, .done, detail: "Uploaded to Mac mini")
                                }
                                state.setLaunchStage(2, .active, detail: msg)
                            } else if !isDirect {
                                state.setLaunchStage(1, .active, detail: msg)
                            } else {
                                state.setLaunchStage(2, .active, detail: msg)
                            }
                        case .log(_, let line):
                            state.launchLogs.append(line)
                        }
                    }
                }

                if !isDirect {
                    setLaunchStage(1, pushRes.uploadedToRelay ? .done : .failed, detail: pushRes.uploadedToRelay ? "Synced to Mac mini" : "Relay upload failed")
                }
                setLaunchStage(2, pushRes.uploadedToPc ? .done : .failed, detail: pushRes.remoteRawdataPath)
                appendLog("Remote rawdata synced: \(pushRes.remoteRawdataPath)")

                // Stage 4: Verify remote plan
                setLaunchStage(3, .active, detail: "Inspecting remote preprocess plan…")
                activeOperationLabel = "Verifying remote plan…"
                activeOperationProgress = 0.80
                let rPlan = try await worker.remotePlan(profileId: profileId, subjectId: bundle.subjectId)
                launchRemotePlan = rPlan
                let passSummary = rPlan.passes.map { "\($0.key) [\($0.correction)]" }.joined(separator: ", ")
                setLaunchStage(3, .done, detail: passSummary.isEmpty ? "\(rPlan.passes.count) passes" : passSummary)
                appendLog("Remote plan verified: \(rPlan.passes.count) pass(es).")

                // Stage 5: Launch job (optional)
                if launchPipeline {
                    setLaunchStage(4, .active, detail: "Starting pipeline on \(profile.pcHost)…")
                    activeOperationLabel = "Starting pipeline job…"
                    activeOperationProgress = 0.92
                    let startRes = try await worker.startJob(
                        profileId: profileId,
                        subjectId: bundle.subjectId,
                        lesionMode: selectedLesionMode,
                        fast: isFast,
                        reusePreproc: reuseP,
                        reuseQc: reuseQ,
                        totalThreads: threads,
                        totalMemMb: memMb
                    )
                    let pidText = startRes.pid.map { "PID \($0)" } ?? "started"
                    setLaunchStage(4, .done, detail: "\(pidText) — \(startRes.message)")
                    appendLog("Pipeline started for sub-\(bundle.subjectId): \(startRes.message)")
                    showBanner("Pipeline launched for sub-\(bundle.subjectId) (\(pidText)).")
                } else {
                    setLaunchStage(4, .skipped, detail: "Stage & upload only")
                    showBanner("Staged and uploaded sub-\(bundle.subjectId).")
                }

                launchCompleted = true
                activeOperationProgress = 1.0
                await refreshSubjects()
                selectedSubjectId = bundle.subjectId
            } catch is CancellationError {
                launchError = "Operation cancelled."
                markActiveStageFailed("Cancelled")
                showBanner("Operation cancelled.", isError: true)
            } catch {
                launchError = error.localizedDescription
                markActiveStageFailed(error.localizedDescription)
                appendLog("ERROR: \(error.localizedDescription)")
                showBanner("Launch failed: \(error.localizedDescription)", isError: true)
            }
        }
    }

    public func cancelLaunchExecution() {
        launchTask?.cancel()
    }

    private func setLaunchStage(_ index: Int, _ state: StageState, detail: String) {
        guard launchStages.indices.contains(index) else { return }
        launchStages[index].state = state
        launchStages[index].detail = detail
    }

    private func markActiveStageFailed(_ detail: String) {
        if let idx = launchStages.firstIndex(where: { $0.state == .active }) {
            launchStages[idx].state = .failed
            launchStages[idx].detail = detail
        }
    }

    // MARK: - Dashboard

    public func refreshSubjects(silent: Bool = false) async {
        guard !activeProfileId.isEmpty else { return }
        if !silent { isLoadingSubjects = true }
        defer { if !silent { isLoadingSubjects = false } }
        do {
            let res = try await worker.listSubjects(profileId: activeProfileId)
            subjects = res.subjects
            if let current = selectedSubjectId, !subjects.contains(where: { $0.subjectId == current }) {
                selectedSubjectId = subjects.first?.subjectId
            } else if selectedSubjectId == nil {
                selectedSubjectId = subjects.first?.subjectId
            }
            if let selected = selectedSubject {
                await refreshLogTail(subjectId: selected.subjectId, silent: true)
            }
        } catch {
            if !silent {
                showBanner("Failed to list subjects: \(error.localizedDescription)", isError: true)
            }
        }
    }

    public func selectSubject(_ subjectId: String?) {
        selectedSubjectId = subjectId
        selectedRemotePlan = nil
        logLines = []
        logTotalBytes = 0
        guard let subjectId else { return }
        Task {
            await refreshLogTail(subjectId: subjectId, silent: false)
            await loadRemotePlan(subjectId: subjectId, silent: true)
        }
    }

    public func refreshLogTail(subjectId: String, lines: Int = 250, silent: Bool = false) async {
        guard !activeProfileId.isEmpty else { return }
        if !silent { isLoadingLog = true }
        defer { if !silent { isLoadingLog = false } }
        do {
            let res = try await worker.tailLog(profileId: activeProfileId, subjectId: subjectId, lines: lines)
            if selectedSubjectId == subjectId {
                logLines = res.lines
                logTotalBytes = res.totalBytes
            }
        } catch {
            if !silent {
                showBanner("Failed to read log: \(error.localizedDescription)", isError: true)
            }
        }
    }

    public func loadRemotePlan(subjectId: String, silent: Bool = false) async {
        guard !activeProfileId.isEmpty else { return }
        if !silent { isLoadingRemotePlan = true }
        defer { if !silent { isLoadingRemotePlan = false } }
        do {
            let plan = try await worker.remotePlan(profileId: activeProfileId, subjectId: subjectId)
            if selectedSubjectId == subjectId {
                selectedRemotePlan = plan
            }
        } catch {
            if !silent {
                showBanner("Failed to fetch remote plan: \(error.localizedDescription)", isError: true)
            }
        }
    }

    public func startOrRerunJob(
        subjectId: String,
        lesionMode: LesionMode,
        fast: Bool,
        reusePreproc: Bool,
        reuseQc: Bool,
        totalThreads: Int? = nil,
        totalMemMb: Int? = nil
    ) async {
        guard !activeProfileId.isEmpty else { return }
        isMutatingJob = true
        defer { isMutatingJob = false }
        do {
            let res = try await worker.startJob(
                profileId: activeProfileId,
                subjectId: subjectId,
                lesionMode: lesionMode.rawValue,
                fast: fast,
                reusePreproc: reusePreproc,
                reuseQc: reuseQc,
                totalThreads: totalThreads,
                totalMemMb: totalMemMb
            )
            showBanner("Started sub-\(subjectId): \(res.message)")
            await refreshSubjects()
            await refreshLogTail(subjectId: subjectId, silent: true)
        } catch {
            showBanner("Failed to start job: \(error.localizedDescription)", isError: true)
        }
    }

    public func stopJob(subjectId: String) async {
        guard !activeProfileId.isEmpty else { return }
        isMutatingJob = true
        defer { isMutatingJob = false }
        do {
            let res = try await worker.stopJob(profileId: activeProfileId, subjectId: subjectId)
            showBanner(res.message.isEmpty ? "Stopped job for sub-\(subjectId)." : res.message)
            await refreshSubjects()
        } catch {
            showBanner("Failed to stop job: \(error.localizedDescription)", isError: true)
        }
    }

    public func uploadReviewedLesion(subjectId: String, maskPath: String) async {
        guard !activeProfileId.isEmpty else { return }
        isUploadingLesion = true
        activeOperationLabel = "Uploading reviewed lesion mask for sub-\(subjectId)…"
        activeOperationProgress = 0.1
        defer {
            isUploadingLesion = false
            activeOperationLabel = nil
            activeOperationProgress = nil
        }
        do {
            let res = try await worker.uploadReviewedLesion(
                profileId: activeProfileId,
                subjectId: subjectId,
                maskPath: maskPath
            ) { [weak self] event in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    switch event {
                    case .progress(_, _, let frac, let msg):
                        self.activeOperationLabel = msg
                        self.activeOperationProgress = frac
                    case .log(_, let line):
                        self.dashboardLogs.append(line)
                    }
                }
            }
            showBanner("Uploaded reviewed lesion mask for sub-\(subjectId) (sha256: \(res.sha256.prefix(12))…).")
            await refreshSubjects()
            await loadRemotePlan(subjectId: subjectId, silent: true)
        } catch {
            showBanner("Lesion mask upload failed: \(error.localizedDescription)", isError: true)
        }
    }

    public func syncResults(subjectId: String) async {
        guard !activeProfileId.isEmpty else { return }
        isSyncing = true
        dashboardLogs = []
        activeOperationLabel = subjectId.isEmpty ? "Syncing results to MacBook…" : "Syncing sub-\(subjectId) to MacBook…"
        activeOperationProgress = 0.1
        defer {
            isSyncing = false
            activeOperationLabel = nil
            activeOperationProgress = nil
        }
        do {
            let res = try await worker.syncResults(profileId: activeProfileId, subjectId: subjectId) { [weak self] event in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    switch event {
                    case .progress(_, _, let frac, let msg):
                        self.activeOperationLabel = msg
                        self.activeOperationProgress = frac
                    case .log(_, let line):
                        self.dashboardLogs.append(line)
                    }
                }
            }
            showBanner("Synced derivatives locally to \(res.localDerivativesDir).")
            await refreshSubjects()
        } catch {
            showBanner("Sync failed: \(error.localizedDescription)", isError: true)
        }
    }

    private func startPollingLoop() {
        pollTask?.cancel()
        pollTask = Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(10))
                guard !Task.isCancelled else { break }
                let hasRunning = subjects.contains(where: { $0.state == "RUNNING" })
                if hasRunning {
                    await refreshSubjects(silent: true)
                    if followLogTail, let sel = selectedSubject, sel.state == "RUNNING" {
                        await refreshLogTail(subjectId: sel.subjectId, silent: true)
                    }
                }
            }
        }
    }

    // MARK: - Handoff Actions

    public func openInViewer(subject: SubjectStatus? = nil) {
        let appPathRaw = activeProfile?.viewerAppPath ?? "/Applications/fMRIViewer.app"
        let appPath = ((appPathRaw.isEmpty ? "/Applications/fMRIViewer.app" : appPathRaw) as NSString).expandingTildeInPath
        let fm = FileManager.default
        guard fm.fileExists(atPath: appPath) else {
            showBanner("fMRIViewer.app not found at \(appPath). Check Settings & Profiles.", isError: true)
            return
        }

        let rawDerivs = activeProfile?.localDerivativesDir ?? "~/Documents/fMRI/derivatives"
        let derivsDir = (rawDerivs as NSString).expandingTildeInPath
        guard Self.directoryHasSubject(derivsDir, fileManager: fm) else {
            showBanner("Sync results to this Mac first before opening fMRIViewer.", isError: true)
            return
        }

        let appURL = URL(fileURLWithPath: appPath).standardizedFileURL
        let isViewerRunning = NSWorkspace.shared.runningApplications.contains { running in
            running.bundleURL?.standardizedFileURL == appURL
        }
        let config = NSWorkspace.OpenConfiguration()
        config.activates = true
        config.environment = ["FMRI_DERIVATIVES": derivsDir]
        // Only spawn a new instance when fMRIViewer is already running so the active
        // profile's FMRI_DERIVATIVES environment variable takes effect cleanly.
        config.createsNewApplicationInstance = isViewerRunning

        NSWorkspace.shared.openApplication(at: appURL, configuration: config) { [weak self] _, error in
            if let error {
                Task { @MainActor [weak self] in
                    self?.showBanner("Could not open fMRIViewer.app: \(error.localizedDescription)", isError: true)
                }
            }
        }
    }

    internal static func directoryHasSubject(_ dirPath: String, fileManager: FileManager = .default) -> Bool {
        var isDir: ObjCBool = false
        guard fileManager.fileExists(atPath: dirPath, isDirectory: &isDir), isDir.boolValue else {
            return false
        }
        let rootURL = URL(fileURLWithPath: dirPath, isDirectory: true)
        guard let topEntries = try? fileManager.contentsOfDirectory(
            at: rootURL,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return false
        }
        for entry in topEntries {
            guard (try? entry.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else { continue }
            if entry.lastPathComponent.hasPrefix("sub-") {
                return true
            }
            if let nested = try? fileManager.contentsOfDirectory(
                at: entry,
                includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]
            ) {
                for sub in nested {
                    if sub.lastPathComponent.hasPrefix("sub-"),
                       (try? sub.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
                    {
                        return true
                    }
                }
            }
        }
        return false
    }

    public func openHTMLReport(subject: SubjectStatus) {
        let candidate = !subject.localReportPath.isEmpty ? subject.localReportPath : subject.localViewerPath
        guard !candidate.isEmpty else {
            showBanner("No local HTML report found for sub-\(subject.subjectId). Sync results to MBP first.", isError: true)
            return
        }
        let expanded = (candidate as NSString).expandingTildeInPath
        guard FileManager.default.fileExists(atPath: expanded) else {
            showBanner("Report file does not exist at \(expanded).", isError: true)
            return
        }
        NSWorkspace.shared.open(URL(fileURLWithPath: expanded))
    }

    public func revealInFinder(subject: SubjectStatus) {
        let fm = FileManager.default
        let derivsRoot = ((activeProfile?.localDerivativesDir ?? "") as NSString).expandingTildeInPath
        let candidates = [
            subject.localReportPath,
            subject.localViewerPath,
            derivsRoot.isEmpty ? "" : (derivsRoot as NSString).appendingPathComponent("firstlevel/sub-\(subject.subjectId)"),
            derivsRoot,
        ].map { ($0 as NSString).expandingTildeInPath }

        if let existing = candidates.first(where: { !$0.isEmpty && fm.fileExists(atPath: $0) }) {
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: existing)])
        } else {
            showBanner("No local files found for sub-\(subject.subjectId) yet. Run Sync to MBP first.", isError: true)
        }
    }

    public func revealPathInFinder(_ path: String) {
        let expanded = (path as NSString).expandingTildeInPath
        guard !expanded.isEmpty, FileManager.default.fileExists(atPath: expanded) else {
            showBanner("Path does not exist: \(expanded)", isError: true)
            return
        }
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: expanded)])
    }

    // MARK: - Helpers

    public static func todayISO() -> String {
        let fmt = DateFormatter()
        fmt.calendar = Calendar(identifier: .gregorian)
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.dateFormat = "yyyy-MM-dd"
        return fmt.string(from: Date())
    }

    public static func initialLaunchStages(isDirect: Bool = false, launchPipeline: Bool = true) -> [LaunchStageItem] {
        [
            LaunchStageItem(id: 0, title: "Stage BIDS locally", state: .pending, detail: "Convert, copy events & run local preflight"),
            LaunchStageItem(id: 1, title: "Upload to Mac mini", state: isDirect ? .skipped : .pending, detail: isDirect ? "Direct-to-PC mode" : "Rsync staged bundle to relay"),
            LaunchStageItem(id: 2, title: "Relay to molinpc", state: .pending, detail: "Sync rawdata, sourcedata & lesion mask to PC"),
            LaunchStageItem(id: 3, title: "Verify remote plan", state: .pending, detail: "Run preprocess.py --plan on PC"),
            LaunchStageItem(id: 4, title: "Launch pipeline job", state: launchPipeline ? .pending : .skipped, detail: launchPipeline ? "Start process_subject.sh on PC" : "Stage & upload only"),
        ]
    }
}
