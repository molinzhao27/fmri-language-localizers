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

public enum BannerStyle: Equatable, Sendable {
    case success
    case warning
    case error
}

/// A question the engine asked by refusing a command. The user's answer decides whether the command is repeated.
public struct ConfirmationRequest: Identifiable, Equatable, Sendable {
    public let id = UUID()
    public let title: String
    public let message: String
    public let confirmLabel: String
}

/// Everything an inspection depends on. A plan is only valid for the inputs it was made from.
struct InspectionInputs: Equatable, Sendable {
    var mode: IngestInputMode
    var dicomPaths: [String]
    var behaviorPath: String
    var bidsPath: String
    var subjectId: String
    var sessionId: String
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
    public var bannerStyle: BannerStyle = .success
    /// Questions waiting for an answer; the first one is shown.
    public private(set) var confirmations: [ConfirmationRequest] = []
    @ObservationIgnored private var confirmationReplies: [UUID: CheckedContinuation<Bool, Never>] = [:]
    public var activeOperationLabel: String?
    public var activeOperationProgress: Double?

    // Ingest Wizard state. Text fields hold only what the user typed; what the inspection found stays in the plan, so
    // that nothing of one participant is carried over to the next.
    public var ingestStep: Int = 1
    public var ingestMode: IngestInputMode = .rawDicom { didSet { inspectionInputsChanged() } }
    public var dicomPaths: [String] = [] { didSet { inspectionInputsChanged() } }
    public var behaviorPath: String = "" { didSet { inspectionInputsChanged() } }
    public var bidsPath: String = "" { didSet { inspectionInputsChanged() } }
    public var subjectIdInput: String = "" { didSet { inspectionInputsChanged() } }
    public var sessionIdInput: String = "" { didSet { inspectionInputsChanged() } }
    public var lesionMaskPath: String = "" {
        didSet {
            guard lesionMaskPath != oldValue, ingestPlan != nil else { return }
            lesionMode = defaultLesionMode()
            metadataChanged()
        }
    }
    public var populationInput: String = "stroke" { didSet { if populationInput != oldValue { metadataChanged() } } }
    public var acqDateInput: String = "" { didSet { if acqDateInput != oldValue { metadataChanged() } } }
    public var responseHandInput: String = "n/a" { didSet { if responseHandInput != oldValue { metadataChanged() } } }
    public var notesInput: String = "" { didSet { if notesInput != oldValue { metadataChanged() } } }
    public var populationUserEdited: Bool = false
    public var responseHandUserEdited: Bool = false

    public var ingestPlan: IngestPlan?
    /// The plan was edited and the engine has not checked it since, so its `canStage` is out of date.
    public private(set) var planNeedsRevalidation: Bool = false
    private var inspectedInputs: InspectionInputs?
    private var detectedAcqDate: String = ""
    private var detectedNotes: String = ""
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
    /// Time for a start command that was cut off to take effect on the PC, before asking the PC about it.
    @ObservationIgnored var startCheckDelay: Duration = .seconds(3)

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
        showBanner(message, style: isError ? .error : .success, autoDismiss: autoDismiss)
    }

    public func showBanner(_ message: String, style: BannerStyle, autoDismiss: Bool = true) {
        bannerMessage = message
        bannerStyle = style
        bannerClearTask?.cancel()
        if autoDismiss && style == .success {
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

    // MARK: - Confirmations

    /// Ask the user and wait. Cancelling the task that asks counts as a no.
    public func confirm(_ request: ConfirmationRequest) async -> Bool {
        await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                guard !Task.isCancelled else { return continuation.resume(returning: false) }
                confirmationReplies[request.id] = continuation
                confirmations.append(request)
            }
        } onCancel: {
            Task { @MainActor in self.answer(request, false) }
        }
    }

    public func answer(_ request: ConfirmationRequest, _ yes: Bool) {
        confirmations.removeAll { $0.id == request.id }
        confirmationReplies.removeValue(forKey: request.id)?.resume(returning: yes)
    }

    /// Run a command that the engine may refuse with a question, and repeat it with what the user agreed to.
    /// Returns nil if the user said no.
    private func asking<T: Sendable>(
        _ questions: [String: (title: String, confirmLabel: String)],
        _ command: (_ agreed: Set<String>) async throws -> T
    ) async throws -> T? {
        var agreed: Set<String> = []
        while true {
            do {
                return try await command(agreed)
            } catch let error as WorkerError {
                guard let question = questions[error.code], !agreed.contains(error.code) else { throw error }
                let details = (error.detail ?? "").split(separator: "\n").prefix(14).joined(separator: "\n")
                let request = ConfirmationRequest(
                    title: question.title,
                    message: error.message + (details.isEmpty ? "" : "\n\n\(details)"),
                    confirmLabel: question.confirmLabel
                )
                guard await confirm(request) else {
                    try Task.checkCancellation()
                    return nil
                }
                agreed.insert(error.code)
            }
        }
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
        // The profile says where data go, not who was scanned: a population that was chosen or inspected stays.
        if !populationUserEdited && ingestPlan == nil { populationInput = profile.defaultPopulation }
        lesionMode = defaultLesionMode()
        customThreads = profile.totalThreads
        customMemMb = profile.totalMemMb
    }

    public func resetWizard() {
        launchTask?.cancel()
        discardPlan()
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
        inspectLogs = []
        isExecutingLaunch = false
        fastMode = false
        reusePreproc = false
        reuseQc = false
        useCustomResources = false
        if let profile = activeProfile {
            applyProfileDefaultsToWizard(profile)
        }
        selectedSection = .ingest
    }

    private var inspectionInputs: InspectionInputs {
        InspectionInputs(
            mode: ingestMode,
            dicomPaths: dicomPaths,
            behaviorPath: behaviorPath,
            bidsPath: bidsPath,
            subjectId: subjectIdInput.trimmingCharacters(in: .whitespacesAndNewlines),
            sessionId: sessionIdInput.trimmingCharacters(in: .whitespacesAndNewlines)
        )
    }

    /// A plan made from other scans, logs or IDs must not be staged, so drop it and start over at step 1.
    private func inspectionInputsChanged() {
        if ingestPlan != nil && inspectionInputs != inspectedInputs {
            discardPlan()
        }
    }

    /// Metadata that only goes along with the scans: check the plan again, without a new inspection.
    private func metadataChanged() {
        if ingestPlan != nil {
            scheduleRevalidate()
        }
    }

    /// Forget the plan, everything read from its scans, and the upload made from it.
    private func discardPlan() {
        revalidateTask?.cancel()
        revalidationGeneration += 1
        isRevalidating = false
        planNeedsRevalidation = false
        ingestPlan = nil
        inspectedInputs = nil
        detectedAcqDate = ""
        detectedNotes = ""
        if !populationUserEdited {
            populationInput = activeProfile?.defaultPopulation ?? "stroke"
        }
        if !responseHandUserEdited {
            responseHandInput = "n/a"
        }
        ingestStep = 1
        stagedBundle = nil
        launchRemotePlan = nil
        launchLogs = []
        launchStages = Self.initialLaunchStages()
        launchCompleted = false
        launchError = nil
    }

    /// The plan passed its checks in its current form.
    public var canStagePlan: Bool {
        ingestPlan?.canStage == true && !planNeedsRevalidation
    }

    private func defaultLesionMode() -> LesionMode {
        let population = ingestPlan?.population ?? populationInput
        if !lesionMaskPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return .reuse }
        let wanted = population == "stroke" || (activeProfile?.defaultLesion == true && population != "nnc")
        return wanted ? .auto : .none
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
        discardPlan()
        isInspecting = true
        inspectLogs = []
        activeOperationLabel = ingestMode == .rawDicom ? "Inspecting DICOMs & Stim-PC…" : "Inspecting BIDS folder…"
        activeOperationProgress = 0.05

        let inputs = inspectionInputs
        let mode = inputs.mode
        let subj = inputs.subjectId
        let ses = inputs.sessionId
        let pop = populationInput
        let hand = responseHandInput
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
                        dicomPaths: inputs.dicomPaths,
                        behaviorPath: inputs.behaviorPath,
                        subjectId: subj,
                        sessionId: ses,
                        population: pop,
                        responseHand: hand,
                        dcm2niixPath: dcm2niix,
                        onEvent: onEvent
                    )
                } else {
                    plan = try await worker.inspectBids(
                        bidsPath: inputs.bidsPath,
                        subjectId: subj,
                        sessionId: ses,
                        population: pop,
                        responseHand: hand,
                        onEvent: onEvent
                    )
                }

                detectedAcqDate = plan.acqDate
                detectedNotes = plan.notes
                // A pre-BIDS folder can say more than the pickers' defaults.
                if mode == .preBids {
                    if !populationUserEdited { populationInput = plan.population }
                    if !responseHandUserEdited { responseHandInput = plan.responseHand }
                }
                // Values typed in step 1 win over the detected ones.
                let found = plan
                if !subj.isEmpty { plan.subjectId = subj }
                if !ses.isEmpty { plan.sessionId = ses }
                applyMetadata(to: &plan)
                if plan != found {
                    activeOperationLabel = "Validating plan & lesion mask…"
                    plan = try await worker.revalidatePlan(plan)
                }

                guard inspectionInputs == inputs else {
                    showBanner("The inputs changed during the inspection. Inspect them again.", style: .warning)
                    return
                }
                // Metadata typed while the engine was busy had no plan to go into yet.
                let checked = plan
                applyMetadata(to: &plan)
                ingestPlan = plan
                inspectedInputs = inputs
                lesionMode = defaultLesionMode()
                ingestStep = 2
                if plan != checked { scheduleRevalidate() }
            } catch {
                showBanner("Inspection failed: \(error.localizedDescription)", isError: true)
            }
        }
    }

    /// Write the metadata fields into a plan. An empty text field means the detected value.
    private func applyMetadata(to plan: inout IngestPlan) {
        let acq = acqDateInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let notes = notesInput.trimmingCharacters(in: .whitespacesAndNewlines)
        plan.population = populationInput
        plan.responseHand = responseHandInput
        plan.acqDate = acq.isEmpty ? detectedAcqDate : acq
        plan.notes = notes.isEmpty ? detectedNotes : notes
        plan.lesionMaskPath = lesionMaskPath.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Change the plan in step 2. It cannot be staged until the engine has checked it again.
    public func editPlan(_ change: (inout IngestPlan) -> Void) {
        guard var plan = ingestPlan else { return }
        change(&plan)
        ingestPlan = plan
        scheduleRevalidate()
    }

    /// Correct the IDs in step 2. They count as typed, but the scans are the same, so no new inspection is needed.
    public func setPlanIdentity(subjectId: String? = nil, sessionId: String? = nil) {
        guard var inputs = inspectedInputs else { return }
        if let subjectId { inputs.subjectId = subjectId.trimmingCharacters(in: .whitespacesAndNewlines) }
        if let sessionId { inputs.sessionId = sessionId.trimmingCharacters(in: .whitespacesAndNewlines) }
        inspectedInputs = inputs
        if let subjectId { subjectIdInput = subjectId }
        if let sessionId { sessionIdInput = sessionId }
        editPlan {
            if let subjectId { $0.subjectId = subjectId }
            if let sessionId { $0.sessionId = sessionId }
        }
    }

    public func setIssue(_ issue: PlanIssue, confirmed: Bool) {
        guard issue.overridable, !issue.isWarning else { return }
        editPlan {
            $0.confirmedIssueIds.removeAll { $0 == issue.id }
            if confirmed { $0.confirmedIssueIds.append(issue.id) }
        }
    }

    public func setOnsetCorrection(seriesId: String, _ apply: Bool) {
        editPlan {
            guard let i = $0.series.firstIndex(where: { $0.id == seriesId }) else { return }
            $0.series[i].applyOnsetCorrection = apply
        }
    }

    public func scheduleRevalidate() {
        planNeedsRevalidation = true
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
        planNeedsRevalidation = true
        revalidationGeneration += 1
        let gen = revalidationGeneration
        applyMetadata(to: &plan)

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
            planNeedsRevalidation = false
        } catch is CancellationError {
            return
        } catch {
            guard gen == revalidationGeneration else { return }
            showBanner("Revalidation failed: \(error.localizedDescription)", isError: true)
        }
    }

    public func executeStageRelayAndLaunch(launchPipeline: Bool) {
        guard !isExecutingLaunch, canStagePlan, let plan = ingestPlan, let profile = activeProfile else { return }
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
                for warning in bundle.preflight.warnings { appendLog("WARNING: \(warning)") }

                // Stage 2 & 3: Upload to Mac mini + Relay to molinpc
                if isDirect {
                    setLaunchStage(1, .skipped, detail: "Direct-to-PC mode")
                    setLaunchStage(2, .active, detail: "Uploading directly to \(profile.pcDirectHost)…")
                } else {
                    setLaunchStage(1, .active, detail: "Uploading to Mac mini relay (\(profile.relayHost))…")
                }

                let onPushEvent: @Sendable (WorkerEvent) -> Void = { [weak state = self] event in
                    Task { @MainActor [weak state] in
                        guard let state else { return }
                        switch event {
                        case .progress(_, let stage, let frac, let msg):
                            state.activeOperationLabel = msg
                            state.activeOperationProgress = 0.25 + frac * 0.50
                            state.showPushProgress(stage: stage, message: msg, isDirect: isDirect)
                        case .log(_, let line):
                            state.launchLogs.append(line)
                        }
                    }
                }
                let ids = "sub-\(bundle.subjectId), ses-\(bundle.sessionId)"
                let push = try await asking([
                    "CONFIRM_NEW_SESSION": ("Add a session to an existing participant? (\(ids))", "Add Session"),
                    "EXISTING_DATA": ("Replace the stored scans of \(ids)?", "Replace Stored Session"),
                ]) { agreed in
                    try await self.worker.pushStaged(
                        profileId: profileId,
                        bundle: bundle,
                        confirmNewSession: agreed.contains("CONFIRM_NEW_SESSION"),
                        overwriteExisting: agreed.contains("EXISTING_DATA"),
                        onEvent: onPushEvent
                    )
                }
                guard let pushRes = push else {
                    launchError = "Not uploaded. Nothing on the Mac mini or the PC was changed."
                    markActiveStageFailed("Not uploaded")
                    showBanner("\(ids) was not uploaded. Nothing on the Mac mini or the PC was changed.", style: .warning)
                    return
                }
                for folder in pushRes.replacedDirs { appendLog("The replaced session was kept: \(folder)") }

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
                for warning in rPlan.warnings { appendLog("WARNING: \(warning)") }

                // Stage 5: Launch job (optional)
                if launchPipeline {
                    setLaunchStage(4, .active, detail: "Starting pipeline on \(profile.pcHost)…")
                    activeOperationLabel = "Starting pipeline job…"
                    activeOperationProgress = 0.92
                    let outcome = await start(
                        profileId: profileId,
                        subjectId: bundle.subjectId,
                        lesionMode: selectedLesionMode,
                        fast: isFast,
                        reusePreproc: reuseP,
                        reuseQc: reuseQ,
                        totalThreads: threads,
                        totalMemMb: memMb
                    )
                    let stage: StageState = outcome.isRunning ? .done : (outcome.style == .warning ? .skipped : .failed)
                    setLaunchStage(4, stage, detail: outcome.message)
                    appendLog(outcome.message)
                    showBanner(outcome.message, style: outcome.style)
                    if outcome.style == .error { launchError = outcome.message }
                } else {
                    setLaunchStage(4, .skipped, detail: "Stage & upload only")
                    showBanner("Staged and uploaded sub-\(bundle.subjectId).")
                }

                launchCompleted = launchError == nil
                activeOperationProgress = 1.0
                // In a task of its own, because a cancelled one cannot ask the PC anything.
                await Task { await refreshSubjects(silent: true) }.value
                selectedSubjectId = bundle.subjectId
            } catch is CancellationError {
                let uploading = launchStages[1].state == .active || launchStages[2].state == .active
                let text = uploading ? "Cancelled during the upload. Uploading the same scans again continues it." : "Operation cancelled."
                launchError = text
                markActiveStageFailed("Cancelled")
                showBanner(text, isError: true)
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

    /// Progress is delivered separately from the result, so it can arrive after a stage was already closed.
    func showPushProgress(stage: String, message: String, isDirect: Bool) {
        let toRelay = !isDirect && ["push_check", "push_relay"].contains(stage)
        if !isDirect && !toRelay && launchStages[1].state == .active {
            setLaunchStage(1, .done, detail: "Uploaded to Mac mini")
        }
        let index = toRelay ? 1 : 2
        if [.pending, .active].contains(launchStages[index].state) {
            setLaunchStage(index, .active, detail: message)
        }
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

    /// Start a run and say what came of it, also when the app stopped waiting for the answer.
    private func start(
        profileId: String,
        subjectId: String,
        lesionMode: String,
        fast: Bool,
        reusePreproc: Bool,
        reuseQc: Bool,
        totalThreads: Int?,
        totalMemMb: Int?
    ) async -> (isRunning: Bool, style: BannerStyle, message: String) {
        let reason: String
        do {
            let result = try await asking([
                "OTHER_JOB_RUNNING": ("Start sub-\(subjectId) while another run is active?", "Start Anyway"),
            ]) { agreed in
                try await self.worker.startJob(
                    profileId: profileId,
                    subjectId: subjectId,
                    lesionMode: lesionMode,
                    fast: fast,
                    reusePreproc: reusePreproc,
                    reuseQc: reuseQc,
                    totalThreads: totalThreads,
                    totalMemMb: totalMemMb,
                    allowConcurrent: agreed.contains("OTHER_JOB_RUNNING")
                )
            }
            guard let result else { return (false, .warning, "sub-\(subjectId) was not started.") }
            return (true, .success, "Started sub-\(subjectId): \(result.message)")
        } catch let error as WorkerError where ["VALIDATION_ERROR", "CONFLICT_ERROR", "CONFIG_ERROR"].contains(error.code) {
            return (false, .error, "sub-\(subjectId) was not started: \(error.localizedDescription)")
        } catch is CancellationError {
            reason = "The start of sub-\(subjectId) was cancelled"
        } catch {
            reason = "Starting sub-\(subjectId) failed (\(error.localizedDescription))"
        }
        // The command may have reached the PC all the same. A new task, because this one may be cancelled.
        let status = await Task {
            try? await Task.sleep(for: startCheckDelay)
            return try? await worker.jobStatus(profileId: profileId, subjectId: subjectId)
        }.value
        guard let status else {
            return (false, .error, "\(reason), and the PC did not say whether it is running. Refresh the list before starting it again.")
        }
        if status.state == "RUNNING" {
            return (true, .warning, "\(reason), but it is running on the PC. Use Stop to end it.")
        }
        return (false, .error, "\(reason). It is not running on the PC.")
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
        let outcome = await start(
            profileId: activeProfileId,
            subjectId: subjectId,
            lesionMode: lesionMode.rawValue,
            fast: fast,
            reusePreproc: reusePreproc,
            reuseQc: reuseQc,
            totalThreads: totalThreads,
            totalMemMb: totalMemMb
        )
        showBanner(outcome.message, style: outcome.style)
        await refreshSubjects(silent: true)
        await refreshLogTail(subjectId: subjectId, silent: true)
    }

    public func stopJob(subjectId: String) async {
        guard !activeProfileId.isEmpty else { return }
        isMutatingJob = true
        defer { isMutatingJob = false }
        do {
            let res = try await worker.stopJob(profileId: activeProfileId, subjectId: subjectId)
            showBanner(res.message.isEmpty ? "Stopped job for sub-\(subjectId)." : res.message, style: res.stopped ? .success : .warning)
            await refreshSubjects(silent: true)
        } catch {
            showBanner("Failed to stop job: \(error.localizedDescription)", isError: true)
        }
    }

    public func uploadReviewedLesion(subjectId: String, maskPath: String) async {
        guard !activeProfileId.isEmpty else { return }
        isUploadingLesion = true
        dashboardLogs = []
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
            let done = "Uploaded reviewed lesion mask for sub-\(subjectId) (sha256: \(res.sha256.prefix(12))…)."
            if res.metricsUpdated && res.warnings.isEmpty {
                showBanner(done)
            } else {
                let why = res.warnings.isEmpty
                    ? "Its volume and QC image could not be refreshed and still describe the previous mask."
                    : res.warnings.joined(separator: " ")
                showBanner("\(done) \(why)", style: .warning)
            }
            await refreshSubjects(silent: true)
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
            let profileId = activeProfileId
            let onEvent: @Sendable (WorkerEvent) -> Void = { [weak self] event in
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
            let synced = try await asking([
                "SUBJECT_RUNNING": ("Sync while the pipeline is running?", "Sync Anyway"),
            ]) { agreed in
                try await self.worker.syncResults(
                    profileId: profileId,
                    subjectId: subjectId,
                    allowRunning: agreed.contains("SUBJECT_RUNNING"),
                    onEvent: onEvent
                )
            }
            guard let res = synced else {
                showBanner("Not synced. Nothing on this Mac was changed.", style: .warning)
                return
            }
            var parts = ["Synced derivatives locally to \(res.localDerivativesDir)."]
            for m in res.machines {
                if m.replaced > 0 { parts.append("\(m.machine): \(m.replaced) replaced, earlier versions in \(m.backupDir).") }
                if m.keptNewer > 0 { parts.append("\(m.machine): \(m.keptNewer) newer kept.") }
            }
            parts += res.warnings
            showBanner(parts.joined(separator: " "), style: res.warnings.isEmpty ? .success : .warning)
            await refreshSubjects(silent: true)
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
