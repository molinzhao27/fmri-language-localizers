// Data models matching pipeline/docs/engine_contract.md 1:1.

import Foundation

public enum PipelineConstants {
    public static let knownTasks: [String] = [
        "readinglocalizer",
        "auditorylocalizer",
        "almsemanticvisual",
        "almrhymevisual",
        "almsentencecompletion",
        "almwordgeneration",
        "production",
        "syllableseq",
    ]

    public static let allTaskChoices: [String] = [""] + knownTasks + ["hcprest"]

    public static let modalities: [String] = [
        "T1w",
        "T2w",
        "fmap_task",
        "fmap_hcp",
        "bold_task",
        "bold_rest",
        "ignore",
    ]

    public static let populations: [String] = ["stroke", "nnc", "als", "other"]
    public static let responseHands: [String] = ["n/a", "right", "left"]

    public static let pipelineSteps: [String] = [
        "MRIQC",
        "Lesion",
        "fMRIPrep",
        "Events",
        "GLMs & Rest",
        "Validation/GLS",
        "Surface & Report",
    ]

    public static func modalityDisplayName(_ modality: String) -> String {
        switch modality {
        case "T1w": "T1w"
        case "T2w": "T2w"
        case "fmap_task": "fmap (Task)"
        case "fmap_hcp": "fmap (HCP Rest)"
        case "bold_task": "BOLD (Task)"
        case "bold_rest": "BOLD (Rest)"
        case "ignore": "Ignore"
        default: modality
        }
    }

    public static func populationDisplayName(_ pop: String) -> String {
        switch pop {
        case "stroke": "Stroke"
        case "nnc": "Control (NNC)"
        case "als": "ALS"
        case "other": "Other"
        default: pop.uppercased()
        }
    }
}

// MARK: - DatasetProfile

public struct DatasetProfile: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var name: String
    public var defaultPopulation: String
    public var defaultLesion: Bool
    public var transportMode: String
    public var relayHost: String
    public var relayUser: String
    public var relayRoot: String
    public var relayCodeDir: String
    public var pcHost: String
    public var pcDirectHost: String
    public var pcUser: String
    public var pcProjectRoot: String
    public var pcSoftwareRoot: String
    public var pcCodeDir: String
    public var localDerivativesDir: String
    public var localStagingDir: String
    public var dcm2niixPath: String
    public var viewerAppPath: String
    public var totalThreads: Int
    public var totalMemMb: Int

    public init(
        id: String,
        name: String,
        defaultPopulation: String = "stroke",
        defaultLesion: Bool = true,
        transportMode: String = "relay",
        relayHost: String = "100.112.173.61",
        relayUser: String = "molin",
        relayRoot: String = "/Users/molin/fmri-datasets/patients",
        relayCodeDir: String = "/Users/molin/.t3/projects/fmri/code",
        pcHost: String = "molinpc-lan",
        pcDirectHost: String = "molinpc",
        pcUser: String = "molin",
        pcProjectRoot: String = "/mnt/bigd/patients",
        pcSoftwareRoot: String = "/mnt/bigd/fMRI",
        pcCodeDir: String = "/mnt/bigd/fMRI/code",
        localDerivativesDir: String = "~/Documents/fMRI/derivatives-patients",
        localStagingDir: String = "~/Library/Caches/fMRIPipeline/staging",
        dcm2niixPath: String = "",
        viewerAppPath: String = "/Applications/fMRIViewer.app",
        totalThreads: Int = 16,
        totalMemMb: Int = 28000
    ) {
        self.id = id
        self.name = name
        self.defaultPopulation = defaultPopulation
        self.defaultLesion = defaultLesion
        self.transportMode = transportMode
        self.relayHost = relayHost
        self.relayUser = relayUser
        self.relayRoot = relayRoot
        self.relayCodeDir = relayCodeDir
        self.pcHost = pcHost
        self.pcDirectHost = pcDirectHost
        self.pcUser = pcUser
        self.pcProjectRoot = pcProjectRoot
        self.pcSoftwareRoot = pcSoftwareRoot
        self.pcCodeDir = pcCodeDir
        self.localDerivativesDir = localDerivativesDir
        self.localStagingDir = localStagingDir
        self.dcm2niixPath = dcm2niixPath
        self.viewerAppPath = viewerAppPath
        self.totalThreads = totalThreads
        self.totalMemMb = totalMemMb
    }

    enum CodingKeys: String, CodingKey {
        case id
        case name
        case defaultPopulation = "default_population"
        case defaultLesion = "default_lesion"
        case transportMode = "transport_mode"
        case relayHost = "relay_host"
        case relayUser = "relay_user"
        case relayRoot = "relay_root"
        case relayCodeDir = "relay_code_dir"
        case pcHost = "pc_host"
        case pcDirectHost = "pc_direct_host"
        case pcUser = "pc_user"
        case pcProjectRoot = "pc_project_root"
        case pcSoftwareRoot = "pc_software_root"
        case pcCodeDir = "pc_code_dir"
        case localDerivativesDir = "local_derivatives_dir"
        case localStagingDir = "local_staging_dir"
        case dcm2niixPath = "dcm2niix_path"
        case viewerAppPath = "viewer_app_path"
        case totalThreads = "total_threads"
        case totalMemMb = "total_mem_mb"
    }
}

// MARK: - Ingest Plan Models

public struct SeriesItem: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var include: Bool
    public var sourceNifti: String
    public var sourceJson: String
    public var seriesNumber: Int
    public var seriesDescription: String
    public var protocolName: String
    public var acquisitionTime: String
    public var acquisitionDate: String
    public var modality: String
    public var task: String
    public var run: Int
    public var fmapAcq: String
    public var peDirection: String
    public var peLabel: String
    public var trS: Double
    public var nVolumes: Int
    public var durationS: Double
    public var imageType: [String]
    public var matchedEventsTsv: String
    public var matchedEventsJson: String
    public var matchConfidence: String
    public var clockResidualS: Double?
    /// Trigger minus scan start, after the session's clock offset.
    public var clockResidualSignedS: Double?
    public var applyOnsetCorrection: Bool
    /// Run number in the assigned behavior log.
    public var behaviorRun: Int?
    public var fmapPairing: String
    public var bidsRelpath: String
    public var warnings: [String]
    public var errors: [String]

    public init(
        id: String,
        include: Bool = true,
        sourceNifti: String = "",
        sourceJson: String = "",
        seriesNumber: Int = 0,
        seriesDescription: String = "",
        protocolName: String = "",
        acquisitionTime: String = "",
        acquisitionDate: String = "",
        modality: String = "ignore",
        task: String = "",
        run: Int = 1,
        fmapAcq: String = "",
        peDirection: String = "",
        peLabel: String = "",
        trS: Double = 0,
        nVolumes: Int = 0,
        durationS: Double = 0,
        imageType: [String] = [],
        matchedEventsTsv: String = "",
        matchedEventsJson: String = "",
        matchConfidence: String = "none",
        clockResidualS: Double? = nil,
        clockResidualSignedS: Double? = nil,
        applyOnsetCorrection: Bool = false,
        behaviorRun: Int? = nil,
        fmapPairing: String = "none",
        bidsRelpath: String = "",
        warnings: [String] = [],
        errors: [String] = []
    ) {
        self.id = id
        self.include = include
        self.sourceNifti = sourceNifti
        self.sourceJson = sourceJson
        self.seriesNumber = seriesNumber
        self.seriesDescription = seriesDescription
        self.protocolName = protocolName
        self.acquisitionTime = acquisitionTime
        self.acquisitionDate = acquisitionDate
        self.modality = modality
        self.task = task
        self.run = run
        self.fmapAcq = fmapAcq
        self.peDirection = peDirection
        self.peLabel = peLabel
        self.trS = trS
        self.nVolumes = nVolumes
        self.durationS = durationS
        self.imageType = imageType
        self.matchedEventsTsv = matchedEventsTsv
        self.matchedEventsJson = matchedEventsJson
        self.matchConfidence = matchConfidence
        self.clockResidualS = clockResidualS
        self.clockResidualSignedS = clockResidualSignedS
        self.applyOnsetCorrection = applyOnsetCorrection
        self.behaviorRun = behaviorRun
        self.fmapPairing = fmapPairing
        self.bidsRelpath = bidsRelpath
        self.warnings = warnings
        self.errors = errors
    }

    enum CodingKeys: String, CodingKey {
        case id
        case include
        case sourceNifti = "source_nifti"
        case sourceJson = "source_json"
        case seriesNumber = "series_number"
        case seriesDescription = "series_description"
        case protocolName = "protocol_name"
        case acquisitionTime = "acquisition_time"
        case acquisitionDate = "acquisition_date"
        case modality
        case task
        case run
        case fmapAcq = "fmap_acq"
        case peDirection = "pe_direction"
        case peLabel = "pe_label"
        case trS = "tr_s"
        case nVolumes = "n_volumes"
        case durationS = "duration_s"
        case imageType = "image_type"
        case matchedEventsTsv = "matched_events_tsv"
        case matchedEventsJson = "matched_events_json"
        case matchConfidence = "match_confidence"
        case clockResidualS = "clock_residual_s"
        case clockResidualSignedS = "clock_residual_signed_s"
        case applyOnsetCorrection = "apply_onset_correction"
        case behaviorRun = "behavior_run"
        case fmapPairing = "fmap_pairing"
        case bidsRelpath = "bids_relpath"
        case warnings
        case errors
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        include = try c.decodeIfPresent(Bool.self, forKey: .include) ?? true
        sourceNifti = try c.decodeIfPresent(String.self, forKey: .sourceNifti) ?? ""
        sourceJson = try c.decodeIfPresent(String.self, forKey: .sourceJson) ?? ""
        seriesNumber = try c.decodeIfPresent(Int.self, forKey: .seriesNumber) ?? 0
        seriesDescription = try c.decodeIfPresent(String.self, forKey: .seriesDescription) ?? ""
        protocolName = try c.decodeIfPresent(String.self, forKey: .protocolName) ?? ""
        acquisitionTime = try c.decodeIfPresent(String.self, forKey: .acquisitionTime) ?? ""
        acquisitionDate = try c.decodeIfPresent(String.self, forKey: .acquisitionDate) ?? ""
        modality = try c.decodeIfPresent(String.self, forKey: .modality) ?? "ignore"
        task = try c.decodeIfPresent(String.self, forKey: .task) ?? ""
        run = try c.decodeIfPresent(Int.self, forKey: .run) ?? 1
        fmapAcq = try c.decodeIfPresent(String.self, forKey: .fmapAcq) ?? ""
        peDirection = try c.decodeIfPresent(String.self, forKey: .peDirection) ?? ""
        peLabel = try c.decodeIfPresent(String.self, forKey: .peLabel) ?? ""
        trS = try c.decodeIfPresent(Double.self, forKey: .trS) ?? 0
        nVolumes = try c.decodeIfPresent(Int.self, forKey: .nVolumes) ?? 0
        durationS = try c.decodeIfPresent(Double.self, forKey: .durationS) ?? 0
        imageType = try c.decodeIfPresent([String].self, forKey: .imageType) ?? []
        matchedEventsTsv = try c.decodeIfPresent(String.self, forKey: .matchedEventsTsv) ?? ""
        matchedEventsJson = try c.decodeIfPresent(String.self, forKey: .matchedEventsJson) ?? ""
        matchConfidence = try c.decodeIfPresent(String.self, forKey: .matchConfidence) ?? "none"
        clockResidualS = try c.decodeIfPresent(Double.self, forKey: .clockResidualS)
        clockResidualSignedS = try c.decodeIfPresent(Double.self, forKey: .clockResidualSignedS)
        applyOnsetCorrection = try c.decodeIfPresent(Bool.self, forKey: .applyOnsetCorrection) ?? false
        behaviorRun = try c.decodeIfPresent(Int.self, forKey: .behaviorRun)
        fmapPairing = try c.decodeIfPresent(String.self, forKey: .fmapPairing) ?? "none"
        bidsRelpath = try c.decodeIfPresent(String.self, forKey: .bidsRelpath) ?? ""
        warnings = try c.decodeIfPresent([String].self, forKey: .warnings) ?? []
        errors = try c.decodeIfPresent([String].self, forKey: .errors) ?? []
    }

    /// Put another behavior log on this scan. A shift chosen for the earlier log does not apply to it.
    public mutating func assignEvents(tsv: String, json: String, confidence: String) {
        matchedEventsTsv = tsv
        matchedEventsJson = json
        matchConfidence = confidence
        clockResidualS = nil
        clockResidualSignedS = nil
        applyOnsetCorrection = false
        behaviorRun = nil
    }

    /// Assign a log by hand. As in automatic matching, its task and run number replace the scan's.
    public mutating func assign(log: BehaviorRun) {
        assignEvents(tsv: log.eventsTsv, json: log.eventsJson, confidence: "manual")
        adopt(task: log.task, run: log.run)
    }

    /// Assign an events file picked from disk, with the task and run number in its name.
    public mutating func assignEventsFile(tsv: String, json: String) {
        assignEvents(tsv: tsv, json: json, confidence: "manual")
        let name = URL(fileURLWithPath: tsv).lastPathComponent
        adopt(task: Self.entity("task", in: name) ?? "", run: Self.entity("run", in: name).flatMap { Int($0) } ?? 0)
    }

    private mutating func adopt(task logTask: String, run logRun: Int) {
        if !logTask.isEmpty && logTask != "hcprest" { task = logTask }
        if logRun > 0 { run = logRun }
    }

    private static func entity(_ key: String, in filename: String) -> String? {
        let stem = filename.lowercased().prefix { $0 != "." }
        return stem.split(separator: "_").first { $0.hasPrefix(key + "-") }.map { String($0.dropFirst(key.count + 1)) }
    }
}

public struct BehaviorRun: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var task: String
    public var run: Int
    public var attempt: Int
    public var status: String
    public var triggerWallclock: String
    public var eventsTsv: String
    public var eventsJson: String
    public var onsetShiftAddedS: Double
    public var nEvents: Int
    public var lastEventS: Double
    public var matchedSeriesId: String
    public var auxiliaryFiles: [String]
    public var notes: String

    public init(
        id: String,
        task: String,
        run: Int = 1,
        attempt: Int = 1,
        status: String = "completed",
        triggerWallclock: String = "",
        eventsTsv: String = "",
        eventsJson: String = "",
        onsetShiftAddedS: Double = 0,
        nEvents: Int = 0,
        lastEventS: Double = 0,
        matchedSeriesId: String = "",
        auxiliaryFiles: [String] = [],
        notes: String = ""
    ) {
        self.id = id
        self.task = task
        self.run = run
        self.attempt = attempt
        self.status = status
        self.triggerWallclock = triggerWallclock
        self.eventsTsv = eventsTsv
        self.eventsJson = eventsJson
        self.onsetShiftAddedS = onsetShiftAddedS
        self.nEvents = nEvents
        self.lastEventS = lastEventS
        self.matchedSeriesId = matchedSeriesId
        self.auxiliaryFiles = auxiliaryFiles
        self.notes = notes
    }

    enum CodingKeys: String, CodingKey {
        case id
        case task
        case run
        case attempt
        case status
        case triggerWallclock = "trigger_wallclock"
        case eventsTsv = "events_tsv"
        case eventsJson = "events_json"
        case onsetShiftAddedS = "onset_shift_added_s"
        case nEvents = "n_events"
        case lastEventS = "last_event_s"
        case matchedSeriesId = "matched_series_id"
        case auxiliaryFiles = "auxiliary_files"
        case notes
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        task = try c.decode(String.self, forKey: .task)
        run = try c.decodeIfPresent(Int.self, forKey: .run) ?? 1
        attempt = try c.decodeIfPresent(Int.self, forKey: .attempt) ?? 1
        status = try c.decodeIfPresent(String.self, forKey: .status) ?? ""
        triggerWallclock = try c.decodeIfPresent(String.self, forKey: .triggerWallclock) ?? ""
        eventsTsv = try c.decodeIfPresent(String.self, forKey: .eventsTsv) ?? ""
        eventsJson = try c.decodeIfPresent(String.self, forKey: .eventsJson) ?? ""
        onsetShiftAddedS = try c.decodeIfPresent(Double.self, forKey: .onsetShiftAddedS) ?? 0
        nEvents = try c.decodeIfPresent(Int.self, forKey: .nEvents) ?? 0
        lastEventS = try c.decodeIfPresent(Double.self, forKey: .lastEventS) ?? 0
        matchedSeriesId = try c.decodeIfPresent(String.self, forKey: .matchedSeriesId) ?? ""
        auxiliaryFiles = try c.decodeIfPresent([String].self, forKey: .auxiliaryFiles) ?? []
        notes = try c.decodeIfPresent(String.self, forKey: .notes) ?? ""
    }
}

public struct FmapSummary: Codable, Sendable, Equatable {
    public var taskPairValid: Bool
    public var taskPairDirs: [String]
    public var hcpPairValid: Bool
    public var hcpPairDirs: [String]
    public var messages: [String]

    public init(
        taskPairValid: Bool = false,
        taskPairDirs: [String] = [],
        hcpPairValid: Bool = false,
        hcpPairDirs: [String] = [],
        messages: [String] = []
    ) {
        self.taskPairValid = taskPairValid
        self.taskPairDirs = taskPairDirs
        self.hcpPairValid = hcpPairValid
        self.hcpPairDirs = hcpPairDirs
        self.messages = messages
    }

    enum CodingKeys: String, CodingKey {
        case taskPairValid = "task_pair_valid"
        case taskPairDirs = "task_pair_dirs"
        case hcpPairValid = "hcp_pair_valid"
        case hcpPairDirs = "hcp_pair_dirs"
        case messages
    }
}

/// A problem the engine found in a plan. An overridable error can be confirmed by the user, one at a time.
public struct PlanIssue: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var severity: String
    public var message: String
    /// Empty for an issue of the whole plan.
    public var seriesId: String
    public var overridable: Bool
    public var confirmed: Bool

    public init(
        id: String,
        severity: String = "error",
        message: String = "",
        seriesId: String = "",
        overridable: Bool = false,
        confirmed: Bool = false
    ) {
        self.id = id
        self.severity = severity
        self.message = message
        self.seriesId = seriesId
        self.overridable = overridable
        self.confirmed = confirmed
    }

    enum CodingKeys: String, CodingKey {
        case id, severity, message, overridable, confirmed
        case seriesId = "series_id"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        severity = try c.decodeIfPresent(String.self, forKey: .severity) ?? "error"
        message = try c.decodeIfPresent(String.self, forKey: .message) ?? id
        seriesId = try c.decodeIfPresent(String.self, forKey: .seriesId) ?? ""
        overridable = try c.decodeIfPresent(Bool.self, forKey: .overridable) ?? false
        confirmed = try c.decodeIfPresent(Bool.self, forKey: .confirmed) ?? false
    }

    public var isWarning: Bool { severity == "warning" }
    public var canConfirm: Bool { !isWarning && overridable && !confirmed }
    /// A trigger 3 to 30 s off its scan. Further off, the log more likely belongs to another scan.
    public var offersOnsetCorrection: Bool { canConfirm && id.hasPrefix("clock-residual") }
}

/// Who the input holds, as counts and dates. Zero means the input does not say.
public struct InputIdentity: Codable, Sendable, Equatable {
    public var patients: Int
    public var studies: Int
    public var scanDates: [String]

    public init(patients: Int = 0, studies: Int = 0, scanDates: [String] = []) {
        self.patients = patients
        self.studies = studies
        self.scanDates = scanDates
    }

    enum CodingKeys: String, CodingKey {
        case patients, studies
        case scanDates = "scan_dates"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        patients = try c.decodeIfPresent(Int.self, forKey: .patients) ?? 0
        studies = try c.decodeIfPresent(Int.self, forKey: .studies) ?? 0
        scanDates = try c.decodeIfPresent([String].self, forKey: .scanDates) ?? []
    }
}

public struct IngestPlan: Codable, Sendable, Equatable {
    public var mode: String
    public var workDir: String
    public var subjectId: String
    public var sessionId: String
    public var population: String
    public var acqDate: String
    public var responseHand: String
    public var notes: String
    public var lesionMaskPath: String
    public var allowNoT1w: Bool
    public var dicomInputs: [String]
    public var behaviorInput: String
    public var bidsInput: String
    public var clockOffsetS: Double?
    public var series: [SeriesItem]
    public var behaviorRuns: [BehaviorRun]
    public var sourcedataFiles: [String]
    public var fmapSummary: FmapSummary
    public var behaviorSubjectId: String
    public var behaviorSessionId: String
    public var behaviorDate: String
    public var scanDate: String
    public var inputIdentity: InputIdentity
    public var issues: [PlanIssue]
    public var confirmedIssueIds: [String]
    public var ingestWarnings: [String]
    public var warnings: [String]
    public var errors: [String]
    public var canStage: Bool

    public init(
        mode: String = "raw_dicom",
        workDir: String = "",
        subjectId: String = "",
        sessionId: String = "01",
        population: String = "stroke",
        acqDate: String = "",
        responseHand: String = "n/a",
        notes: String = "",
        lesionMaskPath: String = "",
        allowNoT1w: Bool = false,
        dicomInputs: [String] = [],
        behaviorInput: String = "",
        bidsInput: String = "",
        clockOffsetS: Double? = nil,
        series: [SeriesItem] = [],
        behaviorRuns: [BehaviorRun] = [],
        sourcedataFiles: [String] = [],
        fmapSummary: FmapSummary = FmapSummary(),
        behaviorSubjectId: String = "",
        behaviorSessionId: String = "",
        behaviorDate: String = "",
        scanDate: String = "",
        inputIdentity: InputIdentity = InputIdentity(),
        issues: [PlanIssue] = [],
        confirmedIssueIds: [String] = [],
        ingestWarnings: [String] = [],
        warnings: [String] = [],
        errors: [String] = [],
        canStage: Bool = false
    ) {
        self.mode = mode
        self.workDir = workDir
        self.subjectId = subjectId
        self.sessionId = sessionId
        self.population = population
        self.acqDate = acqDate
        self.responseHand = responseHand
        self.notes = notes
        self.lesionMaskPath = lesionMaskPath
        self.allowNoT1w = allowNoT1w
        self.dicomInputs = dicomInputs
        self.behaviorInput = behaviorInput
        self.bidsInput = bidsInput
        self.clockOffsetS = clockOffsetS
        self.series = series
        self.behaviorRuns = behaviorRuns
        self.sourcedataFiles = sourcedataFiles
        self.fmapSummary = fmapSummary
        self.behaviorSubjectId = behaviorSubjectId
        self.behaviorSessionId = behaviorSessionId
        self.behaviorDate = behaviorDate
        self.scanDate = scanDate
        self.inputIdentity = inputIdentity
        self.issues = issues
        self.confirmedIssueIds = confirmedIssueIds
        self.ingestWarnings = ingestWarnings
        self.warnings = warnings
        self.errors = errors
        self.canStage = canStage
    }

    enum CodingKeys: String, CodingKey {
        case mode
        case workDir = "work_dir"
        case subjectId = "subject_id"
        case sessionId = "session_id"
        case population
        case acqDate = "acq_date"
        case responseHand = "response_hand"
        case notes
        case lesionMaskPath = "lesion_mask_path"
        case allowNoT1w = "allow_no_t1w"
        case dicomInputs = "dicom_inputs"
        case behaviorInput = "behavior_input"
        case bidsInput = "bids_input"
        case clockOffsetS = "clock_offset_s"
        case series
        case behaviorRuns = "behavior_runs"
        case sourcedataFiles = "sourcedata_files"
        case fmapSummary = "fmap_summary"
        case behaviorSubjectId = "behavior_subject_id"
        case behaviorSessionId = "behavior_session_id"
        case behaviorDate = "behavior_date"
        case scanDate = "scan_date"
        case inputIdentity = "input_identity"
        case issues
        case confirmedIssueIds = "confirmed_issue_ids"
        case ingestWarnings = "_ingest_warnings"
        case warnings
        case errors
        case canStage = "can_stage"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        mode = try c.decodeIfPresent(String.self, forKey: .mode) ?? "raw_dicom"
        workDir = try c.decodeIfPresent(String.self, forKey: .workDir) ?? ""
        subjectId = try c.decodeIfPresent(String.self, forKey: .subjectId) ?? ""
        sessionId = try c.decodeIfPresent(String.self, forKey: .sessionId) ?? "01"
        population = try c.decodeIfPresent(String.self, forKey: .population) ?? "stroke"
        acqDate = try c.decodeIfPresent(String.self, forKey: .acqDate) ?? ""
        responseHand = try c.decodeIfPresent(String.self, forKey: .responseHand) ?? "n/a"
        notes = try c.decodeIfPresent(String.self, forKey: .notes) ?? ""
        lesionMaskPath = try c.decodeIfPresent(String.self, forKey: .lesionMaskPath) ?? ""
        allowNoT1w = try c.decodeIfPresent(Bool.self, forKey: .allowNoT1w) ?? false
        dicomInputs = try c.decodeIfPresent([String].self, forKey: .dicomInputs) ?? []
        behaviorInput = try c.decodeIfPresent(String.self, forKey: .behaviorInput) ?? ""
        bidsInput = try c.decodeIfPresent(String.self, forKey: .bidsInput) ?? ""
        clockOffsetS = try c.decodeIfPresent(Double.self, forKey: .clockOffsetS)
        series = try c.decodeIfPresent([SeriesItem].self, forKey: .series) ?? []
        behaviorRuns = try c.decodeIfPresent([BehaviorRun].self, forKey: .behaviorRuns) ?? []
        sourcedataFiles = try c.decodeIfPresent([String].self, forKey: .sourcedataFiles) ?? []
        fmapSummary = try c.decodeIfPresent(FmapSummary.self, forKey: .fmapSummary) ?? FmapSummary()
        behaviorSubjectId = try c.decodeIfPresent(String.self, forKey: .behaviorSubjectId) ?? ""
        behaviorSessionId = try c.decodeIfPresent(String.self, forKey: .behaviorSessionId) ?? ""
        behaviorDate = try c.decodeIfPresent(String.self, forKey: .behaviorDate) ?? ""
        scanDate = try c.decodeIfPresent(String.self, forKey: .scanDate) ?? ""
        inputIdentity = try c.decodeIfPresent(InputIdentity.self, forKey: .inputIdentity) ?? InputIdentity()
        issues = try c.decodeIfPresent([PlanIssue].self, forKey: .issues) ?? []
        confirmedIssueIds = try c.decodeIfPresent([String].self, forKey: .confirmedIssueIds) ?? []
        ingestWarnings = try c.decodeIfPresent([String].self, forKey: .ingestWarnings) ?? []
        warnings = try c.decodeIfPresent([String].self, forKey: .warnings) ?? []
        errors = try c.decodeIfPresent([String].self, forKey: .errors) ?? []
        canStage = try c.decodeIfPresent(Bool.self, forKey: .canStage) ?? false
    }

    /// Every problem to show: the issues, and any message only listed in `errors` or `warnings`, as an engine
    /// without `issues` does.
    public var allIssues: [PlanIssue] {
        var seen = Set(issues.map(\.message))
        return issues + [("error", errors), ("warning", warnings)].flatMap { severity, messages in
            messages.filter { seen.insert($0).inserted }.map { PlanIssue(id: $0, severity: severity, message: $0) }
        }
    }
}

// MARK: - Staging & Preflight

public struct PreflightPass: Codable, Sendable, Equatable, Identifiable {
    public var id: String { key }
    public var key: String
    public var session: String
    public var rest: Bool
    public var correction: String
    public var anatomy: String
    public var fieldmaps: [String]
    public var bold: [String]

    public init(
        key: String,
        session: String = "",
        rest: Bool = false,
        correction: String = "SyN",
        anatomy: String = "",
        fieldmaps: [String] = [],
        bold: [String] = []
    ) {
        self.key = key
        self.session = session
        self.rest = rest
        self.correction = correction
        self.anatomy = anatomy
        self.fieldmaps = fieldmaps
        self.bold = bold
    }

    enum CodingKeys: String, CodingKey {
        case key, session, rest, correction, anatomy, fieldmaps, bold
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        key = try c.decode(String.self, forKey: .key)
        session = try c.decodeIfPresent(String.self, forKey: .session) ?? ""
        rest = try c.decodeIfPresent(Bool.self, forKey: .rest) ?? false
        correction = try c.decodeIfPresent(String.self, forKey: .correction) ?? ""
        anatomy = try c.decodeIfPresent(String.self, forKey: .anatomy) ?? ""
        fieldmaps = try c.decodeIfPresent([String].self, forKey: .fieldmaps) ?? []
        bold = try c.decodeIfPresent([String].self, forKey: .bold) ?? []
    }
}

public struct PreflightResult: Codable, Sendable, Equatable {
    public var ok: Bool
    public var passes: [PreflightPass]
    public var warnings: [String]
    public var errors: [String]

    public init(
        ok: Bool = false,
        passes: [PreflightPass] = [],
        warnings: [String] = [],
        errors: [String] = []
    ) {
        self.ok = ok
        self.passes = passes
        self.warnings = warnings
        self.errors = errors
    }
}

public struct StagedBundle: Codable, Sendable, Equatable {
    public var stagingDir: String
    public var subjectId: String
    public var sessionId: String
    public var population: String
    public var acqDate: String
    public var responseHand: String
    public var notes: String
    public var lesionMaskStaged: String
    public var lesionMaskSha256: String
    public var rawdataFiles: [String]
    public var sourcedataCount: Int
    public var preflight: PreflightResult

    public init(
        stagingDir: String,
        subjectId: String,
        sessionId: String,
        population: String = "stroke",
        acqDate: String = "",
        responseHand: String = "n/a",
        notes: String = "",
        lesionMaskStaged: String = "",
        lesionMaskSha256: String = "",
        rawdataFiles: [String] = [],
        sourcedataCount: Int = 0,
        preflight: PreflightResult = PreflightResult()
    ) {
        self.stagingDir = stagingDir
        self.subjectId = subjectId
        self.sessionId = sessionId
        self.population = population
        self.acqDate = acqDate
        self.responseHand = responseHand
        self.notes = notes
        self.lesionMaskStaged = lesionMaskStaged
        self.lesionMaskSha256 = lesionMaskSha256
        self.rawdataFiles = rawdataFiles
        self.sourcedataCount = sourcedataCount
        self.preflight = preflight
    }

    enum CodingKeys: String, CodingKey {
        case stagingDir = "staging_dir"
        case subjectId = "subject_id"
        case sessionId = "session_id"
        case population
        case acqDate = "acq_date"
        case responseHand = "response_hand"
        case notes
        case lesionMaskStaged = "lesion_mask_staged"
        case lesionMaskSha256 = "lesion_mask_sha256"
        case rawdataFiles = "rawdata_files"
        case sourcedataCount = "sourcedata_count"
        case preflight
    }
}

// MARK: - Subject & Job Status

public struct SubjectStatus: Codable, Sendable, Equatable, Identifiable {
    public var id: String { subjectId }
    public var subjectId: String
    public var population: String
    public var sessions: [String]
    public var responseHand: String
    public var note: String
    public var state: String
    public var stepIndex: Int
    public var stepTotal: Int
    public var stepLabel: String
    public var pid: Int?
    public var isLocked: Bool
    public var lesionSource: String
    public var lesionVolumeCm3: Double?
    public var hasReportRemote: Bool
    public var hasReportLocal: Bool
    public var localReportPath: String
    public var localViewerPath: String
    public var localDerivativesSynced: Bool
    public var lastUpdated: String
    public var logPath: String
    /// Sessions added or replaced since the last run.
    public var unprocessedSessions: [String]

    /// DONE_REVIEW is a run that finished, but whose outputs failed a check.
    public var isFinished: Bool { state == "DONE" || state == "DONE_REVIEW" }

    public init(
        subjectId: String,
        population: String = "stroke",
        sessions: [String] = [],
        responseHand: String = "n/a",
        note: String = "",
        state: String = "NOT_STARTED",
        stepIndex: Int = 0,
        stepTotal: Int = 7,
        stepLabel: String = "",
        pid: Int? = nil,
        isLocked: Bool = false,
        lesionSource: String = "none",
        lesionVolumeCm3: Double? = nil,
        hasReportRemote: Bool = false,
        hasReportLocal: Bool = false,
        localReportPath: String = "",
        localViewerPath: String = "",
        localDerivativesSynced: Bool = false,
        lastUpdated: String = "",
        logPath: String = "",
        unprocessedSessions: [String] = []
    ) {
        self.subjectId = subjectId
        self.population = population
        self.sessions = sessions
        self.responseHand = responseHand
        self.note = note
        self.state = state
        self.stepIndex = stepIndex
        self.stepTotal = stepTotal
        self.stepLabel = stepLabel
        self.pid = pid
        self.isLocked = isLocked
        self.lesionSource = lesionSource
        self.lesionVolumeCm3 = lesionVolumeCm3
        self.hasReportRemote = hasReportRemote
        self.hasReportLocal = hasReportLocal
        self.localReportPath = localReportPath
        self.localViewerPath = localViewerPath
        self.localDerivativesSynced = localDerivativesSynced
        self.lastUpdated = lastUpdated
        self.logPath = logPath
        self.unprocessedSessions = unprocessedSessions
    }

    enum CodingKeys: String, CodingKey {
        case subjectId = "subject_id"
        case population
        case sessions
        case responseHand = "response_hand"
        case note
        case state
        case stepIndex = "step_index"
        case stepTotal = "step_total"
        case stepLabel = "step_label"
        case pid
        case isLocked = "is_locked"
        case lesionSource = "lesion_source"
        case lesionVolumeCm3 = "lesion_volume_cm3"
        case hasReportRemote = "has_report_remote"
        case hasReportLocal = "has_report_local"
        case localReportPath = "local_report_path"
        case localViewerPath = "local_viewer_path"
        case localDerivativesSynced = "local_derivatives_synced"
        case lastUpdated = "last_updated"
        case logPath = "log_path"
        case unprocessedSessions = "unprocessed_sessions"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        subjectId = try c.decode(String.self, forKey: .subjectId)
        population = try c.decodeIfPresent(String.self, forKey: .population) ?? ""
        sessions = try c.decodeIfPresent([String].self, forKey: .sessions) ?? []
        responseHand = try c.decodeIfPresent(String.self, forKey: .responseHand) ?? "n/a"
        note = try c.decodeIfPresent(String.self, forKey: .note) ?? ""
        state = try c.decodeIfPresent(String.self, forKey: .state) ?? "UNKNOWN"
        stepIndex = try c.decodeIfPresent(Int.self, forKey: .stepIndex) ?? 0
        stepTotal = try c.decodeIfPresent(Int.self, forKey: .stepTotal) ?? 7
        stepLabel = try c.decodeIfPresent(String.self, forKey: .stepLabel) ?? ""
        pid = try c.decodeIfPresent(Int.self, forKey: .pid)
        isLocked = try c.decodeIfPresent(Bool.self, forKey: .isLocked) ?? false
        lesionSource = try c.decodeIfPresent(String.self, forKey: .lesionSource) ?? "none"
        lesionVolumeCm3 = try c.decodeIfPresent(Double.self, forKey: .lesionVolumeCm3)
        hasReportRemote = try c.decodeIfPresent(Bool.self, forKey: .hasReportRemote) ?? false
        hasReportLocal = try c.decodeIfPresent(Bool.self, forKey: .hasReportLocal) ?? false
        localReportPath = try c.decodeIfPresent(String.self, forKey: .localReportPath) ?? ""
        localViewerPath = try c.decodeIfPresent(String.self, forKey: .localViewerPath) ?? ""
        localDerivativesSynced = try c.decodeIfPresent(Bool.self, forKey: .localDerivativesSynced) ?? false
        lastUpdated = try c.decodeIfPresent(String.self, forKey: .lastUpdated) ?? ""
        logPath = try c.decodeIfPresent(String.self, forKey: .logPath) ?? ""
        unprocessedSessions = try c.decodeIfPresent([String].self, forKey: .unprocessedSessions) ?? []
    }
}

// MARK: - Connectivity & Diagnostics

public struct CheckItem: Codable, Sendable, Equatable {
    public var ok: Bool
    public var label: String
    public var detail: String
    public var pathOrHost: String

    public init(ok: Bool, label: String, detail: String, pathOrHost: String) {
        self.ok = ok
        self.label = label
        self.detail = detail
        self.pathOrHost = pathOrHost
    }

    enum CodingKeys: String, CodingKey {
        case ok, label, detail
        case pathOrHost = "path_or_host"
    }
}

public struct ContainerStatus: Codable, Sendable, Equatable {
    public var fmriprep: Bool
    public var mriqc: Bool
    public var lesion: Bool
    public var freesurferLicense: Bool

    public init(fmriprep: Bool = false, mriqc: Bool = false, lesion: Bool = false, freesurferLicense: Bool = false) {
        self.fmriprep = fmriprep
        self.mriqc = mriqc
        self.lesion = lesion
        self.freesurferLicense = freesurferLicense
    }

    enum CodingKeys: String, CodingKey {
        case fmriprep, mriqc, lesion
        case freesurferLicense = "freesurfer_license"
    }
}

public struct ConnectivityReport: Codable, Sendable, Equatable {
    public var dcm2niix: CheckItem
    public var viewerApp: CheckItem
    public var relay: CheckItem
    public var pc: CheckItem
    public var containers: ContainerStatus
    public var pcDiskFreeGb: Double?
    public var relayDiskFreeGb: Double?
    public var allReady: Bool

    public init(
        dcm2niix: CheckItem,
        viewerApp: CheckItem,
        relay: CheckItem,
        pc: CheckItem,
        containers: ContainerStatus,
        pcDiskFreeGb: Double? = nil,
        relayDiskFreeGb: Double? = nil,
        allReady: Bool = false
    ) {
        self.dcm2niix = dcm2niix
        self.viewerApp = viewerApp
        self.relay = relay
        self.pc = pc
        self.containers = containers
        self.pcDiskFreeGb = pcDiskFreeGb
        self.relayDiskFreeGb = relayDiskFreeGb
        self.allReady = allReady
    }

    enum CodingKeys: String, CodingKey {
        case dcm2niix
        case viewerApp = "viewer_app"
        case relay
        case pc
        case containers
        case pcDiskFreeGb = "pc_disk_free_gb"
        case relayDiskFreeGb = "relay_disk_free_gb"
        case allReady = "all_ready"
    }
}

// MARK: - Command Result Models

public struct PingResult: Codable, Sendable, Equatable {
    public var version: String
    public var python: String
    public var knownTasks: [String]

    public init(version: String, python: String, knownTasks: [String]) {
        self.version = version
        self.python = python
        self.knownTasks = knownTasks
    }

    enum CodingKeys: String, CodingKey {
        case version, python
        case knownTasks = "known_tasks"
    }
}

public struct ProfilesListResult: Codable, Sendable, Equatable {
    public var profiles: [DatasetProfile]
    public var activeProfileId: String

    public init(profiles: [DatasetProfile], activeProfileId: String) {
        self.profiles = profiles
        self.activeProfileId = activeProfileId
    }

    enum CodingKeys: String, CodingKey {
        case profiles
        case activeProfileId = "active_profile_id"
    }
}

public struct SaveProfileResult: Codable, Sendable, Equatable {
    public var profile: DatasetProfile
    public var profiles: [DatasetProfile]
    public var activeProfileId: String

    public init(profile: DatasetProfile, profiles: [DatasetProfile], activeProfileId: String) {
        self.profile = profile
        self.profiles = profiles
        self.activeProfileId = activeProfileId
    }

    enum CodingKeys: String, CodingKey {
        case profile, profiles
        case activeProfileId = "active_profile_id"
    }
}

public struct PushStagedResult: Codable, Sendable, Equatable {
    public var uploadedToRelay: Bool
    public var uploadedToPc: Bool
    public var remoteRawdataPath: String
    public var lesionUploaded: Bool
    /// "new_subject", "new_session", "resume" or "replace".
    public var uploadKind: String
    /// Where each machine moved the session this upload replaced.
    public var replacedDirs: [String]

    public init(
        uploadedToRelay: Bool,
        uploadedToPc: Bool,
        remoteRawdataPath: String,
        lesionUploaded: Bool,
        uploadKind: String = "",
        replacedDirs: [String] = []
    ) {
        self.uploadedToRelay = uploadedToRelay
        self.uploadedToPc = uploadedToPc
        self.remoteRawdataPath = remoteRawdataPath
        self.lesionUploaded = lesionUploaded
        self.uploadKind = uploadKind
        self.replacedDirs = replacedDirs
    }

    enum CodingKeys: String, CodingKey {
        case uploadedToRelay = "uploaded_to_relay"
        case uploadedToPc = "uploaded_to_pc"
        case remoteRawdataPath = "remote_rawdata_path"
        case lesionUploaded = "lesion_uploaded"
        case uploadKind = "upload_kind"
        case replacedDirs = "replaced_dirs"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        uploadedToRelay = try c.decode(Bool.self, forKey: .uploadedToRelay)
        uploadedToPc = try c.decode(Bool.self, forKey: .uploadedToPc)
        remoteRawdataPath = try c.decode(String.self, forKey: .remoteRawdataPath)
        lesionUploaded = try c.decodeIfPresent(Bool.self, forKey: .lesionUploaded) ?? false
        uploadKind = try c.decodeIfPresent(String.self, forKey: .uploadKind) ?? ""
        replacedDirs = try c.decodeIfPresent([String].self, forKey: .replacedDirs) ?? []
    }
}

public struct RemotePlan: Codable, Sendable, Equatable {
    public var subject: String
    public var passes: [PreflightPass]
    public var warnings: [String]
    public var lesionMask: String?
    public var lesionSource: String?

    public init(
        subject: String,
        passes: [PreflightPass] = [],
        warnings: [String] = [],
        lesionMask: String? = nil,
        lesionSource: String? = nil
    ) {
        self.subject = subject
        self.passes = passes
        self.warnings = warnings
        self.lesionMask = lesionMask
        self.lesionSource = lesionSource
    }

    enum CodingKeys: String, CodingKey {
        case subject, passes, warnings
        case lesionMask = "lesion_mask"
        case lesionSource = "lesion_source"
    }
}

public struct SubjectsListResult: Codable, Sendable, Equatable {
    public var profileId: String
    public var subjects: [SubjectStatus]

    public init(profileId: String, subjects: [SubjectStatus]) {
        self.profileId = profileId
        self.subjects = subjects
    }

    enum CodingKeys: String, CodingKey {
        case profileId = "profile_id"
        case subjects
    }
}

public struct JobStartResult: Codable, Sendable, Equatable {
    public var started: Bool
    public var subjectId: String
    public var pid: Int?
    public var message: String

    public init(started: Bool, subjectId: String, pid: Int? = nil, message: String = "") {
        self.started = started
        self.subjectId = subjectId
        self.pid = pid
        self.message = message
    }

    enum CodingKeys: String, CodingKey {
        case started
        case subjectId = "subject_id"
        case pid, message
    }
}

public struct JobStopResult: Codable, Sendable, Equatable {
    public var stopped: Bool
    public var subjectId: String
    public var message: String

    public init(stopped: Bool, subjectId: String, message: String = "") {
        self.stopped = stopped
        self.subjectId = subjectId
        self.message = message
    }

    enum CodingKeys: String, CodingKey {
        case stopped
        case subjectId = "subject_id"
        case message
    }
}

public struct LogTailResult: Codable, Sendable, Equatable {
    public var subjectId: String
    public var lines: [String]
    public var totalBytes: Int

    public init(subjectId: String, lines: [String], totalBytes: Int) {
        self.subjectId = subjectId
        self.lines = lines
        self.totalBytes = totalBytes
    }

    enum CodingKeys: String, CodingKey {
        case subjectId = "subject_id"
        case lines
        case totalBytes = "total_bytes"
    }
}

/// What a sync did to files that were already on one of the machines it passed through.
public struct SyncedMachine: Codable, Sendable, Equatable {
    public var machine: String
    public var replaced: Int
    public var keptNewer: Int
    /// Holds the earlier versions of replaced files; empty if there were none.
    public var backupDir: String

    enum CodingKeys: String, CodingKey {
        case machine
        case replaced
        case keptNewer = "kept_newer"
        case backupDir = "backup_dir"
    }
}

public struct SyncResult: Codable, Sendable, Equatable {
    public var syncedToRelay: Bool
    public var syncedToLocal: Bool
    public var localDerivativesDir: String
    public var localReportPath: String
    public var localViewerPath: String
    public var warnings: [String]
    public var machines: [SyncedMachine]

    public init(
        syncedToRelay: Bool,
        syncedToLocal: Bool,
        localDerivativesDir: String,
        localReportPath: String,
        localViewerPath: String,
        warnings: [String] = [],
        machines: [SyncedMachine] = []
    ) {
        self.syncedToRelay = syncedToRelay
        self.syncedToLocal = syncedToLocal
        self.localDerivativesDir = localDerivativesDir
        self.localReportPath = localReportPath
        self.localViewerPath = localViewerPath
        self.warnings = warnings
        self.machines = machines
    }

    enum CodingKeys: String, CodingKey {
        case syncedToRelay = "synced_to_relay"
        case syncedToLocal = "synced_to_local"
        case localDerivativesDir = "local_derivatives_dir"
        case localReportPath = "local_report_path"
        case localViewerPath = "local_viewer_path"
        case warnings
        case machines
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        syncedToRelay = try c.decode(Bool.self, forKey: .syncedToRelay)
        syncedToLocal = try c.decode(Bool.self, forKey: .syncedToLocal)
        localDerivativesDir = try c.decode(String.self, forKey: .localDerivativesDir)
        localReportPath = try c.decodeIfPresent(String.self, forKey: .localReportPath) ?? ""
        localViewerPath = try c.decodeIfPresent(String.self, forKey: .localViewerPath) ?? ""
        warnings = try c.decodeIfPresent([String].self, forKey: .warnings) ?? []
        machines = try c.decodeIfPresent([SyncedMachine].self, forKey: .machines) ?? []
    }
}

public struct LesionUploadResult: Codable, Sendable, Equatable {
    public var subjectId: String
    public var sha256: String
    public var remotePath: String
    public var relayPath: String
    /// False when the volume and QC image still describe the previous mask.
    public var metricsUpdated: Bool
    public var warnings: [String]
    /// Where the earlier mask was kept, one line per machine.
    public var backups: [String]

    public init(
        subjectId: String,
        sha256: String,
        remotePath: String,
        relayPath: String,
        metricsUpdated: Bool,
        warnings: [String] = [],
        backups: [String] = []
    ) {
        self.subjectId = subjectId
        self.sha256 = sha256
        self.remotePath = remotePath
        self.relayPath = relayPath
        self.metricsUpdated = metricsUpdated
        self.warnings = warnings
        self.backups = backups
    }

    enum CodingKeys: String, CodingKey {
        case subjectId = "subject_id"
        case sha256
        case remotePath = "remote_path"
        case relayPath = "relay_path"
        case metricsUpdated = "metrics_updated"
        case warnings, backups
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        subjectId = try c.decode(String.self, forKey: .subjectId)
        sha256 = try c.decode(String.self, forKey: .sha256)
        remotePath = try c.decode(String.self, forKey: .remotePath)
        relayPath = try c.decodeIfPresent(String.self, forKey: .relayPath) ?? ""
        metricsUpdated = try c.decode(Bool.self, forKey: .metricsUpdated)
        warnings = try c.decodeIfPresent([String].self, forKey: .warnings) ?? []
        backups = try c.decodeIfPresent([String].self, forKey: .backups) ?? []
    }
}

// MARK: - Streaming Events & Errors

public struct WorkerError: Codable, Sendable, Equatable, Error, LocalizedError {
    public var code: String
    public var message: String
    public var detail: String?

    public init(code: String, message: String, detail: String? = nil) {
        self.code = code
        self.message = message
        self.detail = detail
    }

    public var errorDescription: String? {
        if let detail, !detail.isEmpty, detail != message {
            return "\(message) (\(detail))"
        }
        return message
    }
}

public enum WorkerEvent: Codable, Sendable, Equatable {
    case progress(id: String, stage: String, fraction: Double, message: String)
    case log(id: String, line: String)

    public var requestId: String {
        switch self {
        case .progress(let id, _, _, _): id
        case .log(let id, _): id
        }
    }

    enum CodingKeys: String, CodingKey {
        case id, event, stage, fraction, message, line
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let id = try c.decode(String.self, forKey: .id)
        let event = try c.decode(String.self, forKey: .event)
        switch event {
        case "progress":
            let stage = try c.decodeIfPresent(String.self, forKey: .stage) ?? ""
            let fraction = try c.decodeIfPresent(Double.self, forKey: .fraction) ?? 0
            let message = try c.decodeIfPresent(String.self, forKey: .message) ?? ""
            self = .progress(id: id, stage: stage, fraction: fraction, message: message)
        case "log":
            let line = try c.decodeIfPresent(String.self, forKey: .line) ?? ""
            self = .log(id: id, line: line)
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .event,
                in: c,
                debugDescription: "Unknown WorkerEvent type: \(event)"
            )
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .progress(let id, let stage, let fraction, let message):
            try c.encode(id, forKey: .id)
            try c.encode("progress", forKey: .event)
            try c.encode(stage, forKey: .stage)
            try c.encode(fraction, forKey: .fraction)
            try c.encode(message, forKey: .message)
        case .log(let id, let line):
            try c.encode(id, forKey: .id)
            try c.encode("log", forKey: .event)
            try c.encode(line, forKey: .line)
        }
    }
}
