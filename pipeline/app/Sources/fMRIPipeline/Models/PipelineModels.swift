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
        case fmapPairing = "fmap_pairing"
        case bidsRelpath = "bids_relpath"
        case warnings
        case errors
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
        ingestWarnings = try c.decodeIfPresent([String].self, forKey: .ingestWarnings) ?? []
        warnings = try c.decodeIfPresent([String].self, forKey: .warnings) ?? []
        errors = try c.decodeIfPresent([String].self, forKey: .errors) ?? []
        canStage = try c.decodeIfPresent(Bool.self, forKey: .canStage) ?? false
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
        logPath: String = ""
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

    public init(uploadedToRelay: Bool, uploadedToPc: Bool, remoteRawdataPath: String, lesionUploaded: Bool) {
        self.uploadedToRelay = uploadedToRelay
        self.uploadedToPc = uploadedToPc
        self.remoteRawdataPath = remoteRawdataPath
        self.lesionUploaded = lesionUploaded
    }

    enum CodingKeys: String, CodingKey {
        case uploadedToRelay = "uploaded_to_relay"
        case uploadedToPc = "uploaded_to_pc"
        case remoteRawdataPath = "remote_rawdata_path"
        case lesionUploaded = "lesion_uploaded"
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

public struct SyncResult: Codable, Sendable, Equatable {
    public var syncedToRelay: Bool
    public var syncedToLocal: Bool
    public var localDerivativesDir: String
    public var localReportPath: String
    public var localViewerPath: String

    public init(
        syncedToRelay: Bool,
        syncedToLocal: Bool,
        localDerivativesDir: String,
        localReportPath: String,
        localViewerPath: String
    ) {
        self.syncedToRelay = syncedToRelay
        self.syncedToLocal = syncedToLocal
        self.localDerivativesDir = localDerivativesDir
        self.localReportPath = localReportPath
        self.localViewerPath = localViewerPath
    }

    enum CodingKeys: String, CodingKey {
        case syncedToRelay = "synced_to_relay"
        case syncedToLocal = "synced_to_local"
        case localDerivativesDir = "local_derivatives_dir"
        case localReportPath = "local_report_path"
        case localViewerPath = "local_viewer_path"
    }
}

public struct LesionUploadResult: Codable, Sendable, Equatable {
    public var subjectId: String
    public var sha256: String
    public var remotePath: String
    public var relayPath: String
    public var metricsUpdated: Bool

    public init(
        subjectId: String,
        sha256: String,
        remotePath: String,
        relayPath: String,
        metricsUpdated: Bool
    ) {
        self.subjectId = subjectId
        self.sha256 = sha256
        self.remotePath = remotePath
        self.relayPath = relayPath
        self.metricsUpdated = metricsUpdated
    }

    enum CodingKeys: String, CodingKey {
        case subjectId = "subject_id"
        case sha256
        case remotePath = "remote_path"
        case relayPath = "relay_path"
        case metricsUpdated = "metrics_updated"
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
