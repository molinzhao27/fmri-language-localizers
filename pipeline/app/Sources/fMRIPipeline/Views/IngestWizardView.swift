// 3-step participant ingest wizard: Input & Metadata -> Review Series & Matching -> Stage, Relay & Launch.

import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct IngestWizardView: View {
    @Environment(AppState.self) private var state

    var body: some View {
        VStack(spacing: 0) {
            stepperHeader
            Divider()

            Group {
                switch state.ingestStep {
                case 1:
                    step1View
                case 2:
                    step2View
                default:
                    step3View
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    // MARK: - Stepper Header

    private var stepperHeader: some View {
        HStack(spacing: 16) {
            stepPill(number: 1, title: "Input & Metadata")
            Image(systemName: "chevron.right")
                .font(.caption)
                .foregroundStyle(.tertiary)
            stepPill(number: 2, title: "Review Series & Matching")
            Image(systemName: "chevron.right")
                .font(.caption)
                .foregroundStyle(.tertiary)
            stepPill(number: 3, title: "Stage, Relay & Launch")

            Spacer()

            Button("Reset") {
                state.resetWizard()
            }
            .controlSize(.small)
            .disabled(state.isExecutingLaunch || state.isInspecting)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
        .background(.bar)
    }

    private func stepPill(number: Int, title: String) -> some View {
        let isActive = state.ingestStep == number
        let isCompleted = state.ingestStep > number
        let canJump = !state.isExecutingLaunch && (number == 1 || (number == 2 && state.ingestPlan != nil) || (number == 3 && state.canStagePlan))

        return Button {
            if canJump {
                state.ingestStep = number
            }
        } label: {
            HStack(spacing: 7) {
                ZStack {
                    Circle()
                        .fill(isActive ? Color.accentColor : (isCompleted ? Color.green : Color.secondary.opacity(0.2)))
                        .frame(width: 22, height: 22)
                    if isCompleted {
                        Image(systemName: "checkmark")
                            .font(.caption2.bold())
                            .foregroundStyle(.white)
                    } else {
                        Text("\(number)")
                            .font(.caption.bold())
                            .foregroundStyle(isActive ? .white : .secondary)
                    }
                }
                Text(title)
                    .font(.subheadline.weight(isActive ? .semibold : .regular))
                    .foregroundStyle(isActive ? .primary : .secondary)
            }
        }
        .buttonStyle(.plain)
        .disabled(!canJump)
    }

    // MARK: - Step 1: Input & Metadata

    private var step1View: some View {
        @Bindable var state = state
        return VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    // Mode Picker
                    HStack {
                        Text("Source Format")
                            .font(.headline)
                        Spacer()
                        Picker("Source Format", selection: $state.ingestMode) {
                            ForEach(IngestInputMode.allCases) { mode in
                                Text(mode.title).tag(mode)
                            }
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .frame(width: 380)
                    }

                    // Input Drop Zones
                    if state.ingestMode == .rawDicom {
                        rawDicomInputsSection
                    } else {
                        preBidsInputSection
                    }

                    // Optional Lesion Mask Drop Zone
                    lesionMaskInputSection

                    // Participant Metadata Form
                    participantMetadataSection

                    if state.isInspecting && !state.inspectLogs.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Inspection Log")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.secondary)
                            ScrollView {
                                LazyVStack(alignment: .leading, spacing: 2) {
                                    ForEach(Array(state.inspectLogs.enumerated()), id: \.offset) { _, line in
                                        Text(line)
                                            .font(.system(.caption, design: .monospaced))
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                    }
                                }
                                .padding(8)
                            }
                            .frame(height: 110)
                            .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 6))
                            .overlay(RoundedRectangle(cornerRadius: 6).stroke(.separator))
                        }
                    }
                }
                .padding(24)
            }

            Divider()

            // Step 1 Footer
            HStack {
                if state.ingestMode == .rawDicom {
                    Text("\(state.dicomPaths.count) DICOM source(s) selected")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else {
                    Text(state.bidsPath.isEmpty ? "Select a BIDS subject/root folder" : state.bidsPath)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                if state.ingestPlan != nil {
                    Text("Changing the scans, behavior folder or IDs here discards the inspection. IDs can also be corrected in step 2.")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
                Spacer()
                Button {
                    state.inspectInputs()
                } label: {
                    if state.isInspecting {
                        HStack(spacing: 6) {
                            ProgressView().controlSize(.small)
                            Text("Inspecting…")
                        }
                    } else {
                        Label("Inspect & Match Series", systemImage: "magnifyingglass")
                    }
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(!canInspect || state.isInspecting)
            }
            .padding(.horizontal, 24)
            .padding(.vertical, 12)
            .background(.bar)
        }
    }

    private var canInspect: Bool {
        if state.ingestMode == .rawDicom {
            return !state.dicomPaths.isEmpty
        } else {
            return !state.bidsPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
    }

    private var rawDicomInputsSection: some View {
        VStack(alignment: .leading, spacing: 14) {
            // DICOM folders / ZIPs
            DropZoneCard(
                title: "DICOM Folders or ZIP Archives",
                subtitle: "Drop one or more scanner DICOM directories or .zip exports here",
                systemImage: "folder.badge.plus",
                hasSelection: !state.dicomPaths.isEmpty,
                onDropURLs: { urls in
                    state.addDicomPaths(urls)
                },
                onBrowse: {
                    let urls = openFilePanel(
                        title: "Select DICOM Folders or ZIP Archives",
                        canChooseFiles: true,
                        canChooseDirectories: true,
                        allowsMultipleSelection: true,
                        allowedTypes: [.zip, .folder]
                    )
                    state.addDicomPaths(urls)
                }
            ) {
                if !state.dicomPaths.isEmpty {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(state.dicomPaths, id: \.self) { path in
                            HStack(spacing: 8) {
                                Image(systemName: path.lowercased().hasSuffix(".zip") ? "doc.zipper" : "folder")
                                    .foregroundStyle(.secondary)
                                Text(path)
                                    .font(.caption)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                Spacer()
                                Button {
                                    state.dicomPaths.removeAll { $0 == path }
                                } label: {
                                    Image(systemName: "xmark.circle.fill")
                                        .foregroundStyle(.secondary)
                                }
                                .buttonStyle(.plain)
                            }
                            .padding(.vertical, 2)
                        }
                    }
                }
            }

            // Stim-PC behavioral folder
            DropZoneCard(
                title: "Stim-PC Behavioral Folder (Optional)",
                subtitle: "Drop the exported PsychoPy / Stim-PC behavioral session directory for automatic clock matching",
                systemImage: "waveform.path.ecg.rectangle",
                hasSelection: !state.behaviorPath.isEmpty,
                onDropURLs: { urls in
                    if let first = urls.first {
                        state.behaviorPath = first.standardizedFileURL.path
                    }
                },
                onBrowse: {
                    if let url = openFilePanel(
                        title: "Select Stim-PC Behavioral Folder",
                        canChooseFiles: false,
                        canChooseDirectories: true,
                        allowsMultipleSelection: false,
                        allowedTypes: [.folder]
                    ).first {
                        state.behaviorPath = url.standardizedFileURL.path
                    }
                }
            ) {
                if !state.behaviorPath.isEmpty {
                    selectedPathRow(path: state.behaviorPath) {
                        state.behaviorPath = ""
                    }
                }
            }
        }
    }

    private var preBidsInputSection: some View {
        DropZoneCard(
            title: "Pre-BIDSified Subject or Dataset Folder",
            subtitle: "Drop a BIDS rawdata directory or sub-<ID> directory containing anat/, func/, fmap/",
            systemImage: "folder.fill",
            hasSelection: !state.bidsPath.isEmpty,
            onDropURLs: { urls in
                if let first = urls.first {
                    state.bidsPath = first.standardizedFileURL.path
                }
            },
            onBrowse: {
                if let url = openFilePanel(
                    title: "Select BIDS Folder",
                    canChooseFiles: false,
                    canChooseDirectories: true,
                    allowsMultipleSelection: false,
                    allowedTypes: [.folder]
                ).first {
                    state.bidsPath = url.standardizedFileURL.path
                }
            }
        ) {
            if !state.bidsPath.isEmpty {
                selectedPathRow(path: state.bidsPath) {
                    state.bidsPath = ""
                }
            }
        }
    }

    private var lesionMaskInputSection: some View {
        DropZoneCard(
            title: "Reviewed Lesion Mask (.nii.gz, Optional)",
            subtitle: "Drop a manual/reviewed binary lesion mask in T1w space if already drawn (otherwise leave blank for auto nnU-Net)",
            systemImage: "brain.head.profile",
            hasSelection: !state.lesionMaskPath.isEmpty,
            onDropURLs: { urls in
                if let first = urls.first {
                    state.lesionMaskPath = first.standardizedFileURL.path
                }
            },
            onBrowse: {
                if let url = openFilePanel(
                    title: "Select Lesion Mask (.nii or .nii.gz)",
                    canChooseFiles: true,
                    canChooseDirectories: false,
                    allowsMultipleSelection: false,
                    allowedTypes: [.gzip, .data]
                ).first {
                    state.lesionMaskPath = url.standardizedFileURL.path
                }
            }
        ) {
            if !state.lesionMaskPath.isEmpty {
                selectedPathRow(path: state.lesionMaskPath) {
                    state.lesionMaskPath = ""
                }
            }
        }
    }

    private func selectedPathRow(path: String, onClear: @escaping () -> Void) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(.green)
            Text(path)
                .font(.caption)
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer()
            Button(action: onClear) {
                Image(systemName: "xmark.circle.fill")
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
        }
    }

    private var participantMetadataSection: some View {
        @Bindable var state = state
        return GroupBox {
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 10) {
                GridRow {
                    Text("Subject ID").foregroundStyle(.secondary).frame(width: 110, alignment: .trailing)
                    TextField(detected(state.ingestPlan?.subjectId, or: "e.g. P001 or NNC006"), text: $state.subjectIdInput)
                        .textFieldStyle(.roundedBorder)
                    Text("Session ID").foregroundStyle(.secondary).frame(width: 100, alignment: .trailing)
                    TextField(detected(state.ingestPlan?.sessionId, or: "Auto (or e.g. 01)"), text: $state.sessionIdInput)
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 160)
                }
                GridRow {
                    Text("Population").foregroundStyle(.secondary).frame(width: 110, alignment: .trailing)
                    Picker("Population", selection: Binding(
                        get: { state.populationInput },
                        set: { newValue in
                            state.populationInput = newValue
                            state.populationUserEdited = true
                            if state.lesionMaskPath.isEmpty {
                                state.lesionMode = (newValue == "stroke") ? .auto : .none
                            }
                        }
                    )) {
                        ForEach(PipelineConstants.populations, id: \.self) { pop in
                            Text(PipelineConstants.populationDisplayName(pop)).tag(pop)
                        }
                    }
                    .labelsHidden()

                    Text("Response Hand").foregroundStyle(.secondary).frame(width: 100, alignment: .trailing)
                    Picker("Response Hand", selection: Binding(
                        get: { state.responseHandInput },
                        set: { newValue in
                            state.responseHandInput = newValue
                            state.responseHandUserEdited = true
                        }
                    )) {
                        ForEach(PipelineConstants.responseHands, id: \.self) { hand in
                            Text(hand).tag(hand)
                        }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 160)
                }
                GridRow {
                    Text("Acq Date").foregroundStyle(.secondary).frame(width: 110, alignment: .trailing)
                    TextField(detected(state.ingestPlan?.acqDate, or: "Auto from scan / YYYY-MM-DD"), text: $state.acqDateInput)
                        .textFieldStyle(.roundedBorder)
                    Text("Notes").foregroundStyle(.secondary).frame(width: 100, alignment: .trailing)
                    TextField(detected(state.ingestPlan?.notes, or: "Optional session notes"), text: $state.notesInput)
                        .textFieldStyle(.roundedBorder)
                }
            }
            .padding(8)
        } label: {
            Label("Participant Metadata", systemImage: "person.text.rectangle")
                .font(.headline)
        }
    }

    /// Placeholder of an empty field: what the inspection found for it.
    private func detected(_ value: String?, or hint: String) -> String {
        guard let value, !value.isEmpty else { return hint }
        return "Detected: \(value)"
    }

    // MARK: - Step 2: Review Series & Matching

    private var step2View: some View {
        VStack(spacing: 0) {
            if let plan = state.ingestPlan {
                // Top metadata summary strip & session controls
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 14) {
                        HStack(spacing: 4) {
                            Label("sub-", systemImage: "person.fill")
                                .font(.headline)
                            TextField("ID", text: Binding(
                                get: { state.ingestPlan?.subjectId ?? "" },
                                set: { state.setPlanIdentity(subjectId: $0) }
                            ))
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 100)
                            Text("ses-")
                            TextField("01", text: Binding(
                                get: { state.ingestPlan?.sessionId ?? "" },
                                set: { state.setPlanIdentity(sessionId: $0) }
                            ))
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 50)
                        }
                        Text(PipelineConstants.populationDisplayName(plan.population))
                            .font(.caption.weight(.medium))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(Color.accentColor.opacity(0.14), in: Capsule())
                        if let offset = plan.clockOffsetS {
                            Text(String(format: "Clock offset: %+.2fs", offset))
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                        Spacer()

                        fmapStatusChip(title: "Task fmap", valid: plan.fmapSummary.taskPairValid, dirs: plan.fmapSummary.taskPairDirs)
                        fmapStatusChip(title: "HCP fmap", valid: plan.fmapSummary.hcpPairValid, dirs: plan.fmapSummary.hcpPairDirs)

                        Button {
                            Task { await state.revalidateCurrentPlan() }
                        } label: {
                            if state.isRevalidating {
                                ProgressView().controlSize(.small)
                            } else {
                                Label("Revalidate", systemImage: "arrow.triangle.2.circlepath")
                            }
                        }
                        .controlSize(.small)
                        .disabled(state.isRevalidating)
                    }

                    HStack {
                        Toggle(
                            "Follow-up session without T1w (reuse prior session T1w on PC)",
                            isOn: Binding(
                                get: { state.ingestPlan?.allowNoT1w ?? false },
                                set: { newValue in state.editPlan { $0.allowNoT1w = newValue } }
                            )
                        )
                        .toggleStyle(.checkbox)
                        .font(.caption)
                        Spacer()
                        Text(identitySummary(plan))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.horizontal, 18)
                .padding(.vertical, 10)
                .background(Color(nsColor: .controlBackgroundColor))

                Divider()

                // Main review body
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        // Preflight Errors & Warnings
                        if !plan.allIssues.isEmpty {
                            issuesBox(plan: plan)
                        }

                        // Editable Series Table
                        seriesReviewTable(plan: plan)

                        // Behavioral Runs Summary
                        if !plan.behaviorRuns.isEmpty {
                            behaviorRunsPanel(runs: plan.behaviorRuns)
                        }
                    }
                    .padding(18)
                }

                Divider()

                // Step 2 Footer
                HStack {
                    Button {
                        state.ingestStep = 1
                    } label: {
                        Label("Back to Inputs", systemImage: "chevron.left")
                    }

                    Spacer()

                    if state.planNeedsRevalidation {
                        Text(state.isRevalidating ? "Checking the plan…" : "The plan changed. Revalidate it before staging.")
                            .font(.callout.weight(.medium))
                            .foregroundStyle(.secondary)
                    } else {
                        HStack(spacing: 8) {
                            Image(systemName: plan.canStage ? "checkmark.circle.fill" : "xmark.octagon.fill")
                                .foregroundStyle(plan.canStage ? Color.green : Color.red)
                            Text(plan.canStage ? "Plan valid — ready to stage" : "Correct or confirm each error before staging")
                                .font(.callout.weight(.medium))
                                .foregroundStyle(plan.canStage ? Color.primary : Color.red)
                        }
                    }

                    Button {
                        state.ingestStep = 3
                    } label: {
                        Label("Continue to Launch", systemImage: "chevron.right")
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(!state.canStagePlan)
                }
                .padding(.horizontal, 20)
                .padding(.vertical, 12)
                .background(.bar)
            } else {
                ContentUnavailableView("No Inspection Plan", systemImage: "doc.text.magnifyingglass", description: Text("Go back to Step 1 and inspect DICOM or BIDS inputs first."))
            }
        }
    }

    private func fmapStatusChip(title: String, valid: Bool, dirs: [String]) -> some View {
        let dirStr = dirs.isEmpty ? "none" : dirs.joined(separator: "/")
        return HStack(spacing: 4) {
            Circle()
                .fill(valid ? Color.green : Color.orange)
                .frame(width: 7, height: 7)
            Text("\(title): \(valid ? "PEPOLAR (\(dirStr))" : "SyN")")
                .font(.caption)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background((valid ? Color.green : Color.orange).opacity(0.12), in: Capsule())
    }

    private func deduplicated(_ items: [String]) -> [String] {
        var seen = Set<String>()
        var result: [String] = []
        for item in items where seen.insert(item).inserted {
            result.append(item)
        }
        return result
    }

    /// What the scans and the behavior logs say about whose visit this is.
    private func identitySummary(_ plan: IngestPlan) -> String {
        let identity = plan.inputIdentity
        let dates = identity.scanDates.isEmpty ? plan.scanDate : identity.scanDates.joined(separator: ", ")
        let log = [
            plan.behaviorSubjectId.isEmpty ? "" : "sub-\(plan.behaviorSubjectId)",
            plan.behaviorSessionId.isEmpty ? "" : "ses-\(plan.behaviorSessionId)",
            plan.behaviorDate,
        ].filter { !$0.isEmpty }
        return [
            dates.isEmpty ? "" : "Scans: \(dates)",
            identity.patients > 0 ? "\(identity.patients) patient(s), \(identity.studies) study(ies)" : "",
            log.isEmpty ? "" : "Stim-PC logs: \(log.joined(separator: " "))",
        ].filter { !$0.isEmpty }.joined(separator: "  ·  ")
    }

    private func issuesBox(plan: IngestPlan) -> some View {
        let issues = plan.allIssues
        let warnings = deduplicated(issues.filter(\.isWarning).map(\.message))
        return VStack(alignment: .leading, spacing: 8) {
            issueGroup("Errors", issues.filter { !$0.isWarning && !$0.confirmed }, icon: "xmark.octagon.fill", color: .red)
            issueGroup("Confirmed by You", issues.filter { !$0.isWarning && $0.confirmed }, icon: "checkmark.seal.fill", color: .blue)
            issueGroup("Warnings", warnings.map { PlanIssue(id: $0, severity: "warning", message: $0) }, icon: "exclamationmark.triangle.fill", color: .orange)
        }
    }

    @ViewBuilder
    private func issueGroup(_ title: String, _ issues: [PlanIssue], icon: String, color: Color) -> some View {
        if !issues.isEmpty {
            VStack(alignment: .leading, spacing: 6) {
                Label("\(title) (\(issues.count))", systemImage: icon)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(color)
                ForEach(Array(issues.enumerated()), id: \.offset) { _, issue in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text("• \(issue.message)")
                            .font(.caption)
                            .textSelection(.enabled)
                        Spacer(minLength: 8)
                        if issue.offersOnsetCorrection {
                            Button("Apply Correction") { state.setOnsetCorrection(seriesId: issue.seriesId, true) }
                                .help("Shift this run's event onsets by the measured difference when staging")
                        }
                        if issue.canConfirm {
                            Button("Confirm") { state.setIssue(issue, confirmed: true) }
                                .help("I checked this and want to stage it as it is")
                        } else if issue.confirmed {
                            Button("Undo") { state.setIssue(issue, confirmed: false) }
                        }
                    }
                    .controlSize(.small)
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(color.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(color.opacity(0.3)))
        }
    }

    private func seriesReviewTable(plan: IngestPlan) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            // Table Header
            HStack(spacing: 8) {
                Text("Inc").frame(width: 28, alignment: .center)
                Text("# / Series Description").frame(minWidth: 185, maxWidth: .infinity, alignment: .leading)
                Text("Modality").frame(width: 122, alignment: .leading)
                Text("Task & Run").frame(width: 210, alignment: .leading)
                Text("Vols / TR").frame(width: 82, alignment: .leading)
                Text("PE").frame(width: 48, alignment: .center)
                Text("Events Match").frame(width: 148, alignment: .leading)
                Text("Fmap").frame(width: 78, alignment: .center)
                Text("Info").frame(width: 34, alignment: .center)
            }
            .font(.caption.weight(.semibold))
            .foregroundStyle(.secondary)
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(Color(nsColor: .controlBackgroundColor))

            Divider()

            ForEach(Array(plan.series.enumerated()), id: \.element.id) { index, _ in
                SeriesReviewRow(
                    item: bindingForSeries(at: index),
                    taskOptions: state.taskPickerOptions,
                    behaviorRuns: plan.behaviorRuns
                )
                if index < plan.series.count - 1 {
                    Divider()
                }
            }
        }
        .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(.separator))
    }

    private func bindingForSeries(at index: Int) -> Binding<SeriesItem> {
        Binding(
            get: {
                guard let series = state.ingestPlan?.series, series.indices.contains(index) else {
                    return SeriesItem(id: "missing-\(index)")
                }
                return series[index]
            },
            set: { newValue in
                state.editPlan {
                    guard $0.series.indices.contains(index) else { return }
                    $0.series[index] = newValue
                }
            }
        )
    }

    private func behaviorRunsPanel(runs: [BehaviorRun]) -> some View {
        let matchedCount = runs.filter { !$0.matchedSeriesId.isEmpty }.count
        return GroupBox {
            VStack(alignment: .leading, spacing: 6) {
                ForEach(runs) { run in
                    HStack(spacing: 10) {
                        Circle()
                            .fill(run.matchedSeriesId.isEmpty ? Color.orange : Color.green)
                            .frame(width: 8, height: 8)
                        Text("\(run.task)  run-\(String(format: "%02d", run.run))")
                            .font(.callout.weight(.medium))
                            .frame(width: 210, alignment: .leading)
                        Text(run.status)
                            .font(.caption)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(.quaternary, in: Capsule())
                        Text("\(run.nEvents) events · \(Int(run.lastEventS))s")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                        Spacer()
                        if !run.matchedSeriesId.isEmpty {
                            Label("Matched (\(run.matchedSeriesId))", systemImage: "link")
                                .font(.caption)
                                .foregroundStyle(.green)
                        } else {
                            Label("Unmatched", systemImage: "exclamationmark.triangle")
                                .font(.caption)
                                .foregroundStyle(.orange)
                        }
                    }
                    .padding(.vertical, 2)
                }
            }
            .padding(6)
        } label: {
            Label("Stim-PC Behavioral Runs (\(matchedCount)/\(runs.count) matched)", systemImage: "list.bullet.clipboard")
                .font(.headline)
        }
    }

    // MARK: - Step 3: Stage, Relay & Launch

    private var step3View: some View {
        @Bindable var state = state
        return VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    // Launch Configuration Card
                    GroupBox {
                        VStack(alignment: .leading, spacing: 14) {
                            HStack(alignment: .top, spacing: 24) {
                                VStack(alignment: .leading, spacing: 6) {
                                    Text("Stroke Lesion Segmentation")
                                        .font(.subheadline.weight(.semibold))
                                    Picker("Lesion Mode", selection: $state.lesionMode) {
                                        ForEach(LesionMode.allCases) { mode in
                                            Text(mode.title).tag(mode)
                                        }
                                    }
                                    .pickerStyle(.radioGroup)
                                    .labelsHidden()
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)

                                VStack(alignment: .leading, spacing: 6) {
                                    Text("Processing Mode")
                                        .font(.subheadline.weight(.semibold))
                                    Picker("Processing Mode", selection: $state.fastMode) {
                                        Text("Full: FreeSurfer + Surface + Rest (~4h)").tag(false)
                                        Text("Fast: Volume-only (~1h)").tag(true)
                                    }
                                    .pickerStyle(.radioGroup)
                                    .labelsHidden()
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                            }

                            DisclosureGroup("Advanced Pipeline Options") {
                                VStack(alignment: .leading, spacing: 10) {
                                    HStack(spacing: 20) {
                                        Toggle("Reuse existing fMRIPrep (--reuse-preproc)", isOn: $state.reusePreproc)
                                        Toggle("Reuse existing MRIQC (--reuse-qc)", isOn: $state.reuseQc)
                                    }
                                    HStack(spacing: 16) {
                                        Toggle("Override CPU / RAM limits", isOn: $state.useCustomResources)
                                        if state.useCustomResources {
                                            Stepper("Threads: \(state.customThreads)", value: $state.customThreads, in: 1...64)
                                            Stepper("RAM: \(state.customMemMb) MB", value: $state.customMemMb, in: 4000...256000, step: 2000)
                                        }
                                    }
                                }
                                .padding(.top, 8)
                            }
                        }
                        .padding(10)
                    } label: {
                        Label("Launch Configuration — sub-\(state.ingestPlan?.subjectId ?? "")", systemImage: "gearshape.2")
                            .font(.headline)
                    }
                    .disabled(state.isExecutingLaunch)

                    // Action Buttons
                    HStack(spacing: 12) {
                        Button {
                            state.executeStageRelayAndLaunch(launchPipeline: true)
                        } label: {
                            Label("Stage, Upload & Start Pipeline", systemImage: "play.fill")
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)
                        .disabled(state.isExecutingLaunch || !state.canStagePlan)

                        Button {
                            state.executeStageRelayAndLaunch(launchPipeline: false)
                        } label: {
                            Label("Stage & Upload Only", systemImage: "arrow.up.doc")
                        }
                        .controlSize(.large)
                        .disabled(state.isExecutingLaunch || !state.canStagePlan)

                        if state.isExecutingLaunch {
                            Button(role: .destructive) {
                                state.cancelLaunchExecution()
                            } label: {
                                Label("Cancel", systemImage: "stop.circle")
                            }
                            .controlSize(.large)
                        }

                        Spacer()

                        if state.launchCompleted {
                            Button {
                                state.selectedSection = .dashboard
                            } label: {
                                Label("Open in Participants & Jobs", systemImage: "arrow.right.circle.fill")
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.green)
                        }
                    }

                    // 5-Step Live Execution Tracker
                    GroupBox {
                        VStack(alignment: .leading, spacing: 10) {
                            ForEach(state.launchStages) { stage in
                                HStack(spacing: 10) {
                                    stageIcon(stage.state)
                                        .frame(width: 20)
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text("\(stage.id + 1). \(stage.title)")
                                            .font(.callout.weight(.medium))
                                        Text(stage.detail)
                                            .font(.caption)
                                            .foregroundStyle(stage.state == .failed ? Color.red : Color.secondary)
                                            .lineLimit(2)
                                    }
                                    Spacer()
                                }
                            }
                        }
                        .padding(8)
                    } label: {
                        Label("Transfer & Launch Progress", systemImage: "arrow.triangle.branch")
                            .font(.headline)
                    }

                    // Live Scrollable Log Output
                    GroupBox {
                        ScrollViewReader { proxy in
                            ScrollView {
                                LazyVStack(alignment: .leading, spacing: 2) {
                                    if state.launchLogs.isEmpty {
                                        Text("Progress and rsync logs will appear here when staging starts.")
                                            .font(.system(.caption, design: .monospaced))
                                            .foregroundStyle(.secondary)
                                    } else {
                                        ForEach(Array(state.launchLogs.enumerated()), id: \.offset) { idx, line in
                                            Text(line)
                                                .font(.system(.caption, design: .monospaced))
                                                .textSelection(.enabled)
                                                .frame(maxWidth: .infinity, alignment: .leading)
                                                .id(idx)
                                        }
                                    }
                                }
                                .padding(8)
                            }
                            .frame(minHeight: 170, maxHeight: 260)
                            .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 6))
                            .onChange(of: state.launchLogs.count) { _, newCount in
                                if newCount > 0 {
                                    proxy.scrollTo(newCount - 1, anchor: .bottom)
                                }
                            }
                        }
                    } label: {
                        HStack {
                            Label("Live Log Output", systemImage: "terminal")
                                .font(.headline)
                            Spacer()
                            if !state.launchLogs.isEmpty {
                                Button("Copy") {
                                    NSPasteboard.general.clearContents()
                                    NSPasteboard.general.setString(state.launchLogs.joined(separator: "\n"), forType: .string)
                                }
                                .controlSize(.mini)
                            }
                        }
                    }
                }
                .padding(24)
            }

            Divider()

            HStack {
                Button {
                    state.ingestStep = 2
                } label: {
                    Label("Back to Series Review", systemImage: "chevron.left")
                }
                .disabled(state.isExecutingLaunch)
                Spacer()
            }
            .padding(.horizontal, 24)
            .padding(.vertical, 12)
            .background(.bar)
        }
    }

    @ViewBuilder
    private func stageIcon(_ state: StageState) -> some View {
        switch state {
        case .pending:
            Image(systemName: "circle")
                .foregroundStyle(.secondary)
        case .active:
            ProgressView()
                .controlSize(.small)
        case .done:
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(.green)
        case .skipped:
            Image(systemName: "minus.circle")
                .foregroundStyle(.secondary)
        case .failed:
            Image(systemName: "xmark.circle.fill")
                .foregroundStyle(.red)
        }
    }

    // MARK: - NSOpenPanel Helper

    @MainActor
    private func openFilePanel(
        title: String,
        canChooseFiles: Bool,
        canChooseDirectories: Bool,
        allowsMultipleSelection: Bool,
        allowedTypes: [UTType]
    ) -> [URL] {
        let panel = NSOpenPanel()
        panel.title = title
        panel.canChooseFiles = canChooseFiles
        panel.canChooseDirectories = canChooseDirectories
        panel.allowsMultipleSelection = allowsMultipleSelection
        if !allowedTypes.isEmpty && canChooseFiles && !canChooseDirectories {
            panel.allowedContentTypes = allowedTypes
        }
        return panel.runModal() == .OK ? panel.urls : []
    }
}

// MARK: - Series Review Row

private struct SeriesReviewRow: View {
    @Binding var item: SeriesItem
    let taskOptions: [String]
    let behaviorRuns: [BehaviorRun]

    @State private var showDetailsPopover = false

    private var effectiveTaskOptions: [String] {
        var opts = taskOptions.filter { $0 != "hcprest" }
        if !item.task.isEmpty && item.task != "hcprest" && !opts.contains(item.task) {
            opts.append(item.task)
        }
        return opts
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Toggle("", isOn: Binding(
                    get: { item.include },
                    set: { item.include = $0 }
                ))
                .labelsHidden()
                .frame(width: 28, alignment: .center)

                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 4) {
                        Text("#\(item.seriesNumber)")
                            .font(.caption.monospacedDigit().weight(.semibold))
                            .foregroundStyle(.secondary)
                        Text(item.seriesDescription.isEmpty ? item.protocolName : item.seriesDescription)
                            .font(.callout.weight(.medium))
                            .lineLimit(1)
                    }
                    if !item.bidsRelpath.isEmpty {
                        Text(item.bidsRelpath)
                            .font(.system(.caption2, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }
                .frame(minWidth: 185, maxWidth: .infinity, alignment: .leading)

                Picker("Modality", selection: Binding(
                    get: { item.modality },
                    set: { newVal in
                        let oldVal = item.modality
                        item.modality = newVal
                        if newVal == "bold_rest" {
                            item.task = "hcprest"
                        } else if newVal == "bold_task" && (oldVal == "bold_rest" || item.task == "hcprest") {
                            item.task = ""
                        }
                        if newVal == "ignore" {
                            item.include = false
                        }
                    }
                )) {
                    ForEach(PipelineConstants.modalities, id: \.self) { mod in
                        Text(PipelineConstants.modalityDisplayName(mod)).tag(mod)
                    }
                }
                .labelsHidden()
                .frame(width: 122)

                // Task & Run controls
                HStack(spacing: 4) {
                    if item.modality == "bold_task" {
                        Picker("Task", selection: Binding(
                            get: { item.task == "hcprest" ? "" : item.task },
                            set: { item.task = $0 }
                        )) {
                            ForEach(effectiveTaskOptions, id: \.self) { t in
                                Text(t.isEmpty ? "— Select task —" : t).tag(t)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 140)

                        Stepper(value: Binding(
                            get: { max(1, item.run) },
                            set: { item.run = $0 }
                        ), in: 1...20) {
                            Text("r\(item.run)")
                                .font(.caption.monospacedDigit())
                        }
                        .frame(width: 66)
                    } else if item.modality == "bold_rest" {
                        Text("hcprest")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                            .frame(width: 140, alignment: .leading)

                        Stepper(value: Binding(
                            get: { max(1, item.run) },
                            set: { item.run = $0 }
                        ), in: 1...20) {
                            Text("r\(item.run)")
                                .font(.caption.monospacedDigit())
                        }
                        .frame(width: 66)
                    } else if item.modality == "fmap_task" || item.modality == "fmap_hcp" {
                        Text(item.fmapAcq.isEmpty ? "auto acq" : "acq-\(item.fmapAcq)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        Text("—")
                            .font(.caption)
                            .foregroundStyle(.tertiary)
                    }
                }
                .frame(width: 210, alignment: .leading)

                // Volumes & TR
                VStack(alignment: .leading, spacing: 1) {
                    Text("\(item.nVolumes) vol")
                        .font(.caption.monospacedDigit())
                    Text(String(format: "TR %.2fs", item.trS))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                .frame(width: 82, alignment: .leading)

                // PE Direction
                Text(item.peDirection.isEmpty ? "—" : item.peDirection)
                    .font(.caption.monospaced())
                    .frame(width: 48, alignment: .center)

                // Events Match + Interactive Assignment Menu
                eventsMatchControl
                    .frame(width: 148, alignment: .leading)

                // Fieldmap Pairing badge
                fmapBadge
                    .frame(width: 78, alignment: .center)

                // Warnings/Errors popover button
                Button {
                    showDetailsPopover.toggle()
                } label: {
                    if !item.errors.isEmpty {
                        Image(systemName: "xmark.octagon.fill")
                            .foregroundStyle(.red)
                    } else if !item.warnings.isEmpty {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(.orange)
                    } else {
                        Image(systemName: "info.circle")
                            .foregroundStyle(.secondary)
                    }
                }
                .buttonStyle(.borderless)
                .frame(width: 34, alignment: .center)
                .popover(isPresented: $showDetailsPopover) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Series #\(item.seriesNumber) — \(item.seriesDescription)")
                            .font(.headline)
                        Text("Acq Time: \(item.acquisitionTime.isEmpty ? "n/a" : item.acquisitionTime)")
                            .font(.caption)
                        if !item.bidsRelpath.isEmpty {
                            Text("BIDS: \(item.bidsRelpath)")
                                .font(.system(.caption, design: .monospaced))
                        }
                        if !item.matchedEventsTsv.isEmpty {
                            Text("Events: \(URL(fileURLWithPath: item.matchedEventsTsv).lastPathComponent)")
                                .font(.caption)
                            if let shift = item.clockResidualSignedS, item.applyOnsetCorrection || (3...30).contains(abs(shift)) {
                                Toggle(String(format: "Shift the event onsets by %+.1f s", shift), isOn: $item.applyOnsetCorrection)
                                    .font(.caption)
                            }
                        }
                        if !item.errors.isEmpty {
                            Divider()
                            ForEach(Array(item.errors.enumerated()), id: \.offset) { _, err in
                                Label(err, systemImage: "xmark.octagon.fill")
                                    .font(.caption)
                                    .foregroundStyle(.red)
                            }
                        }
                        if !item.warnings.isEmpty {
                            Divider()
                            ForEach(Array(item.warnings.enumerated()), id: \.offset) { _, w in
                                Label(w, systemImage: "exclamationmark.triangle.fill")
                                    .font(.caption)
                                    .foregroundStyle(.orange)
                            }
                        }
                    }
                    .padding(12)
                    .frame(width: 340, alignment: .leading)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .opacity(item.include ? 1.0 : 0.5)
        }
    }

    @ViewBuilder
    private var eventsMatchControl: some View {
        if item.modality != "bold_task" {
            Text("—").font(.caption).foregroundStyle(.tertiary)
        } else {
            Menu {
                if !behaviorRuns.isEmpty {
                    Section("Behavior Runs") {
                        ForEach(behaviorRuns) { run in
                            Button {
                                assignBehaviorRun(run)
                            } label: {
                                Text(behaviorRunMenuTitle(run))
                            }
                        }
                    }
                    Divider()
                }
                Button("Browse events.tsv…") {
                    browseEventsTsv()
                }
                if !item.matchedEventsTsv.isEmpty {
                    Divider()
                    Button("Clear Events", role: .destructive) {
                        clearEvents()
                    }
                }
            } label: {
                HStack(spacing: 4) {
                    eventsMatchBadgeContent
                    Spacer(minLength: 2)
                    Image(systemName: "chevron.up.chevron.down")
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                }
                .contentShape(Rectangle())
            }
            // The borderless style would show only the first text of the label and hide the clock difference.
            .menuStyle(.button)
            .buttonStyle(.plain)
            .menuIndicator(.hidden)
        }
    }

    @ViewBuilder
    private var eventsMatchBadgeContent: some View {
        if !item.matchedEventsTsv.isEmpty {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 4) {
                    Circle()
                        .fill(["order", "ambiguous"].contains(item.matchConfidence) ? Color.orange : Color.green)
                        .frame(width: 6, height: 6)
                    Text(item.matchConfidence)
                        .font(.caption2.weight(.semibold))
                    if let res = item.clockResidualSignedS ?? item.clockResidualS {
                        Text(String(format: item.applyOnsetCorrection ? "shift %+.1fs" : "Δ%+.1fs", res))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(abs(res) > 3 && !item.applyOnsetCorrection ? Color.orange : Color.secondary)
                    }
                }
                HStack(spacing: 4) {
                    if let logRun = item.behaviorRun, logRun != item.run {
                        Text("log r\(logRun)")
                            .foregroundStyle(.orange)
                            .fixedSize()
                    }
                    Text(URL(fileURLWithPath: item.matchedEventsTsv).lastPathComponent)
                        .foregroundStyle(.secondary)
                        .truncationMode(.middle)
                }
                .font(.caption2)
                .lineLimit(1)
            }
        } else {
            Label("Unmatched", systemImage: "exclamationmark.triangle.fill")
                .font(.caption2)
                .foregroundStyle(.orange)
        }
    }

    private func behaviorRunMenuTitle(_ run: BehaviorRun) -> String {
        let taskLabel = run.task.isEmpty ? "unknown" : run.task
        let runStr = String(format: "r%02d", max(1, run.run))
        let statusStr = run.status.isEmpty ? "unknown" : run.status
        let matchTag: String
        if run.matchedSeriesId == item.id || (!item.matchedEventsTsv.isEmpty && run.eventsTsv == item.matchedEventsTsv) {
            matchTag = "✓ assigned here"
        } else if !run.matchedSeriesId.isEmpty {
            matchTag = "matched: \(run.matchedSeriesId)"
        } else {
            matchTag = "unmatched"
        }
        return "\(taskLabel) \(runStr) [\(statusStr)] — \(matchTag)"
    }

    private func assignBehaviorRun(_ run: BehaviorRun) {
        item.assignEvents(tsv: run.eventsTsv, json: run.eventsJson, confidence: "manual")
        if item.task.isEmpty && !run.task.isEmpty && run.task != "hcprest" {
            item.task = run.task
        }
    }

    @MainActor
    private func browseEventsTsv() {
        let panel = NSOpenPanel()
        panel.title = "Select events.tsv File"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        var allowed: [UTType] = [.tabSeparatedText]
        if let tsvType = UTType(filenameExtension: "tsv"), !allowed.contains(tsvType) {
            allowed.append(tsvType)
        }
        panel.allowedContentTypes = allowed
        guard panel.runModal() == .OK, let url = panel.url else { return }

        let tsvPath = url.standardizedFileURL.path
        let siblingJsonPath: String
        if tsvPath.lowercased().hasSuffix(".tsv") {
            let candidate = String(tsvPath.dropLast(4)) + ".json"
            siblingJsonPath = FileManager.default.fileExists(atPath: candidate) ? candidate : ""
        } else {
            let candidate = url.deletingPathExtension().appendingPathExtension("json").path
            siblingJsonPath = FileManager.default.fileExists(atPath: candidate) ? candidate : ""
        }

        item.assignEvents(tsv: tsvPath, json: siblingJsonPath, confidence: "manual")
        if item.task.isEmpty, let inferred = Self.inferTaskFromFilename(url.lastPathComponent), inferred != "hcprest" {
            item.task = inferred
        }
    }

    private func clearEvents() {
        item.assignEvents(tsv: "", json: "", confidence: "unmatched")
    }

    private static func inferTaskFromFilename(_ filename: String) -> String? {
        let lower = filename.lowercased()
        guard let range = lower.range(of: "task-") else { return nil }
        let rest = lower[range.upperBound...]
        let end = rest.firstIndex(where: { $0 == "_" || $0 == "." }) ?? rest.endIndex
        let label = String(rest[..<end])
        return label.isEmpty ? nil : label
    }

    @ViewBuilder
    private var fmapBadge: some View {
        switch item.fmapPairing {
        case "pepolar":
            Text("PEPOLAR")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.green)
                .padding(.horizontal, 7)
                .padding(.vertical, 2)
                .background(Color.green.opacity(0.14), in: Capsule())
        case "syn_fallback":
            Text("SyN")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.orange)
                .padding(.horizontal, 7)
                .padding(.vertical, 2)
                .background(Color.orange.opacity(0.16), in: Capsule())
        default:
            Text("—")
                .font(.caption)
                .foregroundStyle(.tertiary)
        }
    }
}

// MARK: - Reusable Drag-and-Drop Card

private struct DropZoneCard<Content: View>: View {
    let title: String
    let subtitle: String
    let systemImage: String
    let hasSelection: Bool
    let onDropURLs: ([URL]) -> Void
    let onBrowse: () -> Void
    @ViewBuilder let content: () -> Content

    @State private var isTargeted = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                Image(systemName: systemImage)
                    .font(.title2)
                    .foregroundStyle(isTargeted ? Color.accentColor : (hasSelection ? Color.green : Color.secondary))
                    .frame(width: 30)

                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.subheadline.weight(.semibold))
                    Text(subtitle)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Spacer()

                Button("Browse…", action: onBrowse)
                    .controlSize(.small)
            }

            content()
        }
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: 10)
                .fill(isTargeted ? Color.accentColor.opacity(0.08) : Color(nsColor: .controlBackgroundColor))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .strokeBorder(
                    isTargeted ? Color.accentColor : Color.secondary.opacity(0.35),
                    style: StrokeStyle(lineWidth: isTargeted ? 2 : 1, dash: hasSelection ? [] : [6, 4])
                )
        )
        .onDrop(of: [.fileURL], isTargeted: $isTargeted) { providers in
            for provider in providers {
                _ = provider.loadObject(ofClass: URL.self) { url, _ in
                    guard let url else { return }
                    Task { @MainActor in
                        onDropURLs([url])
                    }
                }
            }
            return !providers.isEmpty
        }
    }
}
