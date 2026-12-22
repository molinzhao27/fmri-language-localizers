// Participants & Jobs dashboard with live 7-step progress, lesion review handoff, remote plan inspector, and log viewer.

import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ParticipantsDashboardView: View {
    @Environment(AppState.self) private var state

    var body: some View {
        HSplitView {
            subjectListPane
                .frame(minWidth: 270, idealWidth: 310, maxWidth: 380)

            detailPane
                .frame(minWidth: 520, maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    // MARK: - Left Pane: Subject List

    private var subjectListPane: some View {
        @Bindable var state = state
        return VStack(spacing: 0) {
            HStack(spacing: 8) {
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .foregroundStyle(.secondary)
                    TextField("Filter participants…", text: $state.subjectSearchText)
                        .textFieldStyle(.plain)
                    if !state.subjectSearchText.isEmpty {
                        Button {
                            state.subjectSearchText = ""
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 6))
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(.separator))

                Button {
                    Task { await state.refreshSubjects() }
                } label: {
                    if state.isLoadingSubjects {
                        ProgressView().controlSize(.small)
                    } else {
                        Image(systemName: "arrow.clockwise")
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Refresh participants from remote PC")
            }
            .padding(10)

            Divider()

            if state.filteredSubjects.isEmpty {
                VStack(spacing: 10) {
                    Spacer()
                    if state.isLoadingSubjects {
                        ProgressView("Loading participants…")
                    } else {
                        Image(systemName: "person.2.slash")
                            .font(.largeTitle)
                            .foregroundStyle(.secondary)
                        Text(state.subjects.isEmpty ? "No Participants Found" : "No Matching Participants")
                            .font(.headline)
                        Text(state.subjects.isEmpty ? "Ingest a new participant or check your profile connection." : "Try a different search filter.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                    }
                    Spacer()
                }
                .padding()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                List(selection: Binding(
                    get: { state.selectedSubjectId },
                    set: { state.selectSubject($0) }
                )) {
                    ForEach(state.filteredSubjects) { subject in
                        SubjectListRow(subject: subject)
                            .tag(subject.subjectId)
                    }
                }
                .listStyle(.inset)
            }

            Divider()

            HStack {
                Text("\(state.subjects.count) participant(s)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Button {
                    Task { await state.syncResults(subjectId: "") }
                } label: {
                    Label("Sync All", systemImage: "arrow.down.circle")
                        .font(.caption)
                }
                .controlSize(.small)
                .disabled(state.isSyncing)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(.bar)
        }
    }

    // MARK: - Right Pane: Participant Detail

    @ViewBuilder
    private var detailPane: some View {
        if let subject = state.selectedSubject {
            ParticipantDetailView(subject: subject)
        } else {
            ContentUnavailableView(
                "Select a Participant",
                systemImage: "person.crop.rectangle.stack",
                description: Text("Choose a participant on the left to inspect pipeline progress, lesion masks, remote passes, and live logs.")
            )
        }
    }
}

// MARK: - Subject List Row

private struct SubjectListRow: View {
    let subject: SubjectStatus

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Text("sub-\(subject.subjectId)")
                    .font(.headline)
                Spacer()
                SubjectStatusPill(subject: subject)
            }

            HStack(spacing: 6) {
                if !subject.population.isEmpty {
                    Text(PipelineConstants.populationDisplayName(subject.population))
                        .font(.caption2.weight(.medium))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1)
                        .background(.quaternary, in: Capsule())
                }

                if subject.lesionSource == "reviewed" {
                    Label("Reviewed", systemImage: "checkmark.seal.fill")
                        .font(.caption2)
                        .foregroundStyle(.green)
                } else if subject.lesionSource == "nnunet" {
                    Label("nnU-Net", systemImage: "brain.head.profile")
                        .font(.caption2)
                        .foregroundStyle(.purple)
                }

                if !subject.unprocessedSessions.isEmpty {
                    Label("Needs processing", systemImage: "exclamationmark.arrow.circlepath")
                        .font(.caption2)
                        .foregroundStyle(.orange)
                }

                Spacer()

                if subject.localDerivativesSynced {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.caption)
                        .foregroundStyle(.green)
                        .help("Derivatives synced locally on this Mac")
                }
            }
        }
        .padding(.vertical, 4)
    }
}

// MARK: - Status Pill

struct SubjectStatusPill: View {
    let subject: SubjectStatus

    var label: String {
        switch subject.state {
        case "RUNNING":
            return "Running \(subject.stepIndex)/\(subject.stepTotal)"
        case "DONE":
            return "Done"
        case "DONE_REVIEW":
            return "Complete (review failed checks)"
        case "INCOMPLETE_QC":
            return "Incomplete QC"
        case "FAILED":
            return "Failed"
        case "NOT_STARTED":
            return "Not Started"
        default:
            return subject.state
        }
    }

    var color: Color {
        switch subject.state {
        case "RUNNING": .blue
        case "DONE": .green
        case "DONE_REVIEW", "INCOMPLETE_QC": .orange
        case "FAILED": .red
        default: .secondary
        }
    }

    var body: some View {
        HStack(spacing: 4) {
            if subject.state == "RUNNING" {
                Circle()
                    .fill(color)
                    .frame(width: 6, height: 6)
            }
            Text(label)
                .font(.caption2.weight(.semibold))
        }
        .foregroundStyle(color)
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(color.opacity(0.14), in: Capsule())
    }
}

// MARK: - Participant Detail View

private struct ParticipantDetailView: View {
    @Environment(AppState.self) private var state
    let subject: SubjectStatus

    var body: some View {
        @Bindable var state = state
        return ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                headerCard
                pipelineProgressCard
                if !state.dashboardLogs.isEmpty { transferLogCard }
                lesionReviewCard
                remotePlanCard
                liveLogCard
            }
            .padding(20)
        }
        .sheet(isPresented: $state.showRerunSheet) {
            RerunOptionsSheet(subject: subject)
        }
        .sheet(isPresented: $state.showRemotePlanSheet) {
            if let plan = state.selectedRemotePlan {
                RemotePlanDetailSheet(plan: plan)
            }
        }
    }

    // MARK: Header & Quick Actions

    private var headerCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 10) {
                        Text("sub-\(subject.subjectId)")
                            .font(.title2.bold())
                        SubjectStatusPill(subject: subject)
                        if let pid = subject.pid, subject.state == "RUNNING" {
                            Text("PID \(pid)")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }

                    HStack(spacing: 12) {
                        Label(
                            subject.sessions.isEmpty ? "No sessions" : "Sessions: \(subject.sessions.map { "ses-\($0)" }.joined(separator: ", "))",
                            systemImage: "calendar"
                        )
                        Label(PipelineConstants.populationDisplayName(subject.population), systemImage: "person")
                        Label("Hand: \(subject.responseHand)", systemImage: "hand.raised")
                        if !subject.lastUpdated.isEmpty {
                            Text("Updated: \(subject.lastUpdated)")
                                .foregroundStyle(.tertiary)
                        }
                    }
                    .font(.caption)
                    .foregroundStyle(.secondary)

                    if !subject.unprocessedSessions.isEmpty {
                        Label(
                            "Added or replaced since the last run: \(subject.unprocessedSessions.map { "ses-\($0)" }.joined(separator: ", ")). Re-run to process.",
                            systemImage: "exclamationmark.arrow.circlepath"
                        )
                        .font(.caption)
                        .foregroundStyle(.orange)
                    }

                    if !subject.note.isEmpty {
                        Text(subject.note)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                Spacer()
            }

            // Quick Action Bar
            HStack(spacing: 8) {
                Button {
                    state.showRerunSheet = true
                } label: {
                    Label(subject.state == "NOT_STARTED" ? "Run…" : "Re-run…", systemImage: "play.fill")
                }
                .buttonStyle(.borderedProminent)
                .disabled(subject.state == "RUNNING" || state.isMutatingJob)

                if subject.state == "RUNNING" {
                    Button(role: .destructive) {
                        Task { await state.stopJob(subjectId: subject.subjectId) }
                    } label: {
                        Label("Stop", systemImage: "stop.fill")
                    }
                    .buttonStyle(.bordered)
                    .disabled(state.isMutatingJob)
                }

                Button {
                    Task { await state.syncResults(subjectId: subject.subjectId) }
                } label: {
                    Label("Sync to MBP", systemImage: "arrow.down.circle")
                }
                .buttonStyle(.bordered)
                .disabled(state.isSyncing)

                Divider().frame(height: 18)

                Button {
                    state.openHTMLReport(subject: subject)
                } label: {
                    Label("Open Report", systemImage: "doc.richtext")
                }
                .buttonStyle(.bordered)
                .disabled(!subject.hasReportLocal && subject.localReportPath.isEmpty && subject.localViewerPath.isEmpty)

                Button {
                    state.openInViewer(subject: subject)
                } label: {
                    Label("Open in fMRIViewer", systemImage: "cube.transparent")
                }
                .buttonStyle(.bordered)

                Button {
                    state.revealInFinder(subject: subject)
                } label: {
                    Label("Finder", systemImage: "folder")
                }
                .buttonStyle(.bordered)

                Spacer()
            }
        }
        .padding(14)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(.separator))
    }

    // MARK: 7-Step Visual Pipeline Progress Bar

    private var pipelineProgressCard: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 6) {
                    ForEach(Array(PipelineConstants.pipelineSteps.enumerated()), id: \.offset) { idx, stepName in
                        let stepNumber = idx + 1
                        let status = stepVisualState(stepNumber: stepNumber)
                        VStack(spacing: 6) {
                            RoundedRectangle(cornerRadius: 4)
                                .fill(status.barColor)
                                .frame(height: 8)
                            HStack(spacing: 3) {
                                Image(systemName: status.icon)
                                    .font(.caption2)
                                    .foregroundStyle(status.barColor)
                                Text(stepName)
                                    .font(.caption2.weight(status == .active ? .semibold : .regular))
                                    .lineLimit(1)
                                    .minimumScaleFactor(0.8)
                            }
                        }
                        .frame(maxWidth: .infinity)
                    }
                }

                if !subject.stepLabel.isEmpty {
                    HStack {
                        Text("Current Stage:")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.secondary)
                        Text(subject.stepLabel)
                            .font(.caption)
                        Spacer()
                        Text("Step \(subject.stepIndex) of \(subject.stepTotal)")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .padding(8)
        } label: {
            Label("Pipeline Progress (7 Stages)", systemImage: "chart.bar.xaxis")
                .font(.headline)
        }
    }

    private enum VisualStepState {
        case done, active, failed, pending

        var barColor: Color {
            switch self {
            case .done: .green
            case .active: .blue
            case .failed: .red
            case .pending: Color.secondary.opacity(0.25)
            }
        }

        var icon: String {
            switch self {
            case .done: "checkmark.circle.fill"
            case .active: "circle.dotted.circle.fill"
            case .failed: "xmark.circle.fill"
            case .pending: "circle"
            }
        }
    }

    private func stepVisualState(stepNumber: Int) -> VisualStepState {
        if subject.isFinished {
            return .done
        }
        if subject.state == "NOT_STARTED" || subject.stepIndex <= 0 {
            return .pending
        }
        if stepNumber < subject.stepIndex {
            return .done
        }
        if stepNumber == subject.stepIndex {
            if subject.state == "FAILED" { return .failed }
            if subject.state == "RUNNING" { return .active }
            return .done
        }
        return .pending
    }

    // MARK: Last Sync or Mask Upload

    private var transferLogCard: some View {
        GroupBox {
            ScrollView {
                Text(state.dashboardLogs.joined(separator: "\n"))
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8)
            }
            .frame(maxHeight: 160)
        } label: {
            Label("Last Transfer: Files Kept, Replaced and Backed Up", systemImage: "arrow.down.doc")
                .font(.headline)
        }
    }

    // MARK: Lesion Review Card

    private var lesionReviewCard: some View {
        GroupBox {
            HStack(spacing: 16) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text("Lesion Source:")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                        lesionSourceBadge(subject.lesionSource)
                    }
                    if let vol = subject.lesionVolumeCm3 {
                        Text(String(format: "Lesion Volume: %.1f cm³", vol))
                            .font(.callout.monospacedDigit())
                    } else {
                        Text("Lesion Volume: not computed")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                Spacer()

                Button {
                    chooseAndUploadLesionMask()
                } label: {
                    if state.isUploadingLesion {
                        HStack(spacing: 6) {
                            ProgressView().controlSize(.small)
                            Text("Uploading…")
                        }
                    } else {
                        Label("Upload Reviewed Mask…", systemImage: "square.and.arrow.up")
                    }
                }
                .buttonStyle(.bordered)
                .disabled(state.isUploadingLesion)

                Button {
                    Task {
                        await state.startOrRerunJob(
                            subjectId: subject.subjectId,
                            lesionMode: .reuse,
                            fast: false,
                            reusePreproc: false,
                            reuseQc: true
                        )
                    }
                } label: {
                    Label("Re-run with Reviewed Lesion (--reuse-lesion)", systemImage: "arrow.clockwise.circle.fill")
                }
                .buttonStyle(.borderedProminent)
                .disabled(subject.state == "RUNNING" || state.isMutatingJob || subject.lesionSource != "reviewed")
                .help(subject.lesionSource == "reviewed" ? "" : "Upload a reviewed mask first")
            }
            .padding(8)
        } label: {
            Label("Stroke Lesion Review", systemImage: "brain.head.profile")
                .font(.headline)
        }
    }

    private func lesionSourceBadge(_ source: String) -> some View {
        let (title, color): (String, Color) = switch source {
        case "reviewed": ("Reviewed", .green)
        case "nnunet": ("Auto nnU-Net", .purple)
        default: ("None", .secondary)
        }
        return Text(title)
            .font(.caption.weight(.semibold))
            .foregroundStyle(color)
            .padding(.horizontal, 8)
            .padding(.vertical, 2)
            .background(color.opacity(0.14), in: Capsule())
    }

    @MainActor
    private func chooseAndUploadLesionMask() {
        let panel = NSOpenPanel()
        panel.title = "Select Reviewed Lesion Mask (.nii or .nii.gz)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.gzip, .data]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        Task {
            await state.uploadReviewedLesion(subjectId: subject.subjectId, maskPath: url.path)
        }
    }

    // MARK: Remote Plan Inspector Card

    private var remotePlanCard: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 8) {
                if state.isLoadingRemotePlan {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text("Inspecting remote preprocess plan…")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(6)
                } else if let plan = state.selectedRemotePlan {
                    if plan.passes.isEmpty {
                        Text("No fMRIPrep passes detected yet.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(plan.passes) { pass in
                            HStack(spacing: 10) {
                                Text(pass.key)
                                    .font(.system(.caption, design: .monospaced).weight(.semibold))
                                Text("ses-\(pass.session)")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                let isPepolar = pass.correction.uppercased().contains("PEPOLAR")
                                Text(pass.correction.isEmpty ? "SyN" : pass.correction)
                                    .font(.caption2.weight(.semibold))
                                    .foregroundStyle(isPepolar ? .green : .orange)
                                    .padding(.horizontal, 7)
                                    .padding(.vertical, 2)
                                    .background((isPepolar ? Color.green : Color.orange).opacity(0.14), in: Capsule())
                                Spacer()
                                Text("\(pass.bold.count) BOLD · \(pass.fieldmaps.count) fmap")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            .padding(.vertical, 2)
                        }
                    }

                    if !plan.warnings.isEmpty {
                        Divider()
                        ForEach(plan.warnings, id: \.self) { warn in
                            Label(warn, systemImage: "exclamationmark.triangle.fill")
                                .font(.caption)
                                .foregroundStyle(.orange)
                        }
                    }
                } else {
                    Text("Click Refresh to inspect remote preprocess passes and fieldmap pairing on the PC.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(8)
        } label: {
            HStack {
                Label("Remote Plan Inspector", systemImage: "checklist")
                    .font(.headline)
                Spacer()
                if state.selectedRemotePlan != nil {
                    Button("Details…") {
                        state.showRemotePlanSheet = true
                    }
                    .controlSize(.mini)
                }
                Button {
                    Task { await state.loadRemotePlan(subjectId: subject.subjectId) }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .controlSize(.mini)
                .disabled(state.isLoadingRemotePlan)
            }
        }
    }

    // MARK: Live Pipeline Log Viewer

    private var liveLogCard: some View {
        @Bindable var state = state
        return GroupBox {
            VStack(spacing: 0) {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 2) {
                            if state.logLines.isEmpty {
                                Text(state.isLoadingLog ? "Loading log…" : "No remote log lines available yet.")
                                    .font(.system(.caption, design: .monospaced))
                                    .foregroundStyle(.secondary)
                            } else {
                                ForEach(Array(state.logLines.enumerated()), id: \.offset) { idx, line in
                                    Text(line)
                                        .font(.system(.caption, design: .monospaced))
                                        .textSelection(.enabled)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .id(idx)
                                }
                            }
                        }
                        .padding(10)
                    }
                    .frame(minHeight: 220, maxHeight: 340)
                    .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 6))
                    .onChange(of: state.logLines.count) { _, newCount in
                        if state.followLogTail && newCount > 0 {
                            proxy.scrollTo(newCount - 1, anchor: .bottom)
                        }
                    }
                }
            }
            .padding(4)
        } label: {
            HStack(spacing: 10) {
                Label("Live Pipeline Log", systemImage: "terminal")
                    .font(.headline)
                if state.logTotalBytes > 0 {
                    Text("(\(ByteCountFormatter.string(fromByteCount: Int64(state.logTotalBytes), countStyle: .file)))")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Toggle("Follow Tail", isOn: $state.followLogTail)
                    .toggleStyle(.checkbox)
                    .controlSize(.small)
                Button("Copy") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(state.logLines.joined(separator: "\n"), forType: .string)
                }
                .controlSize(.mini)
                .disabled(state.logLines.isEmpty)
                Button {
                    Task { await state.refreshLogTail(subjectId: subject.subjectId) }
                } label: {
                    if state.isLoadingLog {
                        ProgressView().controlSize(.mini)
                    } else {
                        Image(systemName: "arrow.clockwise")
                    }
                }
                .controlSize(.mini)
            }
        }
    }
}

// MARK: - Run / Re-run Options Sheet

private struct RerunOptionsSheet: View {
    @Environment(AppState.self) private var state
    @Environment(\.dismiss) private var dismiss
    let subject: SubjectStatus

    @State private var lesionMode: LesionMode = .none
    @State private var fast: Bool = false
    @State private var reusePreproc: Bool = false
    @State private var reuseQc: Bool = false
    @State private var useCustomResources: Bool = false
    @State private var threads: Int = 16
    @State private var memMb: Int = 28000

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Run Pipeline — sub-\(subject.subjectId)")
                .font(.title3.bold())

            Form {
                Picker("Lesion Segmentation", selection: $lesionMode) {
                    ForEach(LesionMode.allCases) { mode in
                        Text(mode.title).tag(mode)
                    }
                }
                if lesionMode == .reuse && subject.lesionSource != "reviewed" {
                    Label(
                        subject.lesionSource == "none" ? "There is no stored lesion mask to reuse." : "The stored lesion mask has not been reviewed.",
                        systemImage: "exclamationmark.triangle.fill"
                    )
                    .font(.caption)
                    .foregroundStyle(.orange)
                }

                Toggle("Fast Mode (Volume-only, skip FreeSurfer & rest, ~1h)", isOn: $fast)
                Toggle("Reuse existing fMRIPrep (--reuse-preproc)", isOn: $reusePreproc)
                Toggle("Reuse existing MRIQC (--reuse-qc)", isOn: $reuseQc)

                Section("Resources") {
                    Toggle("Override CPU / RAM limits", isOn: $useCustomResources)
                    if useCustomResources {
                        Stepper("Threads: \(threads)", value: $threads, in: 1...64)
                        Stepper("RAM: \(memMb) MB", value: $memMb, in: 4000...256000, step: 2000)
                    }
                }
            }
            .formStyle(.grouped)

            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Start Pipeline") {
                    let t = useCustomResources ? threads : nil
                    let m = useCustomResources ? memMb : nil
                    dismiss()
                    Task {
                        await state.startOrRerunJob(
                            subjectId: subject.subjectId,
                            lesionMode: lesionMode,
                            fast: fast,
                            reusePreproc: reusePreproc,
                            reuseQc: reuseQc,
                            totalThreads: t,
                            totalMemMb: m
                        )
                    }
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 480)
        .onAppear {
            if subject.lesionSource == "reviewed" {
                lesionMode = .reuse
            } else if subject.population == "stroke" {
                lesionMode = .auto
            } else {
                lesionMode = .none
            }
            if let profile = state.activeProfile {
                threads = profile.totalThreads
                memMb = profile.totalMemMb
            }
        }
    }
}

// MARK: - Remote Plan Detail Sheet

private struct RemotePlanDetailSheet: View {
    @Environment(\.dismiss) private var dismiss
    let plan: RemotePlan

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Remote Plan — sub-\(plan.subject)")
                    .font(.title3.bold())
                Spacer()
                Button("Done") { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }

            if let mask = plan.lesionMask, !mask.isEmpty {
                HStack(spacing: 8) {
                    Label("Lesion Mask (\(plan.lesionSource ?? "present")):", systemImage: "brain.head.profile")
                        .font(.callout.weight(.semibold))
                    Text(mask)
                        .font(.system(.caption, design: .monospaced))
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
            }

            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    ForEach(plan.passes) { pass in
                        GroupBox {
                            VStack(alignment: .leading, spacing: 6) {
                                HStack {
                                    Text("Session: ses-\(pass.session)")
                                    Spacer()
                                    Text(pass.rest ? "Resting-State" : "Task BOLD")
                                    Text("•")
                                    Text(pass.correction)
                                        .fontWeight(.semibold)
                                        .foregroundStyle(pass.correction.uppercased().contains("PEPOLAR") ? .green : .orange)
                                }
                                .font(.caption)

                                if !pass.anatomy.isEmpty {
                                    Text("Anatomy: \(pass.anatomy)")
                                        .font(.system(.caption2, design: .monospaced))
                                        .foregroundStyle(.secondary)
                                }
                                if !pass.fieldmaps.isEmpty {
                                    Text("Fieldmaps:")
                                        .font(.caption2.weight(.semibold))
                                    ForEach(pass.fieldmaps, id: \.self) { fm in
                                        Text("  \(fm)")
                                            .font(.system(.caption2, design: .monospaced))
                                            .foregroundStyle(.secondary)
                                    }
                                }
                                Text("BOLD runs (\(pass.bold.count)):")
                                    .font(.caption2.weight(.semibold))
                                ForEach(pass.bold, id: \.self) { b in
                                    Text("  \(b)")
                                        .font(.system(.caption2, design: .monospaced))
                                        .foregroundStyle(.secondary)
                                }
                            }
                            .padding(6)
                        } label: {
                            Text(pass.key).font(.headline)
                        }
                    }
                }
            }
        }
        .padding(20)
        .frame(width: 640, height: 500)
    }
}
