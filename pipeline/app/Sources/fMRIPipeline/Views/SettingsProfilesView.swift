// Dataset profiles management and live connection/container preflight diagnostics.

import SwiftUI

struct SettingsProfilesView: View {
    @Environment(AppState.self) private var state

    @State private var selectedProfileId: String = ""
    @State private var draft: DatasetProfile = DatasetProfile(id: "new-profile", name: "New Dataset Profile")
    @State private var isCreatingNew: Bool = false
    @State private var isSaving: Bool = false

    var body: some View {
        HSplitView {
            profileListPane
                .frame(minWidth: 220, idealWidth: 250, maxWidth: 300)

            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    diagnosticsPanel
                    profileEditorForm
                }
                .padding(20)
            }
            .frame(minWidth: 560, maxWidth: .infinity, maxHeight: .infinity)
        }
        .onAppear {
            syncSelectionFromState()
        }
        .onChange(of: state.activeProfileId) { _, _ in
            if selectedProfileId.isEmpty {
                syncSelectionFromState()
            }
        }
        .onChange(of: state.profiles) { _, _ in
            if !isCreatingNew, let existing = state.profiles.first(where: { $0.id == selectedProfileId }) {
                draft = existing
            } else if !isCreatingNew && selectedProfileId.isEmpty {
                syncSelectionFromState()
            }
        }
    }

    private func syncSelectionFromState() {
        if let active = state.activeProfile {
            selectedProfileId = active.id
            draft = active
            isCreatingNew = false
        }
    }

    // MARK: - Profile List

    private var profileListPane: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Dataset Profiles")
                    .font(.headline)
                Spacer()
                Button {
                    createNewProfile()
                } label: {
                    Image(systemName: "plus")
                }
                .buttonStyle(.borderless)
                .help("Add new dataset profile")
            }
            .padding(12)

            Divider()

            List(selection: Binding<String?>(
                get: { isCreatingNew ? nil : selectedProfileId },
                set: { newId in
                    guard let newId, let profile = state.profiles.first(where: { $0.id == newId }) else { return }
                    isCreatingNew = false
                    selectedProfileId = profile.id
                    draft = profile
                }
            )) {
                ForEach(state.profiles) { profile in
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(profile.name)
                                .font(.callout.weight(.medium))
                            Text(profile.id)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        if profile.id == state.activeProfileId {
                            Text("Active")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(.green)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Color.green.opacity(0.14), in: Capsule())
                        }
                    }
                    .padding(.vertical, 3)
                    .tag(profile.id)
                }
            }
            .listStyle(.inset)

            Divider()

            HStack(spacing: 8) {
                Button("Duplicate") {
                    duplicateCurrentProfile()
                }
                .controlSize(.small)
                .disabled(state.profiles.isEmpty)

                Spacer()

                Button("Delete", role: .destructive) {
                    let idToDelete = selectedProfileId
                    Task {
                        await state.deleteProfile(profileId: idToDelete)
                        syncSelectionFromState()
                    }
                }
                .controlSize(.small)
                .disabled(isCreatingNew || state.profiles.count <= 1)
            }
            .padding(10)
            .background(.bar)
        }
    }

    private func createNewProfile() {
        isCreatingNew = true
        let suffix = Int.random(in: 100...999)
        draft = DatasetProfile(
            id: "dataset-\(suffix)",
            name: "New Study Profile"
        )
    }

    private func duplicateCurrentProfile() {
        var copy = draft
        copy.id = "\(draft.id)-copy"
        copy.name = "\(draft.name) Copy"
        isCreatingNew = true
        draft = copy
    }

    // MARK: - Live Connection & Preflight Diagnostics

    private var diagnosticsPanel: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 10) {
                if state.isCheckingConnectivity && state.connectivity == nil {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text("Running SSH & container preflight checks…")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                    .padding(6)
                } else if let report = state.connectivity {
                    diagnosticRow(
                        item: report.dcm2niix,
                        extra: nil
                    )
                    Divider()
                    diagnosticRow(
                        item: report.viewerApp,
                        extra: nil
                    )
                    Divider()
                    diagnosticRow(
                        item: report.relay,
                        extra: report.relayDiskFreeGb.map { String(format: "%.1f GB free", $0) }
                    )
                    Divider()
                    diagnosticRow(
                        item: report.pc,
                        extra: report.pcDiskFreeGb.map { String(format: "%.1f GB free", $0) }
                    )
                    Divider()

                    VStack(alignment: .leading, spacing: 6) {
                        Text("PC Containers & License")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.secondary)
                        HStack(spacing: 10) {
                            containerChip(name: "fMRIPrep 25.2.8", ok: report.containers.fmriprep)
                            containerChip(name: "MRIQC 24.0.2", ok: report.containers.mriqc)
                            containerChip(name: "nnU-Net Lesion", ok: report.containers.lesion)
                            containerChip(name: "FreeSurfer License", ok: report.containers.freesurferLicense)
                        }
                    }
                    .padding(.top, 2)
                } else {
                    Text("Click Run Diagnostics to verify local tools, Mac mini relay, processing PC SSH, disk space, and containers.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .padding(4)
                }
            }
            .padding(8)
        } label: {
            HStack {
                Label("Connection & Preflight Diagnostics", systemImage: "stethoscope")
                    .font(.headline)
                if let report = state.connectivity {
                    Text(report.allReady ? "All Ready" : "Action Needed")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(report.allReady ? .green : .orange)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background((report.allReady ? Color.green : Color.orange).opacity(0.14), in: Capsule())
                }
                Spacer()
                Button {
                    Task { await state.refreshConnectivity() }
                } label: {
                    if state.isCheckingConnectivity {
                        HStack(spacing: 5) {
                            ProgressView().controlSize(.mini)
                            Text("Checking…")
                        }
                    } else {
                        Label("Run Diagnostics", systemImage: "arrow.clockwise")
                    }
                }
                .controlSize(.small)
                .disabled(state.isCheckingConnectivity)
            }
        }
    }

    private func diagnosticRow(item: CheckItem, extra: String?) -> some View {
        HStack(spacing: 10) {
            Image(systemName: item.ok ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                .foregroundStyle(item.ok ? .green : .red)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 8) {
                    Text(item.label)
                        .font(.callout.weight(.medium))
                    if !item.pathOrHost.isEmpty {
                        Text(item.pathOrHost)
                            .font(.system(.caption2, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                }
                Text(item.detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if let extra {
                Text(extra)
                    .font(.caption.monospacedDigit().weight(.medium))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(.quaternary, in: Capsule())
            }
        }
    }

    private func containerChip(name: String, ok: Bool) -> some View {
        HStack(spacing: 5) {
            Image(systemName: ok ? "checkmark.circle.fill" : "xmark.circle.fill")
                .font(.caption2)
                .foregroundStyle(ok ? .green : .orange)
            Text(name)
                .font(.caption)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background((ok ? Color.green : Color.orange).opacity(0.12), in: RoundedRectangle(cornerRadius: 6))
    }

    // MARK: - Profile Editor Form

    private var profileEditorForm: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 14) {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 10) {
                    GridRow {
                        fieldLabel("Profile Name")
                        TextField("e.g. Patients (Clinical / Stroke)", text: $draft.name)
                            .textFieldStyle(.roundedBorder)
                        fieldLabel("Profile ID")
                        TextField("patients", text: $draft.id)
                            .textFieldStyle(.roundedBorder)
                            .disabled(!isCreatingNew)
                    }

                    GridRow {
                        fieldLabel("Default Population")
                        Picker("Population", selection: $draft.defaultPopulation) {
                            ForEach(PipelineConstants.populations, id: \.self) { pop in
                                Text(PipelineConstants.populationDisplayName(pop)).tag(pop)
                            }
                        }
                        .labelsHidden()

                        fieldLabel("Default Lesion")
                        Toggle("Auto nnU-Net (--lesion)", isOn: $draft.defaultLesion)
                    }

                    GridRow {
                        fieldLabel("Transport Mode")
                        Picker("Transport Mode", selection: $draft.transportMode) {
                            Text("Mac mini Relay (MBP → Mini → PC)").tag("relay")
                            Text("Direct to PC (MBP → PC)").tag("direct")
                        }
                        .labelsHidden()
                        .gridCellColumns(3)
                    }
                }

                Divider()

                Text("Mac mini Relay")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.secondary)
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
                    GridRow {
                        fieldLabel("Relay Host")
                        TextField("100.112.173.61", text: $draft.relayHost).textFieldStyle(.roundedBorder)
                        fieldLabel("Relay User")
                        TextField("molin", text: $draft.relayUser).textFieldStyle(.roundedBorder)
                    }
                    GridRow {
                        fieldLabel("Relay Staging Root")
                        TextField("/Users/molin/fmri-datasets/patients", text: $draft.relayRoot).textFieldStyle(.roundedBorder)
                        fieldLabel("Relay Code Dir")
                        TextField("/Users/molin/.t3/projects/fmri/code", text: $draft.relayCodeDir).textFieldStyle(.roundedBorder)
                    }
                }
                .opacity(draft.transportMode == "relay" ? 1.0 : 0.55)

                Divider()

                Text("Processing PC (molinpc)")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.secondary)
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
                    GridRow {
                        fieldLabel("PC LAN Host (via Mini)")
                        TextField("molinpc-lan", text: $draft.pcHost).textFieldStyle(.roundedBorder)
                        fieldLabel("PC Direct Host")
                        TextField("molinpc", text: $draft.pcDirectHost).textFieldStyle(.roundedBorder)
                    }
                    GridRow {
                        fieldLabel("PC User")
                        TextField("molin", text: $draft.pcUser).textFieldStyle(.roundedBorder)
                        fieldLabel("PC Project Root")
                        TextField("/mnt/bigd/patients", text: $draft.pcProjectRoot).textFieldStyle(.roundedBorder)
                    }
                    GridRow {
                        fieldLabel("PC Software Root")
                        TextField("/mnt/bigd/fMRI", text: $draft.pcSoftwareRoot).textFieldStyle(.roundedBorder)
                        fieldLabel("PC Code Dir")
                        TextField("/mnt/bigd/fMRI/code", text: $draft.pcCodeDir).textFieldStyle(.roundedBorder)
                    }
                }

                Divider()

                Text("Local MacBook Paths & Compute Defaults")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.secondary)
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
                    GridRow {
                        fieldLabel("Local Derivatives Dir")
                        TextField("~/Documents/fMRI/derivatives-patients", text: $draft.localDerivativesDir).textFieldStyle(.roundedBorder)
                        fieldLabel("Local Staging Cache")
                        TextField("~/Library/Caches/fMRIPipeline/staging", text: $draft.localStagingDir).textFieldStyle(.roundedBorder)
                    }
                    GridRow {
                        fieldLabel("dcm2niix Path")
                        TextField("(auto-detect in PATH)", text: $draft.dcm2niixPath).textFieldStyle(.roundedBorder)
                        fieldLabel("fMRIViewer.app Path")
                        TextField("/Applications/fMRIViewer.app", text: $draft.viewerAppPath).textFieldStyle(.roundedBorder)
                    }
                    GridRow {
                        fieldLabel("Total Threads")
                        Stepper("\(draft.totalThreads) threads", value: $draft.totalThreads, in: 1...64)
                        fieldLabel("Total RAM (MB)")
                        Stepper("\(draft.totalMemMb) MB", value: $draft.totalMemMb, in: 4000...256000, step: 2000)
                    }
                }

                Divider()

                HStack {
                    if !state.workerVersion.isEmpty {
                        Text("Engine v\(state.workerVersion) · Python \(state.workerPython)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Save Profile") {
                        saveDraft(setActive: false)
                    }
                    .disabled(isSaving || draft.id.trimmingCharacters(in: .whitespaces).isEmpty || draft.name.trimmingCharacters(in: .whitespaces).isEmpty)

                    Button("Save & Set Active") {
                        saveDraft(setActive: true)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(isSaving || draft.id.trimmingCharacters(in: .whitespaces).isEmpty || draft.name.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
            .padding(10)
        } label: {
            Label(isCreatingNew ? "New Profile" : "Profile Settings — \(draft.name)", systemImage: "slider.horizontal.3")
                .font(.headline)
        }
    }

    private func fieldLabel(_ text: String) -> some View {
        Text(text)
            .font(.caption)
            .foregroundStyle(.secondary)
            .frame(width: 130, alignment: .trailing)
    }

    private func saveDraft(setActive: Bool) {
        isSaving = true
        let cleaned = draft
        Task {
            defer { isSaving = false }
            let ok = await state.saveProfile(cleaned, setActive: setActive)
            if ok {
                isCreatingNew = false
                selectedProfileId = cleaned.id
            }
        }
    }
}
