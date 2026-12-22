// Root NavigationSplitView shell with profile selector, connection health badges, banner, and active work bar.

import SwiftUI

struct MainView: View {
    @Environment(AppState.self) private var state
    @State private var columnVisibility: NavigationSplitViewVisibility = .all

    private var runningCount: Int {
        state.subjects.filter { $0.state == "RUNNING" }.count
    }

    var body: some View {
        NavigationSplitView(columnVisibility: $columnVisibility) {
            sidebar
                .navigationSplitViewColumnWidth(min: 225, ideal: 245, max: 290)
        } detail: {
            VStack(spacing: 0) {
                if let message = state.bannerMessage {
                    bannerView(message: message, style: state.bannerStyle)
                }

                Group {
                    switch state.selectedSection {
                    case .ingest:
                        IngestWizardView()
                    case .dashboard:
                        ParticipantsDashboardView()
                    case .settings:
                        SettingsProfilesView()
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                if let label = state.activeOperationLabel {
                    activeOperationFooter(label: label, progress: state.activeOperationProgress)
                }
            }
        }
        .navigationSplitViewStyle(.balanced)
        // The buttons answer the question and thereby close it.
        .alert(
            state.confirmations.first?.title ?? "",
            isPresented: Binding(get: { !state.confirmations.isEmpty }, set: { _ in }),
            presenting: state.confirmations.first
        ) { request in
            Button("Cancel", role: .cancel) { state.answer(request, false) }
            Button(request.confirmLabel, role: .destructive) { state.answer(request, true) }
        } message: { request in
            Text(request.message)
        }
    }

    // MARK: - Sidebar

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Profile Picker Header
            VStack(alignment: .leading, spacing: 6) {
                Text("DATASET PROFILE")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)

                if state.profiles.isEmpty {
                    Text("Loading profiles…")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                } else {
                    Picker("Profile", selection: Binding(
                        get: { state.activeProfileId },
                        set: { state.selectProfile($0) }
                    )) {
                        ForEach(state.profiles) { profile in
                            Text(profile.name).tag(profile.id)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }

                if let profile = state.activeProfile {
                    HStack(spacing: 6) {
                        Label(
                            profile.transportMode == "direct" ? "Direct PC" : "Mac mini Relay",
                            systemImage: profile.transportMode == "direct" ? "bolt.horizontal" : "arrow.triangle.2.circlepath"
                        )
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        Spacer()
                        Text(PipelineConstants.populationDisplayName(profile.defaultPopulation))
                            .font(.caption2.weight(.medium))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(.quaternary, in: Capsule())
                    }
                }
            }
            .padding(12)

            Divider()

            // Navigation items
            List(selection: Binding(
                get: { state.selectedSection },
                set: { if let v = $0 { state.selectedSection = v } }
            )) {
                ForEach(SidebarSection.allCases) { section in
                    HStack {
                        Label(section.title, systemImage: section.systemImage)
                        Spacer()
                        if section == .dashboard && runningCount > 0 {
                            Text("\(runningCount)")
                                .font(.caption2.weight(.semibold))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .foregroundStyle(.white)
                                .background(Color.blue, in: Capsule())
                        }
                    }
                    .tag(section)
                }
            }
            .listStyle(.sidebar)

            Divider()

            // Compact Connection Health Badges
            connectionHealthPanel
                .padding(12)
        }
    }

    private var connectionHealthPanel: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("CONNECTION HEALTH")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Button {
                    Task { await state.refreshConnectivity() }
                } label: {
                    if state.isCheckingConnectivity {
                        ProgressView()
                            .controlSize(.mini)
                    } else {
                        Image(systemName: "arrow.clockwise")
                            .font(.caption)
                    }
                }
                .buttonStyle(.borderless)
                .help("Re-run connectivity & container checks")
            }

            if let report = state.connectivity {
                VStack(alignment: .leading, spacing: 5) {
                    healthRow(label: "dcm2niix", ok: report.dcm2niix.ok, detail: report.dcm2niix.detail)
                    healthRow(
                        label: "Relay",
                        ok: report.relay.ok,
                        detail: report.relayDiskFreeGb.map { "\(Int($0)) GB free" } ?? report.relay.detail
                    )
                    healthRow(
                        label: "PC",
                        ok: report.pc.ok,
                        detail: report.pcDiskFreeGb.map { "\(Int($0)) GB free" } ?? report.pc.detail
                    )
                    let containersOK = report.containers.fmriprep && report.containers.mriqc && report.containers.freesurferLicense
                    healthRow(
                        label: "Containers",
                        ok: containersOK,
                        detail: report.containers.lesion ? "All + Lesion" : (containersOK ? "Core ready" : "Missing")
                    )
                }
                .contentShape(Rectangle())
                .onTapGesture {
                    state.selectedSection = .settings
                }
                .help("Click to view full preflight diagnostics in Settings & Profiles")
            } else if state.isCheckingConnectivity {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text("Checking hosts…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            } else {
                Button("Check Connections") {
                    Task { await state.refreshConnectivity() }
                }
                .controlSize(.small)
            }
        }
    }

    private func healthRow(label: String, ok: Bool, detail: String) -> some View {
        HStack(spacing: 6) {
            Circle()
                .fill(ok ? Color.green : Color.orange)
                .frame(width: 7, height: 7)
            Text(label)
                .font(.caption.weight(.medium))
            Spacer()
            Text(detail)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
        }
    }

    // MARK: - Banner & Footer

    private func bannerView(message: String, style: BannerStyle) -> some View {
        let color: Color = switch style {
        case .success: .green
        case .warning: .orange
        case .error: .red
        }
        return HStack(spacing: 10) {
            Image(systemName: style == .success ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                .foregroundStyle(color)
            Text(message)
                .font(.callout)
                .textSelection(.enabled)
                .lineLimit(style == .success ? 2 : 8)
            Spacer()
            Button {
                state.dismissBanner()
            } label: {
                Image(systemName: "xmark")
                    .font(.caption)
            }
            .buttonStyle(.borderless)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(color.opacity(0.10))
        .overlay(alignment: .bottom) { Divider() }
    }

    private func activeOperationFooter(label: String, progress: Double?) -> some View {
        VStack(spacing: 0) {
            Divider()
            HStack(spacing: 12) {
                ProgressView()
                    .controlSize(.small)
                Text(label)
                    .font(.caption)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer()
                if let progress {
                    ProgressView(value: min(max(progress, 0), 1))
                        .frame(width: 160)
                    Text("\(Int(min(max(progress, 0), 1) * 100))%")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .frame(width: 34, alignment: .trailing)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 7)
            .background(.bar)
        }
    }
}
