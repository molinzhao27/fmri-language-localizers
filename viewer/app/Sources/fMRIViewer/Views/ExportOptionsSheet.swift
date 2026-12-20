// Export options shown before the folder prompt: format, plan summary and the functional maps to include.
import SwiftUI

struct ExportOptionsSheet: View {
    @Environment(AppState.self) private var state
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Export Project").font(.headline)
                if let label = state.study?.id.label {
                    Text(label).foregroundStyle(ViewerStyle.muted)
                }
            }
            FormatSection()
            VStack(alignment: .leading, spacing: 4) {
                Heading(title: "Plan")
                Text(state.exportPlanLine).monospacedDigit()
                let controls = state.exportControlTargets
                if !controls.isEmpty {
                    Text("Control targets · " + controls.joined(separator: ", ")).foregroundStyle(.orange)
                }
            }
            if !state.exportLesionTargets.isEmpty {
                LesionExportWarningSection(targets: state.exportLesionTargets)
            }
            OverlaySection()
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Choose Folder & Export…") { state.confirmExportOptions() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(!state.canConfirmExportOptions)
            }
        }
        .padding(20)
        .frame(width: 520)
        .foregroundStyle(ViewerStyle.ink)
    }
}

// Prominent warning box requiring explicit clinical acknowledgment before exporting lesion-proximate targets.
private struct LesionExportWarningSection: View {
    @Environment(AppState.self) private var state
    let targets: [TargetPlan]

    var body: some View {
        @Bindable var state = state
        let hasOverlap = targets.contains(where: \.intersectsLesion)
        let tint = hasOverlap ? ViewerStyle.warning : ViewerStyle.caution
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(tint)
                Text(hasOverlap
                     ? "Lesion overlap warning (\(targets.count) \(targets.count == 1 ? "target" : "targets"))"
                     : "Lesion proximity warning (\(targets.count) \(targets.count == 1 ? "target" : "targets"))")
                    .fontWeight(.semibold)
                    .foregroundStyle(tint)
            }
            ViewThatFits(in: .vertical) {
                targetList
                ScrollView { targetList }
            }
            .frame(maxHeight: 110, alignment: .top)
            Text("Review lesion margins on the T1 slices before exporting. Targets inside or within 5 mm of the lesion require explicit confirmation.")
                .font(.caption)
                .foregroundStyle(ViewerStyle.muted)
                .fixedSize(horizontal: false, vertical: true)
            Toggle("I have reviewed lesion proximity and confirm exporting these targets",
                   isOn: $state.exportLesionAcknowledged)
                .toggleStyle(.checkbox)
                .fontWeight(.medium)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(tint.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(tint.opacity(0.45), lineWidth: 1))
    }

    private var targetList: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(targets) { target in
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text(target.name)
                        .fontWeight(.semibold)
                    Text("·")
                        .foregroundStyle(ViewerStyle.muted)
                    Text(target.lesionStatusDetail ?? target.lesionWarning ?? "Within 5 mm of lesion")
                        .foregroundStyle(target.intersectsLesion ? ViewerStyle.warning : ViewerStyle.caution)
                }
                .font(.callout)
                .monospacedDigit()
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// The native draft is offered only when the template and Swift are available.
private struct FormatSection: View {
    @Environment(AppState.self) private var state

    var body: some View {
        @Bindable var state = state
        let native = state.loaded?.nativeExport == true
        VStack(alignment: .leading, spacing: 6) {
            Heading(title: "Format")
            if native {
                Picker("Format", selection: $state.pendingExportImagesOnly) {
                    Text("Brainsight 2.6b draft and images").tag(false)
                    Text("Images only").tag(true)
                }
                .pickerStyle(.radioGroup)
                .labelsHidden()
            } else {
                Text(state.exportMode)
            }
            Text(native && !state.pendingExportImagesOnly
                 ? "Adds DRAFT.bsproj with the embedded 3D reconstructions and Relink.command to the NIfTI images, QC sheets and plan files."
                 : "NIfTI images, QC sheets and plan files for manual import. No Brainsight project or embedded surfaces.")
                .font(.caption)
                .foregroundStyle(ViewerStyle.muted)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

// Target maps are always exported. Extra maps are optional, or all of them with one checkbox.
private struct OverlaySection: View {
    @Environment(AppState.self) private var state

    var body: some View {
        @Bindable var state = state
        let native = state.loaded?.nativeExport == true && !state.pendingExportImagesOnly
        VStack(alignment: .leading, spacing: 8) {
            Heading(title: "Functional overlays")
            Toggle("Export all available overlays", isOn: $state.exportAllOverlays)
                .toggleStyle(.checkbox)
                .fontWeight(.medium)
            Text(native
                 ? "Extra maps start unchecked in Brainsight’s Inspector → Overlays. Turning one on updates the 2D MRI slices and the blended FreeSurfer Midthickness and FreeSurfer Pial surfaces live. No surface is duplicated."
                 : "Each map is written as a NIfTI volume in the same scanner space as the T1w, ready for manual import.")
                .font(.caption)
                .foregroundStyle(ViewerStyle.muted)
                .fixedSize(horizontal: false, vertical: true)
            if !state.exportAllOverlays {
                HStack(spacing: 6) {
                    Button("Target maps only") { state.selectedExtraOverlays = [] }
                    Button("All task") { state.selectAllOverlays(kind: "task") }
                    if state.exportableOverlays.contains(where: { $0.kind == "rest" }) {
                        Button("All rest") { state.selectAllOverlays(kind: "rest") }
                    }
                }
                .controlSize(.small)
            }
            // Short lists keep their natural height. Long lists scroll.
            ViewThatFits(in: .vertical) {
                checklist
                ScrollView { checklist }
            }
            .frame(maxHeight: 220, alignment: .top)
            .background(ViewerStyle.inset, in: RoundedRectangle(cornerRadius: 6))
            .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(ViewerStyle.divider))
            Text(state.exportOverlayCountText).fontWeight(.medium).monospacedDigit()
            if let footprint = state.exportFootprintText {
                Text(footprint)
                    .font(.caption)
                    .foregroundStyle(ViewerStyle.muted)
                    .monospacedDigit()
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var checklist: some View {
        let targets = state.targetOverlayKeys
        return VStack(alignment: .leading, spacing: 3) {
            ForEach(state.loaded?.tasks ?? []) { group in
                Text(group.label.uppercased()).tracking(0.4)
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(ViewerStyle.muted)
                    .padding(.top, group.id == state.loaded?.tasks.first?.id ? 0 : 6)
                ForEach(group.contrasts) { item in
                    OverlayRow(item: item, isTarget: targets.contains(item.key))
                }
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct OverlayRow: View {
    @Environment(AppState.self) private var state
    let item: ContrastItem
    let isTarget: Bool

    var body: some View {
        let exportable = item.exportsVolume
        let checked = exportable && (isTarget || state.exportAllOverlays || state.selectedExtraOverlays.contains(item.key))
        HStack(spacing: 6) {
            Toggle(item.displayName, isOn: Binding(get: { checked },
                                                   set: { state.setExtraOverlay(item.key, selected: $0) }))
                .toggleStyle(.checkbox)
                .lineLimit(1)
                .truncationMode(.middle)
                .disabled(isTarget || state.exportAllOverlays || !exportable)
                .help(item.key)
            Spacer(minLength: 4)
            if isTarget {
                Text("Target")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(Color.accentColor)
                    .padding(.horizontal, 6).padding(.vertical, 1)
                    .background(Color.accentColor.opacity(0.12), in: Capsule())
            } else if !exportable {
                Text("No volume").font(.caption).foregroundStyle(ViewerStyle.muted)
            }
        }
    }
}
