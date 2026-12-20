// Root window layout, toolbar, split surface/slice work area, and floating HUDs.
import SwiftUI

struct ContentView: View {
    @Environment(AppState.self) private var state
    @Environment(\.undoManager) private var undoManager

    var body: some View {
        @Bindable var state = state
        Group {
            if state.loaded == nil {
                emptyState
            } else {
                HStack(spacing: 0) {
                    SidebarView().frame(width: 286)
                    ViewerStyle.divider.frame(width: 1)
                    WorkArea()
                }
                .disabled(state.isBusy)
            }
        }
        .overlay(alignment: .topTrailing) {
            if state.loaded != nil && state.isBusy {
                ProgressView().controlSize(.small).padding(14)
            }
        }
        .preferredColorScheme(.light)
        .toolbar {
            if state.loaded != nil {
                if state.tmsMode {
                    ToolbarItem(placement: .principal) {
                        Picker("View", selection: Binding(get: { state.viewMode }, set: { state.setViewMode($0) })) {
                            ForEach(ViewMode.allCases) { Text($0.rawValue).tag($0) }
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .frame(width: 176)
                        .disabled(state.isBusy || state.meshes?.hasSurface != true)
                    }
                }
                ToolbarItemGroup(placement: .primaryAction) {
                    Toggle("TMS", isOn: Binding(get: { state.tmsMode }, set: { state.setTMSMode($0) }))
                        .toggleStyle(.button)
                        .disabled(state.isBusy)
                    Button("Import…") { state.openImportPanel() }.disabled(state.isBusy)
                }
            }
        }
        .alert(item: $state.panelError) { error in
            Alert(title: Text(error.title), message: Text(error.message), dismissButton: .default(Text("OK")))
        }
        .confirmationDialog("Choose anatomical session", isPresented: Binding(
            get: { !state.sessionChoices.isEmpty }, set: { if !$0 { state.sessionChoices = [] } }
        ), titleVisibility: .visible) {
            ForEach(state.sessionChoices, id: \.id) { choice in
                Button(choice.id.label) { state.load(choice) }
            }
        }
        // Confirming the options closes this sheet. The folder prompt opens from onDismiss.
        .sheet(isPresented: $state.showExportOptionsSheet, onDismiss: { state.exportOptionsDismissed() }) {
            ExportOptionsSheet().environment(state)
        }
        .sheet(isPresented: $state.showExportSheet) {
            if let result = state.exportResult { ExportResultSheet(result: result) }
        }
        .onAppear { state.undoManager = undoManager }
        .onChange(of: undoManager) { _, manager in state.undoManager = manager }
        // Escape backs out of popovers, previews, ruler, or landmark placement in order.
        .onExitCommand {
            if state.overrideSize != nil { state.overrideSize = nil }
            else if state.preview != nil { state.clearPreview() }
            else if state.measuring { state.setMeasuring(false) }
            else { state.cancelLandmark() }
        }
    }

    private var emptyState: some View {
        ZStack {
            ViewerStyle.background
            if state.isBusy || state.running.contains(.startup) {
                ProgressView().controlSize(.small)
            } else {
                HStack(spacing: 10) {
                    Button("Import…") { state.openImportPanel() }.buttonStyle(.borderedProminent)
                    Button("Demo") { state.discover() }
                }
                .controlSize(.large)
            }
        }
    }
}

// Shared light-mode colors matching the offline HTML report.
enum ViewerStyle {
    static let background = Color(.sRGB, red: 244.0/255, green: 244.0/255, blue: 242.0/255)
    static let divider = Color(white: 221.0/255)
    static let inset = Color(white: 250.0/255)
    static let ink = Color(white: 34.0/255)
    static let muted = Color(white: 102.0/255)
    static let warning = Color(.sRGB, red: 178.0/255, green: 24.0/255, blue: 43.0/255)
    // Dark amber for warnings that do not block export. It keeps a 5:1 contrast on white.
    static let caution = Color(.sRGB, red: 166.0/255, green: 90.0/255, blue: 0)
    // Dark green for a confirmed state, such as a flush coil. It keeps a 5:1 contrast on white.
    static let good = Color(.sRGB, red: 20.0/255, green: 122.0/255, blue: 62.0/255)
    // The colours of the 3D coil mark: the handle bar, the forward tip and the gyrus guide.
    static let coilHandle = Color(.sRGB, red: 0x24/255.0, green: 0x38/255.0, blue: 0x48/255.0)
    static let coilForward = Color(.sRGB, red: 0, green: 0x79/255.0, blue: 0xad/255.0)
    static let gyrusGuide = Color(.sRGB, red: 0x7a/255.0, green: 0x3e/255.0, blue: 0x9d/255.0)
}

// Floating error/warning banner with optional overlay retry.
private struct IssueBanner: View {
    @Environment(AppState.self) private var state
    var body: some View {
        if let issue = state.issues.last {
            HStack(spacing: 10) {
                Text(issue.text).font(.callout).textSelection(.enabled)
                if issue.channel == .overlay, state.selectedContrastKey != nil, state.overlay == nil {
                    Button("Retry") { state.retryOverlay() }
                }
                Button { state.dismissIssue(issue.channel) } label: {
                    Image(systemName: "xmark").accessibilityLabel("Dismiss")
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 12).padding(.vertical, 8)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 8))
            .padding(.top, 8)
            .padding(.horizontal, 16)
        }
    }
}

// Hosts the 3D surface and T1 slice panes, with a draggable split divider in TMS mode.
private struct WorkArea: View {
    @Environment(AppState.self) private var state
    @State private var splitFraction: CGFloat = 0.58
    @State private var dragStart: CGFloat?

    var body: some View {
        GeometryReader { proxy in
            let height = proxy.size.height
            let mode = state.tmsMode ? state.viewMode : .surface3D
            let surfaceHeight = mode == .split ? height * splitFraction : (mode == .slices ? 1 : height)
            ZStack(alignment: .top) {
                ViewerStyle.background
                // This representable always occupies the same structural slot.
                // Hiding it does not dismantle the SCNView or reset its camera.
                LiveSurface()
                    .overlay(alignment: .topLeading) {
                        if state.surface != .skin && state.placingLandmark == nil && state.meshes?.cortex.isEmpty == false {
                            MeasureBar().padding(10)
                        }
                    }
                    .overlay(alignment: .topTrailing) {
                        if state.tmsMode, let legend = CoilLegend(state) { legend.padding(10) }
                    }
                    .overlay(alignment: .bottom) {
                        if state.tmsMode, let preview = state.preview {
                            PreviewHUD(preview: preview).padding(12)
                        } else if state.tmsMode, let name = state.placingLandmark {
                            LandmarkHUD(name: name).padding(12)
                        }
                    }
                    .frame(width: proxy.size.width, height: max(1, surfaceHeight))
                    .opacity(mode == .slices ? 0 : 1)
                    .allowsHitTesting(mode != .slices)
                    .accessibilityHidden(mode == .slices)
                    .clipped()
                if mode != .surface3D {
                    let offset = mode == .split ? surfaceHeight + 4 : 0
                    SliceViewerView()
                        .frame(width: proxy.size.width, height: max(1, height - offset))
                        .offset(y: offset)
                }
                if mode == .split {
                    Rectangle().fill(ViewerStyle.divider)
                        .frame(height: 4)
                        .padding(.vertical, 4)
                        .contentShape(Rectangle())
                        .gesture(DragGesture(coordinateSpace: .global).onChanged { drag in
                            if dragStart == nil { dragStart = splitFraction }
                            splitFraction = min(0.74, max(0.32, (dragStart ?? splitFraction) + drag.translation.height / max(1, height)))
                        }.onEnded { _ in dragStart = nil })
                        .offset(y: surfaceHeight - 4)
                }
            }
            .overlay(alignment: .top) { IssueBanner() }
            .overlay(alignment: .bottom) {
                if mode == .slices, state.tmsMode, let name = state.placingLandmark {
                    LandmarkHUD(name: name).padding(12)
                }
            }
        }
    }
}

// Snapshots only 3D-relevant state so sidebar edits do not trigger SceneKit updates.
private struct LiveSurface: View {
    @Environment(AppState.self) private var state
    var body: some View {
        if let meshes = state.meshes {
            let snapshot = SceneSnapshot(state, meshes: meshes)
            CortexSceneView(snapshot: snapshot, state: state).equatable()
        }
    }
}

// Top-left toolbar for toggling the straight-line surface ruler.
private struct MeasureBar: View {
    @Environment(AppState.self) private var state
    @State private var hoveringMeasure = false
    @State private var hoveringClear = false

    var body: some View {
        HStack(spacing: 0) {
            Button { state.setMeasuring(!state.measuring) } label: {
                HStack(spacing: 5) {
                    Image(systemName: "ruler").rotationEffect(.degrees(-45)).frame(width: 16, height: 16)
                    Text("Measure")
                }
                .padding(.horizontal, 10).frame(height: 30)
                .foregroundStyle(state.measuring ? .white : Color(white: 21.0/255))
                .background(state.measuring ? Color(white: 23.0/255) : (hoveringMeasure ? Color(white: 0.93) : .white))
                .contentShape(Rectangle())
            }
            .onHover { hoveringMeasure = $0 }
            .accessibilityAddTraits(state.measuring ? .isSelected : [])
            if !state.endpoints.isEmpty {
                Button { state.endpoints.removeAll() } label: {
                    Text("Clear").padding(.horizontal, 10).frame(height: 30)
                        .background(hoveringClear ? Color(white: 0.93) : .white)
                        .contentShape(Rectangle())
                }
                .onHover { hoveringClear = $0 }
            }
            if state.measuring && state.endpoints.count < 2 {
                ViewerStyle.divider.frame(width: 1, height: 16)
                Text(state.endpoints.isEmpty ? "Point 1" : "Point 2")
                    .foregroundStyle(ViewerStyle.muted).padding(.horizontal, 9)
            }
        }
        .buttonStyle(.plain)
        .font(.system(size: 12))
        .background(.white)
        .clipShape(RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(.black.opacity(34.0/255), lineWidth: 1))
        .fixedSize()
    }
}

// Names the parts of the 3D coil mark while one is on screen. The forward tip is the +Y axis of the
// coil frame. Nothing here states a measured current or field direction.
private struct CoilLegend: View {
    let showsGyrus: Bool

    // Nil while the scene shows no coil mark.
    @MainActor init?(_ state: AppState) {
        let preview = state.preview?.pick?.isOriented == true
        guard preview || state.targets.contains(where: { $0.pick.isOriented }) else { return nil }
        showsGyrus = state.preview?.gyrusGuide != nil || state.selectedTarget?.gyrusGuide != nil
    }

    var body: some View {
        HStack(spacing: 10) {
            item("Handle −Y") {
                HStack(spacing: 0) {
                    RoundedRectangle(cornerRadius: 1.5).fill(ViewerStyle.coilHandle).frame(width: 6, height: 6)
                    Rectangle().fill(ViewerStyle.coilHandle).frame(width: 10, height: 3)
                }
            }
            item("Forward +Y") {
                HStack(spacing: 0) {
                    Rectangle().fill(ViewerStyle.coilForward).frame(width: 9, height: 2.5)
                    Image(systemName: "arrowtriangle.right.fill").font(.system(size: 8)).foregroundStyle(ViewerStyle.coilForward)
                }
            }
            if showsGyrus {
                item("Gyrus guide") {
                    ZStack {
                        Rectangle().fill(ViewerStyle.gyrusGuide).frame(width: 16, height: 1.5)
                        Rectangle().fill(ViewerStyle.gyrusGuide).frame(width: 1.5, height: 8)
                    }
                }
            }
        }
        .font(.system(size: 11))
        .foregroundStyle(ViewerStyle.ink)
        .padding(.horizontal, 9).frame(height: 26)
        .background(.white.opacity(0.92), in: RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(ViewerStyle.divider))
        .fixedSize()
        .help(showsGyrus
              ? "The thick dark bar is the coil handle, along −Y. The blue tip is Forward +Y, the forward axis of the coil frame. The long thin line of the gyrus guide is perpendicular to the local gyrus and the short one runs along it. An aligned coil has its handle on the long line."
              : "The thick dark bar is the coil handle, along −Y. The blue tip is Forward +Y, the forward axis of the coil frame.")
        .accessibilityElement(children: .combine)
    }

    private func item(_ label: String, @ViewBuilder swatch: () -> some View) -> some View {
        HStack(spacing: 4) {
            swatch().frame(width: 18, height: 10)
            Text(label)
        }
    }
}

// Bottom HUD for an active cortical click to commit a point or TMS grid.
private struct PreviewHUD: View {
    @Environment(AppState.self) private var state
    let preview: PickPreview

    private var control: Bool { preview.pick?.requiresOverride(at: preview.threshold) ?? false }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if let lesionWarning = preview.lesionWarning {
                let tint = preview.isInsideLesion ? ViewerStyle.warning : ViewerStyle.caution
                HStack(spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(tint)
                    Text(lesionWarning)
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(tint)
                    Text("·")
                        .foregroundStyle(tint.opacity(0.7))
                    Text("Confirmation required")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(tint)
                }
                .padding(.horizontal, 8).padding(.vertical, 5)
                .background(tint.opacity(0.11), in: RoundedRectangle(cornerRadius: 5))
                .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(tint.opacity(0.45), lineWidth: 1))
            }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 10) {
                    readout.fixedSize()
                    Divider().frame(height: 15)
                    actions.fixedSize()
                }
                VStack(alignment: .leading, spacing: 7) { readout; actions }
            }
            // How the coil of this preview is turned and how it rests on the scalp.
            if state.supportsGyrusAlignment, let coil = preview.coilReadout {
                Text(coil.lines.map(\.text).joined(separator: " · "))
                    .font(.caption)
                    .foregroundStyle(coil.needsReview ? ViewerStyle.caution : Color.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .help(coil.detail)
            }
            if let pick = preview.pick {
                // The lesion banner above already highlights lesion proximity; the coil line carries alignment/contact.
                let messages = preview.lesionWarning == nil
                    ? preview.siteNotices
                    : preview.siteNotices.filter { !$0.localizedCaseInsensitiveContains("lesion") }
                let remainingWarnings = preview.lesionWarning == nil
                    ? preview.siteWarnings
                    : preview.siteWarnings.filter { !$0.localizedCaseInsensitiveContains("lesion") }
                if control || !messages.isEmpty {
                    let reason = (pick.statistic ?? 0) < preview.threshold ? "Below threshold" : "Outside ROI"
                    Text(((control ? [reason] : []) + messages).joined(separator: " · "))
                        .font(.caption).foregroundStyle(control || !remainingWarnings.isEmpty ? ViewerStyle.warning : Color.secondary)
                }
            }
        }
        .font(.system(size: 12, weight: .medium).monospacedDigit())
        .padding(.horizontal, 12).padding(.vertical, 8)
        .background(.white, in: RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(
            preview.needsLesionConfirmation
                ? (preview.isInsideLesion ? ViewerStyle.warning.opacity(0.6) : ViewerStyle.caution.opacity(0.6))
                : ViewerStyle.divider
        ))
        .popover(isPresented: Binding(get: { state.overrideSize != nil },
                                      set: { if !$0 { state.overrideSize = nil } })) {
            if let size = state.overrideSize {
                PreviewConfirmPopover(size: size, preview: preview, control: control)
            }
        }
    }

    @ViewBuilder private var readout: some View {
        if let pick = preview.pick {
            let depth = pick.depthMM.map { String(format: " · %.1f mm", $0) } ?? ""
            let color: Color = (control || preview.isInsideLesion)
                ? ViewerStyle.warning
                : (preview.needsLesionConfirmation ? ViewerStyle.caution : Color.primary)
            Text("\(pick.region) · \(pick.formattedValue) · \(pick.ras.coordinates)\(depth)")
                .foregroundStyle(color)
        } else {
            ProgressView().controlSize(.mini)
        }
    }

    private var actions: some View {
        HStack(spacing: 6) {
            if preview.addingSize != nil { ProgressView().controlSize(.small) }
            Group {
                Button("Point") { state.addPreviewTarget(size: 1) }
                    .keyboardShortcut(.return, modifiers: [])
                    .buttonStyle(.borderedProminent)
                Button("3×3") { state.addPreviewTarget(size: 3) }.disabled(preview.pick?.axesMethod == "unoriented_marker")
                Button("5×5") { state.addPreviewTarget(size: 5) }.disabled(preview.pick?.axesMethod == "unoriented_marker")
            }
            .disabled(preview.pick == nil || preview.addingSize != nil || state.overrideSize != nil)
            Button { state.clearPreview() } label: {
                Image(systemName: "xmark").accessibilityLabel("Dismiss preview")
            }
            .buttonStyle(.plain).padding(.leading, 4)
        }
        .controlSize(.small)
    }
}

// Explicit confirmation popover when adding a control target, a lesion-proximate target, or both.
private struct PreviewConfirmPopover: View {
    @Environment(AppState.self) private var state
    let size: Int
    let preview: PickPreview
    let control: Bool

    private var needsLesion: Bool { preview.needsLesionConfirmation }
    private var lesionTint: Color { preview.isInsideLesion ? ViewerStyle.warning : ViewerStyle.caution }

    private var title: String {
        let label = GridSettings.label(size)
        if control && needsLesion {
            return preview.isInsideLesion
                ? "Add \(label) inside lesion as control?"
                : "Add \(label) near lesion as control?"
        }
        if needsLesion {
            return preview.isInsideLesion
                ? "Add \(label) inside lesion?"
                : "Add \(label) within 5 mm of lesion?"
        }
        return "Add \(label) outside the thresholded ROI?"
    }

    private var confirmTitle: String {
        if control && needsLesion { return "Confirm Control & Lesion" }
        if needsLesion { return "Confirm & Add" }
        return "Add as Control"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title)
                .font(.headline)
                .fixedSize(horizontal: false, vertical: true)
            if needsLesion {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(lesionTint)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(preview.lesionWarning ?? "Within 5 mm of lesion")
                            .fontWeight(.semibold)
                            .foregroundStyle(lesionTint)
                        Text("Review lesion margins on the T1 slices before placing a target here.")
                            .font(.caption)
                            .foregroundStyle(ViewerStyle.muted)
                    }
                }
                .fixedSize(horizontal: false, vertical: true)
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(lesionTint.opacity(0.09), in: RoundedRectangle(cornerRadius: 5))
                .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(lesionTint.opacity(0.4)))
            }
            if control && needsLesion {
                let reason = (preview.pick?.statistic ?? 0) < preview.threshold ? "Below threshold" : "Outside thresholded ROI"
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Image(systemName: "info.circle.fill")
                        .foregroundStyle(.orange)
                    Text("\(reason) — this target will also be marked as a control target.")
                        .font(.callout)
                        .foregroundStyle(ViewerStyle.ink)
                }
                .fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                Button("Cancel") { state.overrideSize = nil }.keyboardShortcut(.cancelAction)
                Button(confirmTitle) {
                    state.addPreviewTarget(size: size, confirmedControl: control, confirmedLesion: needsLesion)
                }
            }
        }
        .padding()
        .frame(maxWidth: 340, alignment: .leading)
    }
}

// Bottom HUD for placing or verifying the currently armed scalp landmark. The landmark's errors and
// warnings sit above the buttons, so the buttons stay in place when a check finishes.
private struct LandmarkHUD: View {
    @Environment(AppState.self) private var state
    let name: String

    var body: some View {
        let row = state.landmarks.first { $0.name == name }
        let problems = state.landmarkFeedback.problems(for: name)
        VStack(alignment: .leading, spacing: 7) {
            if !problems.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(problems) { LandmarkMessage(line: $0, showsName: false) }
                }
                .font(.system(size: 11.5))
                .frame(maxWidth: 440, alignment: .leading)
            }
            HStack(spacing: 10) {
                Text(row?.shortName ?? name).fontWeight(.medium)
                if let ras = state.landmarkCursor ?? row?.ras {
                    Text(ras.coordinates).monospacedDigit()
                }
                if let cursor = state.landmarkCursor {
                    Button("Set here") { state.placeLandmark(at: cursor) }
                        .keyboardShortcut(.return, modifiers: [])
                        .buttonStyle(.borderedProminent)
                        .disabled(!state.canCommitSliceLandmark)
                    if row?.ras != nil {
                        Button("Saved point") { state.showSavedLandmark() }
                            .help("Center the slices on the saved position again without moving the landmark")
                    }
                } else if row?.ras != nil && row?.verified == false {
                    Button("Verify") { state.verifyLandmark(name) }.buttonStyle(.borderedProminent)
                }
                // The T1 slices show the air–skin boundary that the Skin mesh alone can hide.
                if state.viewMode == .surface3D && state.meshes?.hasSurface == true {
                    Button("Show T1 slices") { state.setViewMode(.split) }
                        .help("Check this point against the T1 air–skin boundary in the slices")
                }
                Button("Done") { state.cancelLandmark() }
            }
        }
        .font(.callout)
        .controlSize(.small)
        .padding(.horizontal, 12).padding(.vertical, 8)
        .background(.white, in: RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(ViewerStyle.divider))
    }
}

// Modal summary shown after exporting a Brainsight draft or image bundle.
private struct ExportResultSheet: View {
    @Environment(\.dismiss) private var dismiss
    let result: ExportResponse

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(result.hasBsproj ? "Exported Brainsight 2.6b draft (.bsproj)" : "Exported images only")
                .font(.headline)
            let summary = result.summary
            Text(AppState.resultSummaryText(summary))
                .monospacedDigit()
                .fixedSize(horizontal: false, vertical: true)
            if result.hasBsproj, let names = result.reconstructions {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Embedded reconstructions (\(names.count))").fontWeight(.medium)
                    if !names.isEmpty { Text(names.joined(separator: " · ")) }
                }
            }
            if let controls = summary.overrides, !controls.isEmpty {
                Text("Control targets · " + controls.joined(separator: ", ")).foregroundStyle(.orange)
            }
            if !summary.lesionOverrides.isEmpty {
                Label("Lesion proximity confirmed · " + summary.lesionOverrides.joined(separator: ", "),
                      systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(ViewerStyle.warning)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let warnings = result.warnings, !warnings.isEmpty {
                let messages = Text(warnings.map(LandmarkEntry.humanize).joined(separator: "\n"))
                    .foregroundStyle(ViewerStyle.warning)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                VStack(alignment: .leading, spacing: 4) {
                    Text("Warnings (\(warnings.count))").fontWeight(.medium)
                    ViewThatFits(in: .vertical) {
                        messages
                        ScrollView { messages.frame(maxWidth: .infinity, alignment: .leading) }
                    }
                    .frame(maxHeight: 180, alignment: .leading)
                }
            }
            Text(result.folder).font(.callout).textSelection(.enabled)
            HStack {
                Button("Reveal Folder") { reveal(result.folder) }
                if !result.zip.isEmpty { Button("Reveal Archive") { reveal(result.zip) } }
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.defaultAction)
            }
        }
        .padding(20).frame(width: 490)
    }

    private func reveal(_ path: String) {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
    }
}
