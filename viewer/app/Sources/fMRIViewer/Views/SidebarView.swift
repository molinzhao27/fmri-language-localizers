// Left sidebar controls for subjects, overlays, hemispheres, TMS targets, and landmarks.
import AppKit
import SwiftUI

struct SidebarView: View {
    @Environment(AppState.self) private var state

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    MenuField("Subject", selection: state.study?.id, items: state.subjects.map { ($0.id, $0.label) }) {
                        state.selectSubject($0)
                    }
                    if let catalog = state.catalog, state.selectedTaskID != nil {
                        OverlayControls(catalog: catalog)
                    }
                    HemisphereControls()
                    if let lesion = state.loaded?.lesion, state.loaded?.hasLesion != false {
                        LesionControls(lesion: lesion)
                    }
                    if let reading = state.readout { ClickReadout(reading: reading) }
                    if state.tmsMode {
                        ViewerStyle.divider.frame(height: 1)
                        if state.meshes?.hasSurface == true { SurfaceControls() }
                        TargetList()
                        LandmarkList()
                    }
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            if state.tmsMode {
                ViewerStyle.divider.frame(height: 1)
                ExportControls()
            }
        }
        .monospacedDigit()
        .foregroundStyle(ViewerStyle.ink)
        .background(.white)
    }
}

private struct LesionControls: View {
    @Environment(AppState.self) private var state
    let lesion: LesionSummary

    var body: some View {
        @Bindable var state = state
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Heading(title: "Lesion")
                Spacer()
                Toggle("Show lesion", isOn: $state.showLesionOverlay)
                    .toggleStyle(.checkbox)
                    .controlSize(.small)
            }
            HStack(spacing: 5) {
                Circle().fill(Color(red: 1, green: 0.10, blue: 0.67)).frame(width: 9, height: 9)
                Text(lesion.source == "reviewed" ? "Reviewed" : "nnU-Net ATLASv2")
                Spacer()
                Text(String(format: "%.2f cm³", lesion.volumeCm3))
            }
            if lesion.volumeCm3 < 20 || lesion.smallLesion == true {
                let isEmpty = (lesion.cautionFlags?.contains("no_lesion_detected") == true)
                    || (lesion.cautionFlags == nil && lesion.volumeCm3 == 0)
                let verySmall = lesion.verySmallLesion == true || lesion.volumeCm3 < 10
                Label(isEmpty ? "Empty mask · distance unavailable" :
                        (verySmall ? "Review very small lesion (<10 cm³)" : "Review small lesion (<20 cm³)"),
                      systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(ViewerStyle.warning)
            }
            let otherFlags = (lesion.cautionFlags ?? []).filter {
                !["small_lesion_lt20cm3", "very_small_lesion_lt10cm3", "no_lesion_detected"].contains($0)
            }
            if !otherFlags.isEmpty {
                Text(otherFlags.joined(separator: " · ")).foregroundStyle(ViewerStyle.warning)
            }
        }
        .font(.caption)
    }
}

struct Heading: View {
    let title: String
    var body: some View {
        Text(title.uppercased()).tracking(0.45)
            .font(.system(size: 11.5, weight: .semibold))
            .foregroundStyle(ViewerStyle.muted)
    }
}

// Give every native menu the same width, regardless of the longest label
// in the current subject or contrast. The menu retains system keyboard control.
private struct MenuField<ID: Hashable>: View {
    let title: String
    let selection: ID?
    let items: [(ID, String)]
    let select: (ID) -> Void

    init(_ title: String, selection: ID?, items: [(ID, String)], select: @escaping (ID) -> Void) {
        self.title = title
        self.selection = selection
        self.items = items
        self.select = select
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Heading(title: title)
            Popup(title: title, labels: items.map(\.1), index: items.firstIndex { $0.0 == selection }) { i in
                if items.indices.contains(i) { select(items[i].0) }
            }
            .frame(maxWidth: .infinity)
        }
    }
}

private struct Popup: NSViewRepresentable {
    let title: String
    let labels: [String]
    let index: Int?
    let select: (Int) -> Void

    @MainActor final class Coordinator: NSObject {
        var choose: ((Int) -> Void)?
        var committedIndex = -1

        @objc func changed(_ sender: NSPopUpButton) {
            let proposed = sender.indexOfSelectedItem
            // A subject change can be cancelled or fail while loading. Keep
            // the menu consistent with the anatomy until the model commits.
            sender.selectItem(at: committedIndex)
            choose?(proposed)
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> NSPopUpButton {
        let popup = NSPopUpButton(frame: .zero, pullsDown: false)
        popup.target = context.coordinator
        popup.action = #selector(Coordinator.changed(_:))
        popup.setContentHuggingPriority(.defaultLow, for: .horizontal)
        popup.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        popup.cell?.lineBreakMode = .byTruncatingTail
        return popup
    }

    func updateNSView(_ popup: NSPopUpButton, context: Context) {
        context.coordinator.choose = select
        context.coordinator.committedIndex = index ?? -1
        if popup.itemTitles != labels {
            popup.removeAllItems()
            for label in labels { popup.menu?.addItem(withTitle: label, action: nil, keyEquivalent: "") }
        }
        popup.selectItem(at: context.coordinator.committedIndex)
        popup.setAccessibilityLabel(title)
        popup.isEnabled = context.environment.isEnabled
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: NSPopUpButton, context: Context) -> CGSize? {
        CGSize(width: proposal.width ?? nsView.intrinsicContentSize.width, height: nsView.intrinsicContentSize.height)
    }
}

// Task, condition, model/seed selectors, sliders, and colorbar.
private struct OverlayControls: View {
    @Environment(AppState.self) private var state
    let catalog: OverlayCatalog

    private var tasks: [(String, String)] {
        var items = catalog.tasks.map { ($0.id, $0.title) }
        if !catalog.seeds.isEmpty { items.append(("rest", "Resting-state FC")) }
        if catalog.myelinKey != nil { items.append(("myelin", "Myelin (T1w/T2w)")) }
        return items
    }

    var body: some View {
        MenuField("Task", selection: state.selectedTaskID, items: tasks) { state.selectTask($0) }
        if let task = state.task {
            Conditions(task: task)
            if let models = state.pair?.models, !models.isEmpty {
                MenuField("Model", selection: state.selectedVersion, items: models.map { ($0, ModelName.label($0)) }) {
                    state.selectVersion($0)
                }
            }
        } else if state.mode == .rest {
            MenuField("Seed", selection: state.selectedContrastKey, items: catalog.seeds.map { ($0.mapKey, $0.name) }) {
                state.selectContrast($0)
            }
        }
        if state.mode != .myelin {
            DisplaySlider(title: "Threshold", value: state.threshold, bounds: state.thresholdRange,
                          prefix: "|\(state.unit)| > ", set: { state.setThreshold($0) })
            DisplaySlider(title: "Color scale", value: state.vmax, bounds: state.scaleRange,
                          prefix: "±", set: { state.setVmax($0) })
        }
        Colorbar(settings: state.overlaySettings)
    }
}

// Condition A > B pickers with a swap button for two-condition contrasts.
private struct Conditions: View {
    @Environment(AppState.self) private var state
    let task: ViewerTask

    var body: some View {
        VStack(spacing: 3) {
            condition(first: true)
            if !state.conditionB.isEmpty {
                Text(">").font(.system(size: 19, weight: .semibold))
                    .frame(maxWidth: .infinity)
                    .overlay(alignment: .trailing) {
                        Button { state.swapConditions() } label: {
                            Text("⇅").font(.system(size: 15)).frame(width: 31, height: 22)
                                .background(ViewerStyle.inset, in: RoundedRectangle(cornerRadius: 4))
                                .overlay(RoundedRectangle(cornerRadius: 4).strokeBorder(ViewerStyle.divider))
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Swap conditions")
                    }
                condition(first: false)
            }
        }
    }

    private func condition(first: Bool) -> some View {
        let title = state.conditionB.isEmpty ? "Contrast" : (first ? "Condition 1" : "Condition 2")
        return MenuField(title, selection: first ? state.conditionA : state.conditionB,
                         items: task.conditions.map { ($0[0], $0[1]) }) {
            state.selectCondition($0, first: first)
        }
    }
}

private struct DisplaySlider: View {
    @Environment(AppState.self) private var state
    let title: String
    let value: Double
    let bounds: ClosedRange<Double>
    let prefix: String
    let set: @MainActor @Sendable (Double) -> Void

    var body: some View {
        VStack(spacing: 2) {
            HStack {
                Heading(title: title)
                Spacer()
                Text(prefix + String(format: state.mode == .rest ? "%.2f" : "%.1f", value))
                    .font(.system(size: 12, weight: .medium))
            }
            Slider(value: Binding(get: { value }, set: { set($0) }), in: bounds)
                .controlSize(.small)
                .accessibilityLabel(title)
        }
    }
}

// Renders the 256-entry palette LUT as a crisp 1px-tall CGImage strip.
private struct Colorbar: View {
    let settings: OverlaySettings

    var body: some View {
        let myelin = settings.mode == .myelin
        let format = settings.mode == .task ? "%.1f" : "%.2f"
        VStack(spacing: 2) {
            if let image = image {
                Image(decorative: image, scale: 1)
                    .resizable().interpolation(.none).frame(height: 12)
                    .overlay(Rectangle().strokeBorder(ViewerStyle.divider))
            }
            HStack {
                Text(String(format: format, settings.vmin))
                Spacer()
                Text((myelin ? "" : "+") + String(format: format, settings.vmax))
            }
            .overlay {
                if myelin {
                    if settings.vmin < 1 && settings.vmax > 1 {
                        GeometryReader { proxy in
                            let frac = (1.0 - settings.vmin) / max(settings.vmax - settings.vmin, 1e-6)
                            Text("1").position(x: proxy.size.width * min(max(frac, 0.14), 0.86), y: proxy.size.height * 0.5)
                        }
                    }
                } else {
                    Text("0")
                }
            }
            .font(.system(size: 11))
            .foregroundStyle(ViewerStyle.muted)
        }
    }

    private var image: CGImage? {
        let bytes = SurfacePalette.bar(settings).flatMap { rgb -> [UInt8] in
            [UInt8(rgb >> 16), UInt8((rgb >> 8) & 255), UInt8(rgb & 255), 255]
        }
        guard let provider = CGDataProvider(data: Data(bytes) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        return CGImage(width: 256, height: 1, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 1024,
                       space: space, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}

private struct HemisphereControls: View {
    @Environment(AppState.self) private var state

    var body: some View {
        @Bindable var state = state
        VStack(alignment: .leading, spacing: 7) {
            Heading(title: "Hemispheres")
            HStack(spacing: 16) {
                Toggle("Left", isOn: visible(.left)).disabled(state.meshes?.cortex["L"] == nil)
                Toggle("Right", isOn: visible(.right)).disabled(state.meshes?.cortex["R"] == nil)
            }
            Toggle("Hatch weak / no data", isOn: $state.showHatch).disabled(state.mode == .myelin)
        }
        .toggleStyle(.checkbox)
        .disabled(state.surface == .skin)
    }

    private func visible(_ hemisphere: Hemispheres) -> Binding<Bool> {
        Binding(get: { state.hemisphere.contains(hemisphere) }, set: {
            if $0 { state.hemisphere.insert(hemisphere) }
            else { state.hemisphere.remove(hemisphere) }
        })
    }
}

// Shows RAS coordinates, atlas region, and statistics for the last clicked vertex.
private struct ClickReadout: View {
    let reading: Inspection

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            let point = reading.ras.map { String(format: "%.1f", $0) }.joined(separator: ", ")
            Text("\(reading.hemisphere) · (\(point)) mm").fontWeight(.semibold)
            if let region = reading.region, !region.isEmpty { Text(region) }
            if reading.medialWall {
                Text("Medial wall").foregroundStyle(ViewerStyle.muted)
            } else {
                if let count = reading.surfaceRuns, let total = reading.runs {
                    Text("Surface runs with data \(count) / \(total)")
                }
                ForEach(reading.values, id: \.version) { row in
                    statistic(row.label, value: row.noData ? nil : row.value, prefix: row.label == "z" ? "" : "z = ")
                }
                if reading.restR != nil || reading.restNoData {
                    statistic("Resting-state FC", value: reading.restNoData ? nil : reading.restR, prefix: "r = ")
                }
                if let myelin = reading.myelin { statistic("Myelin", value: myelin, prefix: "") }
                if reading.weakSignal { Text("Weak signal").foregroundStyle(ViewerStyle.warning) }
            }
        }
        .font(.system(size: 12))
        .textSelection(.enabled)
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(ViewerStyle.inset, in: RoundedRectangle(cornerRadius: 4))
        .overlay(RoundedRectangle(cornerRadius: 4).strokeBorder(ViewerStyle.divider))
    }

    private func statistic(_ title: String, value: Double?, prefix: String) -> some View {
        HStack(spacing: 4) {
            Text(title)
            Spacer(minLength: 4)
            if let value, value.isFinite {
                Text(prefix + String(format: "%.2f", value)).fontWeight(.semibold)
            } else { Text("No data").foregroundStyle(ViewerStyle.muted) }
        }
    }
}

private struct SurfaceControls: View {
    @Environment(AppState.self) private var state

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Heading(title: "Surface")
            Picker("Surface", selection: Binding(get: { state.surface }, set: { state.setSurface($0) })) {
                ForEach(SurfaceMode.allCases) { mode in
                    Text(mode.rawValue).tag(mode)
                        .disabled((mode != .cortex && state.meshes?.skin == nil) ||
                                  (mode != .skin && state.meshes?.cortex.isEmpty == true))
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(maxWidth: .infinity)
            .disabled(state.viewMode == .slices)
        }
    }
}

// List and inline editor for planned TMS targets and grids.
private struct TargetList: View {
    @Environment(AppState.self) private var state
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Heading(title: "Targets")
            }
            if let blocker = state.planningBlocker {
                Text(blocker).font(.caption).foregroundStyle(ViewerStyle.muted)
            }
            // The preference applies to the next pick, so it stays reachable with no target selected.
            // A selected coil target shows the same toggle beside its angle controls instead.
            if state.supportsGyrusAlignment && state.selectedTarget?.pick.isOriented != true {
                AutoAlignToggle().font(.callout)
            }
            ForEach(state.targets) { target in
                let selected = target.id == state.selectedTargetID
                Button {
                    state.selectTarget(target.id)
                } label: {
                    HStack(spacing: 5) {
                        Text(target.name)
                            .fontWeight(selected ? .semibold : .regular)
                            .lineLimit(1).truncationMode(.middle)
                        Spacer(minLength: 2)
                        if target.allowBelowThreshold {
                            Text("Control").foregroundStyle(.orange)
                        }
                        Text(GridSettings.label(target.grid.size)).foregroundStyle(.secondary)
                        Text(target.pick.formattedValue).monospacedDigit()
                    }
                    .padding(.horizontal, 6).padding(.vertical, 5)
                    .background(selected ? Color.accentColor.opacity(0.18) : .clear, in: RoundedRectangle(cornerRadius: 5))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .contextMenu {
                    Button("Delete Target", role: .destructive) { state.deleteTarget(target.id) }
                }
                if let warning = target.lesionWarning {
                    Label(warning, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption.bold()).foregroundStyle(ViewerStyle.warning)
                        .padding(.horizontal, 6).padding(.vertical, 3)
                        .background(ViewerStyle.warning.opacity(0.10), in: RoundedRectangle(cornerRadius: 5))
                        .help(target.lesionStatusDetail ?? warning)
                }
            }
            if let target = state.selectedTarget {
                TargetEditor(target: target).id(target.id)
            }
        }
    }
}

// Rename, resize, curve, rotate, or snap the selected target to its local peak.
private struct TargetEditor: View {
    @Environment(AppState.self) private var state
    let target: TargetPlan
    @State private var draft: String = ""
    @FocusState private var naming: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            TextField("Target name", text: $draft)
                .textFieldStyle(.roundedBorder)
                .focused($naming)
                .onAppear { draft = target.name }
                .onChange(of: target.name) { _, name in if !naming { draft = name } }
                .onChange(of: naming) { _, editing in if !editing { draft = currentName } }
                .onChange(of: draft) { _, value in
                    if naming { state.renameTarget(target.id, name: value) }
                }
                .onSubmit { naming = false }
            if target.pick.mismatch == true {
                Text("Surface / volume mismatch").foregroundStyle(ViewerStyle.warning)
            }
            Picker("Grid", selection: Binding(get: { target.grid.size }, set: { state.editGrid(target.id, size: $0) })) {
                ForEach([1, 3, 5], id: \.self) { Text(GridSettings.label($0)).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .disabled(!target.pick.isOriented)
            if target.grid.size > 1 {
                GridSlider(label: "Spacing", suffix: " mm", value: target.grid.spacing, bounds: 5...20, step: 1,
                           id: target.id) { state.editGrid(target.id, spacing: $0) }
                Toggle("Curved to cortex", isOn: Binding(get: { target.grid.curved },
                                                         set: { state.editGrid(target.id, curved: $0) }))
                    .toggleStyle(.checkbox)
                    .controlSize(.small)
            }
            if target.pick.isOriented {
                // The only stepped coil control. Its knob rests on the 5° step nearest the true angle,
                // and the label shows the true angle. Only a move to another step sets a manual angle.
                GridSlider(label: "Coil angle", suffix: "°", value: target.grid.angle,
                           bounds: CoilAngle.sliderBounds, step: CoilAngle.sliderStep,
                           id: target.id) { state.setCoilAngle(target.id, fromSlider: $0) }
                CoilAlignmentRow(target: target)
            }
            HStack {
                Button("Snap to Peak") { state.syncGrid(target.id, snap: true) }
                    .disabled(target.pick.region == "custom" || state.running.contains(.grid(target.id)) || target.isEditing)
                Spacer()
                if let depth = target.pick.validDepthMM {
                    Text(String(format: "Depth %.1f mm", depth))
                        .foregroundStyle(ViewerStyle.muted)
                        .lineLimit(1)
                }
                if state.running.contains(.grid(target.id)) {
                    ProgressView().controlSize(.mini)
                }
            }
        }
        .monospacedDigit()
        .font(.callout)
        .padding(.top, 2)
        .onDisappear {
            if state.draggingGrid == target.id { state.setGridEditing(false, id: target.id) }
        }
    }

    private var currentName: String {
        state.targets.first { $0.id == target.id }?.name ?? target.name
    }
}

private struct GridSlider: View {
    @Environment(AppState.self) private var state
    let label: String
    let suffix: String
    let value: Double
    let bounds: ClosedRange<Double>
    let step: Double
    let id: UUID
    let set: @MainActor @Sendable (Double) -> Void

    var body: some View {
        VStack(spacing: 2) {
            HStack {
                Text(label)
                Spacer()
                Text("\(Int(value.rounded()))\(suffix)")
            }
            // The knob shows the nearest step, so a value between two steps never asks the slider to move it.
            Slider(value: Binding(get: { CoilAngle.tick(value, in: bounds, step: step) }, set: { set($0) }),
                   in: bounds, step: step) { editing in
                state.setGridEditing(editing, id: id)
            }
            .accessibilityLabel(label)
        }
    }
}

// The session preference for new targets. It changes no existing target.
private struct AutoAlignToggle: View {
    @Environment(AppState.self) private var state

    var body: some View {
        Toggle("Auto-align to gyrus", isOn: Binding(get: { state.autoAlignToGyrus },
                                                    set: { state.setAutoAlignToGyrus($0) }))
            .toggleStyle(.checkbox)
            .controlSize(.small)
            .help("A new target starts with the coil handle (−Y) turned across the local gyrus at 90°. Targets that already exist keep their angle.")
    }
}

// Sits right below the coil angle slider: the auto-align preference, Align and Flip 180°, and a
// short readout of how the angle was chosen, the gyrus coherence, the scalp tilt and any notices.
private struct CoilAlignmentRow: View {
    @Environment(AppState.self) private var state
    let target: TargetPlan

    var body: some View {
        let supported = state.supportsGyrusAlignment
        VStack(alignment: .leading, spacing: 5) {
            // One row where the sidebar is wide enough for it, otherwise the buttons go below the toggle.
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 0) {
                    if supported { AutoAlignToggle().fixedSize() }
                    Spacer(minLength: 6)
                    buttons(supported)
                }
                VStack(alignment: .leading, spacing: 5) {
                    if supported { AutoAlignToggle() }
                    buttons(supported)
                }
            }
            if supported, let readout = target.coilReadout {
                VStack(alignment: .leading, spacing: 3) {
                    ForEach(readout.lines) { CoilReadoutLine(line: $0, primary: $0 == readout.alignment) }
                }
                .help(readout.detail)
                .accessibilityElement(children: .combine)
                .accessibilityLabel("Coil alignment")
                .accessibilityValue(readout.lines.map(\.text).joined(separator: ". "))
            }
        }
    }

    private func buttons(_ supported: Bool) -> some View {
        HStack(spacing: 4) {
            if supported {
                let aligned = target.grid.angleMode == .gyrus
                Button("Align") { state.alignCoilToGyrus(target.id) }
                    .disabled(aligned || !target.canAlignToGyrus)
                    .help(aligned ? "The engine already chose this angle from the local gyrus" :
                            (target.canAlignToGyrus ? "Turn the coil handle (−Y) across the local gyrus at 90°" :
                                "The engine found no clear gyrus direction at this point"))
            }
            Button("Flip 180°") { state.flipCoil(target.id) }
                .help("Turn the coil half a turn, so the handle (−Y) and Forward +Y swap ends along the same line")
        }
        .controlSize(.small)
        .fixedSize()
    }
}

// One readout line: a symbol for its tone, then the text, which wraps in full.
private struct CoilReadoutLine: View {
    let line: CoilReadout.Line
    let primary: Bool

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 5) {
            Image(systemName: symbol)
                .foregroundStyle(tint)
                .accessibilityHidden(true)
            Text(line.text)
                .foregroundStyle(primary || line.tone == .caution ? ViewerStyle.ink : ViewerStyle.muted)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .font(.system(size: 11))
    }

    private var symbol: String {
        switch line.tone {
        case .good: "checkmark.circle.fill"
        case .note: "info.circle"
        case .caution: "exclamationmark.triangle.fill"
        }
    }

    private var tint: Color {
        switch line.tone {
        case .good: ViewerStyle.good
        case .note: ViewerStyle.muted
        case .caution: ViewerStyle.caution
        }
    }
}

// Collapsible list of the 4 fiducial landmarks with auto-detect, review and verification controls,
// every message of the latest landmark check, and a reminder to check each point on the T1 slices.
private struct LandmarkList: View {
    @Environment(AppState.self) private var state
    @State private var expanded = true
    @State private var confirmingClear = false

    var body: some View {
        let feedback = state.landmarkFeedback
        DisclosureGroup(isExpanded: $expanded) {
            VStack(alignment: .leading, spacing: 6) {
                ForEach(state.landmarks) { mark in
                    LandmarkRow(mark: mark, problems: feedback.problems(for: mark.name))
                }
                HStack {
                    Button("Auto") { state.autoDetectLandmarks() }
                        .disabled(state.running.contains(.landmarks) || state.placedCount == 4)
                    Spacer()
                    Button("Clear…", role: .destructive) { confirmingClear = true }
                        .disabled(state.placedCount == 0)
                        .confirmationDialog("Clear all landmark positions?", isPresented: $confirmingClear, titleVisibility: .visible) {
                            Button("Clear Landmarks", role: .destructive) { state.clearLandmarks() }
                        }
                }
                // Messages sit below the rows and buttons, so a finished check never moves a button.
                LandmarkFeedbackPanel(feedback: feedback)
                LandmarkGuide(embedsSkin: state.meshes?.skin != nil && state.loaded?.nativeExport == true)
            }
            .font(.callout)
            .padding(.top, 6)
        } label: {
            HStack(spacing: 5) {
                Heading(title: state.verifiedCount == 4 ? "Landmarks 4/4" : "Landmarks \(state.verifiedCount)/4 verified")
                if let worst = feedback.severity() {
                    Image(systemName: worst.symbol)
                        .font(.system(size: 11))
                        .foregroundStyle(worst.tint)
                        .accessibilityLabel(worst == .error ? "Landmark errors" : "Landmark warnings")
                }
                if state.running.contains(.landmarks) || state.running.contains(.check) {
                    ProgressView().controlSize(.mini)
                }
            }
            .help(state.landmarkIssue ?? "Landmarks")
        }
        .onChange(of: state.study?.id) { _, _ in expanded = true }
        .onChange(of: state.placingLandmark) { _, name in if name != nil { expanded = true } }
    }
}

private struct LandmarkRow: View {
    @Environment(AppState.self) private var state
    let mark: LandmarkEntry
    let problems: [LandmarkFeedback.Line]

    var body: some View {
        let active = state.placingLandmark == mark.name
        let color: Color = mark.ras == nil ? (mark.reason == nil ? .secondary : .red) : (mark.verified ? .green : .orange)
        // Review centers the 3D view and the T1 slices on a saved point. Verify then confirms it.
        let step = LandmarkStep(placed: mark.ras != nil, verified: mark.verified, active: active)
        HStack(spacing: 6) {
            Button { state.armLandmark(mark.name) } label: {
                HStack(spacing: 6) {
                    Circle().fill(active ? Color.accentColor : color).frame(width: 7, height: 7)
                    Text(mark.shortName).lineLimit(1).fontWeight(active ? .semibold : .regular)
                    if let worst = problems.map(\.kind).min() {
                        Image(systemName: worst.symbol)
                            .font(.system(size: 11))
                            .foregroundStyle(worst.tint)
                            .accessibilityLabel(worst == .error ? "Has errors" : "Has warnings")
                    }
                    Spacer(minLength: 4)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.vertical, 3)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(([mark.reason.map(LandmarkEntry.humanize) ?? mark.ras?.coordinates ?? mark.name] + problems.map(\.text))
                .joined(separator: "\n"))
            Button(step.title) {
                if step == .review { state.armLandmark(mark.name) } else { state.verifyLandmark(mark.name) }
            }
            .buttonStyle(.borderless)
            .foregroundStyle(mark.verified ? Color.green : Color.accentColor)
            .disabled(mark.ras == nil || (active && state.landmarkCursor != nil))
            .help(step == .review ? "Center the 3D view and the T1 slices on this point before you verify it" :
                    (step == .verified ? "Clear the verification" : "Confirm this point after checking it on the T1 slices"))
            .accessibilityLabel((step == .verified ? "Unverify " : step.title + " ") + mark.name)
        }
        .padding(.horizontal, 6).padding(.vertical, 2)
        .background(active ? Color.accentColor.opacity(0.22) : .clear, in: RoundedRectangle(cornerRadius: 5))
        .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(active ? Color.accentColor.opacity(0.6) : .clear, lineWidth: 1))
    }
}

// Hard errors in a red box, warnings in an amber box and progress notes as grey lines.
// Every line wraps in full. The whole sidebar scrolls, so nothing is clipped or truncated.
private struct LandmarkFeedbackPanel: View {
    let feedback: LandmarkFeedback

    var body: some View {
        let errors = feedback.lines(.error)
        let warnings = feedback.lines(.warning)
        VStack(alignment: .leading, spacing: 6) {
            if !errors.isEmpty {
                LandmarkFeedbackBox(kind: .error, title: "Blocks export", lines: errors)
            }
            if !warnings.isEmpty {
                LandmarkFeedbackBox(kind: .warning, title: warnings.count == 1 ? "Warning" : "Warnings (\(warnings.count))",
                                    lines: warnings)
            }
            ForEach(feedback.lines(.status)) { LandmarkMessage(line: $0) }
        }
    }
}

private struct LandmarkFeedbackBox: View {
    let kind: LandmarkFeedback.Kind
    let title: String
    let lines: [LandmarkFeedback.Line]

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title).fontWeight(.semibold).foregroundStyle(kind.tint)
            ForEach(lines) { LandmarkMessage(line: $0) }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(kind.tint.opacity(0.07), in: RoundedRectangle(cornerRadius: 5))
        .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(kind.tint.opacity(0.35)))
    }
}

// One landmark message: a severity symbol, the landmark's short name in bold, then the text.
// The text wraps over as many lines as it needs and can be selected and copied.
struct LandmarkMessage: View {
    let line: LandmarkFeedback.Line
    var showsName = true

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 5) {
            Image(systemName: line.kind.symbol)
                .foregroundStyle(line.kind.tint)
                .accessibilityLabel(line.kind.label)
            Text(message)
                .foregroundStyle(line.kind == .warning ? ViewerStyle.ink : line.kind.tint)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .textSelection(.enabled)
        }
    }

    private var message: AttributedString {
        let text = AttributedString(line.text)
        guard showsName, let name = line.landmark else { return text }
        var prefix = AttributedString(LandmarkEntry(name: name).shortName + ": ")
        prefix.inlinePresentationIntent = .stronglyEmphasized
        return prefix + text
    }
}

extension LandmarkFeedback.Kind {
    var symbol: String {
        switch self {
        case .error: "xmark.octagon.fill"
        case .warning: "exclamationmark.triangle.fill"
        case .status: "info.circle"
        }
    }

    // Red blocks export, dark amber asks for a closer look and grey reports progress.
    var tint: Color {
        switch self {
        case .error: ViewerStyle.warning
        case .warning: ViewerStyle.caution
        case .status: ViewerStyle.muted
        }
    }

    var label: String {
        switch self {
        case .error: "Error"
        case .warning: "Warning"
        case .status: "Note"
        }
    }
}

// A short reminder of how Brainsight uses the exported Skin and what to check on the T1 slices.
private struct LandmarkGuide: View {
    let embedsSkin: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if embedsSkin {
                Text("A Brainsight 2.5 draft embeds this Skin. Confirm on the target navigator that Brainsight selects it automatically, so that you do not need to build Rogue Research’s default Skin.")
                    .fixedSize(horizontal: false, vertical: true)
            }
            Text("Before you verify a point, check it on the 2D T1 slices, especially the notch just above each tragus (not the tragus itself) and faint nose tips.")
                .fixedSize(horizontal: false, vertical: true)
        }
        .font(.system(size: 11))
        .foregroundStyle(ViewerStyle.muted)
        .padding(.top, 2)
    }
}

// Pinned bottom button to export the Brainsight project bundle.
private struct ExportControls: View {
    @Environment(AppState.self) private var state

    var body: some View {
        Button("Export Project…") { state.exportProject() }
            .buttonStyle(.borderedProminent)
            .controlSize(.regular)
            .disabled(!state.canExport)
            .help(state.landmarkIssue ?? state.exportSummary)
            .padding(12)
            .frame(maxWidth: .infinity)
    }
}
