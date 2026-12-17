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

private struct Heading: View {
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
                GridSlider(label: "Coil angle", suffix: "°", value: target.grid.angle, bounds: 0...360, step: 5,
                           id: target.id) { state.editGrid(target.id, angle: $0) }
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
            Slider(value: Binding(get: { value }, set: { set($0) }), in: bounds, step: step) { editing in
                state.setGridEditing(editing, id: id)
            }
            .accessibilityLabel(label)
        }
    }
}

// Collapsible list of the 4 fiducial landmarks with auto-detect and verification controls.
private struct LandmarkList: View {
    @Environment(AppState.self) private var state
    @State private var expanded = true
    @State private var confirmingClear = false

    var body: some View {
        DisclosureGroup(isExpanded: $expanded) {
            VStack(alignment: .leading, spacing: 6) {
                ForEach(state.landmarks) { mark in
                    LandmarkRow(mark: mark)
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
                if let note = state.landmarkNote, state.placedCount < 4 {
                    Text(note).foregroundStyle(.secondary)
                }
                if let error = state.checkError {
                    Text(error).foregroundStyle(.orange)
                }
            }
            .font(.callout)
            .padding(.top, 6)
        } label: {
            HStack {
                Heading(title: state.verifiedCount == 4 ? "Landmarks 4/4" : "Landmarks \(state.verifiedCount)/4 verified")
                    .help(state.checkNote ?? state.landmarkNote ?? "Landmarks")
                if state.running.contains(.landmarks) || state.running.contains(.check) {
                    ProgressView().controlSize(.mini)
                }
            }
        }
        .onChange(of: state.study?.id) { _, _ in expanded = true }
        .onChange(of: state.placingLandmark) { _, name in if name != nil { expanded = true } }
    }
}

private struct LandmarkRow: View {
    @Environment(AppState.self) private var state
    let mark: LandmarkEntry

    var body: some View {
        let active = state.placingLandmark == mark.name
        let color: Color = mark.ras == nil ? (mark.reason == nil ? .secondary : .red) : (mark.verified ? .green : .orange)
        HStack(spacing: 6) {
            Button { state.armLandmark(mark.name) } label: {
                HStack(spacing: 6) {
                    Circle().fill(active ? Color.accentColor : color).frame(width: 7, height: 7)
                    Text(mark.shortName).lineLimit(1).fontWeight(active ? .semibold : .regular)
                    Spacer(minLength: 4)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.vertical, 3)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(mark.reason.map(LandmarkEntry.humanize) ?? mark.ras?.coordinates ?? mark.name)
            Button(mark.verified ? "Verified" : "Verify") { state.verifyLandmark(mark.name) }
                .buttonStyle(.borderless)
                .foregroundStyle(mark.verified ? Color.green : Color.accentColor)
                .disabled(mark.ras == nil || (active && state.landmarkCursor != nil))
                .accessibilityLabel((mark.verified ? "Unverify " : "Verify ") + mark.name)
        }
        .padding(.horizontal, 6).padding(.vertical, 2)
        .background(active ? Color.accentColor.opacity(0.22) : .clear, in: RoundedRectangle(cornerRadius: 5))
        .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(active ? Color.accentColor.opacity(0.6) : .clear, lineWidth: 1))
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
