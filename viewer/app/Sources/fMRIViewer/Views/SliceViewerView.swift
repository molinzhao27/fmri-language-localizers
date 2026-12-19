// Three-plane orthogonal T1 slice viewer with landmark pins and click/scroll navigation.
import AppKit
import SwiftUI

struct SliceViewerView: View {
    @Environment(AppState.self) private var state

    var body: some View {
        ZStack {
            Color.black.opacity(0.24)
            if let frame = state.sliceFrame, let space = state.space {
                HStack(spacing: 1) {
                    ForEach(0..<3, id: \.self) { i in
                        SlicePane(frame: frame, index: i, space: space, marks: state.landmarks,
                                  active: state.placingLandmark, state: state)
                            .equatable()
                    }
                }
            } else if !state.running.contains(.slices) && !state.running.contains(.overlay) {
                Button("Reload slices") { state.refreshSlices() }
                    .controlSize(.small)
            }
            if state.running.contains(.slices) {
                ProgressView().controlSize(.small).padding(10)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)
                    .allowsHitTesting(false)
            }
        }
        .onChange(of: state.showLesionOverlay) { state.refreshSlices() }
    }
}

// Renders one orthogonal slice PNG, nearby landmarks (within 3 voxels), and input overlay.
// A landmark on the displayed slice has a solid ring. One up to 3 slices away has a faint dashed
// ring, so it is never mistaken for a point on this slice. The armed landmark is drawn larger, on top.
private struct SlicePane: View, Equatable {
    let frame: SliceFrame
    let index: Int
    let space: VoxelSpace
    let marks: [LandmarkEntry]
    let active: String?
    let state: AppState

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.frame === rhs.frame && lhs.index == rhs.index && lhs.marks == rhs.marks && lhs.active == rhs.active &&
            lhs.state === rhs.state
    }

    var body: some View {
        let image = frame.images[index]
        let plane = frame.info.planes[index]
        GeometryReader { geometry in
            if let projection = SliceProjection(plane: plane, shape: frame.info.shape,
                                                pixels: image.size, pane: geometry.size) {
                let fit = projection.fitRect
                ZStack(alignment: .topLeading) {
                    Image(nsImage: image)
                        .resizable()
                        .interpolation(.medium)
                        .frame(width: fit.width, height: fit.height)
                        .position(x: fit.midX, y: fit.midY)
                    // Keep landmarks separate from the PNG. A verification or a
                    // refinement can recolor all views without an engine render.
                    ForEach(marks.sorted { ($0.name == active ? 1 : 0) < ($1.name == active ? 1 : 0) }) { mark in
                        if let ras = mark.ras, let voxel = space.voxel(for: ras),
                           case let offset = abs(voxel[plane.fixedAxis] - frame.info.ijk[plane.fixedAxis]), offset <= 3,
                           let pin = projection.point(for: voxel) {
                            let size: CGFloat = mark.name == active ? 13 : 9
                            Circle()
                                .strokeBorder(mark.verified ? .green : .orange,
                                              style: StrokeStyle(lineWidth: mark.name == active ? 2.5 : 2,
                                                                 dash: offset == 0 ? [] : [2.5, 2]))
                                .frame(width: size, height: size)
                                .opacity(offset == 0 ? 1 : 0.6)
                                .shadow(color: .black, radius: 1)
                                .position(pin)
                        }
                    }
                    SliceInput(onClick: { point in
                        guard state.sliceFrame === frame, state.requestedSlice == nil,
                              let clicked = projection.voxel(at: point, current: frame.info.ijk),
                              let ras = space.ras(for: clicked) else { return }
                        state.moveCrosshair(to: ras)
                    }, onStep: { delta in
                        state.stepSlice(axis: plane.fixedAxis, delta: delta)
                    })
                    .frame(width: geometry.size.width, height: geometry.size.height)
                }
            }
        }
        .clipped()
    }
}

// AppKit overlay capturing clicks (crosshair) and wheel/trackpad scrolling (slice stepping).
private struct SliceInput: NSViewRepresentable {
    let onClick: (CGPoint) -> Void
    let onStep: (Int) -> Void

    func makeNSView(context: Context) -> InputView { InputView() }
    func updateNSView(_ view: InputView, context: Context) {
        view.onClick = onClick
        view.onStep = onStep
    }

    final class InputView: NSView {
        var onClick: ((CGPoint) -> Void)?
        var onStep: ((Int) -> Void)?
        private var residual: CGFloat = 0
        private var down: CGPoint?
        // Match SwiftUI's top-left origin so click points align with SliceProjection.
        override var isFlipped: Bool { true }

        override func mouseDown(with event: NSEvent) {
            down = convert(event.locationInWindow, from: nil)
        }

        override func mouseUp(with event: NSEvent) {
            let point = convert(event.locationInWindow, from: nil)
            defer { down = nil }
            if let down, hypot(point.x - down.x, point.y - down.y) < 6 { onClick?(point) }
        }

        override func scrollWheel(with event: NSEvent) {
            guard event.momentumPhase.isEmpty else { return }
            if event.phase == .began { residual = 0 }
            let delta = event.scrollingDeltaY
            if !event.hasPreciseScrollingDeltas {
                if delta != 0 { onStep?(delta > 0 ? 1 : -1) }
                return
            }
            // Accumulate fine trackpad deltas into discrete 10-pt slice steps.
            residual += delta
            let steps = Int(residual / 10)
            if steps != 0 {
                residual -= CGFloat(steps) * 10
                onStep?(steps)
            }
        }
    }
}
