// SceneKit Metal view for 3D cortex/scalp rendering, orbit camera, and ray picking.
import AppKit
import SceneKit
import SwiftUI
import simd

// Value snapshot of 3D state used to diff updates and keep Equatable fast.
struct SceneSnapshot: Equatable {
    let meshes: MeshBundle
    let overlay: OverlayBuffers?
    let settings: OverlaySettings
    let showLesion: Bool
    let hemispheres: Hemispheres
    let surface: SurfaceMode
    let tmsMode: Bool
    let measuring: Bool
    let endpoints: [RulerEndpoint]
    let selection: SurfaceSelection?
    let preview: PickPreview?
    let targets: [TargetPlan]
    let selectedTarget: UUID?
    let landmarks: [LandmarkEntry]
    let placingLandmark: String?
    let camera: CameraCommand?

    @MainActor init(_ state: AppState, meshes: MeshBundle) {
        self.meshes = meshes
        overlay = state.overlay
        settings = state.overlaySettings
        showLesion = state.showLesionOverlay
        let visible = state.hemisphere
        hemispheres = visible
        tmsMode = state.tmsMode
        surface = tmsMode ? state.surface : .cortex
        measuring = state.measuring
        endpoints = surface != .skin && state.endpoints.allSatisfy { visible.shows($0.hemisphere) } ? state.endpoints : []
        let showSelection = !measuring && (!tmsMode || state.planningKey == nil) && surface != .skin
        selection = showSelection && visible.shows(state.selection?.hemisphere) ? state.selection : nil
        preview = tmsMode && visible.shows(state.preview?.hit.hemisphere) ? state.preview : nil
        targets = tmsMode ? state.targets.filter { visible.shows($0.pick.hemisphere) } : []
        selectedTarget = tmsMode ? state.selectedTargetID : nil
        landmarks = tmsMode ? state.landmarks : []
        placingLandmark = tmsMode ? state.placingLandmark : nil
        camera = state.cameraCommand
    }
}

struct CortexSceneView: NSViewRepresentable, Equatable {
    let snapshot: SceneSnapshot
    let state: AppState

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.state === rhs.state && lhs.snapshot == rhs.snapshot
    }

    func makeNSView(context: Context) -> CorticalSCNView {
        let view = CorticalSCNView(frame: .zero, options: [SCNView.Option.preferredRenderingAPI.rawValue: SCNRenderingAPI.metal.rawValue])
        view.configure()
        view.state = state
        view.sync(snapshot)
        return view
    }

    func updateNSView(_ view: CorticalSCNView, context: Context) { view.sync(snapshot) }
}

@MainActor
final class CorticalSCNView: SCNView {
    weak var state: AppState?
    private let cortexRootNode = SCNNode()
    private let skinNode = SCNNode()
    private let cameraNode = SCNNode()
    private let markers = SceneMarkers()
    private let ruler = RulerOverlay()
    private let cortexMaterial = SurfaceGeometry.cortexMaterial()
    private let skinMaterial = SurfaceGeometry.skinMaterial()
    private var corticalSurfaces: [String: SurfaceGeometry] = [:]
    private var snapshot: SceneSnapshot?
    private var downPoint: NSPoint?
    private var lastDragPoint: NSPoint?
    private var isPanning = false
    private var hasDragged = false
    private var radius = 85.0
    private var headRadius = 85.0
    private var orbitTarget: SIMD3<Double> = .zero
    private var orbitDistance = 390.0
    private var orbitYaw = 0.0
    private var orbitPitch = 0.0

    var projection: SurfaceProjection {
        SurfaceProjection(target: orbitTarget, distance: orbitDistance, yaw: orbitYaw, pitch: orbitPitch, bounds: bounds)
    }

    // Set up the Metal scene, perspective camera, and camera-attached key light.
    func configure() {
        backgroundColor = NSColor(srgbRed: 244.0/255, green: 244.0/255, blue: 242.0/255, alpha: 1)
        antialiasingMode = .multisampling4X
        allowsCameraControl = false
        autoenablesDefaultLighting = false
        rendersContinuously = false
        preferredFramesPerSecond = 120
        let scene = SCNScene()
        scene.background.contents = backgroundColor
        let root = scene.rootNode
        cameraNode.name = "camera"
        let camera = SCNCamera()
        camera.projectionDirection = .vertical
        camera.fieldOfView = SurfaceProjection.fov
        camera.zNear = SurfaceProjection.near
        camera.zFar = SurfaceProjection.far
        cameraNode.camera = camera
        root.addChildNode(cameraNode)
        cortexRootNode.name = "cortex"
        skinNode.name = "skin"
        root.addChildNode(cortexRootNode)
        root.addChildNode(skinNode)
        root.addChildNode(markers.viewer)
        root.addChildNode(markers.targetRoot)
        root.addChildNode(markers.landmarkRoot)

        let ambient = SCNLight()
        ambient.type = .ambient
        ambient.intensity = 320
        let ambientNode = SCNNode()
        ambientNode.light = ambient
        root.addChildNode(ambientNode)
        let key = SCNLight()
        key.type = .directional
        key.intensity = 780
        let keyNode = SCNNode()
        keyNode.light = key
        cameraNode.addChildNode(keyNode)

        self.scene = scene
        pointOfView = cameraNode
        wantsLayer = true
        layer?.addSublayer(ruler.layer)
    }

    // Diff the snapshot and update only changed meshes, uniforms, visibility, and markers.
    func sync(_ new: SceneSnapshot) {
        let old = snapshot
        snapshot = new
        let changedStudy = old?.meshes != new.meshes
        let changedOverlay = changedStudy || old?.overlay != new.overlay
        SCNTransaction.begin()
        SCNTransaction.disableActions = true
        if changedStudy { install(new.meshes) }
        if changedOverlay, let overlay = new.overlay {
            for (side, source) in overlay.texcoords { corticalSurfaces[side]?.setTexcoords(source) }
        }
        if changedOverlay || old?.settings != new.settings || old?.showLesion != new.showLesion {
            SurfaceGeometry.update(cortexMaterial, settings: new.settings, hasOverlay: new.overlay != nil,
                                   showLesion: new.showLesion)
        }
        if changedStudy || old?.hemispheres != new.hemispheres || old?.surface != new.surface || old?.tmsMode != new.tmsMode {
            for (side, surface) in corticalSurfaces { surface.node.isHidden = !new.hemispheres.shows(side) }
            cortexRootNode.isHidden = new.surface == .skin
            markers.targetRoot.isHidden = !new.tmsMode
            skinNode.isHidden = !new.tmsMode || new.surface == .cortex
            markers.landmarkRoot.isHidden = skinNode.isHidden
            // Semi-transparent scalp draws after the cortex without writing depth so cortex shows through.
            let both = new.surface == .both
            skinMaterial.transparency = both ? 0.35 : 1
            skinMaterial.transparencyMode = both ? .dualLayer : .aOne
            skinMaterial.writesToDepthBuffer = !both
            skinNode.childNodes.first?.renderingOrder = both ? 10 : 0
        }
        if changedStudy || old?.selection != new.selection { markers.updateSelection(new.selection) }
        if changedStudy || old?.surface != new.surface || old?.preview != new.preview {
            markers.updatePreview(new.preview, surface: new.surface, meshes: new.meshes)
        }
        if changedStudy || old?.surface != new.surface || old?.targets != new.targets || old?.selectedTarget != new.selectedTarget {
            markers.updateTargets(new.targets, selected: new.selectedTarget, surface: new.surface, meshes: new.meshes)
        }
        if changedStudy || old?.landmarks != new.landmarks || old?.placingLandmark != new.placingLandmark {
            markers.updateLandmarks(new.landmarks, selected: new.placingLandmark)
        }
        SCNTransaction.commit()
        if changedStudy || new.camera != old?.camera {
            positionCamera(new.camera, meshes: new.meshes)
        } else if let old, (old.surface == .cortex) != (new.surface == .cortex), new.meshes.skin != nil {
            // Rescale camera distance smoothly when switching between cortex and full head.
            let ratio = headRadius / radius
            orbitDistance *= new.surface == .cortex ? 1 / ratio : ratio
            applyCamera()
        } else if old?.endpoints != new.endpoints {
            updateRuler()
        }
        if old?.measuring != new.measuring || old?.placingLandmark != new.placingLandmark {
            window?.invalidateCursorRects(for: self)
        }
        needsDisplay = true
    }

    // Replace cortex and scalp meshes and recompute bounding radii for camera framing.
    private func install(_ meshes: MeshBundle) {
        cortexRootNode.childNodes.forEach { $0.removeFromParentNode() }
        skinNode.childNodes.forEach { $0.removeFromParentNode() }
        corticalSurfaces.removeAll()
        if let box = meshes.cortexBounds {
            radius = max(1, simd_length(SIMD3<Double>(box.high - box.low)) * 0.5)
        } else {
            radius = max(1, Double(meshes.skin?.radius ?? 85))
        }
        for (side, mesh) in meshes.cortex {
            let surface = SurfaceGeometry(mesh, material: cortexMaterial, name: "cortex_\(side)", category: 2)
            corticalSurfaces[side] = surface
            cortexRootNode.addChildNode(surface.node)
        }
        headRadius = radius
        if let skin = meshes.skin {
            let bounds = skin.bvh.bounds
            headRadius = max(radius, simd_length(SIMD3<Double>(bounds.high - bounds.low)) * 0.5)
            let surface = SurfaceGeometry(skin, material: skinMaterial, name: "scalp", category: 4)
            skinNode.addChildNode(surface.node)
        }
    }

    // Reset orbit camera to a preset angle (overview, ears, or face) or focus point.
    private func positionCamera(_ command: CameraCommand?, meshes: MeshBundle) {
        let center = meshes.cortexBounds.map { SIMD3<Double>($0.low + $0.high) / 2 } ?? meshes.center.vector
        orbitTarget = command?.focus?.vector ?? center
        let extent = snapshot?.surface == .cortex ? radius : headRadius
        orbitDistance = command?.focus == nil ? extent / SurfaceProjection.halfTangent * 0.8 : 116
        orbitPitch = 0
        switch command?.preset ?? .overview {
        case .leftEar: orbitYaw = .pi
        case .rightEar, .overview: orbitYaw = 0
        case .face: orbitYaw = .pi / 2
        }
        applyCamera()
    }

    // There is deliberately no implicit camera animation or presentation-tree
    // lookup. The rendered pose and the analytical pose advance together.
    private func applyCamera() {
        SCNTransaction.begin()
        SCNTransaction.disableActions = true
        cameraNode.simdTransform = projection.transform
        SCNTransaction.commit()
        updateRuler()
        needsDisplay = true
    }

    private func updateRuler() {
        guard let snapshot, !snapshot.endpoints.isEmpty || !ruler.layer.isHidden else { return }
        ruler.update(snapshot.endpoints, projection: projection, scale: window?.backingScaleFactor ?? 1)
    }

    override func layout() {
        super.layout()
        updateRuler()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        updateRuler()
    }

    override func resetCursorRects() {
        addCursorRect(bounds, cursor: snapshot?.measuring == true || snapshot?.placingLandmark != nil ? .crosshair : .openHand)
    }

    // Translate the orbit target in the camera plane, scaled to match screen pixels.
    private func pan(dx: Double, dy: Double) {
        let camera = projection
        orbitTarget -= (camera.right * dx + camera.up * dy) * (orbitDistance / camera.focalLength)
        applyCamera()
    }

    // Clamp zoom between close-up inspection and a distant overview.
    func zoom(_ factor: Double) {
        let minDistance = snapshot?.camera?.focus == nil ? max(20, radius * 0.25) : 15
        orbitDistance = min(max(orbitDistance * factor, minDistance), 1600)
        applyCamera()
    }

    override func mouseDown(with event: NSEvent) {
        let pt = convert(event.locationInWindow, from: nil)
        let mods = event.modifierFlags.intersection([.control, .option, .command, .shift])
        downPoint = mods.isEmpty ? pt : nil
        lastDragPoint = pt
        isPanning = mods.contains(.shift) || mods.contains(.option)
        hasDragged = false
    }

    override func mouseDragged(with event: NSEvent) {
        let pt = convert(event.locationInWindow, from: nil)
        if !isPanning, let down = downPoint, !hasDragged {
            guard hypot(pt.x - down.x, pt.y - down.y) > 4 else { return }
            hasDragged = true
        }
        guard let last = lastDragPoint else { return }
        let dx = pt.x - last.x, dy = pt.y - last.y
        lastDragPoint = pt
        if isPanning {
            pan(dx: dx, dy: dy)
        } else {
            orbitYaw -= dx * 0.007
            // Clamp pitch just shy of +-90 deg to prevent gimbal flip.
            orbitPitch = min(max(orbitPitch - dy * 0.007, -1.569), 1.569)
            applyCamera()
        }
    }

    override func mouseUp(with event: NSEvent) {
        let pt = convert(event.locationInWindow, from: nil)
        let shouldPick = !hasDragged && !isPanning && downPoint.map { hypot(pt.x - $0.x, pt.y - $0.y) <= 4 } == true
        downPoint = nil
        lastDragPoint = nil
        isPanning = false
        hasDragged = false
        if shouldPick { pick(at: pt) }
    }

    override func rightMouseDown(with event: NSEvent) {
        lastDragPoint = convert(event.locationInWindow, from: nil)
        isPanning = true
    }

    override func rightMouseDragged(with event: NSEvent) { mouseDragged(with: event) }

    override func rightMouseUp(with event: NSEvent) {
        lastDragPoint = nil
        isPanning = false
    }

    override func scrollWheel(with event: NSEvent) {
        let step = event.hasPreciseScrollingDeltas ? 0.004 : 0.04
        zoom(exp(-event.scrollingDeltaY * step))
    }

    override func magnify(with event: NSEvent) { zoom(1 / max(0.25, 1 + event.magnification)) }

    // Screen-space hit test for TMS target pins, skipping pins occluded by the mesh.
    private func targetPin(at point: CGPoint, in snapshot: SceneSnapshot) -> TargetPlan? {
        guard snapshot.tmsMode, !markers.targetRoot.isHidden else { return nil }
        let skinOnly = snapshot.surface == .skin
        guard !skinOnly || !skinNode.isHidden else { return nil }
        let camera = projection
        var best: (target: TargetPlan, distance: CGFloat, depth: Double)?
        for target in snapshot.targets {
            let anchor: SIMD3<Double>
            if skinOnly {
                guard target.pick.isOriented, target.pick.validDepthMM != nil,
                      let scalp = target.pick.scalpRAS, scalp.isPoint else { continue }
                anchor = scalp.vector
            } else {
                anchor = target.markerRAS.vector
            }
            guard let p = camera.project(anchor), bounds.contains(p) else { continue }
            let distance = hypot(p.x - point.x, p.y - point.y)
            let active = target.id == snapshot.selectedTarget
            guard distance <= (active ? 13 : 11) else { continue }
            let depth = simd_distance(camera.origin, anchor)
            if let obstruction = snapshot.meshes.intersect(camera.ray(at: p), hemispheres: snapshot.hemispheres,
                                                         skinOnly: skinOnly), obstruction.hit.t + (active ? 1.35 : 1.1) < depth {
                continue
            }
            if let best, distance > best.distance || (distance == best.distance && depth >= best.depth) { continue }
            best = (target, distance, depth)
        }
        return best?.target
    }

    // Ray-cast clicks against target pins, scalp (when placing landmarks), or cortex.
    func pick(at point: CGPoint) {
        guard bounds.contains(point), let snapshot, let state, state.study != nil, !state.isBusy,
              state.meshes?.id == snapshot.meshes.id, state.tmsMode == snapshot.tmsMode,
              state.measuring == snapshot.measuring, state.placingLandmark == snapshot.placingLandmark else { return }
        let placing = snapshot.placingLandmark != nil
        if !placing, !snapshot.measuring, let target = targetPin(at: point, in: snapshot) {
            state.selectTarget(target.id, focusSurface: snapshot.surface != .skin)
            return
        }
        guard placing ? !skinNode.isHidden : !cortexRootNode.isHidden else { return }
        guard let result = snapshot.meshes.intersect(projection.ray(at: point), hemispheres: snapshot.hemispheres,
                                                     skinOnly: placing) else { return }
        let hit = result.hit
        if placing { state.placeLandmark(at: hit.point.array); return }
        guard let side = result.hemisphere else { return }
        if snapshot.measuring { state.measure(hit, side: side); return }
        state.inspect(side: side, vertex: hit.vertex, point: hit.point)
        guard snapshot.tmsMode else { return }
        if state.planningKey == nil {
            if let blocker = state.planningBlocker { state.report(blocker, in: .preview) }
            return
        }
        guard state.overlay?.id == snapshot.overlay?.id else { return }
        if state.loaded?.meshes[side]?.native == false {
            state.report("Approximate cortex · T1 slices only", in: .preview)
            return
        }
        let value = snapshot.overlay?.value(hemisphere: side, vertex: hit.vertex)
        state.pickCortex(SurfaceHit(ras: hit.point.array, hemisphere: side, vertex: hit.vertex, value: value))
    }
}
