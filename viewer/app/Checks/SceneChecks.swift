import AppKit
import SceneKit
import SwiftUI
import simd

@MainActor
func checkTrajectoryScene(_ target: TargetPlan, legacy: PickResponse) throws {
    let markers = SceneMarkers()
    markers.updateTargets([target], selected: target.id, surface: .cortex)
    guard let group = markers.targetRoot.childNode(withName: "target_\(target.id)", recursively: false),
          let pose = group.childNode(withName: "trajectory", recursively: false),
          let stem = pose.childNode(withName: "stem", recursively: false),
          let cap = pose.childNode(withName: "scalpContact", recursively: false),
          let handle = pose.childNode(withName: "handle", recursively: false),
          let tip = pose.childNode(withName: "fieldTip", recursively: false) else {
        throw PlanningError("Missing trajectory primitives")
    }
    func visible(_ name: String) -> [SCNNode] { group.childNodes.filter { !$0.isHidden && $0.name == name } }
    let edges = visible("gridEdge"), ticks = visible("gridNormal")
    try expect(edges.count == 40 && ticks.count == 24 && visible("gridDot").count == 24 &&
               visible("center").first?.simdWorldPosition == target.markerRAS.vectorF, "Curved 5×5 mesh counts and pin")
    try expect((edges + ticks + [stem, cap, handle, tip]).allSatisfy {
        $0.geometry?.firstMaterial?.readsFromDepthBuffer == true && $0.geometry?.firstMaterial?.writesToDepthBuffer == true
    }, "TMS primitives must obey normal depth testing")
    try expect(cap.isHidden && !pose.isHidden && abs(stem.simdScale.x - 0.28) < 1e-5 &&
               simd_distance(stem.simdConvertPosition([0, -0.5, 0], to: group), .zero) < 1e-4 &&
               simd_distance(stem.simdConvertPosition([0, 0.5, 0], to: group), [0, 0, 14]) < 1e-4,
               "Cortex stem starts at the pial anchor and follows +Z")
    let samples = target.points
    let positions = Dictionary(uniqueKeysWithValues: samples.map {
        (SIMD2($0.i, $0.j), $0.ras.vectorF - target.pick.ras.vectorF + 0.35 * $0.axes![2].vectorF)
    })
    var connections = Set<[SIMD2<Int>]>()
    for edge in edges {
        let a = edge.simdConvertPosition([0,-0.5,0], to: group)
        let b = edge.simdConvertPosition([0,0.5,0], to: group)
        guard let from = positions.first(where: { simd_distance($0.value, a) < 1e-4 })?.key,
              let to = positions.first(where: { simd_distance($0.value, b) < 1e-4 })?.key else {
            throw PlanningError("Grid edge missed a lifted cortical sample")
        }
        try expect(abs(edge.simdScale.x - 0.14) < 1e-5 && abs(from.x - to.x) + abs(from.y - to.y) == 1 &&
                   connections.insert([from, to]).inserted, "Long or duplicate grid edge")
    }
    for (tick, point) in zip(ticks, samples.filter({ $0.i != 0 || $0.j != 0 })) {
        let base = positions[SIMD2(point.i, point.j)]!
        try expect(abs(tick.simdScale.x - 0.15) < 1e-5 &&
                   simd_distance(tick.simdConvertPosition([0,-0.5,0], to: group), base) < 1e-4 &&
                   simd_distance(tick.simdConvertPosition([0,0.5,0], to: group), base + 4.5 * point.axes![2].vectorF) < 1e-4,
                   "Each normal tick follows its own node frame")
    }
    let primitives = group.childNodes
    let geometry = primitives.map(\.geometry)
    var renamed = target
    renamed.name = "Renamed"
    markers.updateTargets([renamed], selected: target.id, surface: .cortex)
    try expect(group.childNodes.elementsEqual(primitives, by: { $0 === $1 }) &&
               zip(primitives, geometry).allSatisfy { $0.geometry === $1 }, "Renaming rebuilt TMS geometry")
    for surface in [SurfaceMode.both, .skin] {
        markers.updateTargets([target], selected: target.id, surface: surface)
        try expect(!cap.isHidden && !pose.isHidden &&
                   simd_distance(cap.simdWorldPosition, target.pick.scalpRAS!.vectorF) < 1e-4 &&
                   visible("gridEdge").count == (surface == .skin ? 0 : 40), "Measured scalp contact and skin visibility")
    }
    markers.updateTargets([target], selected: nil, surface: .cortex)
    try expect(visible("gridNormal").isEmpty && visible("gridEdge").count == 40, "Only selected curved grids fan out")
    var point = target
    point.pick = legacy
    point.grid = GridSettings(size: 1)
    point.validatedGrid = point.grid
    point.grid.angle = 90
    markers.updateTargets([point], selected: point.id, surface: .both)
    try expect(visible("gridDot").isEmpty && visible("gridEdge").isEmpty && !pose.isHidden && cap.isHidden &&
               simd_distance(handle.simdConvertPosition(.zero, to: group), [4.5, 0, 14]) < 1e-4 &&
               simd_distance(tip.simdConvertPosition(.zero, to: group), [-5.9, 0, 14]) < 1e-4 &&
               !point.payload.curved && point.payload.trajectory, "Oriented point and legacy center-axis fallback")
    markers.updateTargets([point], selected: point.id, surface: .skin)
    try expect(pose.isHidden, "Missing scalp coordinates must not produce a skin contact")
    try checkSkinPinAndZoom()
    print("Curved grid adjacency, per-node normals, point rotation, contact, depth testing, skin pin picking, close zoom and geometry reuse passed")
}

// Verifies target pin selection on the scalp in Skin-only mode and relaxed close-up cortex zoom.
@MainActor
private func checkSkinPinAndZoom() throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("skin-pin-check-\(UUID())", isDirectory: true)
    try AppState.makePrivateDirectory(dir)
    defer { try? FileManager.default.removeItem(at: dir) }

    func writeMesh(name: String, verts: [Float], normals: [Float], skin: Bool) throws -> BinaryMesh {
        let path = dir.appendingPathComponent(name)
        var raw = bytes([UInt32(3), 1]) + bytes(verts) + bytes(normals) + bytes([Int32(0), 1, 2])
        if !skin { raw += bytes([Float(0.5), 0.5, 0.5]) + bytes([Int32(1), 1, 1]) }
        try raw.write(to: path)
        return try BinaryMesh.load(MeshDescriptor(path: path.path, nVerts: 3, nFaces: 1), center: .zero, skin: skin)
    }

    // Overview camera looks from +X toward the origin. Place a large cortex triangle at x = 0 (radius >= 80)
    // and a front-facing skin triangle at x = 20.
    let cortex = try writeMesh(name: "cortex.bin",
                               verts: [0, -80, -80, 0, 80, -80, 0, 0, 80],
                               normals: [1, 0, 0, 1, 0, 0, 1, 0, 0], skin: false)
    let skin = try writeMesh(name: "skin.bin",
                             verts: [20, -40, -40, 20, 40, -40, 20, 0, 40],
                             normals: [1, 0, 0, 1, 0, 0, 1, 0, 0], skin: true)
    let meshes = MeshBundle(cortex: ["L": cortex], skin: skin, center: [0, 0, 0], skinError: nil)

    let state = AppState()
    state.study = StudyContext(root: dir, id: StudyID(subject: "SKIN", session: nil), cache: dir)
    state.loaded = try JSONDecoder().decode(LoadResponse.self, from: Data("""
    {"subject":"SKIN","t1_sha256":"hash","t1_shape":[192,244,232],
     "affine":[[1,0,0,-96],[0,1,0,-114],[0,0,1,-112],[0,0,0,1]],"center_ras":[0,0,0],"meshes":{},
     "tasks":[],"has_v20_template":false}
    """.utf8))
    state.meshes = meshes
    state.setTMSMode(true)

    func makePick(ras: [Double], scalp: [Double]?, depth: Double?) throws -> PickResponse {
        var obj: [String: Any] = [
            "ras": ras, "ijk": [96, 114, 112], "region": "L-IFG", "z": 4.5, "in_roi": true,
            "hemisphere": "L", "axes": [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
            "axes_method": "scalp_normal", "curved": false, "trajectory": true,
            "grid_points": [["i": 0, "j": 0, "ras": ras, "in_roi": true]],
        ]
        if let scalp { obj["scalp_ras"] = scalp }
        if let depth { obj["depth_mm"] = depth }
        return try JSONDecoder().decode(PickResponse.self, from: JSONSerialization.data(withJSONObject: obj))
    }

    let front = TargetPlan(name: "Front", key: "production/test", threshold: 3.1,
                           pick: try makePick(ras: [0, 5, 0], scalp: [20, 5, 0], depth: 20),
                           allowBelowThreshold: false, grid: GridSettings(), validatedGrid: GridSettings())
    let back = TargetPlan(name: "Back", key: "production/test", threshold: 3.1,
                          pick: try makePick(ras: [-20, -5, 0], scalp: [-20, -5, 0], depth: 20),
                          allowBelowThreshold: false, grid: GridSettings(), validatedGrid: GridSettings())
    let noScalp = TargetPlan(name: "NoScalp", key: "production/test", threshold: 3.1,
                             pick: try makePick(ras: [0, 18, 0], scalp: nil, depth: nil),
                             allowBelowThreshold: false, grid: GridSettings(), validatedGrid: GridSettings())
    state.targets = [front, back, noScalp]
    state.selectedTargetID = nil
    state.setSurface(.skin)

    let view = CorticalSCNView(frame: NSRect(x: 0, y: 0, width: 400, height: 400), options: nil)
    view.configure()
    view.state = state
    let window = NSWindow(contentRect: NSRect(x: -30000, y: -30000, width: 400, height: 400), styleMask: .borderless,
                          backing: .buffered, defer: false)
    window.isReleasedWhenClosed = false
    window.ignoresMouseEvents = true
    window.alphaValue = 0
    window.contentView = view
    window.orderBack(nil)
    defer { window.orderOut(nil); window.close() }

    view.sync(SceneSnapshot(state, meshes: meshes))
    guard let frontPt = view.projection.project(front.pick.scalpRAS!.vector),
          let backPt = view.projection.project(back.pick.scalpRAS!.vector),
          let noScalpPt = view.projection.project(noScalp.markerRAS.vector) else {
        throw PlanningError("Failed to project synthetic skin pins")
    }
    view.pick(at: backPt)
    try expect(state.selectedTargetID == nil, "Occluded scalp pin behind skin must not be picked")
    view.pick(at: noScalpPt)
    try expect(state.selectedTargetID == nil, "Target without scalpRAS must not be picked in Skin-only mode")
    view.pick(at: frontPt)
    try expect(state.selectedTargetID == front.id && state.surface == .skin,
               "Clicking a visible scalp pin in Skin-only mode must select the target and keep Skin surface")

    // Relaxed cortex zoom allows zooming down to max(20, radius * 0.25) instead of radius * 0.95.
    state.setSurface(.cortex)
    state.triggerCamera(.overview)
    view.sync(SceneSnapshot(state, meshes: meshes))
    let box = meshes.cortexBounds!
    let center = SIMD3<Double>(box.low + box.high) / 2
    let radius = max(1, simd_length(SIMD3<Double>(box.high - box.low)) * 0.5)
    let expectedMin = max(20, radius * 0.25)
    view.zoom(0.01)
    let zoomedDistance = simd_distance(view.projection.origin, center)
    try expect(abs(zoomedDistance - expectedMin) < 1e-6 && zoomedDistance < radius * 0.95,
               "Relaxed cortex minDistance expected \(expectedMin), got \(zoomedDistance) (radius \(radius))")
}

@MainActor
private func findScene(_ parent: NSView) -> CorticalSCNView? {
    if let view = parent as? CorticalSCNView { return view }
    for child in parent.subviews {
        if let scene = findScene(child) { return scene }
    }
    return nil
}

@MainActor
private func popupControls(_ parent: NSView) -> [NSPopUpButton] {
    if let popup = parent as? NSPopUpButton { return [popup] }
    return parent.subviews.flatMap { popupControls($0) }
}

@MainActor
private func editorSliders(_ parent: NSView) -> [NSSlider] {
    if let slider = parent as? NSSlider, slider.numberOfTickMarks > 0 { return [slider] }
    return parent.subviews.flatMap { editorSliders($0) }
}

@MainActor
private func captureEditor(_ host: NSView, slider: NSSlider, name: String) async throws {
    guard ProcessInfo.processInfo.environment["CHECK_RENDER_DIR"] != nil else { return }
    slider.scrollToVisible(slider.bounds.insetBy(dx: 0, dy: -60))
    try await Task.sleep(for: .milliseconds(100))
    try capture(host, name)
}

@MainActor
private func save(_ image: NSImage, name: String) throws {
    guard let path = ProcessInfo.processInfo.environment["CHECK_RENDER_DIR"],
          let data = image.tiffRepresentation, let rep = NSBitmapImageRep(data: data),
          let png = rep.representation(using: .png, properties: [:]) else { return }
    try png.write(to: URL(fileURLWithPath: path).appendingPathComponent("\(name).png"))
}

@MainActor
private func capture(_ host: NSView, _ name: String) throws {
    guard ProcessInfo.processInfo.environment["CHECK_RENDER_DIR"] != nil,
          let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { return }
    // AppKit's cacheDisplay omits the Metal drawable. Supply the actual
    // SceneKit frame beneath the SwiftUI controls for the offscreen capture.
    let drawable = NSImageView()
    if let view = findScene(host) {
        drawable.frame = view.bounds
        drawable.image = view.snapshot()
        drawable.imageScaling = .scaleAxesIndependently
        view.addSubview(drawable, positioned: .below, relativeTo: nil)
    }
    defer { drawable.removeFromSuperview() }
    host.cacheDisplay(in: host.bounds, to: bitmap)
    let image = NSImage(size: host.bounds.size)
    image.addRepresentation(bitmap)
    try save(image, name: name)
}

@MainActor
func checkOverlayMenus(_ state: AppState) async throws {
    let host = NSHostingView(rootView: ContentView().environment(state))
    let window = NSWindow(contentRect: NSRect(x: -30000, y: -30000, width: 960, height: 620), styleMask: .borderless,
                          backing: .buffered, defer: false)
    window.isReleasedWhenClosed = false
    window.ignoresMouseEvents = true
    window.alphaValue = 0
    window.contentView = host
    window.orderBack(nil)
    defer { window.orderOut(nil); window.close() }

    for (mode, fields) in [(OverlayMode.task, ["Subject", "Task", "Condition 1", "Condition 2", "Model"]),
                           (.rest, ["Subject", "Task", "Seed"]), (.myelin, ["Subject", "Task"])] {
        try await Task.sleep(for: .milliseconds(100))
        host.layoutSubtreeIfNeeded()
        let controls = popupControls(host)
        try expect(state.mode == mode && Set(controls.compactMap { $0.accessibilityLabel() }) == Set(fields),
                   "Unexpected controls for \(mode)")
        if mode == .task {
            let model = controls.first { $0.accessibilityLabel() == "Model" }
            try expect(model?.itemTitles == ModelName.order.map(ModelName.label), "Model menu omitted fitted versions")
        }
        try capture(host, "controls-\(mode)")
        if mode == .myelin { break }
        guard let task = controls.first(where: { $0.accessibilityLabel() == "Task" }) else {
            throw PlanningError("Missing task picker")
        }
        task.selectItem(withTitle: mode == .task ? "Resting-state FC" : "Myelin (T1w/T2w)")
        try expect(task.sendAction(task.action, to: task.target), "Native task choice")
        try await settle(state, "native task menu")
    }
    print("Hosted task, seed and myelin controls passed at minimum window size")
}

@MainActor
func checkScene(_ state: AppState) async throws {
    let host = NSHostingView(rootView: ContentView().environment(state))
    let window = NSWindow(contentRect: NSRect(x: -30000, y: -30000, width: 1280, height: 800), styleMask: [.titled, .resizable],
                          backing: .buffered, defer: false)
    window.isReleasedWhenClosed = false
    window.ignoresMouseEvents = true
    window.alphaValue = 0
    window.contentView = host
    window.orderBack(nil)
    defer { window.orderOut(nil); window.close() }
    host.layoutSubtreeIfNeeded()
    try await Task.sleep(for: .milliseconds(250))
    guard let view = findScene(host), let scene = view.scene, let camera = view.pointOfView,
          let meshes = state.meshes,
          let cortex = scene.rootNode.childNode(withName: "cortex_L", recursively: true),
          let other = scene.rootNode.childNode(withName: "cortex_R", recursively: true),
          let marker = scene.rootNode.childNode(withName: "selection", recursively: true),
          let targets = scene.rootNode.childNode(withName: "targets", recursively: true),
          let previewNode = scene.rootNode.childNode(withName: "preview", recursively: true),
          let scalp = scene.rootNode.childNode(withName: "scalp", recursively: true),
          let pins = scene.rootNode.childNode(withName: "landmarks", recursively: true) else {
        throw PlanningError("Hosted 3D scene is incomplete.")
    }
    try save(view.snapshot(), name: "cortex")
    try capture(host, "window")
    func sync() { view.sync(SceneSnapshot(state, meshes: meshes)) }
    let geometry = cortex.geometry
    let otherGeometry = other.geometry
    let initialTransform = camera.simdTransform
    let center = CGPoint(x: view.bounds.midX, y: view.bounds.midY)
    let p = CGPoint(x: center.x + 8.25, y: center.y + 62.75)
    try expect(!state.tmsMode && pins.isHidden && targets.isHidden && marker.isHidden && state.placedCount == 0,
               "TMS controls or markers leaked into viewer")
    try expect(view.bounds.width == host.bounds.width - 287, "286 pt fixed sidebar and divider")
    try expect(camera.camera?.fieldOfView == 30 && camera.camera?.projectionDirection == .vertical, "Vertical FOV")
    let lights = scene.rootNode.childNodes.compactMap(\.light)
    let keyLightNode = camera.childNodes.first { $0.light != nil }
    try expect(lights.count == 1 && lights[0].type == .ambient && lights[0].intensity == 320 &&
               camera.childNodes.compactMap(\.light).count == 1 && keyLightNode?.light?.intensity == 780 &&
               keyLightNode.map { simd_dot($0.simdWorldFront, camera.simdWorldFront) > 0.9999 } == true,
               "Web lighting rig")
    state.setSurface(.skin)
    state.setViewMode(.split)
    state.armLandmark(state.landmarks[0].name)
    try expect(state.surface == .cortex && state.viewMode == .surface3D && state.placingLandmark == nil, "Viewer gating")
    view.pick(at: p)
    sync()
    guard let selection = state.selection, selection.hemisphere == "R" else { throw PlanningError("No viewer selection") }
    try expect(marker.simdPosition == SIMD3<Float>(selection.point) && !marker.isHidden &&
               marker.geometry?.firstMaterial?.readsFromDepthBuffer == true && (marker.geometry as? SCNSphere)?.radius == 1.2 &&
               state.preview == nil, "Immediate pial marker")
    try await settle(state, "inspect")
    if state.loaded?.viewer != nil {
        try expect(state.inspection?.vertex == selection.vertex && state.inspection?.hemisphere == "R" &&
                   state.inspection?.values.isEmpty == false, "No inspected task values")
    }
    try capture(host, "viewer-pick")
    let menus = popupControls(host)
    try expect(menus.count >= 4 && menus.allSatisfy { $0.bounds.width > 240 && $0.bounds.width < 260 },
               "Sidebar picker widths \(menus.map { $0.bounds.width })")
    guard let first = menus.first(where: { $0.accessibilityLabel() == "Condition 1" }) else {
        throw PlanningError("Condition menu is unavailable")
    }
    let originalIndex = first.indexOfSelectedItem
    first.selectItem(at: 1 - originalIndex)
    try expect(first.sendAction(first.action, to: first.target) && state.sign == -1, "Native condition picker action")
    try await Task.sleep(for: .milliseconds(80))
    try expect(first.indexOfSelectedItem == 1 - originalIndex, "Condition menu did not reflect the reversed direction")
    first.selectItem(at: originalIndex)
    try expect(first.sendAction(first.action, to: first.target) && state.sign == 1, "Return to stored direction")
    try await Task.sleep(for: .milliseconds(80))
    try expect(first.indexOfSelectedItem == originalIndex, "Condition menu did not follow the active map")
    let beforeValue = state.readout?.values.first?.value
    let overlayID = state.overlay?.id
    state.swapConditions()
    sync()
    try expect(state.sign == -1 && state.overlay?.id == overlayID && state.running.isEmpty &&
               state.readout?.values.first?.value == beforeValue.map { -$0 }, "Swap reloaded map or stale sign")
    state.swapConditions()
    sync()
    let clock = ContinuousClock()
    let before = clock.now
    for n in 0..<128 {
        state.setThreshold(Double(n % 81) / 10)
        state.setVmax(4 + Double(n % 33) * 0.5)
        state.showHatch.toggle()
        state.swapConditions()
        sync()
        try expect(cortex.geometry === geometry && other.geometry === otherGeometry && state.overlay?.id == overlayID,
                   "Uniform update rebuilt cortex geometry")
    }
    print(String(format: "128 threshold/scale/sign/hatch changes %.2f ms · 0 geometry rebuilds",
                 elapsedMS(before.duration(to: clock.now))))
    state.setThreshold(3.1)
    state.setVmax(10)
    state.setMeasuring(true)
    sync()
    try expect(marker.isHidden, "Marker visible while measuring")
    let q = CGPoint(x: center.x - 80.5, y: center.y - 48.125)
    for point in [p, q] {
        view.pick(at: point)
        sync()
        guard let endpoint = state.endpoints.last, let screen = view.projection.project(endpoint.point) else {
            throw PlanningError("Missing ruler endpoint")
        }
        try expect(hypot(screen.x - point.x, screen.y - point.y) < 1e-8, "Ruler snapped to a vertex")
    }
    guard let ruler = view.layer?.sublayers?.first(where: { $0.name == "RulerOverlay" }),
          let pill = ruler.sublayers?.last,
          let label = pill.sublayers?.first as? CATextLayer else { throw PlanningError("Missing ruler layer") }
    try expect(!ruler.isHidden && state.endpoints.count == 2, "Ruler failed to draw")
    let mm = simd_distance(state.endpoints[0].point, state.endpoints[1].point)
    try expect(label.string as? String == RulerOverlay.text(mm) && RulerOverlay.text(50) == "5.00 cm" &&
               RulerOverlay.text(49) == "49.0 mm", "Ruler units")
    if ProcessInfo.processInfo.environment["CHECK_RENDER_DIR"] != nil {
        let image = NSImage(size: view.bounds.size)
        image.lockFocus()
        view.snapshot().draw(in: view.bounds)
        if let context = NSGraphicsContext.current?.cgContext { ruler.render(in: context) }
        image.unlockFocus()
        try save(image, name: "ruler")
    }
    let labelPosition = pill.position
    let endpoints = state.endpoints
    let down = view.convert(p, to: nil)
    let drag = CGPoint(x: down.x + 27, y: down.y - 20)
    func event(_ type: NSEvent.EventType, _ location: CGPoint) -> NSEvent {
        NSEvent.mouseEvent(with: type, location: location, modifierFlags: [], timestamp: 1, windowNumber: window.windowNumber,
                          context: nil, eventNumber: 1, clickCount: 1, pressure: 1)!
    }
    view.mouseDown(with: event(.leftMouseDown, down))
    view.mouseDragged(with: event(.leftMouseDragged, drag))
    view.mouseUp(with: event(.leftMouseUp, drag))
    try expect(pill.position != labelPosition && state.endpoints == endpoints, "Ruler did not follow orbit")
    view.rightMouseDown(with: event(.rightMouseDown, down))
    view.rightMouseDragged(with: event(.rightMouseDragged, drag))
    view.rightMouseUp(with: event(.rightMouseUp, drag))
    try expect(label.string as? String == RulerOverlay.text(mm), "Pan changed measured distance")
    state.triggerCamera(.overview)
    sync()
    state.hemisphere = .left
    sync()
    try expect(ruler.isHidden && other.isHidden && !cortex.isHidden, "Hidden hemisphere leaked ruler")
    state.hemisphere = []
    sync()
    view.pick(at: center)
    try expect(state.endpoints == endpoints, "Hidden mesh intercepted click")
    state.hemisphere = .both
    state.setMeasuring(false)
    sync()
    try expect(!ruler.isHidden, "Completed ruler should persist")
    state.endpoints.removeAll()
    state.setTMSMode(true)
    try await settle(state, "TMS activation")
    sync()
    try expect(ruler.isHidden && !targets.isHidden && marker.isHidden && state.placedCount == 4, "TMS activation")
    try expect(pins.childNodes.filter { $0.geometry is SCNSphere }.count == 4, "Four proposed pins")
    for mode in [ViewMode.slices, .split, .surface3D] {
        state.setViewMode(mode)
        try await settle(state, "change view")
        try await Task.sleep(for: .milliseconds(80))
        host.layoutSubtreeIfNeeded()
        try expect(findScene(host) === view && view.pointOfView === camera, "Recreated scene or camera")
        try expect(simd_equal(camera.simdTransform, initialTransform), "Mode switch changed camera")
        if mode == .split { try capture(host, "split") }
    }
    state.setSurface(.both)
    state.triggerCamera(.leftEar)
    try await Task.sleep(for: .milliseconds(330))
    try save(view.snapshot(), name: "both")
    try expect(scalp.geometry?.firstMaterial?.writesToDepthBuffer == false &&
               abs((scalp.geometry?.firstMaterial?.transparency ?? 0) - 0.35) < 1e-5, "Translucent skin")
    // The point checks below turn a manual 0° coil to 90°. Auto-align starts on and would start the coil at the
    // gyrus angle instead. The pick fixes the mode, so turn it off before the click.
    state.autoAlignToGyrus = false
    let cortexStart = clock.now
    view.pick(at: p)
    let cortexElapsed = elapsedMS(cortexStart.duration(to: clock.now))
    try expect(state.preview?.hit.hemisphere == "L" && state.preview?.hit.vertex != nil, "Hit cortex through skin")
    let firstHit = state.preview!.hit
    try await settle(state, "3D vertex pick")
    try expect(state.preview?.pick?.vertex == firstHit.vertex, "Pick lost the clicked vertex")
    sync()
    guard let validated = state.preview?.pick, let onScreen = view.projection.project(firstHit.ras.vector) else {
        throw PlanningError("Missing validated pick")
    }
    try expect(hypot(onScreen.x - p.x, onScreen.y - p.y) < 1e-8 && previewNode.simdPosition == firstHit.ras.vectorF &&
               state.crosshair == validated.ras && simd_distance(firstHit.ras.vector, validated.ras.vector) > 0.01,
               "Preview shifted to the validated voxel")
    try expect(validated.trajectory == true && previewNode.childNode(withName: "stem", recursively: true) != nil,
               "Point preview lacks automatic trajectory")
    try capture(host, "hud")
    state.addPreviewTarget(size: 1)
    if state.overrideSize == 1 { state.addPreviewTarget(size: 1, confirmedControl: true) }
    guard let point = state.selectedTarget else { throw PlanningError("Failed to add 3D point") }
    try expect(point.markerRAS == firstHit.ras && point.payload.ras == validated.ras, "Pin and export were conflated")
    try await Task.sleep(for: .milliseconds(100))
    host.layoutSubtreeIfNeeded()
    sync()
    let pointSliders = editorSliders(host)
    guard pointSliders.count == 1, let angle = pointSliders.first, angle.numberOfTickMarks == 73 else {
        throw PlanningError("The point editor must expose only the 0–360° coil slider in 5° steps.")
    }
    try await captureEditor(host, slider: angle, name: "point-controls")
    guard let pointGroup = targets.childNode(withName: "target_\(point.id)", recursively: false),
          let pose = pointGroup.childNode(withName: "trajectory", recursively: false),
          let handle = pose.childNode(withName: "handle", recursively: false),
          let contact = pose.childNode(withName: "scalpContact", recursively: false),
          let scalpRAS = point.pick.scalpRAS else { throw PlanningError("Missing point trajectory or contact") }
    let tail = simd_normalize(handle.simdWorldPosition - pose.simdWorldPosition)
    state.setGridEditing(true, id: point.id)
    state.editGrid(point.id, angle: 45)
    sync()
    try expect(state.running.isEmpty && state.selectedTarget?.isEditing == true, "Point drag queued a request")
    // A native action may also deliver the editing-ended callback.
    angle.doubleValue = angle.minValue + (angle.maxValue - angle.minValue) * 0.25
    try expect(angle.sendAction(angle.action, to: angle.target) && state.selectedTarget?.grid.angle == 90,
               "Native point angle slider action")
    sync()
    let rotatedTail = simd_normalize(handle.simdWorldPosition - pose.simdWorldPosition)
    try expect(abs(simd_dot(tail, rotatedTail)) < 1e-4 &&
               simd_distance(rotatedTail, -state.selectedTarget!.axes[1].vectorF) < 1e-4, "Point handle did not follow -Y")
    try expect(simd_distance(contact.simdWorldPosition, scalpRAS.vectorF) < 1e-4, "Point rotation moved the measured contact")
    state.setGridEditing(false, id: point.id)
    try await settle(state, "point handle")
    state.setSurface(.skin)
    sync()
    try expect(!targets.isHidden && !pose.isHidden && !contact.isHidden &&
               simd_distance(contact.simdWorldPosition, scalpRAS.vectorF) < 1e-4, "Skin-only scalp contact")
    try save(view.snapshot(), name: "point-skin")
    if let scalpPt = view.projection.project(scalpRAS.vector) {
        state.selectTarget(nil)
        sync()
        view.pick(at: scalpPt)
        try expect(state.selectedTargetID == point.id && state.surface == .skin,
                   "Skin-only mode must allow selecting target pins at scalpRAS")
    }
    state.setSurface(.both)
    state.selectTarget(nil)
    sync()
    view.pick(at: CGPoint(x: p.x + 6, y: p.y))
    try expect(state.selectedTargetID == point.id && state.preview == nil, "Pin selection radius")
    state.deleteTarget(point.id)
    state.clearPreview()
    try await checkHostedGyrusGuide(state, hit: firstHit, previewNode: previewNode, sync: sync)
    state.setSurface(.skin)
    state.triggerCamera(.face)
    try await Task.sleep(for: .milliseconds(330))
    try save(view.snapshot(), name: "skin")
    try expect(scalp.geometry?.firstMaterial?.writesToDepthBuffer == true &&
               scalp.geometry?.firstMaterial?.transparency == 1, "Opaque skin")
    let original = state.landmarks
    let name = original[0].name
    state.armLandmark(name)
    try await Task.sleep(for: .milliseconds(330))
    _ = view.snapshot()
    let skinStart = clock.now
    view.pick(at: p)
    let skinElapsed = elapsedMS(skinStart.duration(to: clock.now))
    print(String(format: "First cortex hit %.2f ms; first skin hit %.2f ms", cortexElapsed, skinElapsed))
    try expect(state.landmarks[0].source == "manual" && !state.landmarks[0].verified && state.preview == nil,
               "Skin-only landmark hit")
    let anchor = state.landmarks[0].ras!.vector
    let projected = view.projection.project(anchor)!
    try expect(hypot(projected.x - p.x, projected.y - p.y) < 1e-8, "Landmark parallax")
    for i in original.indices.dropFirst() {
        state.armLandmark(original[i].name)
        sync()
        let cursor = CGPoint(x: center.x + 1.875 * Double(i), y: center.y - 2.25 * Double(i))
        view.pick(at: cursor)
        guard state.landmarks[i].source == "manual", !state.landmarks[i].verified,
              let placed = state.landmarks[i].ras, let screen = view.projection.project(placed.vector) else {
            throw PlanningError("Missing manual skin placement for \(original[i].name)")
        }
        try expect(hypot(screen.x - cursor.x, screen.y - cursor.y) < 1e-8, "Off-center skin landmark moved")
    }
    print("All four manually placed skin landmarks reprojected within 1e-8 pt")
    state.cancelLandmark()
    state.landmarks = original
    state.checkLandmarks()
    state.setSurface(.cortex)
    state.triggerCamera(.leftEar)
    try await settle(state, "scene reset")
    state.pickCortex(SurfaceHit(ras: [-48, -2, 26]))
    try await settle(state, "3D grid preview")
    state.addPreviewTarget(size: 5)
    try await settle(state, "3D grid add")
    try await Task.sleep(for: .milliseconds(280))
    let target = state.selectedTarget!
    guard let group = scene.rootNode.childNode(withName: "target_\(target.id)", recursively: true) else {
        throw PlanningError("No rendered grid")
    }
    let primitives = group.childNodes
    try expect(primitives.filter { !$0.isHidden && $0.geometry is SCNSphere }.count == 25, "Visible grid markers")
    let gridSliders = editorSliders(host)
    try expect(gridSliders.map(\.numberOfTickMarks).sorted() == [16, 73], "Spacing and coil angle sliders")
    try await captureEditor(host, slider: gridSliders.first { $0.numberOfTickMarks == 73 }!, name: "grid-controls")
    try expect(primitives.filter { !$0.isHidden && $0.name == "gridEdge" }.count == 40 &&
               primitives.filter { !$0.isHidden && $0.name == "gridNormal" }.count == 24, "Live curved grid topology")
    // On this lateral demo view, every edge should clear the visible pial
    // surface. Check inside each span as well as at the lifted endpoints.
    let eye = view.projection.origin
    for edge in primitives where edge.name == "gridEdge" {
        for sample in 0...8 {
            let local = SIMD3<Float>(0, Float(sample) / 8 - 0.5, 0)
            let sampleRAS = SIMD3<Double>(edge.simdConvertPosition(local, to: nil))
            let ray = SurfaceRay(origin: eye, direction: sampleRAS - eye, maximum: simd_distance(eye, sampleRAS))
            try expect(meshes.intersect(ray, hemispheres: state.hemisphere, skinOnly: false) == nil,
                       "Curved grid edge clipped by the demo cortex at \(sampleRAS)")
        }
    }
    let shapes = primitives.map(\.geometry)
    state.showHatch.toggle()
    sync()
    try expect(group.childNodes.elementsEqual(primitives, by: { $0 === $1 }) &&
               zip(primitives, shapes).allSatisfy { $0.geometry === $1 }, "Unrelated overlay update rebuilt TMS geometry")
    state.showHatch.toggle()
    sync()
    try save(view.snapshot(), name: "grid")
    state.setSurface(.both)
    sync()
    try save(view.snapshot(), name: "grid-both")
    state.setSurface(.cortex)
    sync()
    state.setGridEditing(true, id: target.id)
    let dragStart = clock.now
    for n in 0...72 {
        state.editGrid(target.id, spacing: 7, angle: Double(n * 5))
        sync()
    }
    print(String(format: "Curved 5×5 drag including SceneKit sync %.2f ms/update", elapsedMS(dragStart.duration(to: clock.now)) / 73))
    state.editGrid(target.id, angle: 45)
    try await Task.sleep(for: .milliseconds(60))
    try expect(group.childNodes.elementsEqual(primitives, by: { $0 === $1 }), "Grid drag replaced scene nodes")
    try expect(state.running.isEmpty, "Grid drag queued engine work")
    try save(view.snapshot(), name: "grid-drag")
    state.setGridEditing(false, id: target.id)
    try await settle(state, "rendered grid sync")
    state.deleteTarget(target.id)
    state.undoManager?.removeAllActions(withTarget: state)
    state.triggerCamera(.overview)
    print("Hosted viewer/TMS gating, ruler, camera persistence, cortex/skin, pin anchoring and validated voxel checks passed")
}

// The gyrus guide in the hosted 3D view. A manual 0° preview already shows the guide where the engine
// found a gyrus direction. Turning auto-align on picks the open preview again at the gyrus angle, so the
// handle lies on the long bar of the guide. The guide belongs to the cortex: it keeps its place in the
// scene while Flip 180° turns the handle the other way and Align to gyrus turns it back. Auto-align is
// off again at the end, so the checks after this one start from a manual 0° coil.
@MainActor
private func checkHostedGyrusGuide(_ state: AppState, hit: SurfaceHit, previewNode: SCNNode,
                                   sync: () -> Void) async throws {
    guard let pose = previewNode.childNode(withName: "trajectory", recursively: false),
          let guide = pose.childNode(withName: "gyrusGuide", recursively: false),
          let across = guide.childNode(withName: "gyrusPerpendicular", recursively: false),
          let handle = pose.childNode(withName: "handle", recursively: false) else {
        throw PlanningError("The preview trajectory lacks the gyrus guide or the coil handle")
    }
    try expect(state.supportsGyrusAlignment && !state.autoAlignToGyrus && state.preview == nil,
               "The hosted gyrus guide check needs a gyrus-capable engine, auto-align off and no open preview")
    // The world direction of the long bar of the guide, and the direction from the coil centre to the handle.
    func acrossLine() -> SIMD3<Float> { simd_normalize(across.simdConvertVector(SIMD3(0, 1, 0), to: nil)) }
    func handleLine() -> SIMD3<Float> { simd_normalize(handle.simdWorldPosition - pose.simdWorldPosition) }
    func near(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ tolerance: Float = 1e-4) -> Bool { simd_distance(a, b) < tolerance }

    state.pickCortex(hit)
    try await settle(state, "manual preview for the gyrus guide")
    sync()
    guard let manual = state.preview, let manualPick = manual.pick, let gyrus = manualPick.validGyrusAngle else {
        throw PlanningError("The hosted demo click has no gyrus angle · \(state.preview?.pick?.alignmentStatus ?? "no pick")")
    }
    try expect(manual.angleMode == .manual && manual.coilAngle == 0 && manualPick.angleMode == "manual" &&
               !previewNode.isHidden && !pose.isHidden && !guide.isHidden,
               "A manual 0° preview must still show the gyrus guide where the engine found a gyrus direction")
    let guideOrigin = guide.simdWorldPosition
    let guideLine = acrossLine()

    state.setAutoAlignToGyrus(true)
    try expect(state.autoAlignToGyrus && state.running.contains(.preview),
               "Turning auto-align on must pick the open preview again")
    try await settle(state, "gyrus-aligned preview")
    sync()
    guard let aligned = state.preview, let pick = aligned.pick, let resolved = pick.resolvedCoilAngle,
          let status = pick.alignmentStatus, let coherence = pick.validGyrusCoherence, let tilt = pick.validTiltDeg else {
        throw PlanningError("The aligned preview lacks the resolved angle, alignment status, coherence or tilt")
    }
    try expect(aligned.angleMode == .gyrus && pick.isGyrusMode && aligned.coilAngle == resolved &&
               ["ok", "ambiguous_sign"].contains(status) && CoilAngle.isSame(resolved, gyrus) &&
               pick.validGyrusAngle.map { CoilAngle.isSame($0, gyrus) } == true && coherence >= 0.30 && tilt <= 0.05,
               "The aligned preview must use the gyrus angle of the manual preview · \(status) \(resolved)° \(gyrus)°")
    try expect(aligned.gyrusGuide?.isPerpendicular == true && abs(aligned.gyrusGuide?.angle ?? .nan) < 1e-9,
               "The aligned preview must draw the guide on the coil frame")
    try expect(!guide.isHidden && near(acrossLine(), pick.axes[1].vectorF) && near(acrossLine(), -handleLine()),
               "The handle of the aligned preview must lie on the long bar of the gyrus guide")
    try expect(near(guide.simdWorldPosition, guideOrigin, 1e-3) && near(acrossLine(), guideLine),
               "Auto-align moved the gyrus guide instead of the coil")
    let alignedAxes = pick.axes
    let alignedHandle = handleLine()

    state.flipCoil()
    try expect(state.running.contains(.preview), "Flip 180° must pick the preview again")
    try await settle(state, "flipped preview")
    sync()
    guard let flipped = state.preview, let flippedPick = flipped.pick else { throw PlanningError("Flip 180° lost the preview") }
    try expect(flipped.angleMode == .manual && !flippedPick.isGyrusMode && flipped.coilAngle == CoilAngle.flipped(resolved) &&
               flippedPick.resolvedCoilAngle.map { CoilAngle.isSame($0, flipped.coilAngle) } == true,
               "Flip 180° must give a manual preview at the opposite angle")
    try expect(simd_distance(flippedPick.axes[0].vector, -alignedAxes[0].vector) < 1e-6 &&
               simd_distance(flippedPick.axes[1].vector, -alignedAxes[1].vector) < 1e-6 &&
               simd_distance(flippedPick.axes[2].vector, alignedAxes[2].vector) < 1e-9,
               "Flip 180° must reverse the in-plane axes about the same coil axis")
    try expect(!guide.isHidden && flipped.gyrusGuide?.isPerpendicular == true && near(handleLine(), -alignedHandle) &&
               near(guide.simdWorldPosition, guideOrigin, 1e-3) && near(acrossLine(), guideLine),
               "After Flip 180° the handle must point the other way while the gyrus guide stays in place")

    state.alignCoilToGyrus()
    try expect(state.running.contains(.preview), "Align to gyrus must pick the preview again")
    try await settle(state, "realigned preview")
    sync()
    guard let realigned = state.preview, let realignedPick = realigned.pick else {
        throw PlanningError("Align to gyrus lost the preview")
    }
    try expect(realigned.angleMode == .gyrus && realignedPick.isGyrusMode && CoilAngle.isSame(realigned.coilAngle, resolved) &&
               zip(realignedPick.axes, alignedAxes).allSatisfy { simd_distance($0.vector, $1.vector) < 1e-6 },
               "Align to gyrus must restore the automatic angle and coil frame")
    try expect(!guide.isHidden && near(handleLine(), alignedHandle) && near(guide.simdWorldPosition, guideOrigin, 1e-3) &&
               near(acrossLine(), guideLine), "Align to gyrus must turn the handle back onto the gyrus guide")

    state.clearPreview()
    state.setAutoAlignToGyrus(false)
    sync()
    try expect(previewNode.isHidden && !state.autoAlignToGyrus && state.running.isEmpty && state.preview == nil,
               "The gyrus guide check must leave no preview and auto-align off")
    print("Hosted gyrus guide · \(status) at \(String(format: "%.4f", resolved))° (coherence " +
          "\(String(format: "%.2f", coherence)), tilt \(String(format: "%.4f", tilt))°) · flip and realign kept the guide in place")
}
