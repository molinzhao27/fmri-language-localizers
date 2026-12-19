// 3D SceneKit markers for selections, TMS targets, curved grids, coil trajectories, and landmarks.
import AppKit
import SceneKit
import simd

// Manages root nodes and incremental updates for all 3D overlays.
@MainActor
final class SceneMarkers {
    let viewer = SCNNode()
    let targetRoot = SCNNode()
    let landmarkRoot = SCNNode()
    private let previewNode = MarkerNode()
    private var targets: [UUID: MarkerNode] = [:]
    private var previous: [UUID: TargetPlan] = [:]
    private var selected: UUID?
    private var previousSurface: SurfaceMode?

    init() {
        let marker = SCNSphere(radius: 1.2)
        marker.segmentCount = 24
        marker.firstMaterial = MarkerColor.green.material()
        viewer.geometry = marker
        viewer.name = "selection"
        viewer.isHidden = true
        targetRoot.name = "targets"
        landmarkRoot.name = "landmarks"
        previewNode.root.name = "preview"
        targetRoot.addChildNode(previewNode.root)
        previewNode.root.isHidden = true
    }

    func updateSelection(_ selection: SurfaceSelection?) {
        viewer.isHidden = selection == nil
        if let selection { viewer.simdPosition = SIMD3<Float>(selection.point) }
    }

    func updatePreview(_ preview: PickPreview?, surface: SurfaceMode, meshes: MeshBundle? = nil) {
        previewNode.root.isHidden = preview == nil
        guard let preview else { return }
        let grid = GridSettings(size: preview.addingSize ?? 1)
        let points: [GridPoint]
        if grid.size > 1, let pick = preview.pick { points = grid.points(center: pick.ras, axes: pick.axes) }
        else { points = [] }
        previewNode.update(anchor: preview.markerRAS, pick: preview.pick, axes: preview.pick?.axes ?? [], points: points,
                           grid: grid, color: .green, selected: true, surface: surface, meshes: meshes,
                           guide: preview.gyrusGuide)
    }

    func updateTargets(_ plans: [TargetPlan], selected: UUID?, surface: SurfaceMode, meshes: MeshBundle? = nil) {
        let live = Set(plans.map(\.id))
        for id in Array(targets.keys) where !live.contains(id) {
            targets.removeValue(forKey: id)?.root.removeFromParentNode()
            previous[id] = nil
        }
        for plan in plans {
            let active = plan.id == selected
            guard previousSurface != surface || previous[plan.id] != plan || active != (plan.id == self.selected) else { continue }
            let node = targets[plan.id] ?? MarkerNode()
            if node.root.parent == nil {
                node.root.name = "target_\(plan.id)"
                targetRoot.addChildNode(node.root)
                targets[plan.id] = node
            }
            node.update(anchor: plan.markerRAS, pick: plan.pick, axes: plan.axes, points: plan.points, grid: plan.grid,
                        color: active ? .selected : (plan.allowBelowThreshold ? .amber : .target), selected: active,
                        surface: surface, meshes: meshes, guide: active ? plan.gyrusGuide : nil)
            previous[plan.id] = plan
        }
        self.selected = selected
        previousSurface = surface
    }

    func updateLandmarks(_ marks: [LandmarkEntry], selected: String?) {
        landmarkRoot.childNodes.forEach { $0.removeFromParentNode() }
        for mark in marks {
            guard let ras = mark.ras else { continue }
            let color: MarkerColor = mark.verified ? .green : .amber
            let pin = SCNNode(geometry: color.sphere)
            pin.name = mark.name
            pin.simdPosition = ras.vectorF
            pin.simdScale = SIMD3(repeating: mark.name == selected ? 1.45 : 1.15)
            landmarkRoot.addChildNode(pin)
        }
    }
}

// Flat unlit materials and shared unit spheres reused across markers.
private enum MarkerColor: CaseIterable {
    case selected, target, amber, green, insideROI, outsideROI, unknown, line, normal, field, gyrus

    @MainActor func material() -> SCNMaterial {
        let rgb: Int = switch self {
        case .selected: 0x0065a2
        case .target: 0x15645f
        case .amber: 0xc06a15
        case .green: 0x00a650
        case .insideROI: 0x18a058
        case .outsideROI: 0xd97706
        case .unknown: 0x8296a6
        case .line: 0x243848
        case .normal: 0x496779
        case .field: 0x0079ad
        case .gyrus: 0x7a3e9d
        }
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = NSColor(srgbRed: Double(rgb >> 16) / 255, green: Double((rgb >> 8) & 255) / 255,
                                            blue: Double(rgb & 255) / 255, alpha: 1)
        material.readsFromDepthBuffer = true
        material.writesToDepthBuffer = true
        return material
    }

    @MainActor private static let spheres: [MarkerColor: SCNSphere] = Dictionary(uniqueKeysWithValues: allCases.map {
        let sphere = SCNSphere(radius: 1)
        sphere.segmentCount = 20
        sphere.firstMaterial = $0.material()
        return ($0, sphere)
    })

    @MainActor var sphere: SCNSphere { Self.spheres[self]! }
}

// Geometry is shared across targets. Drags only change node transforms and tints.
@MainActor
private final class MarkerNode {
    let root = SCNNode()
    private let pin = SCNNode()
    private var dots: [SCNNode] = []
    private var lines: [SCNNode] = []
    private var ticks: [SCNNode] = []
    private var trajectory: TrajectoryNode?

    init() {
        pin.name = "center"
        root.addChildNode(pin)
    }

    // `guide` is the gyrus direction to draw with the coil mark, or nil to draw none.
    func update(anchor: [Double], pick: PickResponse?, axes: [[Double]], points: [GridPoint],
                grid: GridSettings, color: MarkerColor, selected: Bool, surface: SurfaceMode, meshes: MeshBundle?,
                guide: GyrusGuide? = nil) {
        root.simdPosition = anchor.vectorF
        pin.isHidden = surface == .skin
        if pin.geometry !== color.sphere { pin.geometry = color.sphere }
        pin.simdScale = SIMD3(repeating: selected ? 1.35 : 1.1)
        if let pick, pick.isOriented {
            if trajectory == nil { trajectory = TrajectoryNode(parent: root) }
            trajectory?.update(pick: pick, axes: axes, surface: surface, anchor: anchor.vectorF, guide: guide)
        } else {
            trajectory?.root.isHidden = true
        }

        guard let pick, surface != .skin, grid.size > 1, points.count == grid.size * grid.size else {
            dots.forEach { $0.isHidden = true }
            lines.forEach { $0.isHidden = true }
            ticks.forEach { $0.isHidden = true }
            return
        }
        let showTicks = selected && grid.usesCurvature && pick.curved == true
        let cortex = grid.usesCurvature ? pick.hemisphere.flatMap { meshes?.cortex[$0]?.bvh } : nil
        let wire = GridWire(points: points, axes: axes, center: pick.ras.vectorF, anchor: anchor.vectorF, cortex: cortex)
        resize(&dots, count: points.count - 1, name: "gridDot")
        resize(&lines, count: wire.edges.count, name: "gridEdge", geometry: MarkerColor.line.cylinder)
        resize(&ticks, count: showTicks ? points.count - 1 : 0, name: "gridNormal", geometry: MarkerColor.normal.cylinder)
        var index = 0
        for (k, point) in points.enumerated() where point.i != 0 || point.j != 0 {
            let position = wire.positions[k]
            let dot = dots[index]
            let tint = point.inROI.map { $0 ? MarkerColor.insideROI : .outsideROI } ?? .unknown
            if dot.geometry !== tint.sphere { dot.geometry = tint.sphere }
            dot.simdScale = SIMD3(repeating: 0.95)
            dot.simdPosition = position
            if showTicks { segment(ticks[index], from: position, to: position + 4.5 * wire.normals[k], radius: 0.15) }
            index += 1
        }
        for (line, edge) in zip(lines, wire.edges) {
            segment(line, from: wire.positions[edge.x], to: wire.positions[edge.y], radius: 0.14)
        }
    }

    private func resize(_ nodes: inout [SCNNode], count: Int, name: String, geometry: SCNGeometry? = nil) {
        while nodes.count < count {
            let node = SCNNode(geometry: geometry)
            node.name = name
            root.addChildNode(node)
            nodes.append(node)
        }
        for (index, node) in nodes.enumerated() { node.isHidden = index >= count }
    }

    // Orient and stretch a unit Y-cylinder between two local points.
    private func segment(_ node: SCNNode, from start: SIMD3<Float>, to end: SIMD3<Float>, radius: Float) {
        let delta = end - start
        let length = simd_length(delta)
        guard length > 0.0001 else { node.isHidden = true; return }
        node.simdPosition = (start + end) / 2
        node.simdScale = SIMD3(radius, length, radius)
        node.simdOrientation = simd_quatf(from: SIMD3(0, 1, 0), to: delta / length)
    }
}

// Display-only coordinates relative to the pial pin. Engine samples and exports
// retain the original scanner RAS positions, including the validated center.
private struct GridWire {
    let normals: [SIMD3<Float>]
    var positions: [SIMD3<Float>]
    var edges: [SIMD2<Int>] = []

    init(points: [GridPoint], axes: [[Double]], center: SIMD3<Float>, anchor: SIMD3<Float>, cortex: MeshBVH?) {
        // Pair neighbors by index regardless of the order in the response.
        let indices = Dictionary(uniqueKeysWithValues: points.enumerated().map { (SIMD2($1.i, $1.j), $0) })
        for (k, point) in points.enumerated() {
            if let right = indices[SIMD2(point.i + 1, point.j)] { edges.append(SIMD2(k, right)) }
            if let up = indices[SIMD2(point.i, point.j + 1)] { edges.append(SIMD2(k, up)) }
        }
        normals = points.map { ($0.axes ?? axes)[2].vectorF }
        positions = points.map { $0.ras.vectorF - center }
        for k in positions.indices { positions[k] += 0.35 * normals[k] }
        guard let cortex, let pin = indices[.zero] else { return }

        // The engine fits a smooth cortical envelope. Where a pial fold rises
        // above it, find the local surface along the node's outward trajectory.
        func clearance(_ position: SIMD3<Float>, _ normal: SIMD3<Float>) -> Float {
            let reach = 10.0
            let n = SIMD3<Double>(normal)
            let ray = SurfaceRay(origin: SIMD3<Double>(anchor + position) + reach * n,
                                 direction: -n, maximum: reach + 0.35)
            guard let hit = cortex.intersect(ray) else { return 0 }
            return Float(reach + 0.35 - hit.t)
        }
        for k in positions.indices where k != pin {
            positions[k] += clearance(positions[k], normals[k]) * normals[k]
        }

        // A straight segment can still cut a convex ridge between two samples.
        // Share the necessary clearance across adjoining edges. Keep the center
        // fixed and bound the correction to avoid following distant folds.
        var extra = [Float](repeating: 0, count: points.count)
        for edge in edges {
            let a = edge.x, b = edge.y
            let delta = positions[b] - positions[a]
            let steps = Int(min(16, max(2, ceil(simd_length(delta) / 2))))
            for step in 1..<steps {
                let t = Float(step) / Float(steps)
                let n = normals[a] * (1 - t) + normals[b] * t
                guard simd_length_squared(n) > 1e-8 else { continue }
                let lift = clearance(positions[a] + t * delta, simd_normalize(n))
                if a != pin { extra[a] = max(extra[a], b == pin ? lift / (1 - t) : lift) }
                if b != pin { extra[b] = max(extra[b], a == pin ? lift / t : lift) }
            }
        }
        for k in positions.indices { positions[k] += min(extra[k], 2.5) * normals[k] }
    }
}

private extension MarkerColor {
    @MainActor static let cylinders: [MarkerColor: SCNCylinder] = Dictionary(uniqueKeysWithValues: [line, normal, field, gyrus].map {
        let cylinder = SCNCylinder(radius: 1, height: 1)
        cylinder.radialSegmentCount = 12
        cylinder.firstMaterial = $0.material()
        return ($0, cylinder)
    })

    @MainActor var cylinder: SCNCylinder { Self.cylinders[self]! }
}

// A single transform orients the complete coil indicator. The local +Y tip
// and longer -Y handle turn about +Z without replacing any SceneKit geometry.
// The handle is the dark bar that ends in a thick grip. Forward +Y is the blue bar that ends in a
// cone. It is the forward axis of the coil frame, not a measured current or field direction.
// The gyrus guide is a thin cross that stays with the cortex while the coil turns: its long line is
// perpendicular to the local gyrus, where an aligned handle lies, and its short line runs along it.
@MainActor
private final class TrajectoryNode {
    let root = SCNNode()
    private let stem = SCNNode(geometry: MarkerColor.line.cylinder)
    private let contact = SCNNode(geometry: ring)
    private let gyrusGuide = SCNNode()
    private static let ring: SCNTorus = {
        let ring = SCNTorus(ringRadius: 1.3, pipeRadius: 0.18)
        ring.ringSegmentCount = 32
        ring.pipeSegmentCount = 8
        ring.firstMaterial = MarkerColor.line.material()
        return ring
    }()
    private static let tip: SCNCone = {
        let tip = SCNCone(topRadius: 0, bottomRadius: 0.85, height: 2.2)
        tip.radialSegmentCount = 16
        tip.firstMaterial = MarkerColor.field.material()
        return tip
    }()

    init(parent: SCNNode) {
        root.name = "trajectory"
        parent.addChildNode(root)
        stem.name = "stem"
        contact.name = "scalpContact"
        contact.simdOrientation = simd_quatf(angle: .pi / 2, axis: SIMD3(1, 0, 0))
        let handle = SCNNode(geometry: MarkerColor.line.cylinder)
        handle.name = "handle"
        handle.simdScale = SIMD3(0.38, 9, 0.38)
        handle.simdPosition.y = -4.5
        let wings = SCNNode(geometry: MarkerColor.line.cylinder)
        wings.name = "wings"
        wings.simdScale = SIMD3(0.22, 6.8, 0.22)
        wings.simdOrientation = simd_quatf(angle: .pi / 2, axis: SIMD3(0, 0, 1))
        let forward = SCNNode(geometry: MarkerColor.field.cylinder)
        forward.name = "forward"
        forward.simdScale = SIMD3(0.28, 4.8, 0.28)
        forward.simdPosition.y = 2.4
        let tip = SCNNode(geometry: Self.tip)
        tip.name = "fieldTip"
        tip.simdPosition.y = 5.9
        // A thick grip on the far end of the handle. Together with the cone on the forward end it
        // makes the two ends of the Y bar impossible to confuse from any side.
        let grip = SCNNode(geometry: MarkerColor.line.cylinder)
        grip.name = "handleGrip"
        grip.simdScale = SIMD3(0.66, 2.6, 0.66)
        grip.simdPosition.y = -7.7
        // The guide reaches past both ends of the coil mark, so it stays visible under an aligned coil.
        gyrusGuide.name = "gyrusGuide"
        gyrusGuide.isHidden = true
        let across = SCNNode(geometry: MarkerColor.gyrus.cylinder)
        across.name = "gyrusPerpendicular"
        across.simdScale = SIMD3(0.12, 26, 0.12)
        across.simdPosition.y = -1
        let along = SCNNode(geometry: MarkerColor.gyrus.cylinder)
        along.name = "gyrusAxis"
        along.simdScale = SIMD3(0.12, 12, 0.12)
        along.simdOrientation = simd_quatf(angle: .pi / 2, axis: SIMD3(0, 0, 1))
        gyrusGuide.addChildNode(across)
        gyrusGuide.addChildNode(along)
        for node in [stem, contact, handle, wings, forward, tip, grip, gyrusGuide] { root.addChildNode(node) }
    }

    // Align the coil indicator to the engine's local frame and connect it to the cortex pin.
    func update(pick: PickResponse, axes: [[Double]], surface: SurfaceMode, anchor: SIMD3<Float>, guide: GyrusGuide? = nil) {
        let normal = axes[2].vectorF
        root.simdOrientation = simd_quatf(simd_float3x3(columns: (axes[0].vectorF, axes[1].vectorF, normal)))
        // The guide turns about +Z from the drawn coil frame to the frame of the gyrus-aligned coil.
        gyrusGuide.isHidden = guide == nil
        if let guide {
            gyrusGuide.simdOrientation = simd_quatf(angle: Float(guide.angle * .pi / 180), axis: SIMD3(0, 0, 1))
        }
        if surface != .cortex, let scalp = pick.scalpRAS, pick.validDepthMM != nil {
            // Keep the ring at the measured scalp contact, independent of the
            // visual anchor offset. Lift the bar just clear of the skin.
            let lift: Float = 0.65
            root.simdPosition = scalp.vectorF - anchor + normal * lift
            contact.simdPosition.z = -lift
            contact.isHidden = false
        } else {
            guard surface != .skin else { root.isHidden = true; return }
            root.simdPosition = normal * 14
            contact.isHidden = true
        }
        root.isHidden = false
        // The clicked pial point and the validated voxel can differ. Join the
        // visible pin to the contact while retaining the engine's coil frame.
        let axis = root.simdOrientation.inverse.act(root.simdPosition)
        let length = simd_length(axis)
        guard length > 0.0001 else { root.isHidden = true; return }
        stem.simdPosition = -axis / 2
        stem.simdOrientation = simd_quatf(from: SIMD3(0, 1, 0), to: axis / length)
        stem.simdScale = SIMD3(0.28, length, 0.28)
    }
}
