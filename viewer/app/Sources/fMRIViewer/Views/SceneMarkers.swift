import AppKit
import SceneKit
import simd

@MainActor
final class SceneMarkers {
    let viewer = SCNNode()
    let targetRoot = SCNNode()
    let landmarkRoot = SCNNode()
    private let previewNode = MarkerNode()
    private var targets: [UUID: MarkerNode] = [:]
    private var previous: [UUID: TargetPlan] = [:]
    private var selected: UUID?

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

    func updatePreview(_ preview: PickPreview?) {
        previewNode.root.isHidden = preview == nil
        guard let preview else { return }
        let size = preview.addingSize ?? 1
        let axes = preview.pick?.axes ?? []
        let origin = preview.markerRAS
        let points = size == 1 ? [] : GridSettings(size: size).points(center: origin, axes: axes)
        previewNode.update(anchor: origin, center: origin, points: points, size: size, color: .green, selected: true)
    }

    func updateTargets(_ plans: [TargetPlan], selected: UUID?) {
        let live = Set(plans.map(\.id))
        for id in Array(targets.keys) where !live.contains(id) {
            targets.removeValue(forKey: id)?.root.removeFromParentNode()
            previous[id] = nil
        }
        for plan in plans {
            let active = plan.id == selected
            guard previous[plan.id] != plan || active != (plan.id == self.selected) else { continue }
            let node = targets[plan.id] ?? MarkerNode()
            if node.root.parent == nil {
                node.root.name = "target_\(plan.id)"
                targetRoot.addChildNode(node.root)
                targets[plan.id] = node
            }
            node.update(anchor: plan.markerRAS, center: plan.pick.ras, points: plan.points, size: plan.grid.size,
                        color: active ? .selected : (plan.allowBelowThreshold ? .amber : .target), selected: active)
            previous[plan.id] = plan
        }
        self.selected = selected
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

private enum MarkerColor: CaseIterable {
    case selected, target, amber, green, unknown, line

    @MainActor func material() -> SCNMaterial {
        let rgb: Int = switch self {
        case .selected: 0x0065a2
        case .target: 0x15645f
        case .amber: 0xc06a15
        case .green: 0x00a650
        case .unknown: 0x546d80
        case .line: 0x243848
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

// Only the visual origin is moved from the validated voxel to its surface hit.
// Relative grid geometry, sample values and exported coordinates stay unchanged.
@MainActor
private final class MarkerNode {
    let root = SCNNode()
    private let pin = SCNNode()
    private var dots: [SCNNode] = []
    private var lines: [SCNNode] = []
    private static let cylinder: SCNCylinder = {
        let cylinder = SCNCylinder(radius: 1, height: 1)
        cylinder.radialSegmentCount = 8
        cylinder.firstMaterial = MarkerColor.line.material()
        return cylinder
    }()

    init() { root.addChildNode(pin) }

    func update(anchor: [Double], center: [Double], points: [GridPoint], size: Int,
                color: MarkerColor, selected: Bool) {
        root.simdPosition = anchor.vectorF
        if pin.geometry !== color.sphere { pin.geometry = color.sphere }
        pin.simdScale = SIMD3(repeating: selected ? 1.35 : 1.1)
        guard size > 1, points.count == size * size else {
            dots.forEach { $0.isHidden = true }
            lines.forEach { $0.isHidden = true }
            return
        }
        while dots.count < points.count {
            let dot = SCNNode()
            dot.simdScale = SIMD3(repeating: 0.72)
            root.addChildNode(dot)
            dots.append(dot)
        }
        let r = size / 2
        var ends: [SIMD2<Int>: SIMD3<Float>] = [:]
        for (index, node) in dots.enumerated() {
            guard index < points.count else { node.isHidden = true; continue }
            let point = points[index]
            let position = point.ras.vectorF - center.vectorF
            if abs(point.i) == r || abs(point.j) == r { ends[SIMD2(point.i, point.j)] = position }
            node.isHidden = point.i == 0 && point.j == 0
            let tint = point.inROI.map { $0 ? MarkerColor.green : .amber } ?? .unknown
            if node.geometry !== tint.sphere { node.geometry = tint.sphere }
            node.simdPosition = position
        }
        while lines.count < size * 2 {
            let line = SCNNode(geometry: Self.cylinder)
            root.addChildNode(line)
            lines.append(line)
        }
        for (i, line) in lines.enumerated() {
            let k = i / 2 - r
            let a = i.isMultiple(of: 2) ? SIMD2(k, -r) : SIMD2(-r, k)
            let b = i.isMultiple(of: 2) ? SIMD2(k, r) : SIMD2(r, k)
            guard i < 2 * size, let start = ends[a], let end = ends[b] else { line.isHidden = true; continue }
            let d = end - start
            let length = simd_length(d)
            guard length > 0.0001 else { line.isHidden = true; continue }
            line.isHidden = false
            line.simdPosition = (start + end) / 2
            line.simdScale = SIMD3(0.095, length, 0.095)
            line.simdOrientation = simd_quatf(from: SIMD3(0, 1, 0), to: d / length)
        }
    }
}
