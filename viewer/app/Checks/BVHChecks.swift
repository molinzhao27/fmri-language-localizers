import AppKit
import SceneKit
import simd

// Independent reference: no bounding boxes, sort, Möller–Trumbore, or mesh
// nearest-vertex helper. Intersect every triangle plane and test its halfspaces.
private struct ReferenceMesh {
    let side: String?
    let vertices: [SIMD3<Double>]
    let faces: [SIMD3<Int32>]

    init(_ mesh: BinaryMesh, side: String?) {
        self.side = side
        vertices = mesh.vertices.withUnsafeBytes { bytes in
            let raw = bytes.bindMemory(to: Float.self)
            var result: [SIMD3<Double>] = []
            result.reserveCapacity(mesh.vertexCount)
            for k in stride(from: 0, to: raw.count, by: 3) {
                let xyz = SIMD3<Float>(raw[k], raw[k+1], raw[k+2])
                result.append(SIMD3<Double>(xyz))
            }
            return result
        }
        faces = mesh.indices.withUnsafeBytes { bytes in
            let raw = bytes.bindMemory(to: Int32.self)
            var result: [SIMD3<Int32>] = []
            result.reserveCapacity(mesh.faceCount)
            for k in stride(from: 0, to: raw.count, by: 3) { result.append(SIMD3(raw[k], raw[k+1], raw[k+2])) }
            return result
        }
    }

    func first(from eye: SIMD3<Double>, direction: SIMD3<Double>) -> (point: SIMD3<Double>, face: Int)? {
        var best = Double.infinity
        var nearest = -1
        for (index, face) in faces.enumerated() {
            let a = vertices[Int(face.x)], b = vertices[Int(face.y)], c = vertices[Int(face.z)]
            let n = simd_cross(b - a, c - a)
            let denom = simd_dot(n, direction)
            if denom >= -1e-14 { continue }
            let t = simd_dot(n, a - eye) / denom
            if t <= 0 || t >= best { continue }
            let p = eye + t * direction
            if simd_dot(n, simd_cross(b - a, p - a)) < -1e-10 ||
               simd_dot(n, simd_cross(c - b, p - b)) < -1e-10 ||
               simd_dot(n, simd_cross(a - c, p - c)) < -1e-10 { continue }
            best = t
            nearest = index
        }
        return nearest < 0 ? nil : (eye + best * direction, nearest)
    }
}

@MainActor
func checkBVH(_ bundle: MeshBundle) throws {
    guard let left = bundle.cortex["L"], let right = bundle.cortex["R"], let head = bundle.skin else {
        throw PlanningError("Accuracy checks need both demo hemispheres and skin.")
    }
    let l = ReferenceMesh(left, side: "L"), r = ReferenceMesh(right, side: "R"), skin = ReferenceMesh(head, side: nil)
    let clock = ContinuousClock()
    if head.faceCount >= 150_000 {
        let indices = head.indices.subdata(in: 0..<(150_000 * 12))
        var times = [Double]()
        for _ in 0..<5 {
            let start = clock.now
            let bvh = try MeshBVH(vertices: head.vertices, indices: indices, bounds: head.bvh.bounds)
            times.append(elapsedMS(start.duration(to: clock.now)))
            try expect(bvh.bounds.low.x.isFinite, "Invalid benchmark BVH")
        }
        print(String(format: "150,000 triangles · BVH build median %.3f ms", times.sorted()[2]))
    }

    var count = 0, maxProjection = 0.0, maxPixel = 0.0, maxDistance = 0.0, maxCursor = 0.0
    var times = [Double]()
    let sizes = [CGSize(width: 1280, height: 620), CGSize(width: 420, height: 960),
                 CGSize(width: 840, height: 840), CGSize(width: 993, height: 332)]
    for (sizeIndex, size) in sizes.enumerated() {
        let rect = NSRect(origin: CGPoint(x: -30000, y: -30000), size: size)
        let window = NSWindow(contentRect: rect, styleMask: .borderless, backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.ignoresMouseEvents = true
        window.alphaValue = 0
        let view = CorticalSCNView(frame: NSRect(origin: .zero, size: size), options: nil)
        view.configure()
        window.contentView = view
        window.orderBack(nil)
        defer { window.orderOut(nil); window.close() }
        guard let node = view.pointOfView, let camera = node.camera else { throw PlanningError("Missing camera") }
        try expect(camera.projectionDirection == .vertical && camera.fieldOfView == 30 && !view.isFlipped,
                   "Camera convention changed")
        let d = Double(sizeIndex)
        // Include lateral, oblique, bilateral, nose, and ear views on every aspect ratio.
        let cases: [(sources: [ReferenceMesh], target: SIMD3<Double>, yaw: Double, pitch: Double, distance: Double, n: Int)] = [
            ([l], [-26, 0, 5], .pi - 0.52 + d * 0.29, 0.27 - d * 0.16, 340, 10),
            ([r], [26, 0, 5], 0.76 - d * 0.35, -0.43 + d * 0.26, 322, 10),
            ([l,r], [0, 0, 5], 0.22 + d * 1.37, 0.6 - d * 0.38, 396, 10),
            ([skin], [0, 105, -18], .pi/2 + (d - 1.5) * 0.12, 0.16 - d * 0.1, 150, 10),
            ([skin], [-70, -6, -11], .pi - 0.2 + d * 0.12, -0.19 + d * 0.11, 116, 5),
            ([skin], [70, -6, -11], 0.18 - d * 0.13, 0.13 - d * 0.1, 116, 5)
        ]
        for test in cases {
            let projection = SurfaceProjection(target: test.target, distance: test.distance,
                                               yaw: test.yaw, pitch: test.pitch, bounds: view.bounds)
            SCNTransaction.begin()
            SCNTransaction.disableActions = true
            node.simdTransform = projection.transform
            SCNTransaction.commit()
            SCNTransaction.flush()
            let skinOnly = test.sources[0].side == nil
            let mask: Hemispheres = test.sources.count == 2 ? .both : (test.sources[0].side == "L" ? .left : .right)
            var generated = 0
            var trial = 0
            while generated < test.n && trial < 100_000 {
                trial += 1
                let source = test.sources[trial % test.sources.count]
                let index = (trial * 7919 + sizeIndex * 3121) % source.faces.count
                let face = source.faces[index]
                let a = source.vertices[Int(face.x)], b = source.vertices[Int(face.y)], c = source.vertices[Int(face.z)]
                // Use a deterministic interior point, chosen before any BVH lookup.
                let point = a * 0.21 + b * 0.32 + c * 0.47
                guard simd_dot(simd_cross(b - a, c - a), projection.origin - point) > 0 else { continue }
                if skinOnly && simd_distance(point, test.target) > 26 { continue }
                guard let analytical = projection.project(point), view.bounds.insetBy(dx: 7, dy: 7).contains(analytical),
                      hypot(analytical.x - size.width / 2, analytical.y - size.height / 2) > 12 else { continue }
                let scenePoint = view.projectPoint(SCNVector3(point.x, point.y, point.z))
                let screen = CGPoint(x: scenePoint.x, y: scenePoint.y)
                let error = hypot(screen.x - analytical.x, screen.y - analytical.y)
                maxProjection = max(maxProjection, error)
                maxPixel = max(maxPixel, error * window.backingScaleFactor)
                try expect(error * window.backingScaleFactor < 0.05, "Analytical projection \(error) pt at \(size)")

                // Check both the exact world-space aim and SceneKit's rounded
                // screen coordinate. On a grazing face, even 0.0002 pt can be
                // several hundredths of a millimetre along the face. The two
                // exhaustive references must therefore use the respective rays.
                let backward = simd_normalize(projection.origin - test.target)
                let right = simd_normalize(simd_cross(SIMD3<Double>(0, 0, 1), backward))
                let up = simd_cross(backward, right)
                let focal = 0.5 * Double(size.height) / tan(Double(camera.fieldOfView) * .pi / 360)
                let screenX = Double(screen.x - size.width * 0.5)
                let screenY = Double(screen.y - size.height * 0.5)
                let offset = screenX * right + screenY * up
                let pixelDirection = simd_normalize(offset - backward * focal)
                let aims = [(analytical, simd_normalize(point - projection.origin)), (screen, pixelDirection)]
                for (pixel, direction) in aims {
                    var truth: (side: String?, point: SIMD3<Double>, face: Int)?
                    for candidate in test.sources {
                        if let exact = candidate.first(from: projection.origin, direction: direction),
                           simd_distance(exact.point, projection.origin) < (truth.map { simd_distance($0.point, projection.origin) } ?? .infinity) {
                            truth = (candidate.side, exact.point, exact.face)
                        }
                    }
                    guard let truth else { throw PlanningError("Exhaustive reference missed a front-facing triangle") }
                    let start = clock.now
                    let result = bundle.intersect(projection.ray(at: pixel), hemispheres: mask, skinOnly: skinOnly)
                    times.append(elapsedMS(start.duration(to: clock.now)))
                    guard let result else { throw PlanningError("BVH missed sample \(count) · \(pixel)") }
                    let mm = simd_distance(result.hit.point, truth.point)
                    maxDistance = max(maxDistance, mm)
                    try expect(result.hemisphere == truth.side && result.hit.face == truth.face && mm < 0.05,
                               "Wrong frontmost surface · \(count), \(mm) mm")
                    guard let projected = projection.project(result.hit.point) else { throw PlanningError("Clipped hit") }
                    let cursor = hypot(projected.x - pixel.x, projected.y - pixel.y)
                    maxCursor = max(maxCursor, cursor)
                    try expect(cursor < 1e-8, "Cursor round trip")
                    let mesh = result.hemisphere.flatMap { bundle.cortex[$0] } ?? head
                    try expect(mesh.nearestVertex(face: result.hit.face, position: SIMD3<Float>(result.hit.point)) == result.hit.vertex,
                               "Nearest vertex outside hit face")
                }
                generated += 1
                count += 1
            }
            try expect(generated == test.n, "Insufficient off-center samples")
        }
    }
    try expect(count == 200, "Accuracy sample count")
    print(String(format: "BVH %d/200 hits · max SceneKit error %.6f pt (%.6f px) · max frontmost Δ %.3g mm · max cursor Δ %.3g pt",
                 count, maxProjection, maxPixel, maxDistance, maxCursor))
    print(String(format: "BVH queries · median %.4f ms · p95 %.4f ms · maximum %.4f ms",
                 times.sorted()[times.count/2], times.sorted()[times.count * 95 / 100], times.max()!))
}
