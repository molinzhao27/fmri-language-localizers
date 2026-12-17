// Linear BVH (Morton-sorted triangle hierarchy) for fast double-precision ray picking.

import Foundation
import simd

struct SurfaceRay: Sendable {
    let origin: SIMD3<Double>
    let direction: SIMD3<Double>
    let minimum: Double
    let maximum: Double

    init(origin: SIMD3<Double>, direction: SIMD3<Double>, minimum: Double = 0, maximum: Double = .infinity) {
        self.origin = origin
        self.direction = simd_normalize(direction)
        self.minimum = minimum
        self.maximum = maximum
    }
}

struct MeshIntersection: Sendable {
    let t: Double
    let face: Int
    let point: SIMD3<Double>
    let vertex: Int
}

// Linear BVH over immutable, native-RAS triangle buffers. The source face order
// is preserved for SceneKit. Only the compact face indices are spatially sorted.
struct MeshBVH: Sendable {
    struct Bounds: Sendable {
        var low = SIMD3<Float>(repeating: .infinity)
        var high = SIMD3<Float>(repeating: -.infinity)

        mutating func include(_ point: SIMD3<Float>) {
            low = simd_min(low, point)
            high = simd_max(high, point)
        }

        // Slab test returning the ray entry distance t, or .infinity on a miss.
        @inline(__always)
        func entry(origin: SIMD3<Double>, inverse: SIMD3<Double>, minimum: Double, limit: Double) -> Double {
            guard low.x <= high.x else { return .infinity }
            // Expand in double precision so a grazing ray at a shared edge can
            // reach both leaves. A finite reciprocal also handles axial rays.
            let a = (SIMD3<Double>(low) - 1e-8 - origin) * inverse
            let b = (SIMD3<Double>(high) + 1e-8 - origin) * inverse
            let near = max(minimum, simd_reduce_max(simd_min(a, b)))
            let far = min(limit, simd_reduce_min(simd_max(a, b)))
            return near <= far ? near : .infinity
        }
    }

    private static let leafSize = 8
    private let positions: Data
    private let indices: Data
    private let order: [UInt32]
    private let boxes: [Bounds]
    private let base: Int
    var bounds: Bounds { boxes[1] }

    init(vertices: Data, indices: Data, bounds: Bounds) throws {
        positions = vertices
        self.indices = indices
        let count = indices.count / 12
        let leaves = (count + Self.leafSize - 1) / Self.leafSize
        let start = 1 << (Int.bitWidth - (leaves - 1).leadingZeroBitCount)
        base = start
        let result = try vertices.withUnsafeBytes { verts in
            try indices.withUnsafeBytes { faces in
                try Self.build(verts: verts, faces: faces, count: count, base: start, bounds: bounds)
            }
        }
        order = result.0
        boxes = result.1
    }

    @inline(__always)
    private static func position(_ bytes: UnsafeRawBufferPointer, _ vertex: Int) -> SIMD3<Float> {
        let offset = vertex * 12
        return SIMD3(bytes.loadUnaligned(fromByteOffset: offset, as: Float.self),
                     bytes.loadUnaligned(fromByteOffset: offset + 4, as: Float.self),
                     bytes.loadUnaligned(fromByteOffset: offset + 8, as: Float.self))
    }

    @inline(__always)
    private static func index(_ bytes: UnsafeRawBufferPointer, _ i: Int) -> Int {
        Int(bytes.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self))
    }

    // Interleave ten bits per axis into the Morton code of the face centroid.
    @inline(__always)
    private static func spread(_ value: Float) -> UInt32 {
        var x = UInt32(value)
        x = (x | (x << 16)) & 0x030000ff
        x = (x | (x << 8)) & 0x0300f00f
        x = (x | (x << 4)) & 0x030c30c3
        return (x | (x << 2)) & 0x09249249
    }

    private struct Key {
        let code: UInt32
        let face: UInt32
    }

    // Computes 30-bit Morton codes for face centroids, radix-sorts them, and builds the bottom-up tree.
    private static func build(verts: UnsafeRawBufferPointer, faces: UnsafeRawBufferPointer,
                              count: Int, base: Int, bounds: Bounds) throws -> ([UInt32], [Bounds]) {
        let scale = 1023 / simd_max(bounds.high - bounds.low, SIMD3(repeating: 1e-12))
        var keys = [Key]()
        keys.reserveCapacity(count)
        for i in 0..<count {
            if i & 0x3fff == 0 { try Task.checkCancellation() }
            let a = position(verts, index(faces, 3 * i))
            let b = position(verts, index(faces, 3 * i + 1))
            let c = position(verts, index(faces, 3 * i + 2))
            let xyz = simd_clamp(((a + b + c) / 3 - bounds.low) * scale, .zero, SIMD3(repeating: 1023))
            let code = spread(xyz.x) | (spread(xyz.y) << 1) | (spread(xyz.z) << 2)
            keys.append(Key(code: code, face: UInt32(i)))
        }
        // Three stable counting passes avoid the O(n log n) comparison sort.
        var scratch = Array(repeating: Key(code: 0, face: 0), count: count)
        for shift in [0, 10, 20] {
            try Task.checkCancellation()
            var offsets = [Int](repeating: 0, count: 1024)
            for key in keys { offsets[Int((key.code >> shift) & 1023)] += 1 }
            var total = 0
            for i in offsets.indices {
                let n = offsets[i]
                offsets[i] = total
                total += n
            }
            for key in keys {
                let bucket = Int((key.code >> shift) & 1023)
                scratch[offsets[bucket]] = key
                offsets[bucket] += 1
            }
            swap(&keys, &scratch)
        }
        var nodes = Array(repeating: Bounds(), count: base * 2)
        var order = [UInt32]()
        order.reserveCapacity(count)
        for i in stride(from: 0, to: count, by: leafSize) {
            if i & 0x3fff == 0 { try Task.checkCancellation() }
            var box = Bounds()
            for j in i..<min(count, i + leafSize) {
                let face = keys[j].face
                order.append(face)
                let offset = 3 * Int(face)
                box.include(position(verts, index(faces, offset)))
                box.include(position(verts, index(faces, offset + 1)))
                box.include(position(verts, index(faces, offset + 2)))
            }
            nodes[base + i / leafSize] = box
        }
        for i in stride(from: base - 1, through: 1, by: -1) {
            let left = nodes[2 * i], right = nodes[2 * i + 1]
            nodes[i] = Bounds(low: simd_min(left.low, right.low), high: simd_max(left.high, right.high))
        }
        return (order, nodes)
    }

    // Clamps t to [minimum, limit] and guards zero ray components before walking the tree.
    func intersect(_ ray: SurfaceRay, until limit: Double = .infinity) -> MeshIntersection? {
        let maxT = min(ray.maximum, limit)
        guard maxT > ray.minimum else { return nil }
        let nonzero = ray.direction.replacing(with: SIMD3(repeating: 1e-100),
                                              where: ray.direction .== .zero)
        let inv = 1 / nonzero
        let near = bounds.entry(origin: ray.origin, inverse: inv, minimum: ray.minimum, limit: maxT)
        guard near.isFinite else { return nil }
        return positions.withUnsafeBytes { verts in
            indices.withUnsafeBytes { faces in
                trace(ray, inv: inv, near: near, limit: maxT, verts: verts, faces: faces)
            }
        }
    }

    // Iterative front-to-back BVH traversal with Möller–Trumbore ray-triangle tests.
    private func trace(_ ray: SurfaceRay, inv: SIMD3<Double>, near: Double, limit: Double,
                       verts: UnsafeRawBufferPointer, faces: UnsafeRawBufferPointer) -> MeshIntersection? {
        var best = limit
        var face = -1
        // A depth-first walk only needs one pending sibling per level.
        withUnsafeTemporaryAllocation(of: (Int, Double).self, capacity: Int.bitWidth) { stack in
            stack[0] = (1, near)
            var top = 1
            while top > 0 {
                top -= 1
                let (node, entry) = stack[top]
                if entry > best { continue }
                if node < base {
                    let left = node * 2
                    let a = boxes[left].entry(origin: ray.origin, inverse: inv, minimum: ray.minimum, limit: best)
                    let b = boxes[left + 1].entry(origin: ray.origin, inverse: inv, minimum: ray.minimum, limit: best)
                    if a.isFinite && b.isFinite {
                        // Push the farther child first so the nearer child is popped and tested first.
                        stack[top] = a < b ? (left + 1, b) : (left, a)
                        top += 1
                        stack[top] = a < b ? (left, a) : (left + 1, b)
                        top += 1
                    } else if a.isFinite || b.isFinite {
                        stack[top] = a.isFinite ? (left, a) : (left + 1, b)
                        top += 1
                    }
                    continue
                }
                let first = (node - base) * Self.leafSize
                // A partial last level has no faces in its unused leaves.
                if first >= order.count { continue }
                for i in first..<min(first + Self.leafSize, order.count) {
                    let candidate = Int(order[i]), k = candidate * 3
                    let a = SIMD3<Double>(Self.position(verts, Self.index(faces, k)))
                    let e1 = SIMD3<Double>(Self.position(verts, Self.index(faces, k + 1))) - a
                    let e2 = SIMD3<Double>(Self.position(verts, Self.index(faces, k + 2))) - a
                    // Double-precision Möller–Trumbore. Match the renderer's
                    // back-face culling and include triangle boundaries.
                    let p = simd_cross(ray.direction, e2)
                    let det = simd_dot(e1, p)
                    if det <= 1e-14 { continue }
                    let eps = 1e-10 * det
                    let delta = ray.origin - a
                    let u = simd_dot(delta, p)
                    if u < -eps || u > det + eps { continue }
                    let q = simd_cross(delta, e1)
                    let v = simd_dot(ray.direction, q)
                    if v < -eps || u + v > det + eps { continue }
                    let t = simd_dot(e2, q) / det
                    if t >= ray.minimum && (t < best || (t == best && (face < 0 || candidate < face))) {
                        best = t
                        face = candidate
                    }
                }
            }
        }
        guard face >= 0 else { return nil }
        // Snap the hit point to the nearest corner vertex of the winning triangle.
        let point = ray.origin + best * ray.direction
        var vertex = 0, distance = Double.infinity
        for k in (3 * face)..<(3 * face + 3) {
            let index = Self.index(faces, k)
            let d = simd_distance_squared(point, SIMD3<Double>(Self.position(verts, index)))
            if d < distance { vertex = index; distance = d }
        }
        return MeshIntersection(t: best, face: face, point: point, vertex: vertex)
    }
}
