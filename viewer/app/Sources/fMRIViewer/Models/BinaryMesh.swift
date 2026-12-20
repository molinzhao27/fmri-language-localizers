// Binary surface mesh loader, vertex overlay packing, and ray-mesh bundle queries.

import CryptoKit
import Foundation
import simd

// Run the entire read/validate/pack operation away from the main actor, including
// when the caller is a SwiftUI task. Propagate cancellation to the detached job.
func offMain<T: Sendable>(_ operation: @escaping @Sendable () throws -> T) async throws -> T {
    let job = Task.detached(priority: .userInitiated) {
        try Task.checkCancellation()
        return try operation()
    }
    return try await withTaskCancellationHandler {
        try await job.value
    } onCancel: {
        job.cancel()
    }
}

// The engine already packs little-endian float3s with stride 12. Do not expand to
// SIMD3 arrays (stride 16) and repack those on the rendering thread.
struct BinaryMesh: Sendable {
    let vertexCount: Int
    let faceCount: Int
    let vertices: Data
    let normals: Data
    let indices: Data
    let baseTexcoords: Data
    let flags: Data
    let lesionMask: Data?
    let labels: Data
    let bvh: MeshBVH
    let radius: Float

    // Layout: [nVerts:u32][nFaces:u32][verts:n*12][normals:n*12][faces:f*12][sulc:n*4][labels:n*4] (skin omits sulc+labels).
    static func load(_ descriptor: MeshDescriptor, center: SIMD3<Float>, skin: Bool = false) throws -> BinaryMesh {
        let url = URL(fileURLWithPath: descriptor.path)
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        let invalid = PlanningError("Invalid \(url.lastPathComponent) geometry or byte count.")
        guard data.count >= 8 else { throw invalid }
        if let expected = descriptor.sha256 {
            let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            guard digest == expected else { throw PlanningError("Checksum mismatch for \(url.lastPathComponent).") }
        }
        let (n, f) = data.withUnsafeBytes { raw in
            (Int(raw.loadUnaligned(as: UInt32.self)), Int(raw.loadUnaligned(fromByteOffset: 4, as: UInt32.self)))
        }
        let positionsEnd = 8 + 12 * n
        let normalsEnd = positionsEnd + 12 * n
        let facesEnd = normalsEnd + 12 * f
        guard n > 0, f > 0, n == descriptor.nVerts, f == descriptor.nFaces,
              data.count == facesEnd + 8 * n || (skin && data.count == facesEnd) else { throw invalid }

        let flags = try mask(skin ? nil : descriptor.flagsPath, count: n)
        let lesion = try (skin ? nil : descriptor.lesionPath).map { try mask($0, count: n) }
        guard lesion?.allSatisfy({ $0 <= 1 }) != false else { throw PlanningError("Invalid binary lesion mask.") }
        var radiusSquared: Float = 0
        var bounds = MeshBVH.Bounds()
        var coords = Data(count: skin ? 0 : n * 8)
        var minGray = Float.infinity
        var maxGray = -Float.infinity
        try data.withUnsafeBytes { raw in
            try coords.withUnsafeMutableBytes { output in
                for i in 0..<n {
                    if i & 0x3fff == 0 { try Task.checkCancellation() }
                    let pos = vector(raw, offset: 8 + 12 * i)
                    let normal = vector(raw, offset: positionsEnd + 12 * i)
                    let d = simd_length_squared(pos - center)
                    guard d.isFinite, simd_length_squared(normal).isFinite else { throw invalid }
                    radiusSquared = max(radiusSquared, d)
                    bounds.include(pos)
                    if !skin {
                        let s = raw.loadUnaligned(fromByteOffset: facesEnd + 4 * i, as: Float.self)
                        let gray = s.isFinite ? s : 0.70
                        minGray = min(minGray, gray)
                        maxGray = max(maxGray, gray)
                        output.storeBytes(of: gray, toByteOffset: i * 8, as: Float.self)
                        let bits = (flags[i] & 7) | ((lesion?[i] ?? 0) << 3)
                        output.storeBytes(of: Float(bits), toByteOffset: i * 8 + 4, as: Float.self)
                    }
                }
                // No sulc file: the legacy/demo curvature fallback is normalized
                // to [0, 1]. Only that full-range signal needs the web gray ramp.
                // Native 0.70 − 0.13 tanh(...) samples pass through unchanged.
                if minGray == 0 && maxGray == 1 {
                    let floats = output.bindMemory(to: Float.self)
                    for j in stride(from: 0, to: floats.count, by: 2) {
                        floats[j] = 0.57 + 0.26 * floats[j]
                    }
                }
            }
            for i in 0..<(3 * f) {
                guard raw.loadUnaligned(fromByteOffset: normalsEnd + 4 * i, as: UInt32.self) < n else { throw invalid }
            }
        }
        let vertices = data.subdata(in: 8..<positionsEnd)
        let indices = data.subdata(in: normalsEnd..<facesEnd)
        let bvh = try MeshBVH(vertices: vertices, indices: indices, bounds: bounds)
        return BinaryMesh(vertexCount: n, faceCount: f, vertices: vertices,
                          normals: data.subdata(in: positionsEnd..<normalsEnd), indices: indices,
                          baseTexcoords: coords, flags: flags, lesionMask: lesion,
                          labels: skin ? Data() : data.subdata(in: (facesEnd + 4 * n)..<data.count),
                          bvh: bvh, radius: sqrt(radiusSquared))
    }

    private static func mask(_ path: String?, count: Int) throws -> Data {
        guard let path else { return Data(count: count) }
        let url = URL(fileURLWithPath: path)
        // Copy small per-vertex byte masks into owned memory rather than retaining
        // open memory-mapped file descriptors into study.cache.
        let data = try Data(contentsOf: url)
        guard data.count == count else { throw PlanningError("Invalid vertex mask: \(url.lastPathComponent)") }
        return data
    }

    func position(at vertex: Int) -> SIMD3<Double>? {
        guard (0..<vertexCount).contains(vertex) else { return nil }
        return vertices.withUnsafeBytes { SIMD3<Double>(Self.vector($0, offset: vertex * 12)) }
    }

    func label(at vertex: Int) -> Int? {
        guard (0..<vertexCount).contains(vertex), !labels.isEmpty else { return nil }
        return labels.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: vertex * 4, as: Int32.self)) }
    }

    // Bit 1 of the per-vertex flags byte marks the medial wall.
    func isMedial(_ vertex: Int) -> Bool {
        flags.indices.contains(vertex) && flags[vertex] & 2 != 0
    }

    private static func vector(_ raw: UnsafeRawBufferPointer, offset: Int) -> SIMD3<Float> {
        SIMD3(raw.loadUnaligned(fromByteOffset: offset, as: Float.self),
              raw.loadUnaligned(fromByteOffset: offset + 4, as: Float.self),
              raw.loadUnaligned(fromByteOffset: offset + 8, as: Float.self))
    }

    // Picks the closest corner vertex of a hit triangle.
    func nearestVertex(face: Int, position: SIMD3<Float>) -> Int? {
        guard (0..<faceCount).contains(face) else { return nil }
        return indices.withUnsafeBytes { raw in
            vertices.withUnsafeBytes { verts in
                var best = 0, distance = Float.infinity
                for k in 0..<3 {
                    let i = Int(raw.loadUnaligned(fromByteOffset: face * 12 + k * 4, as: UInt32.self))
                    let d = simd_length_squared(Self.vector(verts, offset: 12 * i) - position)
                    if d < distance { best = i; distance = d }
                }
                return best
            }
        }
    }

    // The only per-vertex overlay work is this interleave, once per contrast.
    // Threshold and display range are always Metal uniforms.
    func texcoords(overlayPath: String?, noDataPath: String? = nil, partialPath: String? = nil) throws -> Data {
        guard let overlayPath else { throw PlanningError("The engine did not supply an overlay for this hemisphere.") }
        let url = URL(fileURLWithPath: overlayPath)
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard data.count == vertexCount * 4, baseTexcoords.count == vertexCount * 8 else {
            throw PlanningError("\(url.lastPathComponent) has \(data.count) bytes. Expected \(vertexCount * 4) for this cortex.")
        }
        let missing = try Self.mask(noDataPath, count: vertexCount)
        let partial = try Self.mask(partialPath, count: vertexCount)
        var packed = Data(count: vertexCount * 8)
        try packed.withUnsafeMutableBytes { dst in
            try data.withUnsafeBytes { raw in
                for i in 0..<vertexCount {
                    if i & 0x3fff == 0 { try Task.checkCancellation() }
                    let value = raw.loadUnaligned(fromByteOffset: i * 4, as: Float.self)
                    let noData = !value.isFinite || missing[i] != 0
                    dst.storeBytes(of: noData ? 0 : value, toByteOffset: i * 8, as: Float.self)
                    // 1 = missing, 2 = finite but partial surface run coverage.
                    let coverage: Float = noData ? 1 : (partial[i] == 0 ? 0 : 2)
                    dst.storeBytes(of: coverage, toByteOffset: i * 8 + 4, as: Float.self)
                }
            }
        }
        return packed
    }
}

// Loaded left/right cortical meshes and optional skin mesh for one study.
struct MeshBundle: Sendable, Equatable {
    let id = UUID()
    let cortex: [String: BinaryMesh]
    let skin: BinaryMesh?
    let center: [Double]
    let skinError: String?
    var hasSurface: Bool { !cortex.isEmpty || skin != nil }

    static func == (lhs: Self, rhs: Self) -> Bool { lhs.id == rhs.id }

    static func load(_ response: LoadResponse) async throws -> Self {
        try await offMain {
            guard response.centerRAS.isPoint else { throw PlanningError("Missing surface center.") }
            let center = response.centerRAS.vectorF
            var cortex: [String: BinaryMesh] = [:]
            for hemi in ["L", "R"] {
                if let descriptor = response.meshes[hemi] {
                    cortex[hemi] = try BinaryMesh.load(descriptor, center: center)
                }
            }
            var skin: BinaryMesh?
            var issue: String?
            if let descriptor = response.skin {
                do {
                    if let hash = descriptor.t1Sha256, hash != response.t1Sha256 {
                        throw PlanningError("The skin mesh belongs to a different T1.")
                    }
                    skin = try BinaryMesh.load(descriptor, center: center, skin: true)
                } catch {
                    try Task.checkCancellation()
                    issue = error.localizedDescription
                }
            }
            return Self(cortex: cortex, skin: skin, center: response.centerRAS, skinError: issue)
        }
    }
}

// Packed per-vertex (value, coverage) float2 buffers ready for Metal upload.
struct OverlayBuffers: Sendable, Equatable {
    let id = UUID()
    let info: OverlayResponse
    let texcoords: [String: Data]

    static func == (lhs: Self, rhs: Self) -> Bool { lhs.id == rhs.id }

    static func load(_ info: OverlayResponse, meshes: MeshBundle) async throws -> Self {
        try await offMain {
            var buffers: [String: Data] = [:]
            for (side, mesh) in meshes.cortex {
                buffers[side] = try mesh.texcoords(overlayPath: side == "L" ? info.overlayL : info.overlayR,
                                                   noDataPath: side == "L" ? info.nodataL : info.nodataR,
                                                   partialPath: side == "L" ? info.partialL : info.partialR)
            }
            return Self(info: info, texcoords: buffers)
        }
    }

    func value(hemisphere: String, vertex: Int) -> Double? {
        guard let data = texcoords[hemisphere], vertex >= 0, vertex < data.count / 8 else { return nil }
        return data.withUnsafeBytes { raw in
            guard raw.loadUnaligned(fromByteOffset: vertex * 8 + 4, as: Float.self) != 1 else { return nil }
            return Double(raw.loadUnaligned(fromByteOffset: vertex * 8, as: Float.self))
        }
    }
}

struct SurfaceIntersection: Sendable {
    let hemisphere: String?  // nil for skin
    let hit: MeshIntersection
}

extension MeshBundle {
    // Tests a ray against skin or visible hemispheres, pruning later meshes by closest t.
    func intersect(_ ray: SurfaceRay, hemispheres: Hemispheres, skinOnly: Bool) -> SurfaceIntersection? {
        if skinOnly {
            return skin?.bvh.intersect(ray).map { SurfaceIntersection(hemisphere: nil, hit: $0) }
        }
        var best: SurfaceIntersection?
        for side in ["L", "R"] where hemispheres.shows(side) {
            if let hit = cortex[side]?.bvh.intersect(ray, until: best?.hit.t ?? .infinity),
               hit.t < (best?.hit.t ?? .infinity) {
                best = SurfaceIntersection(hemisphere: side, hit: hit)
            }
        }
        return best
    }

    var cortexBounds: MeshBVH.Bounds? {
        if cortex.isEmpty { return nil }
        var result = MeshBVH.Bounds()
        for mesh in cortex.values {
            result.include(mesh.bvh.bounds.low)
            result.include(mesh.bvh.bounds.high)
        }
        return result
    }
}
