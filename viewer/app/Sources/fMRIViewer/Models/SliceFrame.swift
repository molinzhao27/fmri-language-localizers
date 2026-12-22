// Voxel/RAS affine transforms, slice pixel-to-voxel mapping, and off-main PNG decoding.

import AppKit
import ImageIO
import simd

// Wraps the T1 4x4 voxel-to-RAS affine and its inverse for bounds checks and coordinate conversion.
struct VoxelSpace: Sendable {
    let shape: [Int]
    private let affine: simd_double4x4
    private let inverse: simd_double4x4

    init(shape: [Int], affine rows: [[Double]]) throws {
        guard shape.count == 3, shape.allSatisfy({ $0 > 0 && $0 <= 100_000 }),
              rows.count == 4, rows.allSatisfy({ $0.count == 4 && $0.allSatisfy(\.isFinite) }) else {
            throw PlanningError("Invalid T1 dimensions or affine.")
        }
        let matrix = simd_double4x4(rows: rows.map { SIMD4<Double>($0) })
        guard abs(matrix.determinant) > 1e-10 else { throw PlanningError("Singular T1 affine.") }
        self.shape = shape
        affine = matrix
        inverse = matrix.inverse
    }

    func ras(for voxel: [Int]) -> [Double]? {
        guard voxel.count == 3, zip(voxel, shape).allSatisfy({ 0 <= $0 && $0 < $1 }) else { return nil }
        let p = affine * SIMD4(Double(voxel[0]), Double(voxel[1]), Double(voxel[2]), 1)
        return [p.x, p.y, p.z]
    }

    func voxel(for ras: [Double]) -> [Int]? {
        guard ras.isPoint else { return nil }
        let v = inverse * SIMD4(ras[0], ras[1], ras[2], 1)
        let coords = [v.x, v.y, v.z]
        guard zip(coords, shape).allSatisfy({ $0 >= -1e-6 && $0 <= Double($1 - 1) + 1e-6 }) else { return nil }
        let values = coords.map { $0.rounded(.toNearestOrEven) }
        guard zip(values, shape).allSatisfy({ $0 >= 0 && $0 < Double($1) }) else { return nil }
        return values.map { Int($0) }
    }

    // Snaps skin clicks slightly outside the T1 volume (up to 2 voxels) back onto the boundary.
    func clampNearBoundary(_ ras: [Double], tolerance: Double = 2.0) -> [Double]? {
        guard ras.isPoint else { return nil }
        let v = inverse * SIMD4(ras[0], ras[1], ras[2], 1)
        let coords = [v.x, v.y, v.z]
        guard zip(coords, shape).allSatisfy({ $0 >= -tolerance && $0 <= Double($1 - 1) + tolerance }) else { return nil }
        let clamped = zip(coords, shape).map { min(max($0, 0), Double($1 - 1)) }
        let p = affine * SIMD4(clamped[0], clamped[1], clamped[2], 1)
        return [p.x, p.y, p.z]
    }

    func contains(_ points: [GridPoint]) -> Bool {
        points.allSatisfy { voxel(for: $0.ras) != nil }
    }
}

// There are two independent margins: the aspect-fit PNG inside its SwiftUI
// pane, then the anatomical box inside the PNG. Both exclude clicks.
struct SliceProjection: Sendable {
    let plane: SlicePlaneInfo
    let shape: [Int]
    let pixelSize: CGSize
    let fitRect: CGRect

    init?(plane: SlicePlaneInfo, shape: [Int], pixels: CGSize, pane: CGSize) {
        guard plane.box.count == 4, plane.box.allSatisfy(\.isFinite),
              plane.box[2] > 0, plane.box[3] > 0,
              (0...2).contains(plane.xAxis), (0...2).contains(plane.yAxis), plane.xAxis != plane.yAxis,
              shape.count == 3, shape.allSatisfy({ $0 > 0 }), pixels.width > 0, pixels.height > 0,
              pane.width > 0, pane.height > 0 else { return nil }
        self.plane = plane
        self.shape = shape
        pixelSize = pixels
        let scale = min(pane.width / pixels.width, pane.height / pixels.height)
        let w = pixels.width * scale, h = pixels.height * scale
        fitRect = CGRect(x: (pane.width - w) / 2, y: (pane.height - h) / 2, width: w, height: h)
    }

    // Converts a SwiftUI pane click to a T1 voxel, accounting for aspect-fit margins, PNG box, and axis flips.
    func voxel(at point: CGPoint, current: [Int]) -> [Int]? {
        guard current.count == 3, fitRect.contains(point) else { return nil }
        let u = (point.x - fitRect.minX) * pixelSize.width / fitRect.width
        let v = (point.y - fitRect.minY) * pixelSize.height / fitRect.height
        let box = plane.box
        guard u >= box[0], u < box[0] + box[2], v >= box[1], v < box[1] + box[3] else { return nil }
        let nx = shape[plane.xAxis], ny = shape[plane.yAxis]
        let x = min(nx - 1, Int((u - box[0]) * Double(nx) / box[2]))
        let y = min(ny - 1, Int((v - box[1]) * Double(ny) / box[3]))
        var result = current
        result[plane.xAxis] = plane.flipX ? nx - 1 - x : x
        result[plane.yAxis] = ny - 1 - y
        return result
    }

    // Maps a T1 voxel center back to SwiftUI pane coordinates for drawing crosshairs and markers.
    func point(for voxel: [Int]) -> CGPoint? {
        guard voxel.count == 3 else { return nil }
        let nx = shape[plane.xAxis], ny = shape[plane.yAxis]
        let x = plane.flipX ? nx - 1 - voxel[plane.xAxis] : voxel[plane.xAxis]
        let y = ny - 1 - voxel[plane.yAxis]
        let u = plane.box[0] + (Double(x) + 0.5) * plane.box[2] / Double(nx)
        let v = plane.box[1] + (Double(y) + 0.5) * plane.box[3] / Double(ny)
        return CGPoint(x: fitRect.minX + u * fitRect.width / pixelSize.width,
                       y: fitRect.minY + v * fitRect.height / pixelSize.height)
    }
}

struct SliceKey: Equatable, Sendable {
    let map: String
    let threshold: Double
    let vmax: Double
    let voxel: [Int]
    let showLesion: Bool
}

// Validates and decodes the three slice PNGs off the main actor.
struct DecodedSlices: Sendable {
    let info: SlicesResponse
    let images: [CGImage]

    static func load(_ response: SlicesResponse, expected: SliceKey) async throws -> Self {
        try await offMain {
            guard response.ijk == expected.voxel, response.ras.isPoint,
                  (response.key ?? expected.map) == expected.map,
                  abs((response.threshold ?? expected.threshold) - expected.threshold) < 1e-8,
                  abs((response.vmax ?? expected.vmax) - expected.vmax) < 1e-8 else {
                throw PlanningError("Slice position differs from the requested T1 voxel.")
            }
            let images = try response.planes.map { plane -> CGImage in
                try Task.checkCancellation()
                let url = URL(fileURLWithPath: plane.path) as CFURL
                let options = [kCGImageSourceShouldCacheImmediately: true] as CFDictionary
                guard let source = CGImageSourceCreateWithURL(url, nil),
                      let image = CGImageSourceCreateImageAtIndex(source, 0, options) else {
                    throw PlanningError("Could not decode the T1 slice.")
                }
                let size = CGSize(width: image.width, height: image.height)
                guard SliceProjection(plane: plane, shape: response.shape, pixels: size, pane: size) != nil else {
                    throw PlanningError("Invalid slice metadata.")
                }
                return image
            }
            return Self(info: response, images: images)
        }
    }
}

// NSImage is constructed once for a validated image set and kept on the main
// actor. The view body never touches the filesystem or decodes a PNG.
@MainActor
final class SliceFrame {
    let key: SliceKey
    let info: SlicesResponse
    let images: [NSImage]

    init(key: SliceKey, decoded: DecodedSlices) {
        self.key = key
        info = decoded.info
        images = decoded.images.map { NSImage(cgImage: $0, size: CGSize(width: $0.width, height: $0.height)) }
    }
}
