// Orbit camera math for projecting 3D RAS points and casting picking rays.

import Foundation
import simd

// The renderer, ruler, pin selection and picking all use this same vertical-FOV
// camera. Points are in local AppKit coordinates, with y increasing upwards.
struct SurfaceProjection: Sendable {
    static let fov = 30.0
    static let near = 1.0
    static let far = 5000.0
    static let halfTangent = tan(fov * .pi / 360)

    let bounds: CGRect
    let origin: SIMD3<Double>
    let right: SIMD3<Double>
    let up: SIMD3<Double>
    let back: SIMD3<Double>
    let focalLength: Double

    // Builds an orthonormal camera frame orbiting target at spherical angles (yaw, pitch).
    init(target: SIMD3<Double>, distance: Double, yaw: Double, pitch: Double, bounds: CGRect) {
        self.bounds = bounds
        let cp = cos(pitch), sy = sin(yaw), cy = cos(yaw)
        back = SIMD3(cp * cy, cp * sy, sin(pitch))
        right = SIMD3(-sy, cy, 0)
        up = simd_cross(back, right)
        origin = target + back * distance
        focalLength = max(1, bounds.height) / (2 * Self.halfTangent)
    }

    var transform: simd_float4x4 {
        simd_float4x4(SIMD4(SIMD3<Float>(right), 0), SIMD4(SIMD3<Float>(up), 0),
                      SIMD4(SIMD3<Float>(back), 0), SIMD4(SIMD3<Float>(origin), 1))
    }

    // Unprojects a local AppKit view point into a world-space picking ray.
    func ray(at point: CGPoint) -> SurfaceRay {
        let x = (point.x - bounds.midX) / focalLength
        let y = (point.y - bounds.midY) / focalLength
        let d = x * right + y * up - back
        // SceneKit clips against camera-space planes, not spheres around the eye.
        let length = simd_length(d)
        return SurfaceRay(origin: origin, direction: d, minimum: Self.near * length, maximum: Self.far * length)
    }

    // Projects a 3D RAS point to local AppKit view coordinates, returning nil if outside [near, far].
    func project(_ point: SIMD3<Double>) -> CGPoint? {
        let delta = point - origin
        let depth = -simd_dot(delta, back)
        guard depth >= Self.near && depth <= Self.far else { return nil }
        let scale = focalLength / depth
        return CGPoint(x: bounds.midX + simd_dot(delta, right) * scale,
                       y: bounds.midY + simd_dot(delta, up) * scale)
    }
}
