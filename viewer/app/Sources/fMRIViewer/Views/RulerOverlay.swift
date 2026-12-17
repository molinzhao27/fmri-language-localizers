// 2D Core Animation overlay for the straight-line cortical ruler and tick marks.
import AppKit
import QuartzCore
import simd

// Core Animation draws in AppKit points on top of the Metal viewport. Updating
// layers in the camera event avoids a SwiftUI state round trip on every drag.
@MainActor
final class RulerOverlay {
    let layer = CALayer()
    private let halo = CAShapeLayer()
    private let line = CAShapeLayer()
    private let caps = CAShapeLayer()
    private let pill = CALayer()
    private let label = CATextLayer()
    private let font = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .medium)
    private let ink = NSColor(srgbRed: 1.0/15, green: 1.0/15, blue: 1.0/15, alpha: 1).cgColor

    init() {
        layer.name = "RulerOverlay"
        layer.isHidden = true
        layer.masksToBounds = true
        layer.zPosition = 1
        for shape in [halo, line, caps] {
            shape.fillColor = nil
            shape.strokeColor = NSColor.white.cgColor
            layer.addSublayer(shape)
        }
        halo.lineWidth = 2.25
        line.strokeColor = ink
        line.lineWidth = 1
        caps.fillColor = ink
        caps.lineWidth = 1.25
        pill.backgroundColor = NSColor.white.cgColor
        pill.borderColor = NSColor.black.withAlphaComponent(0.2).cgColor
        pill.borderWidth = 0.5
        pill.cornerRadius = 9
        label.alignmentMode = .center
        label.font = font
        label.fontSize = 11
        label.foregroundColor = ink
        pill.addSublayer(label)
        layer.addSublayer(pill)
    }

    // Switch from mm to cm at 50 mm.
    static func text(_ mm: Double) -> String {
        mm < 50 ? String(format: "%.1f mm", mm) : String(format: "%.2f cm", mm / 10)
    }

    // Reproject endpoints and mm tick marks into view points whenever the camera moves.
    func update(_ endpoints: [RulerEndpoint], projection: SurfaceProjection, scale: CGFloat) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        let screen = endpoints.compactMap { projection.project($0.point) }
        guard let a = screen.first, screen.count == endpoints.count else { layer.isHidden = true; return }
        layer.isHidden = false
        layer.frame = projection.bounds
        for shape in [halo, line, caps] {
            shape.frame = layer.bounds
            shape.contentsScale = scale
        }
        let circles = CGMutablePath()
        for p in screen {
            circles.addEllipse(in: CGRect(x: p.x - 2.875, y: p.y - 2.875, width: 5.75, height: 5.75))
        }
        caps.path = circles
        for item in [line, halo, pill] { item.isHidden = screen.count < 2 }
        guard screen.count == 2 else { return }
        let b = screen[1]
        let path = CGMutablePath()
        path.move(to: a)
        path.addLine(to: b)
        let dx = b.x - a.x, dy = b.y - a.y
        let length = hypot(dx, dy)
        let angle = atan2(dy, dx)
        let start = endpoints[0].point, chord = endpoints[1].point - start
        let mm = simd_length(chord)
        // Perspective makes equally spaced millimetres unequal on screen.
        if length > 0, mm > 0, let step = [1, 5, 10].first(where: { Double($0) * length >= 2.5 * mm }) {
            for i in stride(from: step, to: Int(ceil(mm)), by: step) {
                guard let p = projection.project(start + chord * (Double(i) / mm)) else { continue }
                let along = hypot(p.x - a.x, p.y - a.y)
                guard along >= 4, length - along >= 4 else { continue }
                let half: Double = i % 10 == 0 ? 5 : (i % 5 == 0 ? 3.5 : 2)
                let x = -dy * half / length, y = dx * half / length
                path.move(to: CGPoint(x: p.x - x, y: p.y - y))
                path.addLine(to: CGPoint(x: p.x + x, y: p.y + y))
            }
        }
        line.path = path
        halo.path = path
        let text = Self.text(mm)
        pill.contentsScale = scale
        label.contentsScale = scale
        if label.string as? String != text {
            label.string = text
            let size = (text as NSString).size(withAttributes: [.font: font])
            let w = ceil(size.width) + 12
            let h: CGFloat = 18
            let textH = ceil(size.height)
            pill.bounds = CGRect(x: 0, y: 0, width: w, height: h)
            label.frame = CGRect(x: 0, y: floor((h - textH) * 0.5), width: w, height: textH)
        }
        // Keep the distance pill right-side-up and lift it off short segments.
        let tilt = dx < 0 ? angle + .pi : angle
        let lift: Double = length < 88 ? 17 : 0
        pill.position = CGPoint(x: (a.x + b.x) * 0.5 - sin(tilt) * lift,
                                y: (a.y + b.y) * 0.5 + cos(tilt) * lift)
        pill.setAffineTransform(CGAffineTransform(rotationAngle: tilt))
    }
}
