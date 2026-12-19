import AppKit
import CryptoKit
import Metal
import SceneKit

private func paletteDigest(_ colors: [UInt32]) -> String {
    let bytes = colors.flatMap { x in [UInt8(x >> 16), UInt8((x >> 8) & 255), UInt8(x & 255)] }
    return SHA256.hash(data: Data(bytes)).map { String(format: "%02x", $0) }.joined()
}

@MainActor
func checkRendering(_ mesh: BinaryMesh, overlay: Data, root: URL) throws {
    // Independently sampled Python payloads, in uncompressed RGB byte order.
    try expect(paletteDigest(SurfacePalette.coldHot) == "cc264071a1355f4c1e7553b94b7a35fc8d5474cc404cee1dbb04e5216c351436",
               "cold_hot palette changed")
    try expect(paletteDigest(SurfacePalette.inferno) == "bc4960759a3947672e8d6a632f78ca3c687f07ec28ad0be51ee455708ed4f2c4",
               "inferno palette changed")
    let bar = SurfacePalette.bar(OverlaySettings())
    try expect(bar[88] == 0xc8c8c8 && bar[167] == 0xc8c8c8 && bar[87] != 0xc8c8c8 && bar[168] != 0xc8c8c8,
               "Incorrect threshold gap")
    guard let device = MTLCreateSystemDefaultDevice() else { throw PlanningError("No Metal device available.") }
    let material = SurfaceGeometry.cortexMaterial()
    try expect(material.lightingModel == .lambert, "Cortex must be matte")
    let surface = SurfaceGeometry(mesh, material: material, name: "test", category: 1)
    let geometry = surface.node.geometry!
    let staticSources = geometry.sources(for: .vertex) + geometry.sources(for: .normal) + geometry.sources(for: .texcoord)
    surface.setTexcoords(overlay)
    let updated = surface.node.geometry!
    try expect(staticSources[0] === updated.sources(for: .vertex).first && staticSources[1] === updated.sources(for: .normal).first &&
               staticSources[2] === updated.sources(for: .texcoord).first && updated.sources(for: .texcoord).count == 2 &&
               geometry.elements.first === updated.elements.first, "Overlay replaced fixed buffers")

    let scene = SCNScene()
    let camera = SCNNode()
    camera.camera = SCNCamera()
    camera.simdPosition = SIMD3(0, 0, 3)
    scene.rootNode.addChildNode(camera)
    // Include a zero-intensity key to disable SceneKit's ambient-only headlight.
    for type in [SCNLight.LightType.ambient, .directional] {
        let node = SCNNode()
        let light = SCNLight()
        light.type = type
        light.intensity = type == .ambient ? 1000 : 0
        node.light = light
        scene.rootNode.addChildNode(node)
    }
    scene.rootNode.addChildNode(surface.node)
    let renderer = SCNRenderer(device: device, options: nil)
    renderer.autoenablesDefaultLighting = false
    renderer.scene = scene
    renderer.pointOfView = camera
    var settings = OverlaySettings()
    func verify(_ expected: UInt32, _ message: String, showLesion: Bool = false) throws {
        SCNTransaction.begin()
        SCNTransaction.disableActions = true
        SurfaceGeometry.update(material, settings: settings, hasOverlay: true, showLesion: showLesion)
        SCNTransaction.commit()
        SCNTransaction.flush()
        let image = renderer.snapshot(atTime: 0, with: CGSize(width: 96, height: 96), antialiasingMode: .none)
        guard let tiff = image.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff) else {
            throw PlanningError("Could not read the Metal snapshot.")
        }
        var pixel = [Int](repeating: 0, count: rep.samplesPerPixel)
        rep.getPixel(&pixel, atX: rep.pixelsWide / 2, y: rep.pixelsHigh / 2)
        let rgb = [Int(expected >> 16), Int((expected >> 8) & 255), Int(expected & 255)]
        try expect(zip(rgb, pixel).allSatisfy { abs($0 - $1) <= 2 }, "\(message) · expected \(rgb), read \(pixel)")
    }

    try verify(0xff5900, "Positive z")
    settings.sign = -1
    try verify(0x0059ff, "Negative z")
    settings.vmax = 20
    try verify(SurfacePalette.coldHot[96], "Scale change")
    settings.threshold = 5
    try verify(0x808080, "Strict threshold")
    settings.mode = .myelin
    settings.vmin = 3
    settings.vmax = 7
    try verify(SurfacePalette.inferno[128], "Inferno")
    try expect(surface.node.geometry === updated, "Display controls rebuilt geometry")
    surface.node.removeFromParentNode()

    // Put all three vertices in the same odd, positive RAS stripe. Use the
    // real flags, missing and partial mask readers rather than a shader mock.
    var triangle = bytes([UInt32(3), 1])
    triangle += bytes([Float(-1), -1, 5.6, 1, -1, 5.6, 0, 1, 5.6])
    triangle += mesh.normals + mesh.indices
    triangle += bytes([Float(0.5), 0.5, 0.5])
    triangle += mesh.labels
    let path = root.appendingPathComponent("stripe.bin")
    try triangle.write(to: path)
    let mask = root.appendingPathComponent("mask.bin")
    try Data([1, 1, 1]).write(to: mask)
    let flags = root.appendingPathComponent("flags.bin")
    let desc = MeshDescriptor(path: path.path, nVerts: 3, nFaces: 1, flagsPath: flags.path, lesionPath: mask.path)
    camera.simdPosition.z = 8.6
    for bit: UInt8 in [0, 1, 2, 4, 7] {
        try Data(repeating: bit, count: 3).write(to: flags)
        let m = try BinaryMesh.load(desc, center: .zero)
        let stripe = SurfaceGeometry(m, material: material, name: "stripe", category: 1)
        stripe.setTexcoords(overlay)
        scene.rootNode.addChildNode(stripe.node)
        let original = stripe.node.geometry!
        try verify(SurfacePalette.lesion, "Lesion overrides shading and activation", showLesion: true)
        let medial = bit & 2 != 0
        settings = OverlaySettings()
        try verify(medial ? 0x808080 : (bit & 1 != 0 ? 0x616161 : 0xff5900), "Task mask \(bit)")
        settings.mode = .rest
        try verify(medial ? 0x808080 : (bit & 4 != 0 ? 0x616161 : 0xff5900), "Rest mask \(bit)")
        settings.hatch = false
        try verify(medial ? 0x808080 : 0xff5900, "Hatch toggle \(bit)")
        settings.mode = .myelin
        settings.vmin = 3
        settings.vmax = 7
        try verify(medial ? 0x808080 : SurfacePalette.inferno[128], "Myelin mask \(bit)")
        try expect(stripe.node.geometry === original, "Hatch changed geometry")
        if bit == 0 {
            let values = root.appendingPathComponent("overlay.bin").path
            stripe.setTexcoords(try m.texcoords(overlayPath: values, noDataPath: mask.path))
            settings = OverlaySettings()
            try verify(0x616161, "No data stripe")
            settings.hatch = false
            try verify(0x808080, "No data gray")
            stripe.setTexcoords(try m.texcoords(overlayPath: values, partialPath: mask.path))
            try verify(0xff5900, "Partial coverage retains its sample")
            settings.hatch = true
            try verify(0x616161, "Partial surface coverage stripe")
        }
        stripe.node.removeFromParentNode()
    }
    print("Metal snapshots passed · both 256-entry palettes, sign, strict threshold, scale, weak, missing, partial and medial masks")
}
