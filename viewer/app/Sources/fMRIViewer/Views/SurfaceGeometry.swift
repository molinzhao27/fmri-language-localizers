// SceneKit mesh wrapper and Metal shader modifiers for cortical overlays and hatching.
import AppKit
import SceneKit

// Immutable mesh buffers. On a map/model change only the second float2
// attribute is replaced. All display controls are material uniforms.
@MainActor
final class SurfaceGeometry {
    let node = SCNNode()
    let mesh: BinaryMesh
    private let fixed: [SCNGeometrySource]
    private let triangles: SCNGeometryElement
    private let material: SCNMaterial

    init(_ mesh: BinaryMesh, material: SCNMaterial, name: String, category: Int) {
        self.mesh = mesh
        self.material = material
        var sources = [
            Self.source(mesh.vertices, semantic: .vertex, count: mesh.vertexCount, components: 3),
            Self.source(mesh.normals, semantic: .normal, count: mesh.vertexCount, components: 3)
        ]
        if !mesh.baseTexcoords.isEmpty {
            sources.append(Self.source(mesh.baseTexcoords, semantic: .texcoord, count: mesh.vertexCount, components: 2))
        }
        fixed = sources
        triangles = SCNGeometryElement(data: mesh.indices, primitiveType: .triangles,
                                       primitiveCount: mesh.faceCount, bytesPerIndex: 4)
        node.name = name
        node.categoryBitMask = category
        setTexcoords(Data(count: mesh.baseTexcoords.count))
    }

    private static func source(_ bytes: Data, semantic: SCNGeometrySource.Semantic,
                               count: Int, components: Int) -> SCNGeometrySource {
        SCNGeometrySource(data: bytes, semantic: semantic, vectorCount: count,
                          usesFloatComponents: true, componentsPerVector: components,
                          bytesPerComponent: 4, dataOffset: 0, dataStride: components * 4)
    }

    // Swap only the overlay value/missing texcoord stream while keeping vertex buffers intact.
    func setTexcoords(_ bytes: Data) {
        var sources = fixed
        if !bytes.isEmpty {
            sources.append(Self.source(bytes, semantic: .texcoord, count: mesh.vertexCount, components: 2))
        }
        let geometry = SCNGeometry(sources: sources, elements: [triangles])
        geometry.firstMaterial = material
        node.geometry = geometry
    }

    // Push display slider and mode changes to the Metal shader as uniforms.
    static func update(_ material: SCNMaterial, settings: OverlaySettings, hasOverlay: Bool,
                       showLesion: Bool = false) {
        material.setValue(Float(showLesion ? 1 : 0), forKey: "uShowLesion")
        material.setValue(Float(settings.threshold), forKey: "uThreshold")
        material.setValue(Float(settings.vmin), forKey: "uVmin")
        material.setValue(Float(settings.vmax), forKey: "uVmax")
        material.setValue(Float(settings.sign), forKey: "uSign")
        material.setValue(Float(settings.mode.rawValue), forKey: "uColorMode")
        material.setValue(Float(settings.hatch ? 1 : 0), forKey: "uShowHatch")
        material.setValue(Float(settings.hatchMM * 0.5), forKey: "uHalfPeriod")
        material.setValue(Float(hasOverlay ? 1 : 0), forKey: "uHasOverlay")
    }

    // Lambert cortex material with per-vertex LUT lookup and 3D diagonal hatching.
    static func cortexMaterial() -> SCNMaterial {
        let material = SCNMaterial()
        material.lightingModel = .lambert
        material.diffuse.contents = NSColor.white
        material.specular.contents = NSColor.black
        material.cullMode = .back
        // texcoords[0] = (sulcal gray, flags: 1=weak task, 2=medial wall, 4=weak rest, 8=lesion);
        // texcoords[1] = (overlay value, missing flag).
        // Evaluate the mask and LUT at vertices, before interpolation, just
        // like the WebGL vertex colors. RAS positions are already in mm.
        material.shaderModifiers = [
            .geometry: """
            #pragma arguments
            float uThreshold;
            float uVmin;
            float uVmax;
            float uSign;
            float uColorMode;
            float uShowHatch;
            float uHalfPeriod;
            float uHasOverlay;
            float uShowLesion;
            #pragma varyings
            float3 cortexColor;
            #pragma body
            constexpr uint coldHot[256] = { \(SurfacePalette.metal(SurfacePalette.coldHot)) };
            constexpr uint inferno[256] = { \(SurfacePalette.metal(SurfacePalette.inferno)) };
            float2 anatomy = _geometry.texcoords[0];
            float2 sample = _geometry.texcoords[1];
            uint flags = uint(anatomy.y);
            float3 color = float3(anatomy.x);
            if (uHasOverlay > 0.5 && (flags & 2u) == 0u) {
                bool myelin = uColorMode == 2.0;
                bool weak = (flags & (uColorMode == 1.0 ? 4u : 1u)) != 0u;
                bool missing = sample.y == 1.0;
                float3 pos = _geometry.position.xyz;
                float stripe = floor((pos.x + pos.y + pos.z) / 1.7320508 / uHalfPeriod);
                float signedVal = sample.x * uSign;
                if (!myelin && uShowHatch > 0.5 && (weak || sample.y > 0.5) && (int(stripe) & 1) != 0) {
                    color = float3(0.38);
                } else if (!missing && (myelin || abs(signedVal) > uThreshold)) {
                    float t = myelin ? (sample.x - uVmin) / max(uVmax - uVmin, 0.0001)
                                     : (signedVal + uVmax) / (2.0 * uVmax);
                    uint k = uint(floor(saturate(t) * 255.0 + 0.5));
                    uint rgb = myelin ? inferno[k] : coldHot[k];
                    color = float3(rgb >> 16u, (rgb >> 8u) & 255u, rgb & 255u) / 255.0;
                }
            }
            if (uShowLesion > 0.5 && (flags & 8u) != 0u) {
                constexpr uint lesion = \(SurfacePalette.lesion)u;
                color = float3(lesion >> 16u, (lesion >> 8u) & 255u, lesion & 255u) / 255.0;
            }
            out.cortexColor = color;
            """,
            .surface: """
            #pragma body
            _surface.diffuse = float4(in.cortexColor, 1.0);
            """,
            // The bundled Three.js renderer writes the lit RGB values directly.
            // Decode once before the Metal sRGB render target encodes them.
            .fragment: """
            #pragma body
            float3 rgb = saturate(_output.color.rgb);
            _output.color.rgb = select(pow((rgb + 0.055) / 1.055, float3(2.4)), rgb / 12.92, rgb <= 0.04045);
            """
        ]
        update(material, settings: OverlaySettings(), hasOverlay: false)
        return material
    }

    // Matte Blinn material for the scalp surface.
    static func skinMaterial() -> SCNMaterial {
        let material = SCNMaterial()
        material.lightingModel = .blinn
        material.diffuse.contents = NSColor(srgbRed: 216.0/255, green: 194.0/255, blue: 178.0/255, alpha: 1)
        material.specular.contents = NSColor(white: 0.06, alpha: 1)
        material.shininess = 0.2
        material.cullMode = .back
        return material
    }
}
