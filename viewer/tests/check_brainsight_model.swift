// Independent, read-only check against the installed Brainsight 2.5 Core Data model.
import CoreData

// The app's custom transformer is unavailable outside its process. Fail if
// any check tries to load or write an archive instead of counting rows.
final class CountOnlyTransformer: ValueTransformer {
    override class func transformedValueClass() -> AnyClass { NSData.self }
    override class func allowsReverseTransformation() -> Bool { true }
    override func transformedValue(_ value: Any?) -> Any? { fatalError("Unexpected archive write") }
    override func reverseTransformedValue(_ value: Any?) -> Any? { fatalError("Unexpected archive read") }
}
ValueTransformer.setValueTransformer(CountOnlyTransformer(),
    forName: NSValueTransformerName("RRSecureUnarchiveFromDataTransformer"))

guard CommandLine.arguments.count == 3 else {
    fatalError("Pass the Brainsight 2.5 .app path and draft folder")
}
let modelPath = URL(fileURLWithPath: CommandLine.arguments[1])
    .appendingPathComponent("Contents/Resources/BSProjectDocument.momd/BSProjectDocument20.mom")
guard let model = NSManagedObjectModel(contentsOf: modelPath), model.entities.count == 73 else {
    fatalError("Expected the 73-entity Brainsight v20 model")
}
let folder = URL(fileURLWithPath: CommandLine.arguments[2])
let url = folder.appendingPathComponent("DRAFT.bsproj")
let options = [NSReadOnlyPersistentStoreOption: true, NSMigratePersistentStoresAutomaticallyOption: false,
               NSInferMappingModelAutomaticallyOption: false]
let metadata = try NSPersistentStoreCoordinator.metadataForPersistentStore(
    ofType: NSSQLiteStoreType, at: url, options: options)
let coord = NSPersistentStoreCoordinator(managedObjectModel: model)
guard model.isConfiguration(withName: nil, compatibleWithStoreMetadata: metadata),
      metadata["com.rogue-research.xcdatamodel-version"] as? Int == 20,
      metadata[NSStoreModelVersionIdentifiersKey] as? [String] == ["BSProjectDocument20"],
      metadata[NSStoreModelVersionHashesKey] as? [String: Data] == model.entityVersionHashesByName else {
    fatalError("Incompatible Brainsight v20 metadata or entity hashes")
}
if #available(macOS 14, *) {
    if let rawChecksum = metadata["NSStoreModelVersionChecksumKey"] {
        guard let checksum = rawChecksum as? String, checksum == model.versionChecksum else {
            fatalError("Incompatible Brainsight v20 version checksum")
        }
    }
}

struct Plan: Decodable {
    struct Overlay: Decodable { let kind: String }
    struct Grid: Decodable { let size: Int }
    struct Point: Decodable { let name: String }
    struct Surface: Decodable {
        let name: String
        let should_blend: Bool
    }
    let overlays: [Overlay]
    let grids: [Grid]
    let targets, landmarks: [Point]
    let reconstructions: [Surface]?
}

let plan = try JSONDecoder().decode(Plan.self, from: Data(contentsOf: folder.appendingPathComponent("plan.json")))
_ = try coord.addPersistentStore(type: .sqlite, at: url, options: options)
let context = NSManagedObjectContext(concurrencyType: .mainQueueConcurrencyType)
context.persistentStoreCoordinator = coord

let rois = plan.overlays.filter { $0.kind == "roi" }.count
let users = plan.overlays.count - rois
let surfaces = plan.reconstructions ?? []
let actors = plan.targets.count + plan.grids.count
let nodes = plan.grids.reduce(0) { $0 + $1.size * $1.size }
let concrete = [
    "Project": 1, "Anatomical": 1, "Overlay": users + rois, "PaintSegmentation": rois,
    "FileReference": 1 + users, "WorldTransform": 1 + users, "DataSetProperty": 1 + users + 2 * rois,
    "LandmarkActor": plan.landmarks.count, "LandmarkProperty": plan.landmarks.count,
    "Trajectory": plan.targets.count, "RectangularGrid": plan.grids.count,
    "RectangularGridNode": nodes, "TargetProperty": actors,
    "Isosurface": surfaces.count, "SurfaceProperty": surfaces.count,
    "Scene": 21 + 3 * surfaces.count + 4 * rois
]

// Compute inherited counts independently from the model. A count request avoids
// loading proprietary transformables and also works for properties without UUIDs.
var expected = Dictionary(uniqueKeysWithValues: model.entitiesByName.keys.map { ($0, 0) })
for (name, count) in concrete {
    guard let entity = model.entitiesByName[name] else { fatalError("Missing entity \(name)") }
    var current: NSEntityDescription? = entity
    while let entry = current, let key = entry.name {
        expected[key, default: 0] += count
        current = entry.superentity
    }
}

func checkCount(_ name: String, _ expectedCount: Int, _ predicate: NSPredicate? = nil) throws {
    let request = NSFetchRequest<NSFetchRequestResult>(entityName: name)
    request.includesSubentities = true
    request.predicate = predicate
    let actual = try context.count(for: request)
    guard actual == expectedCount else {
        fatalError("Expected \(expectedCount) \(name) objects, found \(actual)")
    }
}

for name in expected.keys.sorted() {
    let count = expected[name]!
    try checkCount(name, count)
    if count > 0 || ["TransientSurface", "Reconstruction", "Isosurface", "SurfaceProperty",
                     "Session", "Sample", "AtlasSpace"].contains(name) {
        print(name, count)
    }
}
try checkCount("Overlay", users, NSPredicate(format: "type == 1 AND registrationType == 1"))
try checkCount("Overlay", rois, NSPredicate(format: "type == 4 AND registrationType == 0 AND segmentation != nil"))
try checkCount("PaintSegmentation", rois, NSPredicate(format: "type == 3 AND maskOverlay != nil"))
try checkCount("DataSetProperty", 1 + users + 2 * rois, NSPredicate(
    format: "showVectors == 0 AND vectorKernelStride == 8 AND vectorScaleFactor == 1.0 AND vectorShape == 2"))
try checkCount("TransientSurface", 0)
try checkCount("SurfaceProperty", surfaces.count, NSPredicate(format: "defaultSurface != nil AND stageGroup == nil"))
let families = 7 + surfaces.count
try checkCount("Scene", 21 + 3 * surfaces.count + 4 * rois, NSPredicate(
    format: "rectanglesOperation == 0 AND rectanglesUseAutoRange == YES AND rectanglesLookupTable != nil"))
try checkCount("Scene", 3 * families, NSPredicate(
    format: "hasAnatomical == YES AND hasAllUserOverlays == YES AND hasSomeMaskOverlays == NO " +
            "AND dataSetsWeak.@count == %d AND dataSetsStrong.@count == 0",
    1 + users + rois))
try checkCount("Scene", 3 * surfaces.count, NSPredicate(
    format: "interfaceGroup == %@ AND dimension == 3 AND reconstructionsStrong.@count == 1",
    "scene.interfacegroup.Reconstructions"))
try checkCount("Scene", 4 * rois, NSPredicate(
    format: "hasSomeMaskOverlays == YES AND hasAllUserOverlays == NO " +
            "AND dataSetsWeak.@count == 1 AND dataSetsStrong.@count == 2"))
try checkCount("Scene", families, NSPredicate(
    format: "hasAllTargets == YES AND targetsWeak.@count == %d", actors))
try checkCount("Scene", families, NSPredicate(
    format: "hasAllSubjectLandmarks == YES AND landmarksWeak.@count == %d", plan.landmarks.count))
for surface in surfaces {
    try checkCount("Isosurface", 1, NSPredicate(
        format: "name == %@ AND type == 2 AND dataSet == nil AND defaultProperty != nil " +
                "AND box != nil AND thresholdMin == 0 AND thresholdMax == 0",
        surface.name))
}
print("User overlays", users, "companion masks", rois)
print("v20 schema, 73 entity hashes and all entity counts match")
