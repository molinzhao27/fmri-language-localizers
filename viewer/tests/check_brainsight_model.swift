// Read-only check against an installed Brainsight 2.3.12 Core Data model.
// This checks entity counts and schema compatibility independently of the Python writer.
import CoreData

guard CommandLine.arguments.count == 3 else {
    fatalError("Pass the 2.3.12 Brainsight.app path and draft folder")
}
let modelPath = URL(fileURLWithPath: CommandLine.arguments[1])
    .appendingPathComponent("Contents/Resources/BSProjectDocument.momd/BSProjectDocument17.mom")
guard let model = NSManagedObjectModel(contentsOf: modelPath) else {
    fatalError("Model version 17 is missing")
}
let folder = URL(fileURLWithPath: CommandLine.arguments[2])
let url = folder.appendingPathComponent("DRAFT.bsproj")
let options = [NSReadOnlyPersistentStoreOption: true]
let metadata = try NSPersistentStoreCoordinator.metadataForPersistentStore(
    ofType: NSSQLiteStoreType, at: url, options: options)
guard model.isConfiguration(withName: nil, compatibleWithStoreMetadata: metadata) else {
    fatalError("Incompatible project")
}
struct Plan: Decodable {
    struct Overlay: Decodable { let kind: String }
    struct Grid: Decodable { let size: Int }
    struct Point: Decodable { let name: String }
    let overlays: [Overlay]
    let grids: [Grid]
    let targets, landmarks: [Point]
}
let plan = try JSONDecoder().decode(Plan.self, from: Data(contentsOf: folder.appendingPathComponent("plan.json")))
let coord = NSPersistentStoreCoordinator(managedObjectModel: model)
_ = try coord.addPersistentStore(type: .sqlite, at: url, options: options)
let context = NSManagedObjectContext(concurrencyType: .mainQueueConcurrencyType)
context.persistentStoreCoordinator = coord
let rois = plan.overlays.filter { $0.kind == "roi" }.count
let expected = ["Project": 1, "Anatomical": 1, "Overlay": plan.overlays.count - rois,
                "PaintSegmentation": rois, "TargetActor": plan.targets.count + plan.grids.count,
                "RectangularGrid": plan.grids.count,
                "RectangularGridNode": plan.grids.reduce(0) { $0 + $1.size * $1.size },
                "LandmarkActor": plan.landmarks.count, "Session": 0]
for name in expected.keys.sorted() {
    let request = NSFetchRequest<NSDictionary>(entityName: name)
    request.resultType = .dictionaryResultType
    request.propertiesToFetch = ["uuid"]
    let count = try context.fetch(request).count
    print(name, count)
    guard count == expected[name] else { fatalError("Unexpected entity count") }
}
print("v17 schema and entity counts match")
