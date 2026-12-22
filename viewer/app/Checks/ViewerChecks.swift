import Foundation

@MainActor
func checkExtendedViewer(_ root: URL, source: URL, install: EngineInstallation) async throws {
    let script = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("ViewerFixtures.py")
    let derivatives = root.appendingPathComponent("additional/derivatives")
    let fixture = EngineInstallation(python: install.python, script: script)
    let child = try EngineProcess(fixture, arguments: [source.path, derivatives.path])
    _ = try await child.collect()

    let bridge = EngineBridge(installation: install)
    let state = AppState(bridge: bridge, cache: root.appendingPathComponent("extended"))
    defer { state.closeStudy() }
    state.warmUp(defaultRoots: [derivatives])
    try await settle(state, "load six models")
    guard let study = state.study, let meshes = state.meshes, let left = meshes.cortex["L"],
          let index = left.flags.firstIndex(where: { $0 & 2 == 0 }) else {
        throw PlanningError("Missing extended demo mesh")
    }
    try expect(state.pair?.models == ModelName.order && state.selectedVersion == "block" &&
               state.overlay?.info.version == "block", "Wrong model order or default")
    state.inspect(side: "L", vertex: index)
    try await settle(state, "all model values")
    guard let readout = state.readout, let ratio = readout.myelin else { throw PlanningError("Missing myelin value") }
    try expect(readout.values.map(\.version) == ModelName.order && readout.weakSignal && !readout.medialWall,
               "Inspection flags and available models")
    try expect(readout.values.first?.value == 5.5 && readout.values[2].value == -2.75, "Known task values")

    let key = "production/sprod_gt_evsem"
    try expect(state.loaded?.lesion?.source == "reviewed" && state.showLesionOverlay &&
               left.lesionMask?.contains(1) == true && meshes.cortex["R"]?.lesionMask?.contains(1) == false,
               "Reviewed lesion projection in scanner RAS")
    let ras = [-48.0, -2.0, 26.0]
    let pick = try await bridge.pick(study, key: key, hit: SurfaceHit(ras: ras), threshold: 3.1)
    try expect(pick.inLesion == true && pick.distanceToLesionMm == 0 && pick.gridPoints.first?.inLesion == true,
               "Reviewed lesion pick and centre node")
    let shown = try await bridge.slices(study, key: key, ras: ras, threshold: 3.1, vmax: 10, showLesion: true, out: root)
    let hidden = try await bridge.slices(study, key: key, ras: ras, threshold: 3.1, vmax: 10, showLesion: false, out: root)
    for (a, b) in zip(shown.planes, hidden.planes) {
        try expect(!FileManager.default.contentsEqual(atPath: a.path, andPath: b.path), "Lesion slice toggle")
    }
    state.showLesionOverlay = false
    try expect(!SceneSnapshot(state, meshes: meshes).showLesion, "Lesion visibility in SceneKit snapshot")
    print("Reviewed lesion, hemisphere masks, proximity and three-plane toggle passed")
    state.swapConditions()
    try expect(state.readout?.values.first?.value == -5.5 && state.readout?.values[2].value == 2.75 &&
               state.readout?.myelin == ratio && state.planningKey == nil, "Live sign flip")
    let reverse = try await bridge.inspect(study, hemisphere: "L", vertex: index, key: key, sign: -1)
    try expect(reverse.values == state.readout?.values, "Immediate sign disagrees with engine")
    state.selectCondition("sprod", first: true)
    try expect(state.conditionB == "evsem" && state.sign == 1 && state.running.isEmpty, "Same-side choice did not swap")
    state.setThreshold(4.2)
    state.setVmax(12.5)
    for model in ModelName.order {
        state.selectVersion(model)
        try await settle(state, "model \(model)")
        try expect(state.overlay?.info.version == model && state.meshes?.id == meshes.id &&
                   state.threshold == 4.2 && state.vmax == 12.5, "Model changed sliders or meshes")
        let value = state.overlay?.value(hemisphere: "L", vertex: index)
        let expected = readout.values.first { $0.version == model }?.value
        try expect(value == expected, "Surface and inspection disagree for \(model)")
        if model == "surface" {
            try expect(state.overlay?.info.partialL != nil && value == 4.25, "Finite partial coverage was discarded")
        }
        try expect((state.planningKey == key) == ["block", "blockVolume"].contains(model), "Planning model mismatch")
    }

    state.selectCondition("fix", first: false)
    try await settle(state, "sparse model pair")
    try expect(state.pair?.models == ["surface"] && state.selectedVersion == "surface" &&
               state.readout?.values.first?.value == -3.25 && state.planningKey == nil, "Invalid pair retained unavailable model")
    state.selectCondition("evsem", first: true)
    try await settle(state, "repair missing pair")
    try expect(state.conditionB == "sprod" && state.sign == -1 && state.readout?.values.first?.value == -5.5,
               "Unfitted combination was not repaired")

    state.selectTask("myelin")
    try await settle(state, "myelin overlay")
    try expect(state.mode == .myelin && state.overlay?.info.kind == "myelin" && state.selectedVersion == nil &&
               !state.overlaySettings.hatch && state.planningKey == nil && state.readout?.values.isEmpty == true &&
               state.readout?.weakSignal == false, "Myelin inherited task settings")
    try expect(state.overlaySettings.vmin == 0.71 && state.overlaySettings.vmax == 1.39 &&
               state.overlay?.value(hemisphere: "L", vertex: index) == ratio, "Myelin range or sample")
    state.selectTask("rest")
    try await settle(state, "rest after myelin")
    try expect(state.mode == .rest && state.threshold == 0.25 && state.vmax == 0.8 && state.showHatch &&
               state.readout?.weakSignal == false && state.readout?.myelin == ratio, "Rest flags and range")
    if let medial = left.flags.firstIndex(where: { $0 & 2 != 0 }) {
        state.setMeasuring(true)
        state.measure(MeshIntersection(t: 1, face: 0, point: .zero, vertex: medial), side: "L")
        try expect(state.endpoints.isEmpty, "Ruler accepted medial wall")
    }
    print("Six models, sparse contrasts, live and engine signs, task/rest flags, partial runs and myelin passed")
    state.setMeasuring(false)
    state.selectContrast(key)
    try await settle(state, "hosted model controls")
    try await checkOverlayMenus(state)
    await bridge.worker.stop()
}
