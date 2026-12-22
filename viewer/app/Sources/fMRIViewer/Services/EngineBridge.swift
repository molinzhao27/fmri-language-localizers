// Typed IPC bridge to the Python engine over a persistent JSON-lines worker with CLI fallback.

import Foundation
import os

// Encode the daemon and CLI forms from the same arguments. In particular an
// anatomical session, vertex or threshold must survive a transport fallback.
enum EngineArgument: Encodable, Sendable {
    case text(String), integer(Int), number(Double), vector([Double]), flag(Bool), marks([LandmarkDTO])

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .text(let value): try container.encode(value)
        case .integer(let value): try container.encode(value)
        case .number(let value): try container.encode(value)
        case .vector(let value): try container.encode(value)
        case .flag(let value): try container.encode(value)
        case .marks(let value): try container.encode(value)
        }
    }

    private static func formatDecimal(_ value: Double) -> String {
        guard value.isFinite else { return String(value) }
        var text = String(format: "%.6f", locale: Locale(identifier: "en_US_POSIX"), value)
        if text == "-0.000000" { return "0" }
        while text.last == "0" { text.removeLast() }
        if text.last == "." { text.removeLast() }
        return text
    }

    func cli(key: String) throws -> [String] {
        let flag = "--" + key.replacingOccurrences(of: "_", with: "-")
        switch self {
        case .text(let value): return [flag, value]
        case .integer(let value): return [flag, String(value)]
        case .number(let value): return [flag, Self.formatDecimal(value)]
        case .vector(let values): return [flag] + values.map { Self.formatDecimal($0) }
        case .flag(let enabled):
            if key == "show_lesion" && !enabled { return ["--no-show-lesion"] }
            return enabled ? [flag] : []
        case .marks(let marks): return [flag, String(decoding: try JSONEncoder().encode(marks), as: UTF8.self)]
        }
    }
}

typealias EngineArguments = [String: EngineArgument]

// One engine command, serializable either as a JSON line for the daemon or CLI flags for one-shot runs.
struct EngineRequest: Encodable, Sendable {
    let id: Int
    let cmd: String
    let args: EngineArguments

    func line() throws -> Data {
        var data = try JSONEncoder().encode(self)
        data.append(10)
        return data
    }

    func cli() throws -> [String] {
        if cmd == "ping" { return ["--help"] }
        return try [cmd] + args.sorted(by: { $0.key < $1.key }).flatMap { try $0.value.cli(key: $0.key) }
    }
}

private struct ReplyHeader: Decodable {
    let id: Int
    let ok: Bool
    let error: String?
}

private struct Reply<T: Decodable>: Decodable { let result: T }
private struct Ping: Decodable, Sendable {}

// A single serialized stream keeps Python's working set warm. Waiting tasks
// retain their Swift cancellation state instead of sending stale commands to
// stdin. Picks take priority over not-yet-started slice and landmark requests.
actor EngineWorker {
    private struct Waiter {
        let id: Int
        let priority: Int
        let continuation: CheckedContinuation<Void, any Error>
    }

    private struct ActiveState: Sendable {
        var process: EngineProcess?
        var oneShots: [ObjectIdentifier: EngineProcess] = [:]
        var stopGeneration = 0
        var stopped = false
    }

    private static let slowCommands: Set<String> = ["load", "landmarks", "slices"]

    private var nextID = 0
    private var nextTicket = 0
    private var occupied = false
    private var queue: [Waiter] = []
    private var cliOnly = false
    private let installation: EngineInstallation?
    private let active = OSAllocatedUnfairLock(initialState: ActiveState())

    init(installation: EngineInstallation? = nil) { self.installation = installation }

    // Priority FIFO lock: picks and inspections jump ahead of queued slice and landmark jobs.
    private func acquire(id: Int, cmd: String) async throws {
        guard !active.withLock({ $0.stopped }) else { throw CancellationError() }
        guard occupied else { occupied = true; return }
        let priority = ["pick", "inspect"].contains(cmd) ? 2 : (["slices", "landmarks", "check_landmarks"].contains(cmd) ? 0 : 1)
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                if active.withLock({ $0.stopped }) {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                let index = queue.firstIndex { $0.priority < priority } ?? queue.endIndex
                queue.insert(Waiter(id: id, priority: priority, continuation: continuation), at: index)
            }
        } onCancel: {
            Task { await self.cancelWaiting(id) }
        }
    }

    private func cancelWaiting(_ id: Int) {
        if let index = queue.firstIndex(where: { $0.id == id }) {
            queue.remove(at: index).continuation.resume(throwing: CancellationError())
        }
    }

    private func release() {
        if queue.isEmpty { occupied = false }
        else { queue.removeFirst().continuation.resume() }
    }

    private func checkNotStopped(_ generation: Int) throws {
        let stopped = active.withLock { $0.stopped || $0.stopGeneration != generation }
        if stopped { throw CancellationError() }
    }

    private func clearProcess(_ target: EngineProcess) {
        active.withLock { state in
            if state.process === target { state.process = nil }
        }
    }

    // Synchronously stops and reaps the active daemon and any one-shot helpers.
    // Safe to call from AppState.closeStudy() / applicationWillTerminate before removing study.cache.
    nonisolated func terminateSync(grace: TimeInterval = 0.35) {
        let processes = active.withLock { state -> [EngineProcess] in
            state.stopped = true
            state.stopGeneration += 1
            var list = Array(state.oneShots.values)
            state.oneShots.removeAll()
            if let proc = state.process {
                list.append(proc)
                state.process = nil
            }
            return list
        }
        for proc in processes {
            proc.terminate(synchronous: true, grace: grace)
        }
    }

    func stop() {
        let processes = active.withLock { state -> [EngineProcess] in
            state.stopped = true
            state.stopGeneration += 1
            var list = Array(state.oneShots.values)
            state.oneShots.removeAll()
            if let proc = state.process {
                list.append(proc)
                state.process = nil
            }
            return list
        }
        for proc in processes {
            proc.terminate()
        }
        let waiting = queue
        queue.removeAll()
        for item in waiting { item.continuation.resume(throwing: CancellationError()) }
    }

    // Sends one request line and verifies the reply header ID matches before checking ok/error.
    private func exchange(_ command: EngineRequest, with child: EngineProcess) async throws -> Data {
        let timeout: TimeInterval = command.cmd == "ping" ? 12 : 180
        let cancelDrain: TimeInterval? = Self.slowCommands.contains(command.cmd) ? 0.5 : nil
        let data = try await child.transact(command.line(), timeout: timeout, cancelDrainWindow: cancelDrain)
        guard let header = try? JSONDecoder().decode(ReplyHeader.self, from: data), header.id == command.id else {
            throw TransportError(detail: "Unexpected engine response ID.")
        }
        guard header.ok else {
            let error = header.error ?? "The engine rejected \(command.cmd)."
            if command.cmd == "ping" { throw TransportError(detail: error) }
            throw PlanningError(error)
        }
        return data
    }

    // Runs a command on the warm daemon (spawning and pinging if needed), falling back to one-shot CLI on transport error.
    func run<T: Decodable & Sendable>(_ type: T.Type, _ cmd: String, _ args: EngineArguments = [:]) async throws -> T {
        try Task.checkCancellation()
        let startGeneration = try active.withLock { state -> Int in
            if state.stopped { throw CancellationError() }
            return state.stopGeneration
        }
        nextTicket += 1
        try await acquire(id: nextTicket, cmd: cmd)
        defer { release() }
        try Task.checkCancellation()
        try checkNotStopped(startGeneration)
        let installation = try installation ?? EngineInstallation.cached.get()

        nextID += 1
        var request = EngineRequest(id: nextID, cmd: cmd, args: args)
        if !cliOnly {
            var currentChild: EngineProcess?
            do {
                let existing = active.withLock { $0.process }
                if let existing, existing.isRunning {
                    currentChild = existing
                } else {
                    if let existing {
                        clearProcess(existing)
                        existing.terminate()
                    }
                    try checkNotStopped(startGeneration)
                    let child = try EngineProcess(installation, arguments: ["serve"])
                    let installed = active.withLock { state -> Bool in
                        guard !state.stopped, state.stopGeneration == startGeneration else { return false }
                        state.process = child
                        return true
                    }
                    guard installed else {
                        child.terminate()
                        throw CancellationError()
                    }
                    currentChild = child
                    if cmd != "ping" {
                        _ = try await exchange(EngineRequest(id: nextID, cmd: "ping", args: [:]), with: child)
                        nextID += 1
                        request = EngineRequest(id: nextID, cmd: cmd, args: args)
                    }
                }
                try Task.checkCancellation()
                try checkNotStopped(startGeneration)
                if let child = currentChild {
                    let data = try await exchange(request, with: child)
                    try Task.checkCancellation()
                    try checkNotStopped(startGeneration)
                    if cmd == "ping" { return try JSONDecoder().decode(type, from: Data("{}".utf8)) }
                    return try Self.decode(Reply<T>.self, from: data, cmd: cmd).result
                }
            } catch is CancellationError {
                if let child = currentChild, child.isTerminated {
                    clearProcess(child)
                }
                throw CancellationError()
            } catch let error as TransportError {
                if let child = currentChild {
                    clearProcess(child)
                    child.terminate()
                }
                // Never fall back to oneShot if stop() or terminateSync() interrupted the worker.
                try checkNotStopped(startGeneration)
                // An old CLI need only be probed once. A crashed or slow worker
                // gets a fresh launch on the next request.
                cliOnly = error.detail.contains("invalid choice: 'serve'") || error.detail.contains("unknown command: serve")
                try Task.checkCancellation()
            }
        }
        try checkNotStopped(startGeneration)
        return try await runOneShot(type, installation: installation, request: request)
    }

    // Runs a single command in a fresh Python process tracked by this worker so terminateSync() can reap it.
    nonisolated func runOneShot<T: Decodable & Sendable>(_ type: T.Type, installation: EngineInstallation,
                                                         request: EngineRequest) async throws -> T {
        try Task.checkCancellation()
        if active.withLock({ $0.stopped }) { throw CancellationError() }
        let child = try EngineProcess(installation, arguments: request.cli())
        let key = ObjectIdentifier(child)
        let registered = active.withLock { state -> Bool in
            guard !state.stopped else { return false }
            state.oneShots[key] = child
            return true
        }
        guard registered else {
            child.terminate()
            throw CancellationError()
        }
        defer { active.withLock { _ = $0.oneShots.removeValue(forKey: key) } }
        let bytes = try await child.collect()
        let data = request.cmd == "ping" ? Data("{}".utf8) : bytes
        return try Self.decode(type, from: data, cmd: request.cmd)
    }

    // Runs a single command in a fresh Python process when the daemon is unavailable or bypassed.
    static func oneShot<T: Decodable & Sendable>(_ type: T.Type, installation: EngineInstallation,
                                                 request: EngineRequest) async throws -> T {
        try Task.checkCancellation()
        let child = try EngineProcess(installation, arguments: request.cli())
        let bytes = try await child.collect()
        let data = request.cmd == "ping" ? Data("{}".utf8) : bytes
        return try decode(type, from: data, cmd: request.cmd)
    }

    private static func decode<T: Decodable>(_ type: T.Type, from bytes: Data, cmd: String) throws -> T {
        let decoder = JSONDecoder()
        decoder.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "Infinity",
                                                                        negativeInfinity: "-Infinity", nan: "NaN")
        do {
            return try decoder.decode(type, from: bytes)
        } catch {
            // Older engines may send a result containing only an error field.
            if let object = try? JSONSerialization.jsonObject(with: bytes) as? [String: Any],
               let message = ((object["result"] as? [String: Any]) ?? object)["error"] as? String {
                throw PlanningError(message)
            }
            if case DecodingError.keyNotFound(let key, _) = error {
                throw PlanningError("Missing \(key.stringValue) in the \(cmd) response.")
            }
            throw PlanningError("Invalid \(cmd) response. \(error.localizedDescription)")
        }
    }
}

extension StudyContext {
    var arguments: EngineArguments {
        var result: EngineArguments = ["root": .text(root.path), "subject": .text(id.subject)]
        if let session = id.session, !session.isEmpty { result["anat_session"] = .text(session) }
        return result
    }
}

// High-level async API for every engine command, validating responses against the requested study.
struct EngineBridge: Sendable {
    let worker: EngineWorker
    private let installation: EngineInstallation?

    init(installation: EngineInstallation? = nil) {
        self.installation = installation
        self.worker = EngineWorker(installation: installation)
    }

    func warmUp() async throws {
        do {
            _ = try await worker.run(Ping.self, "ping")
        } catch {
            throw PlanningError("\(error.localizedDescription) Check BRAINSIGHT_PYTHON or run scripts/setup_venv.sh and rebuild.")
        }
    }

    func discover(root: URL) async throws -> DiscoverResponse {
        try await worker.run(DiscoverResponse.self, "discover", ["root": .text(root.path)])
    }

    func load(_ study: StudyContext) async throws -> LoadResponse {
        var args = study.arguments
        args["cache"] = .text(study.cache.path)
        let result = try await worker.run(LoadResponse.self, "load", args)
        guard result.subject == study.id.subject,
              study.id.session == nil || result.anatSession == nil || result.anatSession == study.id.session else {
            throw PlanningError("The engine returned another subject or anatomical session.")
        }
        return result
    }

    func overlay(_ study: StudyContext, key: String, version: String? = nil, cache: URL) async throws -> OverlayResponse {
        var args = study.arguments
        args["map"] = .text(key)
        if let version { args["version"] = .text(version) }
        args["cache"] = .text(cache.path)
        let result = try await worker.run(OverlayResponse.self, "overlay", args)
        let correctUnit = key == "myelin" ? result.kind == "myelin" : result.unit == (key.hasPrefix("rest/") ? "r" : "z")
        guard result.key == key, correctUnit, version == nil || result.version == nil || result.version == version,
              result.max.isFinite, result.defaultThreshold.isFinite else {
            throw PlanningError("The returned overlay does not match \(key).")
        }
        return result
    }

    func inspect(_ study: StudyContext, hemisphere: String, vertex: Int,
                 key: String?, sign: Int) async throws -> Inspection {
        var args = study.arguments
        args["hemisphere"] = .text(hemisphere)
        args["vertex"] = .integer(vertex)
        args["sign"] = .integer(sign)
        if let key { args["map"] = .text(key) }
        let result = try await worker.run(Inspection.self, "inspect", args)
        guard result.hemisphere == hemisphere, result.vertex == vertex, result.ras.isPoint else {
            throw PlanningError("The engine returned a different surface vertex.")
        }
        return result
    }

    // True when a pick with this angle mode asks the engine to resolve the coil angle itself.
    // Only an engine that reports supports_gyrus_alignment knows --angle-mode. An older engine
    // rejects the whole pick on an unknown flag, so it must never receive one.
    static func requestsGyrusAngle(_ study: StudyContext, angleMode: String) -> Bool {
        angleMode == CoilAngleMode.gyrus.rawValue && study.supportsGyrusAlignment
    }

    // The arguments of one pick, for the worker and for the CLI fallback alike. A gyrus request
    // carries angle_mode "gyrus" with angle 0, because the engine chooses the angle. Every other
    // request omits angle_mode, whose default is "manual", and carries the grid's own angle.
    static func pickArguments(_ study: StudyContext, key: String, hit: SurfaceHit? = nil, peakInRegion: String? = nil,
                              threshold: Double, grid: GridSettings = .init(),
                              angleMode: String = "manual") throws -> EngineArguments {
        var args = study.arguments
        args["map"] = .text(key)
        if let peakInRegion {
            args["peak_in_region"] = .text(peakInRegion)
        } else if let hit, hit.ras.isPoint {
            args["ras"] = .vector(hit.ras)
            if let hemisphere = hit.hemisphere { args["hemisphere"] = .text(hemisphere) }
            if let vertex = hit.vertex { args["vertex"] = .integer(vertex) }
        } else {
            throw PlanningError("No point selected.")
        }
        let gyrus = requestsGyrusAngle(study, angleMode: angleMode)
        args["threshold"] = .number(threshold)
        args["size"] = .integer(grid.size)
        args["spacing"] = .number(grid.spacing)
        args["angle"] = .number(gyrus ? 0 : grid.angle)
        if gyrus { args["angle_mode"] = .text(CoilAngleMode.gyrus.rawValue) }
        args["curved"] = .flag(grid.usesCurvature)
        args["trajectory"] = .flag(true)
        return args
    }

    // angleMode is "manual" or "gyrus". In gyrus mode the engine turns the coil handle across the
    // local gyrus in this same call and reports the angle it used as coil_angle.
    func pick(_ study: StudyContext, key: String, hit: SurfaceHit? = nil, peakInRegion: String? = nil,
              threshold: Double, grid: GridSettings = .init(), angleMode: String = "manual") async throws -> PickResponse {
        let args = try Self.pickArguments(study, key: key, hit: hit, peakInRegion: peakInRegion,
                                          threshold: threshold, grid: grid, angleMode: angleMode)
        let result = try await worker.run(PickResponse.self, "pick", args)
        if let expected = study.t1Sha256, let actual = result.t1Sha256, expected != actual {
            throw PlanningError("The source T1 changed. Reload the subject.")
        }
        try result.validate(key: key, size: grid.size, threshold: threshold)
        if Self.requestsGyrusAngle(study, angleMode: angleMode) { try result.validateGyrusReply() }
        return result
    }

    func landmarks(_ study: StudyContext) async throws -> LandmarksResponse {
        try await worker.run(LandmarksResponse.self, "landmarks", study.arguments)
    }

    // Returns the whole check, including hard errors, so its soft warnings are never dropped.
    // The caller reads `blockingErrors`, which matches `validate()`.
    func checkLandmarks(_ study: StudyContext, marks: [LandmarkDTO]) async throws -> LandmarkCheck {
        var args = study.arguments
        args["landmarks"] = .marks(marks)
        return try await worker.run(LandmarkCheck.self, "check_landmarks", args)
    }

    func slices(_ study: StudyContext, key: String, ras: [Double], threshold: Double, vmax: Double,
                showLesion: Bool = true, out: URL) async throws -> SlicesResponse {
        var args = study.arguments
        args["show_lesion"] = .flag(showLesion)
        if !key.isEmpty { args["map"] = .text(key) }
        args["ras"] = .vector(ras)
        args["threshold"] = .number(threshold)
        args["vmax"] = .number(vmax)
        args["out"] = .text(out.path)
        return try await worker.run(SlicesResponse.self, "slices", args)
    }

    // Always export in a fresh interpreter. It must re-read the source hashes,
    // and a long ZIP operation must never block subsequent interactive picks.
    func exportProject(_ study: StudyContext, payload: ExportRequestPayload,
                       out: URL, imagesOnly: Bool) async throws -> ExportResponse {
        let requestURL = study.cache.appendingPathComponent("request-\(UUID().uuidString).json")
        try JSONEncoder().encode(payload).write(to: requestURL, options: .atomic)
        defer { try? FileManager.default.removeItem(at: requestURL) }
        var args = study.arguments
        args["request"] = .text(requestURL.path)
        args["out"] = .text(out.path)
        args["images_only"] = .flag(imagesOnly)
        return try await worker.runOneShot(ExportResponse.self, installation: installation ?? EngineInstallation.cached.get(),
                                           request: EngineRequest(id: 0, cmd: "export", args: args))
    }

    func demo(out: URL) async throws -> DemoResponse {
        try await worker.run(DemoResponse.self, "demo", ["out": .text(out.path)])
    }
}
