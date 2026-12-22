// Locates the Python pipeline worker, manages child processes, and handles JSON-line IPC.

import Darwin
import Foundation
import os

// MARK: - Installation Discovery

public struct WorkerInstallation: Sendable {
    public let python: URL
    public let script: URL

    public static func resolve() throws -> Self {
        let env = ProcessInfo.processInfo.environment
        let fm = FileManager.default
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)

        var roots: [URL] = []
        if let resources = Bundle.main.resourceURL {
            roots.append(resources)
        }
        if let root = env["FMRIPIPELINE_ROOT"], !root.isEmpty {
            roots.append(URL(fileURLWithPath: (root as NSString).expandingTildeInPath))
        }
        var dir = Bundle.main.executableURL?.deletingLastPathComponent() ?? cwd
        for _ in 0..<8 {
            roots.append(dir)
            dir.deleteLastPathComponent()
        }
        roots.append(contentsOf: [cwd, cwd.deletingLastPathComponent(), cwd.deletingLastPathComponent().deletingLastPathComponent()])

        // Locate engine/worker.py either directly under a root or under pipeline/engine/worker.py
        let candidates = ["engine/worker.py", "pipeline/engine/worker.py"]
        var foundScript: URL?
        var pipelineRoot: URL?
        outer: for root in roots {
            for rel in candidates {
                let scriptURL = root.appendingPathComponent(rel)
                if fm.fileExists(atPath: scriptURL.path) {
                    foundScript = scriptURL.standardizedFileURL
                    pipelineRoot = scriptURL.deletingLastPathComponent().deletingLastPathComponent().standardizedFileURL
                    break outer
                }
            }
        }
        guard let script = foundScript, let pRoot = pipelineRoot else {
            throw WorkerError(
                code: "ENGINE_NOT_FOUND",
                message: "Could not locate pipeline/engine/worker.py.",
                detail: "Rebuild fMRIPipeline.app or set FMRIPIPELINE_ROOT."
            )
        }

        if let override = env["FMRIPIPELINE_PYTHON"], !override.isEmpty {
            let expanded = (override as NSString).expandingTildeInPath
            guard fm.isExecutableFile(atPath: expanded) else {
                throw WorkerError(
                    code: "PYTHON_NOT_FOUND",
                    message: "FMRIPIPELINE_PYTHON is not executable at \(expanded)."
                )
            }
            return Self(python: URL(fileURLWithPath: expanded), script: script)
        }

        var pythonCandidates: [String] = []
        if let pinned = Bundle.main.object(forInfoDictionaryKey: "FMRIPipelinePythonPath") as? String, !pinned.isEmpty {
            pythonCandidates.append((pinned as NSString).expandingTildeInPath)
        }
        // Checkout pipeline/.venv/bin/python and sibling viewer/.venv/bin/python
        pythonCandidates.append(pRoot.appendingPathComponent(".venv/bin/python").path)
        let repoRoot = pRoot.deletingLastPathComponent()
        pythonCandidates.append(repoRoot.appendingPathComponent("pipeline/.venv/bin/python").path)
        pythonCandidates.append(repoRoot.appendingPathComponent("viewer/.venv/bin/python").path)
        for root in roots {
            pythonCandidates.append(root.appendingPathComponent(".venv/bin/python").path)
            pythonCandidates.append(root.appendingPathComponent("pipeline/.venv/bin/python").path)
            pythonCandidates.append(root.appendingPathComponent("viewer/.venv/bin/python").path)
        }
        pythonCandidates.append(contentsOf: [
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3",
            "/usr/bin/python3",
        ])

        guard let pythonPath = pythonCandidates.first(where: { fm.isExecutableFile(atPath: $0) }) else {
            throw WorkerError(
                code: "PYTHON_NOT_FOUND",
                message: "Could not find a Python 3 interpreter.",
                detail: "Run pipeline/scripts/setup_venv.sh or set FMRIPIPELINE_PYTHON."
            )
        }
        // Preserve the venv symlink rather than resolving it to the base interpreter.
        return Self(python: URL(fileURLWithPath: pythonPath), script: script)
    }

    public var environment: [String: String] {
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPYCACHEPREFIX"] = NSHomeDirectory() + "/Library/Caches/fMRIPipeline/pycache"
        env["PATH"] = [env["PATH"], "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"]
            .compactMap { $0 }
            .joined(separator: ":")
        env["PYTHONPATH"] = [script.deletingLastPathComponent().path, env["PYTHONPATH"]]
            .compactMap { $0 }
            .joined(separator: ":")
        return env
    }
}

// MARK: - Transport Helpers

private struct TransportError: Error, Sendable {
    let detail: String
}

private func workerStderrMessage(stderr: Data, fallback: String) -> String {
    let lines = String(decoding: stderr, as: UTF8.self)
        .split(whereSeparator: \.isNewline)
        .map { $0.trimmingCharacters(in: .whitespaces) }
        .filter { !$0.isEmpty }
    let selected = lines.last(where: { $0.hasPrefix("Error:") }) ?? lines.last ?? fallback
    return selected.hasPrefix("Error: ") ? String(selected.dropFirst(7)) : selected
}

private func blockingIO<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
    try await withCheckedThrowingContinuation { continuation in
        DispatchQueue.global(qos: .userInitiated).async {
            continuation.resume(with: Result { try work() })
        }
    }
}

// MARK: - Subprocess Wrapper

final class WorkerProcess: Sendable {
    private struct Lifecycle: Sendable {
        var launched = false
        var pid: pid_t = 0
        var terminated = false
        var reapingStarted = false
        var inputClosed = false
        var outputClosed = false
        var activeWrites = 0
        var activeReads = 0
    }

    private let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private let stderrTail = OSAllocatedUnfairLock(initialState: Data())
    private let readBuffer = OSAllocatedUnfairLock(initialState: Data())
    private let lifecycle = OSAllocatedUnfairLock(initialState: Lifecycle())
    private let exited = DispatchGroup()
    private let errorsFinished = DispatchGroup()

    var isRunning: Bool { process.isRunning }
    var isTerminated: Bool { lifecycle.withLock { $0.terminated } }
    var pid: pid_t { lifecycle.withLock { $0.pid } }

    init(_ installation: WorkerInstallation, arguments: [String] = ["serve"]) throws {
        let errors = Pipe()
        process.executableURL = installation.python
        process.arguments = ["-u", installation.script.path] + arguments
        process.environment = installation.environment
        process.standardInput = input
        process.standardOutput = output
        process.standardError = errors

        _ = fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)

        exited.enter()
        let exitedGroup = exited
        process.terminationHandler = { _ in exitedGroup.leave() }

        do {
            try process.run()
        } catch {
            process.terminationHandler = nil
            exitedGroup.leave()
            throw WorkerError(code: "SPAWN_ERROR", message: "Failed to launch worker process.", detail: error.localizedDescription)
        }

        lifecycle.withLock { state in
            state.launched = true
            state.pid = process.processIdentifier
        }

        errorsFinished.enter()
        DispatchQueue.global(qos: .utility).async { [stderrTail, errorsFinished] in
            defer {
                try? errors.fileHandleForReading.close()
                errorsFinished.leave()
            }
            while let bytes = try? errors.fileHandleForReading.read(upToCount: 8192), !bytes.isEmpty {
                stderrTail.withLock { tail in
                    tail.append(bytes)
                    if tail.count > 8192 {
                        tail.removeFirst(tail.count - 8192)
                    }
                }
            }
        }
    }

    deinit {
        terminate(synchronous: false)
    }

    func terminate(synchronous: Bool = false, grace: TimeInterval = 0.4) {
        let action = lifecycle.withLock { state -> (launched: Bool, pid: pid_t, closeIn: Bool, startAsyncReap: Bool) in
            state.terminated = true
            var closeIn = false
            if state.activeWrites == 0 && !state.inputClosed {
                state.inputClosed = true
                closeIn = true
            }
            var startAsyncReap = false
            if state.launched && !synchronous && !state.reapingStarted {
                state.reapingStarted = true
                startAsyncReap = true
            }
            return (state.launched, state.pid, closeIn, startAsyncReap)
        }
        if action.closeIn {
            try? input.fileHandleForWriting.close()
        }
        guard action.launched else {
            Self.closePipesIfIdle(lifecycle: lifecycle, input: input, output: output)
            return
        }
        if !process.isRunning {
            if synchronous {
                _ = exited.wait(timeout: .now() + 0.5)
            }
            Self.closePipesIfIdle(lifecycle: lifecycle, input: input, output: output)
            return
        }
        Self.signalTree(pid: action.pid, signal: SIGTERM)
        if process.isRunning {
            process.terminate()
        }
        let proc = process
        let pid = action.pid
        let lc = lifecycle
        let grp = exited
        let inp = input
        let out = output
        if synchronous {
            Self.escalateAndReap(process: proc, pid: pid, grace: grace, exited: grp, lifecycle: lc, input: inp, output: out)
        } else if action.startAsyncReap {
            DispatchQueue.global(qos: .utility).async {
                Self.escalateAndReap(process: proc, pid: pid, grace: grace, exited: grp, lifecycle: lc, input: inp, output: out)
            }
        }
    }

    private static func signalTree(pid: pid_t, signal: Int32, depth: Int = 0) {
        guard pid > 0, depth < 4 else { return }
        let pgid = getpgid(pid)
        if depth == 0 && pgid == pid && pgid != getpgrp() {
            _ = Darwin.kill(-pid, signal)
            return
        }
        var children = [pid_t](repeating: 0, count: 64)
        let count = proc_listchildpids(pid, &children, Int32(children.count * MemoryLayout<pid_t>.stride))
        if count > 0 {
            for child in children.prefix(min(Int(count), children.count)) where child > 0 {
                signalTree(pid: child, signal: signal, depth: depth + 1)
            }
        }
        _ = Darwin.kill(pid, signal)
    }

    private static func escalateAndReap(
        process: Process,
        pid: pid_t,
        grace: TimeInterval,
        exited: DispatchGroup,
        lifecycle: OSAllocatedUnfairLock<Lifecycle>,
        input: Pipe,
        output: Pipe
    ) {
        if exited.wait(timeout: .now() + max(0, grace)) == .timedOut, process.isRunning {
            signalTree(pid: pid, signal: SIGKILL)
            _ = exited.wait(timeout: .now() + 2.0)
        }
        closePipesIfIdle(lifecycle: lifecycle, input: input, output: output)
    }

    private static func closePipesIfIdle(lifecycle: OSAllocatedUnfairLock<Lifecycle>, input: Pipe, output: Pipe) {
        let (closeIn, closeOut) = lifecycle.withLock { state -> (Bool, Bool) in
            var ci = false, co = false
            if state.activeWrites == 0 && !state.inputClosed { state.inputClosed = true; ci = true }
            if state.activeReads == 0 && !state.outputClosed { state.outputClosed = true; co = true }
            return (ci, co)
        }
        if closeIn { try? input.fileHandleForWriting.close() }
        if closeOut { try? output.fileHandleForReading.close() }
    }

    private func beginWrite() -> Bool {
        lifecycle.withLock { state in
            guard state.launched, !state.terminated, !state.inputClosed else { return false }
            state.activeWrites += 1
            return true
        }
    }

    private func endWrite() {
        let shouldClose = lifecycle.withLock { state -> Bool in
            state.activeWrites -= 1
            if state.terminated && state.activeWrites == 0 && !state.inputClosed {
                state.inputClosed = true
                return true
            }
            return false
        }
        if shouldClose { try? input.fileHandleForWriting.close() }
    }

    private func beginRead() -> Bool {
        lifecycle.withLock { state in
            guard state.launched, !state.terminated, !state.outputClosed else { return false }
            state.activeReads += 1
            return true
        }
    }

    private func endRead() {
        let shouldClose = lifecycle.withLock { state -> Bool in
            state.activeReads -= 1
            if state.terminated && state.activeReads == 0 && !state.outputClosed {
                state.outputClosed = true
                return true
            }
            return false
        }
        if shouldClose { try? output.fileHandleForReading.close() }
    }

    // Sends one JSON line, streams intermediate progress/log events via onEvent, and returns the final response line.
    func transact(
        _ line: Data,
        requestId: String,
        timeout: TimeInterval,
        terminateOnCancel: Bool = true,
        cancelDrainWindow: TimeInterval? = 0.2,
        onEvent: (@Sendable (WorkerEvent) -> Void)? = nil
    ) async throws -> Data {
        struct CancelState: Sendable {
            var isCanceled = false
            var deadline: TimeInterval? = nil
        }
        let cancelState = OSAllocatedUnfairLock<CancelState>(initialState: CancelState())
        let markCanceled: @Sendable () -> Void = {
            let target = cancelDrainWindow.map { ProcessInfo.processInfo.systemUptime + $0 }
            cancelState.withLock { state in
                state.isCanceled = true
                if state.deadline == nil {
                    state.deadline = target
                }
            }
        }
        return try await withTaskCancellationHandler {
            if Task.isCancelled {
                markCanceled()
                if terminateOnCancel {
                    self.terminate()
                }
            }
            return try await blockingIO { [self] in
                guard beginWrite() else {
                    if cancelState.withLock({ $0.isCanceled }) {
                        throw CancellationError()
                    }
                    throw TransportError(detail: "Worker process is not running.")
                }
                do {
                    try input.fileHandleForWriting.write(contentsOf: line)
                    endWrite()
                } catch {
                    endWrite()
                    if cancelState.withLock({ $0.isCanceled }) {
                        throw CancellationError()
                    }
                    throw TransportError(detail: error.localizedDescription)
                }

                guard beginRead() else {
                    if cancelState.withLock({ $0.isCanceled }) {
                        throw CancellationError()
                    }
                    throw TransportError(detail: "Worker process is not running.")
                }
                defer { endRead() }

                var buffer = readBuffer.withLock { current -> Data in
                    defer { current.removeAll(keepingCapacity: false) }
                    return current
                }
                defer {
                    let remaining = buffer
                    readBuffer.withLock { $0 = remaining }
                }

                do {
                    let deadline = ProcessInfo.processInfo.systemUptime + timeout
                    let fd = output.fileHandleForReading.fileDescriptor
                    var descriptor = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                    var chunk = [UInt8](repeating: 0, count: 16384)
                    let decoder = JSONDecoder()

                    while true {
                        while let rawLine = Self.takeNextLine(&buffer) {
                            if let probe = try? decoder.decode(LineProbe.self, from: rawLine) {
                                if probe.ready == true && probe.ok == nil && probe.event == nil {
                                    continue
                                }
                                if probe.event != nil {
                                    if let ev = try? decoder.decode(WorkerEvent.self, from: rawLine) {
                                        onEvent?(ev)
                                    }
                                    continue
                                }
                                if probe.ok != nil {
                                    if let lineId = probe.id, lineId != requestId {
                                        continue
                                    }
                                    // Response line is fully drained; respect cancellation without killing a shared worker.
                                    if cancelState.withLock({ $0.isCanceled }) {
                                        throw CancellationError()
                                    }
                                    return rawLine
                                }
                            }
                            // Unrecognized non-empty line; if it contains "ok" fall through, else ignore noise.
                            if let s = String(data: rawLine, encoding: .utf8), s.contains("\"ok\"") {
                                if cancelState.withLock({ $0.isCanceled }) {
                                    throw CancellationError()
                                }
                                return rawLine
                            }
                        }

                        guard buffer.count < 64 * 1024 * 1024 else {
                            self.terminate()
                            throw TransportError(detail: "Worker response exceeds 64 MB size limit.")
                        }

                        let now = ProcessInfo.processInfo.systemUptime
                        let cState = cancelState.withLock { $0 }
                        let effectiveDeadline = cState.deadline.map { min(deadline, $0) } ?? deadline
                        let remaining = effectiveDeadline - now
                        if remaining <= 0 {
                            self.terminate()
                            if cState.isCanceled {
                                throw CancellationError()
                            }
                            throw TransportError(detail: "Worker request timed out.")
                        }

                        let slice = min(remaining, 0.1)
                        let waitMS = Int32(min(max(ceil(slice * 1000), 1), Double(Int32.max - 1)))
                        let ready = poll(&descriptor, 1, waitMS)
                        if ready < 0 && errno == EINTR { continue }
                        if ready == 0 { continue }
                        guard ready > 0 else {
                            throw TransportError(detail: "Worker pipe poll failed.")
                        }
                        let count = Darwin.read(fd, &chunk, chunk.count)
                        if count < 0 && errno == EINTR { continue }
                        guard count > 0 else {
                            if cancelState.withLock({ $0.isCanceled }) {
                                throw CancellationError()
                            }
                            _ = errorsFinished.wait(timeout: .now() + 0.25)
                            throw TransportError(
                                detail: workerStderrMessage(
                                    stderr: stderrTail.withLock { $0 },
                                    fallback: "Worker process exited unexpectedly."
                                )
                            )
                        }
                        buffer.append(contentsOf: chunk.prefix(count))
                    }
                } catch is CancellationError {
                    throw CancellationError()
                } catch let error as TransportError {
                    throw error
                } catch {
                    throw TransportError(detail: error.localizedDescription)
                }
            }
        } onCancel: {
            markCanceled()
            if terminateOnCancel {
                self.terminate()
            }
        }
    }

    private static func takeNextLine(_ buffer: inout Data) -> Data? {
        while let end = buffer.firstIndex(of: 10) {
            let line = Data(buffer[buffer.startIndex..<end])
            buffer.removeSubrange(buffer.startIndex...end)
            if line.isEmpty { continue }
            return line
        }
        return nil
    }

    private struct LineProbe: Decodable {
        let id: String?
        let ok: Bool?
        let event: String?
        let ready: Bool?
    }
}

// MARK: - Wire Envelopes

private struct WorkerRequest<P: Encodable & Sendable>: Encodable, Sendable {
    let id: String
    let cmd: String
    let params: P
}

private struct WorkerResponse<R: Decodable & Sendable>: Decodable, Sendable {
    let id: String?
    let ok: Bool
    let result: R?
    let error: WorkerError?
}

private struct EmptyParams: Encodable, Sendable {}

// MARK: - Actor Client

public actor WorkerClient {
    private struct PersistentWaiter {
        let id: UUID
        let continuation: CheckedContinuation<Void, Error>
    }

    private var installation: WorkerInstallation?
    private var persistentProcess: WorkerProcess?
    private var isolatedProcesses: [String: WorkerProcess] = [:]
    private var nextRequestNumber: Int = 0
    private var isBusy: Bool = false
    private var waiters: [PersistentWaiter] = []

    public init() {}

    internal var persistentProcessPid: pid_t? {
        guard let proc = persistentProcess, proc.isRunning, !proc.isTerminated else { return nil }
        return proc.pid
    }

    private func acquirePersistentGate() async throws {
        try Task.checkCancellation()
        if !isBusy {
            isBusy = true
            return
        }
        let waiterId = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                if !isBusy {
                    isBusy = true
                    continuation.resume()
                    return
                }
                waiters.append(PersistentWaiter(id: waiterId, continuation: continuation))
            }
        } onCancel: {
            Task {
                await self.cancelPersistentWaiter(id: waiterId)
            }
        }
    }

    private func cancelPersistentWaiter(id: UUID) {
        if let index = waiters.firstIndex(where: { $0.id == id }) {
            let waiter = waiters.remove(at: index)
            waiter.continuation.resume(throwing: CancellationError())
        }
    }

    private func releasePersistentGate() {
        if !waiters.isEmpty {
            let next = waiters.removeFirst()
            next.continuation.resume()
        } else {
            isBusy = false
        }
    }

    private func resolveInstallation() throws -> WorkerInstallation {
        if let existing = installation {
            return existing
        }
        let resolved = try WorkerInstallation.resolve()
        installation = resolved
        return resolved
    }

    private func ensurePersistentProcess() throws -> WorkerProcess {
        if let proc = persistentProcess, proc.isRunning, !proc.isTerminated {
            return proc
        }
        persistentProcess?.terminate()
        let inst = try resolveInstallation()
        let proc = try WorkerProcess(inst, arguments: ["serve"])
        persistentProcess = proc
        return proc
    }

    private func allocateRequestId() -> String {
        nextRequestNumber += 1
        return "req-\(nextRequestNumber)"
    }

    public func shutdown() {
        let pending = waiters
        waiters.removeAll()
        for waiter in pending {
            waiter.continuation.resume(throwing: CancellationError())
        }
        persistentProcess?.terminate(synchronous: true, grace: 0.3)
        persistentProcess = nil
        for (_, proc) in isolatedProcesses {
            proc.terminate(synchronous: true, grace: 0.3)
        }
        isolatedProcesses.removeAll()
    }

    // Executes a command on either the persistent worker (strictly serialized via FIFO gate,
    // with automatic retry on pipe EOF) or a dedicated isolated worker subprocess
    // (for long-running / cancellable transfers).
    private func call<P: Encodable & Sendable, R: Decodable & Sendable>(
        cmd: String,
        params: P,
        timeout: TimeInterval = 60,
        isolated: Bool = false,
        onEvent: (@Sendable (WorkerEvent) -> Void)? = nil
    ) async throws -> R {
        let reqId = allocateRequestId()
        let envelope = WorkerRequest(id: reqId, cmd: cmd, params: params)
        var payload = try JSONEncoder().encode(envelope)
        payload.append(0x0A) // newline delimiter

        let replyData: Data
        if isolated {
            try Task.checkCancellation()
            let inst = try resolveInstallation()
            let proc = try WorkerProcess(inst, arguments: ["serve"])
            isolatedProcesses[reqId] = proc
            defer {
                isolatedProcesses.removeValue(forKey: reqId)
                proc.terminate(synchronous: false, grace: 0.2)
            }
            do {
                replyData = try await proc.transact(
                    payload,
                    requestId: reqId,
                    timeout: timeout,
                    terminateOnCancel: true,
                    cancelDrainWindow: 0.2,
                    onEvent: onEvent
                )
            } catch let transport as TransportError {
                throw WorkerError(code: "IPC_ERROR", message: transport.detail)
            }
        } else {
            try await acquirePersistentGate()
            defer { releasePersistentGate() }
            try Task.checkCancellation()

            do {
                let proc = try ensurePersistentProcess()
                replyData = try await proc.transact(
                    payload,
                    requestId: reqId,
                    timeout: timeout,
                    terminateOnCancel: false,
                    cancelDrainWindow: 2.0,
                    onEvent: onEvent
                )
            } catch is CancellationError {
                if let proc = persistentProcess, proc.isTerminated || !proc.isRunning {
                    persistentProcess = nil
                }
                throw CancellationError()
            } catch let firstError as TransportError {
                // Recycle the persistent worker once on pipe EOF / crash and retry cleanly.
                persistentProcess?.terminate()
                persistentProcess = nil
                try Task.checkCancellation()
                do {
                    let proc = try ensurePersistentProcess()
                    replyData = try await proc.transact(
                        payload,
                        requestId: reqId,
                        timeout: timeout,
                        terminateOnCancel: false,
                        cancelDrainWindow: 2.0,
                        onEvent: onEvent
                    )
                } catch is CancellationError {
                    if let proc = persistentProcess, proc.isTerminated || !proc.isRunning {
                        persistentProcess = nil
                    }
                    throw CancellationError()
                } catch let retryError as TransportError {
                    persistentProcess?.terminate()
                    persistentProcess = nil
                    throw WorkerError(
                        code: "IPC_ERROR",
                        message: retryError.detail,
                        detail: firstError.detail != retryError.detail ? firstError.detail : nil
                    )
                }
            }
        }

        let decoded: WorkerResponse<R>
        do {
            decoded = try JSONDecoder().decode(WorkerResponse<R>.self, from: replyData)
        } catch {
            let raw = String(decoding: replyData.prefix(400), as: UTF8.self)
            throw WorkerError(
                code: "DECODE_ERROR",
                message: "Failed to decode response for '\(cmd)'.",
                detail: "\(error.localizedDescription) — raw: \(raw)"
            )
        }

        if decoded.ok, let result = decoded.result {
            return result
        }
        if let err = decoded.error {
            throw err
        }
        throw WorkerError(code: "UNKNOWN_ERROR", message: "Worker returned an invalid response for '\(cmd)'.")
    }

    // MARK: - Typed Commands

    /// Seconds to wait for a reply. The engine limits each of its own steps and explains which one failed, so these
    /// have to be longer than its limits added up (testTheAppWaitsLongerThanTheEngine).
    enum Limit {
        static let connectivity: TimeInterval = 90
        static let query: TimeInterval = 90
        static let startJob: TimeInterval = 120
        static let lesion: TimeInterval = 3 * 3600
        static let sync: TimeInterval = 2.5 * 3600
        static let push: TimeInterval = 12 * 3600
    }

    public func ping() async throws -> PingResult {
        try await call(cmd: "ping", params: EmptyParams(), timeout: 15)
    }

    public func listProfiles() async throws -> ProfilesListResult {
        try await call(cmd: "list_profiles", params: EmptyParams(), timeout: 15)
    }

    public func saveProfile(_ profile: DatasetProfile, setActive: Bool = true) async throws -> SaveProfileResult {
        struct Params: Encodable, Sendable {
            let profile: DatasetProfile
            let set_active: Bool
        }
        return try await call(
            cmd: "save_profile",
            params: Params(profile: profile, set_active: setActive),
            timeout: 15
        )
    }

    public func deleteProfile(profileId: String) async throws -> ProfilesListResult {
        struct Params: Encodable, Sendable {
            let profile_id: String
        }
        return try await call(cmd: "delete_profile", params: Params(profile_id: profileId), timeout: 15)
    }

    public func checkConnectivity(profileId: String) async throws -> ConnectivityReport {
        struct Params: Encodable, Sendable {
            let profile_id: String
        }
        return try await call(cmd: "check_connectivity", params: Params(profile_id: profileId), timeout: Limit.connectivity, isolated: true)
    }

    public func inspectRaw(
        dicomPaths: [String],
        behaviorPath: String,
        subjectId: String,
        sessionId: String,
        population: String,
        responseHand: String,
        dcm2niixPath: String,
        onEvent: (@Sendable (WorkerEvent) -> Void)? = nil
    ) async throws -> IngestPlan {
        struct Params: Encodable, Sendable {
            let dicom_paths: [String]
            let behavior_path: String
            let subject_id: String
            let session_id: String
            let population: String
            let response_hand: String
            let dcm2niix_path: String
        }
        return try await call(
            cmd: "inspect_raw",
            params: Params(
                dicom_paths: dicomPaths,
                behavior_path: behaviorPath,
                subject_id: subjectId,
                session_id: sessionId,
                population: population,
                response_hand: responseHand,
                dcm2niix_path: dcm2niixPath
            ),
            timeout: 1800,
            isolated: true,
            onEvent: onEvent
        )
    }

    public func inspectBids(
        bidsPath: String,
        subjectId: String,
        sessionId: String,
        population: String,
        responseHand: String,
        onEvent: (@Sendable (WorkerEvent) -> Void)? = nil
    ) async throws -> IngestPlan {
        struct Params: Encodable, Sendable {
            let bids_path: String
            let subject_id: String
            let session_id: String
            let population: String
            let response_hand: String
        }
        return try await call(
            cmd: "inspect_bids",
            params: Params(
                bids_path: bidsPath,
                subject_id: subjectId,
                session_id: sessionId,
                population: population,
                response_hand: responseHand
            ),
            timeout: 300,
            isolated: true,
            onEvent: onEvent
        )
    }

    public func revalidatePlan(_ plan: IngestPlan) async throws -> IngestPlan {
        struct Params: Encodable, Sendable {
            let plan: IngestPlan
        }
        return try await call(cmd: "revalidate_plan", params: Params(plan: plan), timeout: 30)
    }

    public func stageBids(
        plan: IngestPlan,
        profileId: String,
        onEvent: (@Sendable (WorkerEvent) -> Void)? = nil
    ) async throws -> StagedBundle {
        struct Params: Encodable, Sendable {
            let plan: IngestPlan
            let profile_id: String
        }
        return try await call(
            cmd: "stage_bids",
            params: Params(plan: plan, profile_id: profileId),
            timeout: 1800,
            isolated: true,
            onEvent: onEvent
        )
    }

    public func pushStaged(
        profileId: String,
        bundle: StagedBundle,
        confirmNewSession: Bool = false,
        overwriteExisting: Bool = false,
        onEvent: (@Sendable (WorkerEvent) -> Void)? = nil
    ) async throws -> PushStagedResult {
        struct Params: Encodable, Sendable {
            let profile_id: String
            let bundle: StagedBundle
            let confirm_new_session: Bool
            let overwrite_existing: Bool
        }
        return try await call(
            cmd: "push_staged",
            params: Params(
                profile_id: profileId,
                bundle: bundle,
                confirm_new_session: confirmNewSession,
                overwrite_existing: overwriteExisting
            ),
            timeout: Limit.push,
            isolated: true,
            onEvent: onEvent
        )
    }

    public func remotePlan(profileId: String, subjectId: String) async throws -> RemotePlan {
        struct Params: Encodable, Sendable {
            let profile_id: String
            let subject_id: String
        }
        return try await call(
            cmd: "remote_plan",
            params: Params(profile_id: profileId, subject_id: subjectId),
            timeout: Limit.query
        )
    }

    public func listSubjects(profileId: String) async throws -> SubjectsListResult {
        struct Params: Encodable, Sendable {
            let profile_id: String
        }
        return try await call(cmd: "list_subjects", params: Params(profile_id: profileId), timeout: Limit.query)
    }

    public func startJob(
        profileId: String,
        subjectId: String,
        lesionMode: String,
        fast: Bool,
        reusePreproc: Bool,
        reuseQc: Bool,
        totalThreads: Int?,
        totalMemMb: Int?,
        allowConcurrent: Bool = false
    ) async throws -> JobStartResult {
        struct Params: Encodable, Sendable {
            let profile_id: String
            let subject_id: String
            let lesion_mode: String
            let fast: Bool
            let reuse_preproc: Bool
            let reuse_qc: Bool
            let total_threads: Int?
            let total_mem_mb: Int?
            let allow_concurrent: Bool
        }
        return try await call(
            cmd: "start_job",
            params: Params(
                profile_id: profileId,
                subject_id: subjectId,
                lesion_mode: lesionMode,
                fast: fast,
                reuse_preproc: reusePreproc,
                reuse_qc: reuseQc,
                total_threads: totalThreads,
                total_mem_mb: totalMemMb,
                allow_concurrent: allowConcurrent
            ),
            timeout: Limit.startJob,
            isolated: true  // The shared worker repeats a request whose reply was lost, which could start a job twice.
        )
    }

    public func stopJob(profileId: String, subjectId: String) async throws -> JobStopResult {
        struct Params: Encodable, Sendable {
            let profile_id: String
            let subject_id: String
        }
        return try await call(
            cmd: "stop_job",
            params: Params(profile_id: profileId, subject_id: subjectId),
            timeout: Limit.query,
            isolated: true
        )
    }

    public func jobStatus(profileId: String, subjectId: String) async throws -> SubjectStatus {
        struct Params: Encodable, Sendable {
            let profile_id: String
            let subject_id: String
        }
        return try await call(
            cmd: "job_status",
            params: Params(profile_id: profileId, subject_id: subjectId),
            timeout: Limit.query
        )
    }

    public func tailLog(profileId: String, subjectId: String, lines: Int = 200) async throws -> LogTailResult {
        struct Params: Encodable, Sendable {
            let profile_id: String
            let subject_id: String
            let lines: Int
        }
        return try await call(
            cmd: "tail_log",
            params: Params(profile_id: profileId, subject_id: subjectId, lines: lines),
            timeout: Limit.query
        )
    }

    public func uploadReviewedLesion(
        profileId: String,
        subjectId: String,
        maskPath: String,
        onEvent: (@Sendable (WorkerEvent) -> Void)? = nil
    ) async throws -> LesionUploadResult {
        struct Params: Encodable, Sendable {
            let profile_id: String
            let subject_id: String
            let mask_path: String
        }
        return try await call(
            cmd: "upload_reviewed_lesion",
            params: Params(profile_id: profileId, subject_id: subjectId, mask_path: maskPath),
            timeout: Limit.lesion,
            isolated: true,
            onEvent: onEvent
        )
    }

    public func syncResults(
        profileId: String,
        subjectId: String,
        allowRunning: Bool = false,
        onEvent: (@Sendable (WorkerEvent) -> Void)? = nil
    ) async throws -> SyncResult {
        struct Params: Encodable, Sendable {
            let profile_id: String
            let subject_id: String
            let allow_running: Bool
        }
        return try await call(
            cmd: "sync_results",
            params: Params(profile_id: profileId, subject_id: subjectId, allow_running: allowRunning),
            timeout: Limit.sync,
            isolated: true,
            onEvent: onEvent
        )
    }
}
