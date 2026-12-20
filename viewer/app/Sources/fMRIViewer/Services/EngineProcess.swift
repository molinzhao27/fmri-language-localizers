// Locates the Python engine, manages child processes, and handles line-framed pipe IPC.

import Darwin
import Foundation
import os

// Resolves the bundled or checkout Python interpreter, engine script, and default data paths.
struct EngineInstallation: Sendable {
    let python: URL
    let script: URL

    static let cached = Result { try resolve() }

    static func resolve() throws -> Self {
        let env = ProcessInfo.processInfo.environment
        let fm = FileManager.default
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        var roots = [URL]()
        if let resources = Bundle.main.resourceURL { roots.append(resources) }
        if let root = env["BRAINSIGHT_ROOT"], !root.isEmpty { roots.append(URL(fileURLWithPath: root)) }
        var dir = Bundle.main.executableURL?.deletingLastPathComponent() ?? cwd
        for _ in 0..<7 {
            roots.append(dir)
            dir.deleteLastPathComponent()
        }
        roots.append(contentsOf: [cwd, cwd.deletingLastPathComponent()])
        guard let root = roots.first(where: { fm.fileExists(atPath: $0.appendingPathComponent("engine/brainsight_surface.py").path) }) else {
            throw PlanningError("Could not locate engine/brainsight_surface.py. Rebuild the app or set BRAINSIGHT_ROOT.")
        }
        let script = root.appendingPathComponent("engine/brainsight_surface.py")
        if let override = env["BRAINSIGHT_PYTHON"], !override.isEmpty {
            let path = (override as NSString).expandingTildeInPath
            guard fm.isExecutableFile(atPath: path) else { throw PlanningError("BRAINSIGHT_PYTHON is not executable at \(path).") }
            return Self(python: URL(fileURLWithPath: path), script: script)
        }
        var paths: [String] = []
        for key in ["FMRIViewerPythonPath", "BSPythonPath"] {
            if let pinned = Bundle.main.object(forInfoDictionaryKey: key) as? String { paths.append(pinned) }
        }
        paths += roots.map { $0.appendingPathComponent(".venv/bin/python").path }
        paths += ["/opt/homebrew/bin/python3", "/usr/local/bin/python3", "/usr/bin/python3"]
        guard let path = paths.first(where: { fm.isExecutableFile(atPath: $0) }) else {
            throw PlanningError("Set BRAINSIGHT_PYTHON or run scripts/setup_venv.sh and rebuild.")
        }
        // Preserve the venv symlink. Resolving it would select the base interpreter.
        return Self(python: URL(fileURLWithPath: path), script: script)
    }

    static func defaultRoots() -> [URL] {
        let env = ProcessInfo.processInfo.environment
        let pinned = Bundle.main.object(forInfoDictionaryKey: "FMRIViewerDefaultDerivatives") as? String
        var paths = [env["FMRI_DERIVATIVES"], pinned, "~/Documents/fMRI/derivatives"].compactMap { $0 }
        if let installation = try? cached.get() {
            // A SwiftPM checkout has viewer/engine next to viewer/app. An installed
            // bundle still points to the checkout via viewer/.venv/bin/python.
            for (url, levels) in [(installation.script, 3), (installation.python, 4)] {
                var root = url
                for _ in 0..<levels { root.deleteLastPathComponent() }
                paths.append(root.appendingPathComponent("derivatives").path)
            }
        }
        var seen = Set<URL>()
        return paths.filter { !$0.isEmpty }.map {
            URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath, isDirectory: true).standardizedFileURL
        }.filter { seen.insert($0).inserted }
    }

    var environment: [String: String] {
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPYCACHEPREFIX"] = NSHomeDirectory() + "/Library/Caches/fMRIViewer/pycache"
        env["PATH"] = [env["PATH"], "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"]
            .compactMap { $0 }.joined(separator: ":")
        env["PYTHONPATH"] = [script.deletingLastPathComponent().path, env["PYTHONPATH"]]
            .compactMap { $0 }.joined(separator: ":")
        return env
    }
}

struct TransportError: Error, Sendable {
    let detail: String
}

// Extracts the last useful error line from engine stderr/stdout for user-facing alerts.
func engineMessage(stderr: Data, stdout: Data = Data(), fallback: String) -> String {
    let lines = [stderr, stdout].flatMap { String(decoding: $0, as: UTF8.self).split(whereSeparator: \.isNewline) }
        .map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    let selected = lines.last(where: { $0.hasPrefix("Error:") }) ?? lines.last ?? fallback
    return selected.hasPrefix("Error: ") ? String(selected.dropFirst(7)) : selected
}

// The actor serializes transactions. Pipe reads and waitUntilExit are blocking and
// belong on Dispatch threads, never the main actor or Swift's cooperative pool.
private func blockingIO<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
    try await withCheckedThrowingContinuation { continuation in
        DispatchQueue.global(qos: .userInitiated).async {
            continuation.resume(with: Result { try work() })
        }
    }
}

// Wraps one Python subprocess with a background stderr ring buffer and blocking pipe I/O.
final class EngineProcess: Sendable {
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
    var processIdentifier: pid_t { lifecycle.withLock { $0.pid } }

    init(_ installation: EngineInstallation, arguments: [String]) throws {
        let errors = Pipe()
        process.executableURL = installation.python
        process.arguments = [installation.script.path] + arguments
        process.environment = installation.environment
        process.standardInput = input
        process.standardOutput = output
        process.standardError = errors
        // A worker may exit between isRunning and write. Report EPIPE instead of
        // delivering SIGPIPE to the macOS app.
        _ = fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        // Use a terminationHandler-backed DispatchGroup instead of NSConcreteTask.waitUntilExit()
        // to avoid CFRunLoop wakeup deadlocks on background/cooperative threads and enable timed waits.
        exited.enter()
        let exitedGroup = exited
        process.terminationHandler = { _ in exitedGroup.leave() }
        do {
            try process.run()
        } catch {
            process.terminationHandler = nil
            exitedGroup.leave()
            throw error
        }
        lifecycle.withLock { state in
            state.launched = true
            state.pid = process.processIdentifier
        }
        // Drain stderr continuously into an 8 KB ring buffer so the child never blocks on a full pipe.
        errorsFinished.enter()
        DispatchQueue.global(qos: .utility).async { [stderrTail, errorsFinished] in
            defer {
                try? errors.fileHandleForReading.close()
                errorsFinished.leave()
            }
            while let bytes = try? errors.fileHandleForReading.read(upToCount: 8192), !bytes.isEmpty {
                stderrTail.withLock { tail in
                    tail.append(bytes)
                    if tail.count > 8192 { tail.removeFirst(tail.count - 8192) }
                }
            }
        }
    }

    deinit { terminate(synchronous: false) }

    // Signals SIGTERM, escalates to SIGKILL after `grace`, reaps the child, and closes pipes cleanly.
    // Never captures `self` on the background utility queue so calling from `deinit` is safe.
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
        if action.closeIn { try? input.fileHandleForWriting.close() }
        guard action.launched else {
            Self.closePipesIfIdle(lifecycle: lifecycle, input: input, output: output)
            return
        }
        if !process.isRunning {
            if synchronous { _ = exited.wait(timeout: .now() + 0.5) }
            Self.closePipesIfIdle(lifecycle: lifecycle, input: input, output: output)
            return
        }
        Self.signalTree(pid: action.pid, signal: SIGTERM)
        if process.isRunning { process.terminate() }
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

    private static func escalateAndReap(process: Process, pid: pid_t, grace: TimeInterval, exited: DispatchGroup,
                                        lifecycle: OSAllocatedUnfairLock<Lifecycle>, input: Pipe, output: Pipe) {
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

    private func closeInputIfIdle() {
        let shouldClose = lifecycle.withLock { state -> Bool in
            guard state.activeWrites == 0, !state.inputClosed else { return false }
            state.inputClosed = true
            return true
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

    // Runs a one-shot CLI command to completion and returns stdout bytes.
    func collect() async throws -> Data {
        try await withTaskCancellationHandler {
            try Task.checkCancellation()
            let bytes = try await blockingIO { [self] in
                guard beginRead() else { throw CancellationError() }
                defer { endRead() }
                closeInputIfIdle()
                let bytes = try output.fileHandleForReading.readToEnd() ?? Data()
                exited.wait()
                errorsFinished.wait()
                guard process.terminationStatus == 0 else {
                    throw PlanningError(engineMessage(stderr: stderrTail.withLock { $0 }, stdout: bytes,
                                                      fallback: "Engine exited with status \(process.terminationStatus)."))
                }
                return bytes
            }
            try Task.checkCancellation()
            return bytes
        } onCancel: {
            self.terminate()
        }
    }

    // Exactly one command is outstanding on this pipe. Leftover bytes after a newline
    // remain in `readBuffer` for the next transaction. When `cancelDrainWindow` is set,
    // a canceled long command that fails to reply within that window recycles the process.
    func transact(_ line: Data, timeout: TimeInterval, cancelDrainWindow: TimeInterval? = nil) async throws -> Data {
        let cancelDeadline = OSAllocatedUnfairLock<TimeInterval?>(initialState: nil)
        let markCanceled: @Sendable () -> Void = {
            guard let drain = cancelDrainWindow else { return }
            let target = ProcessInfo.processInfo.systemUptime + drain
            cancelDeadline.withLock { if $0 == nil { $0 = target } }
        }
        return try await withTaskCancellationHandler {
            if Task.isCancelled { markCanceled() }
            return try await blockingIO { [self] in
                guard beginWrite() else { throw TransportError(detail: "The engine stopped.") }
                do {
                    try input.fileHandleForWriting.write(contentsOf: line)
                    endWrite()
                } catch {
                    endWrite()
                    throw TransportError(detail: error.localizedDescription)
                }
                guard beginRead() else { throw TransportError(detail: "The engine stopped.") }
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
                    // Check persisted buffer first, then poll stdout with a deadline.
                    while true {
                        if let reply = Self.takeReplyLine(&buffer) {
                            return reply
                        }
                        guard buffer.count < 32 * 1024 * 1024 else {
                            throw TransportError(detail: "Engine response exceeds the size limit.")
                        }
                        let now = ProcessInfo.processInfo.systemUptime
                        let canceledAt = cancelDeadline.withLock { $0 }
                        let effectiveDeadline = canceledAt.map { min(deadline, $0) } ?? deadline
                        let remaining = effectiveDeadline - now
                        if remaining <= 0 {
                            if canceledAt != nil {
                                self.terminate()
                                throw CancellationError()
                            }
                            throw TransportError(detail: "Engine timed out.")
                        }
                        let slice = cancelDrainWindow != nil ? min(remaining, 0.05) : remaining
                        let waitMS = Int32(min(max(ceil(slice * 1000), 1), Double(Int32.max - 1)))
                        let ready = poll(&descriptor, 1, waitMS)
                        if ready < 0 && errno == EINTR { continue }
                        if ready == 0 { continue }
                        guard ready > 0 else { throw TransportError(detail: "Engine pipe poll failed.") }
                        let count = Darwin.read(fd, &chunk, chunk.count)
                        if count < 0 && errno == EINTR { continue }
                        guard count > 0 else {
                            _ = errorsFinished.wait(timeout: .now() + 0.25)
                            throw TransportError(detail: engineMessage(stderr: stderrTail.withLock { $0 },
                                                                      fallback: "The engine stopped."))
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
        }
    }

    private static func takeReplyLine(_ buffer: inout Data) -> Data? {
        while let end = buffer.firstIndex(of: 10) {
            let reply = Data(buffer[buffer.startIndex..<end])
            buffer.removeSubrange(buffer.startIndex...end)
            if reply.isEmpty { continue }
            if reply.count < 512, let hello = try? JSONDecoder().decode(Ready.self, from: reply), hello.ready {
                continue
            }
            return reply
        }
        return nil
    }

    private struct Ready: Decodable { let ready: Bool }
}
