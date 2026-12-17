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
    private let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private let stderrTail = OSAllocatedUnfairLock(initialState: Data())
    private let errorsFinished = DispatchGroup()
    var isRunning: Bool { process.isRunning }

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
        try process.run()
        // Drain stderr continuously into an 8 KB ring buffer so the child never blocks on a full pipe.
        errorsFinished.enter()
        DispatchQueue.global(qos: .utility).async { [stderrTail, errorsFinished] in
            defer { errorsFinished.leave() }
            while let bytes = try? errors.fileHandleForReading.read(upToCount: 8192), !bytes.isEmpty {
                stderrTail.withLock { tail in
                    tail.append(bytes)
                    if tail.count > 8192 { tail.removeFirst(tail.count - 8192) }
                }
            }
        }
    }

    deinit { terminate() }

    func terminate() {
        if process.isRunning { process.terminate() }
    }

    // Runs a one-shot CLI command to completion and returns stdout bytes.
    func collect() async throws -> Data {
        try await withTaskCancellationHandler {
            try Task.checkCancellation()
            let bytes = try await blockingIO { [self] in
                try input.fileHandleForWriting.close()
                let bytes = try output.fileHandleForReading.readToEnd() ?? Data()
                process.waitUntilExit()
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

    // Exactly one command is outstanding on this pipe. Even when its caller is
    // superseded, drain its reply before writing the next command.
    func transact(_ line: Data, timeout: TimeInterval) async throws -> Data {
        try await blockingIO { [self] in
            do {
                try input.fileHandleForWriting.write(contentsOf: line)
                let deadline = ProcessInfo.processInfo.systemUptime + timeout
                let fd = output.fileHandleForReading.fileDescriptor
                var descriptor = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                var buffer = Data()
                var chunk = [UInt8](repeating: 0, count: 16384)
                // Poll stdout with a deadline, skipping empty lines and the daemon's initial {"ready":true} banner.
                while buffer.count < 32 * 1024 * 1024 {
                    let remaining = deadline - ProcessInfo.processInfo.systemUptime
                    guard remaining > 0 else { throw TransportError(detail: "Engine timed out.") }
                    let ready = poll(&descriptor, 1, Int32(remaining * 1000) + 1)
                    if ready < 0 && errno == EINTR { continue }
                    guard ready > 0 else { throw TransportError(detail: "Engine timed out.") }
                    let count = Darwin.read(fd, &chunk, chunk.count)
                    if count < 0 && errno == EINTR { continue }
                    guard count > 0 else {
                        _ = errorsFinished.wait(timeout: .now() + 0.25)
                        throw TransportError(detail: engineMessage(stderr: stderrTail.withLock { $0 },
                                                                  fallback: "The engine stopped."))
                    }
                    buffer.append(contentsOf: chunk.prefix(count))
                    while let end = buffer.firstIndex(of: 10) {
                        let reply = Data(buffer[..<end])
                        buffer.removeSubrange(...end)
                        if reply.isEmpty { continue }
                        if reply.count < 512, let hello = try? JSONDecoder().decode(Ready.self, from: reply), hello.ready {
                            continue
                        }
                        return reply
                    }
                }
                throw TransportError(detail: "Engine response exceeds the size limit.")
            } catch let error as TransportError {
                throw error
            } catch {
                throw TransportError(detail: error.localizedDescription)
            }
        }
    }

    private struct Ready: Decodable { let ready: Bool }
}
