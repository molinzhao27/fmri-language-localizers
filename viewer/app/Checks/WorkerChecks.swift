import Darwin
import Foundation

private struct FakeReply: Decodable, Sendable {
    let pid: Int
    let cli: Bool
    let cache: String
}

func checkWorker(_ root: URL) async throws {
    let script = root.appendingPathComponent("test_worker.py")
    try #"""
    import json, sys, os, time, signal
    def result(cli):
        return {"pid":os.getpid(), "cli":cli, "cache":os.environ["PYTHONPYCACHEPREFIX"]}
    if sys.argv[1] != "serve":
        if sys.argv[1] == "sleep":
            time.sleep(15)
        if sys.argv[1] == "stop_trap":
            open(os.path.join(os.path.dirname(__file__), "stop_respawned"), "w").close()
        print(json.dumps(result(True)))
        sys.exit()
    print('{"ready":true,"version":1}', flush=True)
    previous = 0
    for line in sys.stdin:
        request = json.loads(line)
        ident, cmd = request["id"], request["cmd"]
        assert ident > previous, "IDs must advance in wire order"
        previous = ident
        if cmd == "exit":
            sys.exit(2)
        if cmd == "slow":
            time.sleep(0.15)
        if cmd == "stop_trap":
            open(os.path.join(os.path.dirname(__file__), "stop_started"), "w").close()
            time.sleep(10)
        if cmd == "load":
            open(os.path.join(os.path.dirname(__file__), "load_started"), "w").close()
            time.sleep(10)
        if cmd == "ignore_term":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if cmd == "large":
            print("x"*200000, file=sys.stderr, flush=True)
        if cmd == "forbidden":
            open(os.path.join(os.path.dirname(__file__),"stale"),"w").close()
        if cmd == "bad_id":
            ident += 100
        if cmd == "rejected":
            print(json.dumps({"id":ident,"ok":False,"error":"explicit failure"}), flush=True)
        else:
            print(json.dumps({"id":ident,"ok":True,"result":result(False)}), flush=True)
    """#.write(to: script, atomically: true, encoding: .utf8)
    let install = try EngineInstallation(python: EngineInstallation.resolve().python, script: script)
    let worker = EngineWorker(installation: install)
    let first = try await worker.run(FakeReply.self, "large")
    try expect(!first.cli && first.cache == NSHomeDirectory() + "/Library/Caches/fMRIViewer/pycache", "Worker pycache")
    do {
        _ = try await worker.run(FakeReply.self, "rejected")
        throw PlanningError("Worker retried a domain error via CLI")
    } catch {
        try expect(error.localizedDescription == "explicit failure", "Domain error propagation")
    }
    let slow = Task { try await worker.run(FakeReply.self, "slow") }
    try await Task.sleep(for: .milliseconds(20))
    let queued = Task { try await worker.run(FakeReply.self, "forbidden") }
    try await Task.sleep(for: .milliseconds(10))
    queued.cancel()
    slow.cancel()
    let next = try await worker.run(FakeReply.self, "next")
    try expect(next.pid == first.pid && !FileManager.default.fileExists(atPath: root.appendingPathComponent("stale").path),
               "Worker failed to coalesce canceled requests")
    for task in [slow, queued] {
        do {
            _ = try await task.value
            throw PlanningError("Canceled task returned a result")
        } catch is CancellationError {}
    }
    let fallback = try await worker.run(FakeReply.self, "exit")
    let restarted = try await worker.run(FakeReply.self, "next")
    try expect(fallback.cli && !restarted.cli && restarted.pid != first.pid, "CLI fallback and worker restart")
    let mismatched = try await worker.run(FakeReply.self, "bad_id")
    try expect(mismatched.cli, "Wrong response ID accepted")
    let long = Task {
        try await EngineWorker.oneShot(FakeReply.self, installation: install,
                                       request: EngineRequest(id: 0, cmd: "sleep", args: [:]))
    }
    try await Task.sleep(for: .milliseconds(60))
    let clock = ContinuousClock()
    let start = clock.now
    long.cancel()
    do {
        _ = try await long.value
        throw PlanningError("Canceled CLI did not stop")
    } catch {
        try expect(elapsedMS(start.duration(to: clock.now)) < 1500, "Worker did not kill canceled CLI")
    }
    await worker.stop()

    // 1. stop() must never fall back to spawning a oneShot CLI process (in-flight or subsequent).
    let stopWorker = EngineWorker(installation: install)
    let stopStarted = root.appendingPathComponent("stop_started")
    let stopRespawned = root.appendingPathComponent("stop_respawned")
    let inFlight = Task { try await stopWorker.run(FakeReply.self, "stop_trap") }
    let stopWait = clock.now + .seconds(5)
    while !FileManager.default.fileExists(atPath: stopStarted.path) && clock.now < stopWait {
        try await Task.sleep(for: .milliseconds(10))
    }
    try expect(FileManager.default.fileExists(atPath: stopStarted.path), "Daemon did not start stop_trap")
    await stopWorker.stop()
    do {
        _ = try await inFlight.value
        throw PlanningError("Stopped worker returned a result")
    } catch is CancellationError {}
    try await Task.sleep(for: .milliseconds(80))
    try expect(!FileManager.default.fileExists(atPath: stopRespawned.path),
               "EngineWorker.stop() fell back to spawning a oneShot CLI process")
    do {
        _ = try await stopWorker.run(FakeReply.self, "stop_trap")
        throw PlanningError("Stopped worker accepted a new command")
    } catch is CancellationError {}
    try expect(!FileManager.default.fileExists(atPath: stopRespawned.path),
               "Stopped worker spawned a oneShot CLI process on a later call")

    // 2. terminateSync() synchronously escalates SIGTERM -> SIGKILL and reaps a stubborn child.
    let syncWorker = EngineWorker(installation: install)
    let stubborn = try await syncWorker.run(FakeReply.self, "ignore_term")
    try expect(kill(pid_t(stubborn.pid), 0) == 0, "Stubborn worker should be alive before terminateSync")
    syncWorker.terminateSync(grace: 0.25)
    try expect(kill(pid_t(stubborn.pid), 0) != 0, "terminateSync did not synchronously kill and reap SIGTERM-ignoring worker")

    // 3. Persistent EngineProcess read buffer preserves a second NDJSON frame delivered in the same read chunk.
    let bufferedScript = root.appendingPathComponent("test_buffered.py")
    try #"""
    import json, os, sys
    req1 = json.loads(sys.stdin.readline())
    payload = (
        '{"ready":true,"version":1}\n'
        + json.dumps({"id": req1["id"], "ok": True, "result": {"seq": 1}}) + "\n"
        + json.dumps({"id": req1["id"] + 1, "ok": True, "result": {"seq": 2}}) + "\n"
    ).encode()
    os.write(1, payload)
    _ = sys.stdin.readline()
    """#.write(to: bufferedScript, atomically: true, encoding: .utf8)
    let bufferedInstall = try EngineInstallation(python: EngineInstallation.resolve().python, script: bufferedScript)
    let bufferedProc = try EngineProcess(bufferedInstall, arguments: ["serve"])
    defer { bufferedProc.terminate(synchronous: true, grace: 0.2) }
    struct SeqFrame: Decodable {
        struct Body: Decodable { let seq: Int }
        let id: Int
        let ok: Bool
        let result: Body
    }
    let raw1 = try await bufferedProc.transact(EngineRequest(id: 1, cmd: "a", args: [:]).line(), timeout: 5)
    let raw2 = try await bufferedProc.transact(EngineRequest(id: 2, cmd: "b", args: [:]).line(), timeout: 5)
    let frame1 = try JSONDecoder().decode(SeqFrame.self, from: raw1)
    let frame2 = try JSONDecoder().decode(SeqFrame.self, from: raw2)
    try expect(frame1.id == 1 && frame1.ok && frame1.result.seq == 1 &&
               frame2.id == 2 && frame2.ok && frame2.result.seq == 2,
               "Persistent read buffer lost second NDJSON frame delivered in one read chunk")

    // 4. Slow commands (load/landmarks/slices) recycle the daemon after the cancel drain window expires.
    let cancelWorker = EngineWorker(installation: install)
    let beforeCancel = try await cancelWorker.run(FakeReply.self, "next")
    let loadStarted = root.appendingPathComponent("load_started")
    let slowLoad = Task { try await cancelWorker.run(FakeReply.self, "load") }
    let loadWait = clock.now + .seconds(5)
    while !FileManager.default.fileExists(atPath: loadStarted.path) && clock.now < loadWait {
        try await Task.sleep(for: .milliseconds(10))
    }
    try expect(FileManager.default.fileExists(atPath: loadStarted.path), "Daemon did not start slow load")
    let cancelStart = clock.now
    slowLoad.cancel()
    do {
        _ = try await slowLoad.value
        throw PlanningError("Canceled slow load returned a result")
    } catch is CancellationError {}
    let recovered = try await cancelWorker.run(FakeReply.self, "next")
    let cancelElapsed = elapsedMS(cancelStart.duration(to: clock.now))
    try expect(recovered.pid != beforeCancel.pid && cancelElapsed < 3500,
               "Slow canceled load did not recycle the daemon promptly (\(cancelElapsed) ms)")
    await cancelWorker.stop()
    print("Worker cancellation, stop/no-respawn, sync reap, buffered NDJSON frames, slow-cancel recycle and CLI fallback passed")
}
