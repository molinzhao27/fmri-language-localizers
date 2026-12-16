import Foundation

private struct FakeReply: Decodable, Sendable {
    let pid: Int
    let cli: Bool
    let cache: String
}

func checkWorker(_ root: URL) async throws {
    let script = root.appendingPathComponent("test_worker.py")
    try #"""
    import json, sys, os, time
    def result(cli):
        return {"pid":os.getpid(), "cli":cli, "cache":os.environ["PYTHONPYCACHEPREFIX"]}
    if sys.argv[1] != "serve":
        if sys.argv[1] == "sleep":
            time.sleep(15)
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
    print("Worker cancellation, stderr drain, ID mismatch, restart, CLI fallback and termination passed")
}
