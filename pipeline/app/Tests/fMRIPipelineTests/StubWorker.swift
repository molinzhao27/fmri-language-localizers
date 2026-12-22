// A stand-in for engine/worker.py: answers each command from a list of replies and records what was asked.

import Foundation
import XCTest
@testable import fMRIPipeline

final class StubWorker {
    let root: URL
    private var engine: URL { root.appendingPathComponent("engine") }

    // Without a reply, a command that sends a plan gets it back as valid, and there are no subjects.
    private static let script = """
    import json, os, sys, time
    here = os.path.dirname(os.path.abspath(__file__))
    for line in sys.stdin:
        req = json.loads(line)
        path = f"{here}/{req['cmd']}.json"
        plan = req["params"].get("plan")
        reply = {"result": {**plan, "can_stage": True} if plan else {"profile_id": "test", "subjects": []}}
        if os.path.exists(path):
            with open(path) as f:
                queue = json.load(f)
            reply = queue[0]
            if len(queue) > 1:
                with open(path, "w") as f:
                    json.dump(queue[1:], f)
        with open(here + "/requests.jsonl", "a") as f:
            f.write(json.dumps(req) + "\\n")
        time.sleep(reply.pop("sleep", 0))
        for event in reply.pop("events", []):
            print(json.dumps({"id": req["id"], **event}), flush=True)
        print(json.dumps({"id": req["id"], "ok": "error" not in reply, **reply}), flush=True)
    """

    init() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("fmripipeline_stub_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: engine, withIntermediateDirectories: true)
        try Self.script.write(to: engine.appendingPathComponent("worker.py"), atomically: true, encoding: .utf8)
        setenv("FMRIPIPELINE_ROOT", root.path, 1)
    }

    func remove() {
        unsetenv("FMRIPIPELINE_ROOT")
        try? FileManager.default.removeItem(at: root)
    }

    /// Replies used in this order; the last one repeats.
    func reply(_ cmd: String, _ replies: [String: Any]...) throws {
        let data = try JSONSerialization.data(withJSONObject: replies)
        try data.write(to: engine.appendingPathComponent("\(cmd).json"), options: .atomic)
    }

    func reply(_ cmd: String, result: [String: Any]) throws {
        try reply(cmd, ["result": result])
    }

    static func error(_ code: String, _ message: String, detail: String = "") -> [String: Any] {
        ["error": ["code": code, "message": message, "detail": detail]]
    }

    /// Parameters of every request for this command so far.
    func requests(_ cmd: String) -> [[String: Any]] {
        let text = (try? String(contentsOf: engine.appendingPathComponent("requests.jsonl"), encoding: .utf8)) ?? ""
        return text.split(separator: "\n").compactMap {
            let req = (try? JSONSerialization.jsonObject(with: Data($0.utf8))) as? [String: Any]
            return req?["cmd"] as? String == cmd ? req?["params"] as? [String: Any] : nil
        }
    }

    @MainActor
    func appState() -> AppState {
        let state = AppState()
        state.profiles = [DatasetProfile(id: "test", name: "Test")]
        state.activeProfileId = "test"
        state.startCheckDelay = .zero
        return state
    }
}

@MainActor
func eventually(_ what: String, file: StaticString = #filePath, line: UInt = #line, _ condition: () -> Bool) async {
    for _ in 0..<1000 {
        if condition() { return }
        try? await Task.sleep(for: .milliseconds(10))
    }
    XCTFail("Timed out waiting for: \(what)", file: file, line: line)
}
