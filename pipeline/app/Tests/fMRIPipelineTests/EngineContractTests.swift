// The app's models against what the real Python engine answers (pipeline/tests/engine_samples.py), and against
// hand-written plans that follow docs/engine_contract.md.

import XCTest
@testable import fMRIPipeline

final class EngineContractTests: XCTestCase {
    private struct Samples {
        var replies: [String: Any] = [:]
        var refusals: [String: [String: Any]] = [:]
        var limits: [String: Double] = [:]
    }

    private func samples() throws -> Samples {
        let pipeline = (0..<4).reduce(URL(fileURLWithPath: #filePath)) { url, _ in url.deletingLastPathComponent() }
        let out = FileManager.default.temporaryDirectory.appendingPathComponent("engine_samples_\(UUID().uuidString).json")
        FileManager.default.createFile(atPath: out.path, contents: nil)
        defer { try? FileManager.default.removeItem(at: out) }
        let process = Process()
        process.executableURL = try WorkerInstallation.resolve().python
        process.arguments = ["-B", pipeline.appendingPathComponent("tests/engine_samples.py").path]
        process.standardOutput = try FileHandle(forWritingTo: out)
        try process.run()
        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 0)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: out)) as? [String: Any])
        return Samples(
            replies: try XCTUnwrap(json["replies"] as? [String: Any]),
            refusals: try XCTUnwrap(json["refusals"] as? [String: [String: Any]]),
            limits: try XCTUnwrap(json["limits"] as? [String: Double])
        )
    }

    private func decode<T: Decodable>(_ type: T.Type, _ json: Any?) throws -> T {
        try JSONDecoder().decode(type, from: JSONSerialization.data(withJSONObject: XCTUnwrap(json)))
    }

    /// Keys with a value that are lost when the app sends the object back.
    private func lostKeys(_ sent: Any, _ kept: Any?, at path: String = "") -> [String] {
        if let sent = sent as? [String: Any] {
            let kept = kept as? [String: Any]
            return sent.flatMap { key, value -> [String] in
                if value is NSNull { return [] }
                guard let there = kept?[key] else { return ["\(path)/\(key)"] }
                return lostKeys(value, there, at: "\(path)/\(key)")
            }
        }
        if let sent = sent as? [Any] {
            let kept = kept as? [Any] ?? []
            return sent.enumerated().flatMap { i, value in lostKeys(value, kept.indices.contains(i) ? kept[i] : nil, at: path) }
        }
        return []
    }

    private func reencoded<T: Encodable>(_ value: T) throws -> Any {
        try JSONSerialization.jsonObject(with: JSONEncoder().encode(value))
    }

    func testRealEngineRepliesDecode() throws {
        let samples = try samples()
        let replies = samples.replies

        // The plan and the bundle go back to the engine, so nothing in them may get lost.
        for cmd in ["inspect_bids", "revalidate_plan"] {
            let plan = try decode(IngestPlan.self, replies[cmd])
            XCTAssertEqual(plan.subjectId, "P001")
            XCTAssertFalse(plan.series.isEmpty)
            XCTAssertEqual(lostKeys(try XCTUnwrap(replies[cmd]), try reencoded(plan)), [], cmd)
        }
        let bundle = try decode(StagedBundle.self, replies["stage_bids"])
        XCTAssertTrue(bundle.preflight.ok)
        XCTAssertEqual(lostKeys(try XCTUnwrap(replies["stage_bids"]), try reencoded(bundle)), [])

        let push = try decode(PushStagedResult.self, replies["push_staged"])
        XCTAssertEqual(push.uploadKind, "replace")
        XCTAssertEqual(push.replacedDirs.count, 2)
        XCTAssertEqual(try decode(RemotePlan.self, replies["remote_plan"]).passes.count, 1)

        let subject = try XCTUnwrap(try decode(SubjectsListResult.self, replies["list_subjects"]).subjects.first)
        XCTAssertEqual(subject.state, "DONE_REVIEW")
        XCTAssertEqual(subject.stepIndex, subject.stepTotal)
        XCTAssertEqual(subject.unprocessedSessions, ["01"])
        XCTAssertEqual(subject.lesionSource, "reviewed")
        XCTAssertEqual(try decode(SubjectStatus.self, replies["job_status"]), subject)
        XCTAssertFalse(try decode(LogTailResult.self, replies["tail_log"]).lines.isEmpty)

        let mask = try decode(LesionUploadResult.self, replies["upload_reviewed_lesion"])
        XCTAssertFalse(mask.metricsUpdated)
        XCTAssertEqual(mask.warnings.count, 1)
        XCTAssertFalse(mask.backups.isEmpty)

        let sync = try decode(SyncResult.self, replies["sync_results"])
        XCTAssertEqual(sync.machines.map(\.machine), ["Mac mini", "This Mac"])
        XCTAssertEqual(sync.machines.map(\.keptNewer), [0, 1])
        XCTAssertEqual(lostKeys(try XCTUnwrap(replies["sync_results"]), try reencoded(sync)), [])
        XCTAssertFalse(sync.warnings.isEmpty)

        XCTAssertEqual(try decode(JobStartResult.self, replies["start_job"]).pid, 42)
        XCTAssertFalse(try decode(JobStopResult.self, replies["stop_job"]).stopped)
        _ = try decode(ConnectivityReport.self, replies["check_connectivity"])

        // The refusals the app turns into questions, under the codes AppState looks for.
        XCTAssertEqual(
            Set(samples.refusals.keys),
            ["CONFIRM_NEW_SESSION", "EXISTING_DATA", "OTHER_JOB_RUNNING", "SUBJECT_RUNNING"]
        )
        for refusal in samples.refusals.values {
            XCTAssertTrue(try decode(WorkerError.self, refusal).message.contains("sub-P001"))
        }
    }

    func testTheAppWaitsLongerThanTheEngine() throws {
        let limits = try samples().limits
        let waits: [String: TimeInterval] = [
            "check_connectivity": WorkerClient.Limit.connectivity,
            "push_staged": WorkerClient.Limit.push,
            "remote_plan": WorkerClient.Limit.query,
            "list_subjects": WorkerClient.Limit.query,
            "job_status": WorkerClient.Limit.query,
            "tail_log": WorkerClient.Limit.query,
            "stop_job": WorkerClient.Limit.query,
            "start_job": WorkerClient.Limit.startJob,
            "upload_reviewed_lesion": WorkerClient.Limit.lesion,
            "sync_results": WorkerClient.Limit.sync,
        ]
        for (cmd, wait) in waits {
            XCTAssertGreaterThan(wait, try XCTUnwrap(limits[cmd]), cmd)
        }
    }

    func testPlanIssuesFollowTheContract() throws {
        let json = """
        {
          "subject_id": "P002", "session_id": "01",
          "behavior_subject_id": "P001", "behavior_session_id": "01",
          "behavior_date": "2031-02-03", "scan_date": "2031-02-04",
          "input_identity": {"patients": 1, "studies": 2, "scan_dates": ["2031-02-04"]},
          "series": [{
            "id": "s-009", "modality": "bold_task", "match_confidence": "ambiguous", "clock_residual_s": 9.5,
            "clock_residual_signed_s": -9.5, "apply_onset_correction": false, "behavior_run": 2
          }],
          "issues": [
            {"id": "clock-residual:s-009:3f1c", "severity": "error", "message": "Triggered early", "series_id": "s-009",
             "overridable": true, "confirmed": false},
            {"id": "several-patients:plan:1", "severity": "error", "message": "Two patients", "series_id": "",
             "overridable": false, "confirmed": false},
            {"id": "match-order:s-008:2", "severity": "error", "message": "By order only", "series_id": "s-008",
             "overridable": true, "confirmed": true},
            {"id": "fieldmaps:plan:3", "severity": "warning", "message": "No fieldmaps", "series_id": "",
             "overridable": false, "confirmed": false}
          ],
          "confirmed_issue_ids": ["match-order:s-008:2"],
          "warnings": ["No fieldmaps"], "errors": ["Triggered early", "Two patients"], "can_stage": false
        }
        """
        let object = try JSONSerialization.jsonObject(with: Data(json.utf8))
        let plan = try decode(IngestPlan.self, object)
        XCTAssertEqual(lostKeys(object, try reencoded(plan)), [])
        XCTAssertEqual(plan.behaviorSubjectId, "P001")
        XCTAssertEqual(plan.inputIdentity, InputIdentity(patients: 1, studies: 2, scanDates: ["2031-02-04"]))
        XCTAssertEqual(plan.series[0].clockResidualSignedS, -9.5)
        XCTAssertEqual(plan.series[0].behaviorRun, 2)
        // Nothing is listed twice, and only open overridable errors can be confirmed.
        XCTAssertEqual(plan.allIssues, plan.issues)
        XCTAssertEqual(plan.issues.map(\.canConfirm), [true, false, false, false])
        XCTAssertEqual(plan.issues.map(\.offersOnsetCorrection), [true, false, false, false])
    }

    func testAPlanWithoutIssuesShowsItsErrorsAndWarnings() throws {
        let plan = try decode(IngestPlan.self, ["errors": ["No T1w"], "warnings": ["SyN"], "can_stage": false])
        XCTAssertEqual(plan.allIssues.map(\.message), ["No T1w", "SyN"])
        XCTAssertEqual(plan.allIssues.map(\.isWarning), [false, true])
        XCTAssertFalse(plan.allIssues[0].canConfirm)
        // An engine that ignores `issues` hands back the empty list it was sent.
        let echoed = try decode(IngestPlan.self, ["errors": ["No T1w"], "issues": [Any]()])
        XCTAssertEqual(echoed.allIssues.map(\.message), ["No T1w"])
    }
}
