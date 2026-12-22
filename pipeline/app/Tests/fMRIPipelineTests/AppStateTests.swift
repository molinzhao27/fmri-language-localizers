// What the app does with inspected plans, refusals and warnings of the engine, seen from AppState.

import XCTest
@testable import fMRIPipeline

@MainActor
final class AppStateTests: XCTestCase {
    private var stub: StubWorker!
    private var state: AppState!

    override func setUp() async throws {
        stub = try StubWorker()
        state = stub.appState()
    }

    override func tearDown() async throws {
        await state.worker.shutdown()
        stub.remove()
    }

    private func plan(_ subject: String, date: String = "2031-02-03", _ extra: [String: Any] = [:]) -> [String: Any] {
        ["subject_id": subject, "session_id": "01", "acq_date": date, "population": "stroke", "can_stage": true]
            .merging(extra) { $1 }
    }

    private func inspect(_ path: String, finding plan: [String: Any]) async throws {
        try stub.reply("inspect_raw", result: plan)
        state.dicomPaths = [path]
        let before = stub.requests("inspect_raw").count
        state.inspectInputs()
        await eventually("inspection") { !state.isInspecting && stub.requests("inspect_raw").count > before }
    }

    // MARK: Inspected plan and its inputs

    func testChangingTheScansDiscardsThePlanAndEverythingReadFromThem() async throws {
        try await inspect("/scans/ana", finding: plan("P001"))
        XCTAssertEqual(state.ingestPlan?.subjectId, "P001")
        XCTAssertEqual(state.ingestStep, 2)

        state.dicomPaths = ["/scans/ben"]
        XCTAssertNil(state.ingestPlan)
        XCTAssertEqual(state.ingestStep, 1)

        try await inspect("/scans/ben", finding: plan("P002", date: "2031-05-06"))
        let request = try XCTUnwrap(stub.requests("inspect_raw").last)
        XCTAssertEqual(request["subject_id"] as? String, "")
        XCTAssertEqual(request["session_id"] as? String, "")
        XCTAssertEqual(state.ingestPlan?.subjectId, "P002")
        XCTAssertEqual(state.ingestPlan?.acqDate, "2031-05-06")
    }

    func testEveryInputOfTheInspectionDiscardsThePlan() async throws {
        let changes: [(String, (AppState) -> Void)] = [
            ("scans", { $0.dicomPaths.append("/scans/more") }),
            ("behavior", { $0.behaviorPath = "/stim/other" }),
            ("BIDS folder", { $0.bidsPath = "/bids" }),
            ("source format", { $0.ingestMode = .preBids }),
            ("subject", { $0.subjectIdInput = "P009" }),
            ("session", { $0.sessionIdInput = "02" }),
        ]
        for (name, change) in changes {
            state.resetWizard()
            state.ingestMode = .rawDicom
            try await inspect("/scans/ana", finding: plan("P001"))
            XCTAssertNotNil(state.ingestPlan, name)
            change(state)
            XCTAssertNil(state.ingestPlan, name)
            XCTAssertEqual(state.ingestStep, 1, name)
        }
    }

    func testTypedValuesSurviveANewInspection() async throws {
        state.subjectIdInput = "P007"
        state.acqDateInput = "2031-09-09"
        try await inspect("/scans/ana", finding: plan("P007"))
        XCTAssertEqual(state.ingestPlan?.acqDate, "2031-09-09")
        state.dicomPaths = ["/scans/ana2"]
        XCTAssertEqual(state.subjectIdInput, "P007")
        XCTAssertEqual(state.acqDateInput, "2031-09-09")
    }

    func testInputsChangedDuringTheInspectionDiscardItsResult() async throws {
        try stub.reply("inspect_raw", ["result": plan("P001"), "sleep": 0.3])
        state.dicomPaths = ["/scans/ana"]
        state.inspectInputs()
        state.dicomPaths = ["/scans/ben"]
        await eventually("inspection") { !state.isInspecting }
        XCTAssertNil(state.ingestPlan)
        XCTAssertEqual(state.bannerStyle, .warning)
    }

    func testMetadataEnteredWhileTheInspectionFinishesReachesThePlan() async throws {
        try stub.reply("inspect_raw", result: plan("P001"))
        // The first check answers late, with a plan that lacks what was entered since.
        try stub.reply("revalidate_plan", ["result": plan("P001", date: "2031-09-09"), "sleep": 0.5])
        state.dicomPaths = ["/scans/ana"]
        state.acqDateInput = "2031-09-09"
        state.inspectInputs()
        await eventually("first check") { !stub.requests("revalidate_plan").isEmpty }
        state.lesionMaskPath = "/masks/ana.nii.gz"
        state.responseHandInput = "left"
        await eventually("inspection") { !state.isInspecting }
        XCTAssertEqual(state.ingestPlan?.lesionMaskPath, "/masks/ana.nii.gz")
        XCTAssertEqual(state.ingestPlan?.responseHand, "left")
        XCTAssertEqual(state.lesionMode, .reuse)
        XCTAssertFalse(state.canStagePlan, "not checked with the mask yet")
        await eventually("second check") { !state.planNeedsRevalidation }
        let sent = try XCTUnwrap(stub.requests("revalidate_plan").last?["plan"] as? [String: Any])
        XCTAssertEqual(sent["lesion_mask_path"] as? String, "/masks/ana.nii.gz")
        XCTAssertEqual(sent["response_hand"] as? String, "left")
    }

    func testSwitchingTheProfileKeepsThePopulationOfTheParticipant() async throws {
        state.profiles.append(DatasetProfile(id: "controls", name: "Controls", defaultPopulation: "nnc"))
        state.selectProfile("controls")
        XCTAssertEqual(state.populationInput, "nnc", "nothing was chosen yet")

        state.populationInput = "als"
        state.populationUserEdited = true
        state.selectProfile("test")
        XCTAssertEqual(state.populationInput, "als")

        // Found by the inspection rather than chosen.
        state.resetWizard()
        try await inspect("/scans/ana", finding: plan("P001"))
        state.selectProfile("controls")
        XCTAssertEqual(state.populationInput, "stroke")
        XCTAssertEqual(state.ingestPlan?.population, "stroke")
        XCTAssertTrue(state.canStagePlan, "the plan is as it was checked")

        state.resetWizard()
        XCTAssertEqual(state.populationInput, "nnc")
    }

    func testCorrectingTheSubjectInStep2KeepsThePlanAndShowsTheConflict() async throws {
        try await inspect("/scans/ana", finding: plan("P001"))
        let conflict: [String: Any] = [
            "id": "subject:P001:P002", "severity": "error", "message": "The logs say P001, the plan says P002.",
            "series_id": "", "overridable": true, "confirmed": false,
        ]
        try stub.reply(
            "revalidate_plan",
            ["result": plan("P002", ["can_stage": false, "issues": [conflict], "errors": [conflict["message"]!]])],
            ["result": plan("P002", ["issues": [conflict.merging(["confirmed": true]) { $1 }]])]
        )
        state.setPlanIdentity(subjectId: "P002")
        XCTAssertFalse(state.canStagePlan)
        await eventually("check") { !state.planNeedsRevalidation }
        XCTAssertEqual((stub.requests("revalidate_plan").last?["plan"] as? [String: Any])?["subject_id"] as? String, "P002")
        XCTAssertFalse(state.canStagePlan)
        XCTAssertEqual(state.ingestStep, 2)
        XCTAssertEqual(state.subjectIdInput, "P002")

        let issue = try XCTUnwrap(state.ingestPlan?.allIssues.first)
        state.setIssue(issue, confirmed: true)
        await eventually("check") { !state.planNeedsRevalidation }
        let sent = stub.requests("revalidate_plan").last?["plan"] as? [String: Any]
        XCTAssertEqual(sent?["confirmed_issue_ids"] as? [String], ["subject:P001:P002"])
        XCTAssertTrue(state.canStagePlan)
    }

    func testErrorsThatCannotBeOverriddenCannotBeConfirmed() async throws {
        try await inspect("/scans/ana", finding: plan("P001", ["can_stage": false, "errors": ["Two patients"]]))
        let issue = try XCTUnwrap(state.ingestPlan?.allIssues.first)
        XCTAssertEqual(issue.message, "Two patients")
        XCTAssertFalse(issue.canConfirm)
        state.setIssue(issue, confirmed: true)
        XCTAssertEqual(state.ingestPlan?.confirmedIssueIds, [])
    }

    func testOnsetCorrectionIsSentAndLapsesWithAnotherLog() async throws {
        let bold: [String: Any] = ["id": "s-009", "modality": "bold_task", "clock_residual_signed_s": -9.5]
        try await inspect("/scans/ana", finding: plan("P001", ["series": [bold]]))
        state.setOnsetCorrection(seriesId: "s-009", true)
        await eventually("check") { !state.planNeedsRevalidation }
        let sent = stub.requests("revalidate_plan").last?["plan"] as? [String: Any]
        XCTAssertEqual((sent?["series"] as? [[String: Any]])?.first?["apply_onset_correction"] as? Bool, true)

        var item = try XCTUnwrap(state.ingestPlan?.series.first)
        XCTAssertTrue(item.applyOnsetCorrection)
        item.assignEvents(tsv: "/other.tsv", json: "", confidence: "manual")
        XCTAssertFalse(item.applyOnsetCorrection)
        XCTAssertNil(item.clockResidualSignedS)
    }

    func testALogAssignedByHandBringsItsTaskAndRun() async throws {
        let bold: [String: Any] = ["id": "s-009", "modality": "bold_task", "task": "production", "run": 1,
                                   "clock_residual_signed_s": -9.5, "apply_onset_correction": true]
        try await inspect("/scans/ana", finding: plan("P001", ["series": [bold]]))
        let scan = try XCTUnwrap(state.ingestPlan?.series.first)

        let wire: [String: Any] = ["id": "b2", "task": "almrhymevisual", "run": 2, "events_tsv": "/logs/b2.tsv",
                                   "events_json": "/logs/b2.json"]
        let log = try JSONDecoder().decode(BehaviorRun.self, from: JSONSerialization.data(withJSONObject: wire))
        var item = scan
        item.assign(log: log)
        XCTAssertEqual([item.task, item.matchedEventsTsv, item.matchedEventsJson, item.matchConfidence],
                       ["almrhymevisual", "/logs/b2.tsv", "/logs/b2.json", "manual"])
        XCTAssertEqual(item.run, 2)
        XCTAssertFalse(item.applyOnsetCorrection)

        item = scan
        item.assignEventsFile(tsv: "/task-x_run-9/sub-P001_ses-01_task-auditoryLocalizer_run-03_events.tsv", json: "")
        XCTAssertEqual(item.task, "auditorylocalizer")
        XCTAssertEqual(item.run, 3)

        // Neither a name without entities nor a resting-state one changes what the scan is.
        for name in ["/logs/events.tsv", "/logs/task-hcprest_events.tsv"] {
            item = scan
            item.assignEventsFile(tsv: name, json: "")
            XCTAssertEqual(item.task, "production")
            XCTAssertEqual(item.run, 1)
        }
    }

    func testAnUncheckedPlanCannotBeUploaded() async throws {
        try await inspect("/scans/ana", finding: plan("P001"))
        XCTAssertTrue(state.canStagePlan)
        try stub.reply("revalidate_plan", StubWorker.error("INTERNAL_ERROR", "failed"))
        state.lesionMaskPath = "/tmp/mask.nii.gz"
        state.executeStageRelayAndLaunch(launchPipeline: true)
        XCTAssertFalse(state.isExecutingLaunch)
        await eventually("failed check") { state.bannerStyle == .error }
        XCTAssertFalse(state.canStagePlan)
        XCTAssertEqual(stub.requests("stage_bids").count, 0)
    }

    // MARK: Upload and start

    private static let refusal = "sub-P001 already has ses-01: 4 files would change and 7 files would be left behind."

    /// Get to step 3 with everything after staging still to be answered by the test.
    private func readyToUpload() async throws {
        try await inspect("/scans/ana", finding: plan("P001"))
        try stub.reply("stage_bids", result: [
            "staging_dir": "/staged", "subject_id": "P001", "session_id": "01", "population": "stroke", "acq_date": "",
            "response_hand": "n/a", "notes": "", "lesion_mask_staged": "", "lesion_mask_sha256": "", "rawdata_files": [],
            "sourcedata_count": 0, "preflight": ["ok": true, "passes": [], "warnings": [], "errors": []],
        ])
        try stub.reply("push_staged", ["result": Self.pushed])
        try stub.reply("remote_plan", result: ["subject": "P001", "passes": [], "warnings": []])
        try stub.reply("start_job", ["result": ["started": true, "subject_id": "P001", "pid": 42, "message": "started"]])
    }

    private static let pushed: [String: Any] = [
        "uploaded_to_relay": true, "uploaded_to_pc": true, "remote_rawdata_path": "/pc/rawdata/sub-P001",
        "lesion_uploaded": false, "upload_kind": "replace", "replaced_dirs": ["PC: /pc/rawdata_replaced/x"],
    ]

    private func launch() {
        state.executeStageRelayAndLaunch(launchPipeline: true)
        XCTAssertTrue(state.isExecutingLaunch)
    }

    func testExistingScansAreOnlyReplacedAfterConfirmation() async throws {
        try await readyToUpload()
        let refused = StubWorker.error("EXISTING_DATA", Self.refusal, detail: "PC: would change\n  a.nii.gz")
        try stub.reply("push_staged", refused)
        launch()
        await eventually("question") { !state.confirmations.isEmpty }
        var question = state.confirmations[0]
        for fact in ["sub-P001", "ses-01"] { XCTAssertTrue(question.title.contains(fact), question.title) }
        XCTAssertTrue(question.message.contains(Self.refusal))
        XCTAssertTrue(question.message.contains("a.nii.gz"))
        state.answer(question, false)
        await eventually("end") { !state.isExecutingLaunch }
        XCTAssertEqual(stub.requests("push_staged").count, 1)
        XCTAssertEqual(stub.requests("start_job").count, 0)
        XCTAssertEqual(state.bannerStyle, .warning)
        XCTAssertFalse(state.launchCompleted)

        try stub.reply("push_staged", refused, ["result": Self.pushed])
        launch()
        await eventually("question") { !state.confirmations.isEmpty }
        question = state.confirmations[0]
        state.answer(question, true)
        await eventually("end") { !state.isExecutingLaunch }
        let last = try XCTUnwrap(stub.requests("push_staged").last)
        XCTAssertEqual(last["overwrite_existing"] as? Bool, true)
        XCTAssertEqual(last["confirm_new_session"] as? Bool, false)
        XCTAssertEqual(stub.requests("start_job").count, 1)
        XCTAssertTrue(state.launchCompleted)
        XCTAssertTrue(state.launchLogs.contains { $0.contains("/pc/rawdata_replaced/x") })
        XCTAssertEqual(state.launchStages.map(\.state), [.done, .done, .done, .done, .done])
    }

    func testANewSessionOfAKnownSubjectIsConfirmed() async throws {
        try await readyToUpload()
        try stub.reply("push_staged", StubWorker.error("CONFIRM_NEW_SESSION", "sub-P001 already has ses-02"), ["result": Self.pushed])
        launch()
        await eventually("question") { !state.confirmations.isEmpty }
        state.answer(state.confirmations[0], true)
        await eventually("end") { !state.isExecutingLaunch }
        let last = try XCTUnwrap(stub.requests("push_staged").last)
        XCTAssertEqual(last["confirm_new_session"] as? Bool, true)
        XCTAssertEqual(last["overwrite_existing"] as? Bool, false)
    }

    func testAnUploadThatDiffersStartsNoJob() async throws {
        for code in ["UPLOAD_MISMATCH", "PLAN_MISMATCH", "SUBJECT_RUNNING"] {
            state.resetWizard()
            try await readyToUpload()
            try stub.reply("push_staged", StubWorker.error(code, "differs"))
            launch()
            await eventually("end") { !state.isExecutingLaunch }
            XCTAssertEqual(state.confirmations, [], code)
            XCTAssertEqual(stub.requests("start_job").count, 0, code)
            XCTAssertEqual(state.bannerStyle, .error, code)
        }
    }

    func testCancellingWhileAQuestionIsOpenUploadsNothing() async throws {
        try await readyToUpload()
        try stub.reply("push_staged", StubWorker.error("EXISTING_DATA", Self.refusal))
        launch()
        await eventually("question") { !state.confirmations.isEmpty }
        state.cancelLaunchExecution()
        await eventually("end") { !state.isExecutingLaunch }
        XCTAssertEqual(state.confirmations, [])
        XCTAssertEqual(stub.requests("push_staged").count, 1)
    }

    func testASecondRunAtTheSameTimeIsConfirmed() async throws {
        try stub.reply(
            "start_job",
            StubWorker.error("OTHER_JOB_RUNNING", "sub-P002 is still being processed."),
            ["result": ["started": true, "subject_id": "P001", "pid": 42, "message": "started"]]
        )
        let run = Task { await state.startOrRerunJob(subjectId: "P001", lesionMode: .none, fast: true, reusePreproc: false, reuseQc: false) }
        await eventually("question") { !state.confirmations.isEmpty }
        XCTAssertEqual(stub.requests("start_job").last?["allow_concurrent"] as? Bool, false)
        state.answer(state.confirmations[0], true)
        await run.value
        XCTAssertEqual(stub.requests("start_job").last?["allow_concurrent"] as? Bool, true)
        XCTAssertEqual(state.bannerStyle, .success)
    }

    func testACancelledStartIsLookedUpOnThePC() async throws {
        try await readyToUpload()
        try stub.reply("start_job", ["result": [:], "sleep": 30])
        try stub.reply("job_status", result: ["subject_id": "P001", "state": "RUNNING"])
        launch()
        await eventually("start") { stub.requests("start_job").count == 1 }
        state.cancelLaunchExecution()
        await eventually("end") { !state.isExecutingLaunch }
        XCTAssertEqual(stub.requests("job_status").count, 1)
        XCTAssertEqual(state.bannerStyle, .warning)
        XCTAssertTrue(state.bannerMessage?.contains("running on the PC") == true, state.bannerMessage ?? "")
        XCTAssertEqual(state.launchStages[4].state, .done)
    }

    func testAFailedStartSaysWhatThePCReports() async throws {
        try stub.reply("start_job", StubWorker.error("SSH_ERROR", "timed out"))
        try stub.reply("job_status", ["result": ["subject_id": "P001", "state": "FAILED"]], StubWorker.error("SSH_ERROR", "down"))
        for expected in ["not running on the PC", "did not say"] {
            await state.startOrRerunJob(subjectId: "P001", lesionMode: .none, fast: true, reusePreproc: false, reuseQc: false)
            XCTAssertTrue(state.bannerMessage?.contains(expected) == true, state.bannerMessage ?? "")
            XCTAssertEqual(state.bannerStyle, .error)
        }
        // A lost reply is never answered by sending the command again.
        XCTAssertEqual(stub.requests("start_job").count, 2)
    }

    func testUploadProgressStaysOnTheRightStage() {
        state.launchStages = AppState.initialLaunchStages()
        for (stage, expected) in [("push_check", [StageState.active, .pending]), ("push_relay", [.active, .pending]),
                                  ("push_pc", [.done, .active]), ("push_verify", [.done, .active]), ("push_done", [.done, .active])] {
            state.showPushProgress(stage: stage, message: stage, isDirect: false)
            XCTAssertEqual(state.launchStages[1...2].map(\.state), expected, stage)
        }
    }

    // MARK: Sync

    private static let synced: [String: Any] = [
        "synced_to_relay": true, "synced_to_local": true, "local_derivatives_dir": "/mac/derivatives",
        "local_report_path": "", "local_viewer_path": "",
        "machines": [
            ["machine": "Mac mini", "replaced": 2, "kept_newer": 3, "backup_dir": "/mini/sync_backups/x"],
            ["machine": "This Mac", "replaced": 1, "kept_newer": 1, "backup_dir": "/mac/sync_backups/x"],
        ],
        "warnings": ["This Mac: rest/sub-P001 mixes different versions"],
    ]

    func testSyncingARunningSubjectIsConfirmed() async throws {
        let refused = StubWorker.error("SUBJECT_RUNNING", "sub-P001 is being processed")
        try stub.reply("sync_results", refused, refused, ["result": Self.synced])
        for answer in [false, true] {
            let sync = Task { await state.syncResults(subjectId: "P001") }
            await eventually("question") { !state.confirmations.isEmpty }
            state.answer(state.confirmations[0], answer)
            await sync.value
            XCTAssertEqual(stub.requests("sync_results").last?["allow_running"] as? Bool, answer)
            XCTAssertEqual(state.bannerStyle, .warning)
        }
        for fact in ["different versions", "Mac mini: 2 replaced, earlier versions in /mini/sync_backups/x", "Mac mini: 3 newer",
                     "This Mac: 1 replaced, earlier versions in /mac/sync_backups/x", "This Mac: 1 newer"] {
            XCTAssertTrue(state.bannerMessage?.contains(fact) == true, state.bannerMessage ?? "")
        }
    }

    // MARK: Dashboard

    func testFinishedRunWithFailedChecksIsOrangeAndComplete() {
        let subject = SubjectStatus(subjectId: "P001", state: "DONE_REVIEW", stepIndex: 7)
        let pill = SubjectStatusPill(subject: subject)
        XCTAssertEqual(pill.label, "Complete (review failed checks)")
        XCTAssertEqual(pill.color, .orange)
        XCTAssertTrue(subject.isFinished)
        XCTAssertFalse(SubjectStatus(subjectId: "P001", state: "FAILED").isFinished)
    }

    // MARK: Reviewed mask

    func testMaskWithoutRefreshedMetricsIsNotReportedAsSuccess() async throws {
        try stub.reply("upload_reviewed_lesion", result: [
            "subject_id": "P001", "sha256": "abc", "remote_path": "/pc/mask", "relay_path": "", "metrics_updated": false,
        ])
        await state.uploadReviewedLesion(subjectId: "P001", maskPath: "/tmp/mask.nii.gz")
        XCTAssertTrue(state.bannerMessage?.contains("previous mask") == true, state.bannerMessage ?? "no banner")
        XCTAssertEqual(state.bannerStyle, .warning)
    }
}
