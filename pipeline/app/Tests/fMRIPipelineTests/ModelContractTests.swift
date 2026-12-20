import Foundation
import XCTest
@testable import fMRIPipeline

final class ModelContractTests: XCTestCase {
    private let decoder = JSONDecoder()
    private let encoder: JSONEncoder = {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        return enc
    }()

    func testDatasetProfileRoundTrip() throws {
        let json = """
        {
          "id": "patients",
          "name": "Patients (Clinical / Stroke)",
          "default_population": "stroke",
          "default_lesion": true,
          "transport_mode": "relay",
          "relay_host": "100.112.173.61",
          "relay_user": "molin",
          "relay_root": "/Users/molin/fmri-datasets/patients",
          "relay_code_dir": "/Users/molin/.t3/projects/fmri/code",
          "pc_host": "molinpc-lan",
          "pc_direct_host": "molinpc",
          "pc_user": "molin",
          "pc_project_root": "/mnt/bigd/patients",
          "pc_software_root": "/mnt/bigd/fMRI",
          "pc_code_dir": "/mnt/bigd/fMRI/code",
          "local_derivatives_dir": "/Users/molin/Documents/fMRI/derivatives-patients",
          "local_staging_dir": "/Users/molin/Library/Caches/fMRIPipeline/staging",
          "dcm2niix_path": "",
          "viewer_app_path": "/Applications/fMRIViewer.app",
          "total_threads": 16,
          "total_mem_mb": 28000
        }
        """
        let profile = try decoder.decode(DatasetProfile.self, from: Data(json.utf8))
        XCTAssertEqual(profile.id, "patients")
        XCTAssertEqual(profile.defaultPopulation, "stroke")
        XCTAssertTrue(profile.defaultLesion)
        XCTAssertEqual(profile.transportMode, "relay")
        XCTAssertEqual(profile.totalThreads, 16)
        XCTAssertEqual(profile.totalMemMb, 28000)

        let reencoded = try encoder.encode(profile)
        let roundTripped = try decoder.decode(DatasetProfile.self, from: reencoded)
        XCTAssertEqual(roundTripped, profile)

        let rawDict = try XCTUnwrap(try JSONSerialization.jsonObject(with: reencoded) as? [String: Any])
        XCTAssertEqual(rawDict["default_population"] as? String, "stroke")
        XCTAssertEqual(rawDict["pc_project_root"] as? String, "/mnt/bigd/patients")
        XCTAssertEqual(rawDict["total_mem_mb"] as? Int, 28000)
    }

    func testSeriesItemAndIngestPlanRoundTrip() throws {
        let json = """
        {
          "mode": "raw_dicom",
          "work_dir": "/tmp/fmripipeline_inspect_xxxx",
          "subject_id": "P001",
          "session_id": "01",
          "population": "stroke",
          "acq_date": "2026-12-19",
          "response_hand": "n/a",
          "notes": "",
          "lesion_mask_path": "",
          "dicom_inputs": ["/path/to/dicoms"],
          "behavior_input": "/path/to/behavior",
          "bids_input": "",
          "clock_offset_s": 0.4,
          "series": [
            {
              "id": "s-001",
              "include": true,
              "source_nifti": "/path/to/converted/3_3D_SAG_T1_MPR.nii.gz",
              "source_json": "/path/to/converted/3_3D_SAG_T1_MPR.json",
              "series_number": 3,
              "series_description": "3D SAG T1 MPR",
              "protocol_name": "3D SAG T1 MPR",
              "acquisition_time": "14:29:37.327500",
              "acquisition_date": "2026-12-15",
              "modality": "T1w",
              "task": "",
              "run": 1,
              "fmap_acq": "",
              "pe_direction": "",
              "pe_label": "",
              "tr_s": 2.25,
              "n_volumes": 1,
              "duration_s": 2.25,
              "image_type": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"],
              "matched_events_tsv": "",
              "matched_events_json": "",
              "match_confidence": "exact",
              "clock_residual_s": null,
              "fmap_pairing": "none",
              "bids_relpath": "anat/sub-P001_ses-01_T1w.nii.gz",
              "warnings": [],
              "errors": []
            }
          ],
          "behavior_runs": [
            {
              "id": "b-001",
              "task": "almsemanticvisual",
              "run": 1,
              "attempt": 1,
              "status": "completed",
              "trigger_wallclock": "2026-12-15T15:47:54.582-08:00",
              "events_tsv": "/path/to/events.tsv",
              "events_json": "/path/to/events.json",
              "onset_shift_added_s": 0.0,
              "n_events": 92,
              "last_event_s": 398.5,
              "matched_series_id": "s-007",
              "auxiliary_files": [],
              "notes": ""
            }
          ],
          "sourcedata_files": ["/path/to/behavior/file.csv"],
          "fmap_summary": {
            "task_pair_valid": true,
            "task_pair_dirs": ["j-", "j"],
            "hcp_pair_valid": false,
            "hcp_pair_dirs": [],
            "messages": []
          },
          "warnings": [],
          "errors": [],
          "can_stage": true
        }
        """
        let plan = try decoder.decode(IngestPlan.self, from: Data(json.utf8))
        XCTAssertEqual(plan.subjectId, "P001")
        XCTAssertEqual(plan.sessionId, "01")
        XCTAssertEqual(plan.clockOffsetS, 0.4)
        XCTAssertTrue(plan.canStage)
        XCTAssertEqual(plan.series.count, 1)
        XCTAssertEqual(plan.series[0].bidsRelpath, "anat/sub-P001_ses-01_T1w.nii.gz")
        XCTAssertNil(plan.series[0].clockResidualS)
        XCTAssertEqual(plan.behaviorRuns.count, 1)
        XCTAssertEqual(plan.behaviorRuns[0].nEvents, 92)
        XCTAssertTrue(plan.fmapSummary.taskPairValid)
        XCTAssertEqual(plan.fmapSummary.taskPairDirs, ["j-", "j"])

        let reencoded = try encoder.encode(plan)
        let roundTripped = try decoder.decode(IngestPlan.self, from: reencoded)
        XCTAssertEqual(roundTripped, plan)
    }

    func testStagedBundleRoundTrip() throws {
        let json = """
        {
          "staging_dir": "/Users/molin/Library/Caches/fMRIPipeline/staging/patients/sub-P001_ses-01_20261219-233000",
          "subject_id": "P001",
          "session_id": "01",
          "population": "stroke",
          "acq_date": "2026-12-19",
          "response_hand": "n/a",
          "notes": "",
          "lesion_mask_staged": "",
          "lesion_mask_sha256": "",
          "rawdata_files": ["sub-P001/ses-01/anat/sub-P001_ses-01_T1w.nii.gz"],
          "sourcedata_count": 14,
          "preflight": {
            "ok": true,
            "passes": [
              {
                "key": "00_tasks_ses-01",
                "session": "01",
                "rest": false,
                "correction": "PEPOLAR",
                "anatomy": "sub-P001/ses-01/anat",
                "fieldmaps": ["sub-P001/ses-01/fmap/a.nii.gz"],
                "bold": ["sub-P001/ses-01/func/b.nii.gz"]
              }
            ],
            "warnings": [],
            "errors": []
          }
        }
        """
        let bundle = try decoder.decode(StagedBundle.self, from: Data(json.utf8))
        XCTAssertEqual(bundle.subjectId, "P001")
        XCTAssertEqual(bundle.sourcedataCount, 14)
        XCTAssertTrue(bundle.preflight.ok)
        XCTAssertEqual(bundle.preflight.passes.first?.correction, "PEPOLAR")

        let reencoded = try encoder.encode(bundle)
        let roundTripped = try decoder.decode(StagedBundle.self, from: reencoded)
        XCTAssertEqual(roundTripped, bundle)
    }

    func testSubjectStatusRoundTrip() throws {
        let json = """
        {
          "subject_id": "P001",
          "population": "stroke",
          "sessions": ["01"],
          "response_hand": "right",
          "note": "",
          "state": "RUNNING",
          "step_index": 2,
          "step_total": 7,
          "step_label": "2/7 preprocessing and run inventory",
          "pid": 48123,
          "is_locked": true,
          "lesion_source": "nnunet",
          "lesion_volume_cm3": 34.2,
          "has_report_remote": false,
          "has_report_local": false,
          "local_report_path": "",
          "local_viewer_path": "",
          "local_derivatives_synced": false,
          "last_updated": "2026-12-19T23:45:00-08:00",
          "log_path": "/mnt/bigd/patients/logs/sub-P001_pipeline.log"
        }
        """
        let status = try decoder.decode(SubjectStatus.self, from: Data(json.utf8))
        XCTAssertEqual(status.subjectId, "P001")
        XCTAssertEqual(status.state, "RUNNING")
        XCTAssertEqual(status.stepIndex, 2)
        XCTAssertEqual(status.pid, 48123)
        XCTAssertEqual(status.lesionVolumeCm3, 34.2)

        let reencoded = try encoder.encode(status)
        let roundTripped = try decoder.decode(SubjectStatus.self, from: reencoded)
        XCTAssertEqual(roundTripped, status)
    }

    func testConnectivityReportRoundTrip() throws {
        let json = """
        {
          "dcm2niix": {"ok": true, "label": "dcm2niix", "detail": "v1.0.2024", "path_or_host": "/opt/homebrew/bin/dcm2niix"},
          "viewer_app": {"ok": true, "label": "fMRIViewer.app", "detail": "Installed", "path_or_host": "/Applications/fMRIViewer.app"},
          "relay": {"ok": true, "label": "Mac mini Relay", "detail": "molins-mac-mini (100.112.173.61)", "path_or_host": "100.112.173.61"},
          "pc": {"ok": true, "label": "Processing PC", "detail": "molinpc", "path_or_host": "molinpc-lan"},
          "containers": {"fmriprep": true, "mriqc": true, "lesion": true, "freesurfer_license": true},
          "pc_disk_free_gb": 1420.5,
          "relay_disk_free_gb": 310.2,
          "all_ready": true
        }
        """
        let report = try decoder.decode(ConnectivityReport.self, from: Data(json.utf8))
        XCTAssertTrue(report.allReady)
        XCTAssertTrue(report.containers.freesurferLicense)
        XCTAssertEqual(report.pcDiskFreeGb, 1420.5)
        XCTAssertEqual(report.relay.pathOrHost, "100.112.173.61")

        let reencoded = try encoder.encode(report)
        let roundTripped = try decoder.decode(ConnectivityReport.self, from: reencoded)
        XCTAssertEqual(roundTripped, report)
    }

    func testWorkerEventAndErrorRoundTrip() throws {
        let progressJSON = """
        {"id": "req-1", "event": "progress", "stage": "dcm2niix", "fraction": 0.35, "message": "Converting DICOM folder 1/2..."}
        """
        let progressEvent = try decoder.decode(WorkerEvent.self, from: Data(progressJSON.utf8))
        XCTAssertEqual(
            progressEvent,
            .progress(id: "req-1", stage: "dcm2niix", fraction: 0.35, message: "Converting DICOM folder 1/2...")
        )
        let reencodedProgress = try encoder.encode(progressEvent)
        XCTAssertEqual(try decoder.decode(WorkerEvent.self, from: reencodedProgress), progressEvent)

        let logJSON = """
        {"id": "req-1", "event": "log", "line": "rsync: transferring sub-P001_ses-01_T1w.nii.gz"}
        """
        let logEvent = try decoder.decode(WorkerEvent.self, from: Data(logJSON.utf8))
        XCTAssertEqual(logEvent, .log(id: "req-1", line: "rsync: transferring sub-P001_ses-01_T1w.nii.gz"))
        let reencodedLog = try encoder.encode(logEvent)
        XCTAssertEqual(try decoder.decode(WorkerEvent.self, from: reencodedLog), logEvent)

        let errJSON = """
        {"code": "SSH_ERROR", "message": "Human-readable summary", "detail": "Optional stderr/traceback"}
        """
        let err = try decoder.decode(WorkerError.self, from: Data(errJSON.utf8))
        XCTAssertEqual(err.code, "SSH_ERROR")
        XCTAssertEqual(err.message, "Human-readable summary")
        XCTAssertEqual(err.detail, "Optional stderr/traceback")
    }

    func testIngestPlanAllowNoT1wAndIngestWarningsRoundTrip() throws {
        // 1. Omitted fields default to false / []
        let minimalJSON = """
        {
          "mode": "raw_dicom",
          "work_dir": "",
          "subject_id": "P002",
          "session_id": "02",
          "population": "stroke",
          "acq_date": "2026-12-20",
          "response_hand": "n/a",
          "notes": "",
          "lesion_mask_path": "",
          "dicom_inputs": [],
          "behavior_input": "",
          "bids_input": "",
          "clock_offset_s": null,
          "series": [],
          "behavior_runs": [],
          "sourcedata_files": [],
          "fmap_summary": {
            "task_pair_valid": false,
            "task_pair_dirs": [],
            "hcp_pair_valid": false,
            "hcp_pair_dirs": [],
            "messages": []
          },
          "warnings": [],
          "errors": [],
          "can_stage": false
        }
        """
        let defaultPlan = try decoder.decode(IngestPlan.self, from: Data(minimalJSON.utf8))
        XCTAssertFalse(defaultPlan.allowNoT1w)
        XCTAssertEqual(defaultPlan.ingestWarnings, [])

        // 2. Explicit fields round-trip with exact wire keys allow_no_t1w and _ingest_warnings
        let explicitJSON = """
        {
          "mode": "raw_dicom",
          "work_dir": "/tmp/inspect",
          "subject_id": "P002",
          "session_id": "02",
          "population": "stroke",
          "acq_date": "2026-12-20",
          "response_hand": "right",
          "notes": "Follow-up visit",
          "lesion_mask_path": "",
          "allow_no_t1w": true,
          "dicom_inputs": [],
          "behavior_input": "",
          "bids_input": "",
          "clock_offset_s": null,
          "series": [],
          "behavior_runs": [],
          "sourcedata_files": [],
          "fmap_summary": {
            "task_pair_valid": false,
            "task_pair_dirs": [],
            "hcp_pair_valid": false,
            "hcp_pair_dirs": [],
            "messages": []
          },
          "_ingest_warnings": ["Excluded aborted behavior run: aborted/task-reading_events.tsv"],
          "warnings": ["Excluded aborted behavior run: aborted/task-reading_events.tsv"],
          "errors": [],
          "can_stage": true
        }
        """
        let plan = try decoder.decode(IngestPlan.self, from: Data(explicitJSON.utf8))
        XCTAssertTrue(plan.allowNoT1w)
        XCTAssertEqual(plan.ingestWarnings, ["Excluded aborted behavior run: aborted/task-reading_events.tsv"])

        let encoded = try encoder.encode(plan)
        let rawDict = try XCTUnwrap(try JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        XCTAssertEqual(rawDict["allow_no_t1w"] as? Bool, true)
        XCTAssertEqual(
            rawDict["_ingest_warnings"] as? [String],
            ["Excluded aborted behavior run: aborted/task-reading_events.tsv"]
        )

        let roundTripped = try decoder.decode(IngestPlan.self, from: encoded)
        XCTAssertEqual(roundTripped, plan)
    }

    @MainActor
    func testAppStateDefaultsTaskPickerAndDerivativesDetection() throws {
        let state = AppState()
        XCTAssertEqual(state.sessionIdInput, "")
        XCTAssertEqual(state.acqDateInput, "")
        XCTAssertFalse(state.taskPickerOptions.contains("hcprest"))
        XCTAssertTrue(state.taskPickerOptions.contains("readinglocalizer"))

        state.sessionIdInput = "02"
        state.acqDateInput = "2026-12-20"
        state.resetWizard()
        XCTAssertEqual(state.sessionIdInput, "")
        XCTAssertEqual(state.acqDateInput, "")

        let fm = FileManager.default
        let tmpRoot = fm.temporaryDirectory.appendingPathComponent("fmripipeline_test_\(UUID().uuidString)")
        defer { try? fm.removeItem(at: tmpRoot) }

        XCTAssertFalse(AppState.directoryHasSubject(tmpRoot.path, fileManager: fm))
        try fm.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        XCTAssertFalse(AppState.directoryHasSubject(tmpRoot.path, fileManager: fm))

        let nestedSub = tmpRoot.appendingPathComponent("firstlevel/sub-NNC005", isDirectory: true)
        try fm.createDirectory(at: nestedSub, withIntermediateDirectories: true)
        XCTAssertTrue(AppState.directoryHasSubject(tmpRoot.path, fileManager: fm))
    }

    func testWorkerClientConcurrentSerializationAndCancellation() async throws {
        guard (try? WorkerInstallation.resolve()) != nil else {
            throw XCTSkip("Worker installation not available in test environment")
        }

        let client = WorkerClient()
        defer {
            Task { await client.shutdown() }
        }

        // Prime persistent worker and capture PID
        let first = try await client.ping()
        XCTAssertFalse(first.version.isEmpty)
        let initialPid = await client.persistentProcessPid
        XCTAssertNotNil(initialPid)

        // Fire 12 concurrent requests on the shared persistent worker to verify strict FIFO serialization
        let results = try await withThrowingTaskGroup(of: PingResult.self) { group in
            for _ in 0..<12 {
                group.addTask {
                    try await client.ping()
                }
            }
            var collected: [PingResult] = []
            for try await res in group {
                collected.append(res)
            }
            return collected
        }
        XCTAssertEqual(results.count, 12)
        for res in results {
            XCTAssertEqual(res.version, first.version)
        }
        let pidAfterBurst = await client.persistentProcessPid
        XCTAssertEqual(pidAfterBurst, initialPid)

        // Launch concurrent requests and cancel several queued waiters; remaining & subsequent calls must succeed
        let tasks: [Task<PingResult, Error>] = (0..<8).map { _ in
            Task {
                try await client.ping()
            }
        }
        for idx in [1, 3, 5] {
            tasks[idx].cancel()
        }
        var succeeded = 0
        for (idx, task) in tasks.enumerated() {
            do {
                let res = try await task.value
                XCTAssertEqual(res.version, first.version)
                succeeded += 1
            } catch is CancellationError {
                XCTAssertTrue([1, 3, 5].contains(idx))
            }
        }
        XCTAssertGreaterThanOrEqual(succeeded, 5)

        // Persistent worker remains healthy and usable after waiter cancellations
        let afterCancel = try await client.ping()
        XCTAssertEqual(afterCancel.version, first.version)
        let pidAfterCancel = await client.persistentProcessPid
        XCTAssertEqual(pidAfterCancel, initialPid)

        await client.shutdown()
    }
}
