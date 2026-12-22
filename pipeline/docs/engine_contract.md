# fMRIPipeline Engine Contract (IPC & CLI)

This document defines the exact JSON-line IPC protocol between the native macOS SwiftUI app (`pipeline/app`, `fMRIPipeline.app`) and the Python engine (`pipeline/engine/worker.py`).

## Transport

- The Swift app spawns `python3 -u pipeline/engine/worker.py serve` as a long-lived child process (or per-task subprocess for cancellable long operations) communicating over newline-delimited UTF-8 JSON on `stdin` / `stdout`.
- `stderr` is reserved for diagnostic crash/debug messages and is never parsed as JSON.
- Every request has the form:
  ```json
  {"id": "req-1", "cmd": "<command>", "params": { ... }}
  ```
- During a long-running request, the worker may emit zero or more streaming event lines with the matching `"id"`:
  ```json
  {"id": "req-1", "event": "progress", "stage": "dcm2niix", "fraction": 0.35, "message": "Converting DICOM folder 1/2..."}
  {"id": "req-1", "event": "log", "line": "rsync: transferring sub-P001_ses-01_T1w.nii.gz"}
  ```
- Every request terminates with exactly one final response line:
  ```json
  {"id": "req-1", "ok": true, "result": { ... }}
  ```
  or on failure:
  ```json
  {"id": "req-1", "ok": false, "error": {"code": "SSH_ERROR", "message": "Human-readable summary", "detail": "Optional stderr/traceback"}}
  ```
- A step that needs the user's word fails before changing anything, with an `error.code` the app turns into a question. `error.message` is the text to show; repeating the command with the flag confirms it:

  | `error.code` | Command | Flag that confirms | Meaning |
  |---|---|---|---|
  | `CONFIRM_NEW_SESSION` | `push_staged` | `confirm_new_session` | The ID already has other sessions (or results without scans) |
  | `EXISTING_DATA` | `push_staged` | `overwrite_existing` | The session is stored with different, or additional, files |
  | `OTHER_JOB_RUNNING` | `start_job` | `allow_concurrent` | Another subject is being processed |
  | `SUBJECT_RUNNING` | `sync_results` | `allow_running` | The results are being rewritten by a run |
- The app waits longer than the engine's own time limits added up (`WorkerClient.Limit`), so the engine can say which step failed. When a `start_job` is cancelled or its reply is lost, the app asks `job_status` rather than sending it again.
- Every command is also invokable as a CLI subcommand (`python3 pipeline/engine/worker.py <command> --json-params '...'`) for testing and shell scripting.

---

## Core Data Models

### `DatasetProfile`
```json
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
```
Notes:
- `transport_mode`: `"relay"` (MBP -> Mac mini -> PC, default) or `"direct"` (MBP -> PC directly).
- Built-in default profiles created on first launch if `profiles.json` does not exist:
  1. `patients`: `default_population="stroke"`, `default_lesion=true`, `relay_root="/Users/molin/fmri-datasets/patients"`, `pc_project_root="/mnt/bigd/patients"`, `local_derivatives_dir="~/Documents/fMRI/derivatives-patients"`.
  2. `controls`: `name="Controls / Pilot (NNC)"`, `default_population="nnc"`, `default_lesion=false`, `relay_root="/Users/molin/.t3/projects/fmri"`, `pc_project_root="/mnt/bigd/fMRI"`, `local_derivatives_dir="~/Documents/fMRI/derivatives"`.

### `SeriesItem` (inside `IngestPlan`)
```json
{
  "id": "s-001",
  "include": true,
  "source_nifti": "/path/to/converted/3_3D_SAG_T1_MPR.nii.gz",
  "source_json": "/path/to/converted/3_3D_SAG_T1_MPR.json",
  "series_number": 3,
  "series_description": "3D SAG T1 MPR",
  "protocol_name": "3D SAG T1 MPR",
  "acquisition_time": "14:29:7.327500",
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
  "match_confidence": "none",
  "clock_residual_s": null,
  "clock_residual_signed_s": null,
  "apply_onset_correction": false,
  "behavior_run": null,
  "fmap_pairing": "none",
  "bids_relpath": "anat/sub-P001_ses-01_T1w.nii.gz",
  "warnings": [],
  "errors": []
}
```
Allowed `modality` values:
- `"T1w"`, `"T2w"`, `"fmap_task"`, `"fmap_hcp"`, `"bold_task"`, `"bold_rest"`, `"ignore"`
Allowed `fmap_pairing` values:
- `"pepolar"` (reversed-PE pair linked), `"syn_fallback"` (no valid pair, fMRIPrep uses SyN), `"none"` (not a BOLD series)
Allowed `match_confidence` values:
- `"exact"` / `"clock"`: the log's trigger time is within 3 s / 30 s of the scan start, by a clock offset that at least two runs agree on (three if it exceeds 10 min). No run is `"exact"` when as many runs support another offset.
- `"ambiguous"`: another offset fits about as well with other partners, or a single run is the only evidence. Needs confirmation.
- `"order"`: a time is missing on one side, so runs of one task family were paired by trigger or session-log order. Needs confirmation.
- `"manual"` (chosen by the user), `"unmatched"` (task BOLD without events), `"none"` (not a task BOLD)

Other fields:
- `acquisition_time` is as dcm2niix writes it: hours, minutes and seconds are not zero-padded.
- `clock_residual_signed_s` (float or null): trigger minus scan start after the session's clock offset; negative when the task started before the scan. `clock_residual_s` is its absolute value.
- `apply_onset_correction` (bool, set by the UI): staging adds `clock_residual_signed_s` to the onsets and records it in `events.json` as `AlignmentCorrection_s`, with a note. `shift_events.py` leaves that field alone.
- `behavior_run` (int or null): run number in the assigned log. Inspection stages a scan under this number, since `motor_events.py` looks up button presses by run number.
- Fieldmaps: a valid `IntendedFor`/`B0Field*` link in a source dataset is kept. Otherwise a BOLD gets the reversed pair of its class (task or HCP rest) that is nearest in time and has its matrix, voxel size and readout time. BOLDs with different pairs run as separate preprocessing passes.

### `BehaviorRun` (inside `IngestPlan`)
```json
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
```

### `IngestPlan`
```json
{
  "mode": "raw_dicom",
  "work_dir": "/tmp/fmripipeline_inspect_xxxx",
  "subject_id": "P001",
  "session_id": "01",
  "population": "stroke",
  "acq_date": "2026-12-19",
  "response_hand": "n/a",
  "notes": "",
  "allow_no_t1w": false,
  "lesion_mask_path": "",
  "dicom_inputs": ["/path/to/dicoms"],
  "behavior_input": "/path/to/behavior",
  "bids_input": "",
  "clock_offset_s": 0.4,
  "series": [ ... ],
  "behavior_runs": [ ... ],
  "sourcedata_files": ["/path/to/behavior/..."],
  "fmap_summary": {
    "task_pair_valid": true,
    "task_pair_dirs": ["j-", "j"],
    "hcp_pair_valid": false,
    "hcp_pair_dirs": [],
    "messages": []
  },
  "behavior_subject_id": "P001",
  "behavior_session_id": "01",
  "behavior_date": "2026-12-19",
  "scan_date": "2026-12-19",
  "input_identity": {"patients": 1, "studies": 1, "scan_dates": ["2026-12-19"]},
  "issues": [
    {
      "id": "clock-residual:s-009:3f1c0a92be47",
      "severity": "error",
      "message": "Series 14 (ep2d_bold_task_EVLAB, 15:29:12): the task was triggered 9.5 s before the scan started, ...",
      "series_id": "s-009",
      "overridable": true,
      "confirmed": false
    }
  ],
  "confirmed_issue_ids": [],
  "_ingest_warnings": [],
  "warnings": [],
  "errors": ["Series 14 (ep2d_bold_task_EVLAB, 15:29:12): the task was triggered 9.5 s before the scan started, ..."],
  "can_stage": false
}
```
- `issues` is the full list of problems; `series_id` is `""` for the plan as a whole. `errors` holds the messages of unconfirmed error issues, `warnings` those of warning issues, and `can_stage` is true when `errors` is empty.
- To accept an overridable error, the UI adds its `id` to `confirmed_issue_ids` and calls `revalidate_plan`. An id contains a hash of the facts it concerns, so a confirmation lapses when they change. Confirmed issues are listed again in the staging preflight warnings.
- Not overridable: several patients in one input, one events file on two scans, no usable events, missing events, invalid IDs, missing scans, duplicate output paths.
- Overridable: an `order` or `ambiguous` match; a residual over 3 s without `apply_onset_correction`; equally large groups of runs that disagree on the clock offset (`clock-tie`, for the whole plan, without an offered correction); a second log of the same task, run and trigger time with other events (`log-versions`); behavior subject, session or date that disagrees with the plan or scan; scans of several visits; events of another task than the scan's; events that outlast the scan by more than one block (20 s); behavior run different from the staged run.
- `clock_offset_s` (trigger minus scan start) is worked out from the logs as assigned now, on every `revalidate_plan`. It is null unless at least two runs agree on it and no other offset has as much support; ambiguous matches do not outvote others. An aborted run counts when its log and its scan agree with the others.
- Two dates are one visit when scans or logs of the same subject on both are at most 3 h apart: a session past midnight needs no answer about dates.
- `behavior_*` and `scan_date` are `""` when unknown, and comma-separated if the logs disagree. `input_identity` has counts and dates only (0 = the input does not say). Names and IDs from the scans are never stored, logged or shown.
- `session_id` left blank on inspection comes from the matched logs. If nothing names a session, it becomes `01` with a warning. A pre-BIDS folder with several sessions is refused until one is chosen.
- `_ingest_warnings` (optional) holds the messages from inspection. Pass it back unchanged, or `revalidate_plan` drops them.
- `work_dir` holds the converted images, never the unzipped DICOMs. It is deleted by the next inspection after the plan was staged, or after a day.

### `StagedBundle` (returned by `stage_bids`)
```json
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
        "fieldmaps": ["sub-P001/ses-01/fmap/..."],
        "bold": ["sub-P001/ses-01/func/..."]
      }
    ],
    "warnings": [],
    "errors": []
  }
}
```

Staged JSON files lose the keys that name an experimenter or operator, also in `events.json` and `sourcedata`; image sidecars lose everything that identifies the person or visit as well. `TriggerWallClock` stays: the clocks are matched by it. Other behavior files (`.tsv`, `.mat`, ...) are copied as they are.

### `SubjectStatus` (returned in `list_subjects` & `job_status`)
```json
{
  "subject_id": "P001",
  "population": "stroke",
  "sessions": ["01"],
  "unprocessed_sessions": [],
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
```
Allowed `state` values: `"NOT_STARTED"`, `"RUNNING"`, `"DONE"`, `"DONE_REVIEW"`, `"INCOMPLETE_QC"`, `"FAILED"`, `"UNKNOWN"`.
- `RUNNING` means the subject's `flock` is held. The PID file never decides it, and `pid` is null in any other state.
- `DONE_REVIEW` is a finished run with complete, consistent outputs in which a scientific control failed: all outputs are kept, at step 7/7.
- `unprocessed_sessions` lists sessions the last run has not seen: absent from its plan, or stored or replaced after it started, whenever it was staged. `state` still describes the last run.
- Progress restarts at each `=== <time> START sub-<label>` header (`1/7` in older logs), so an early failure reports step 0.

---

## Commands

| Command | Params | Result |
|---|---|---|
| `ping` | `{}` | `{"version": "1.0.0", "python": "3.13.x", "known_tasks": [...]}` |
| `list_profiles` | `{}` | `{"profiles": [DatasetProfile], "active_profile_id": "patients"}` |
| `save_profile` | `{"profile": DatasetProfile, "set_active": true}` | `{"profile": DatasetProfile, "profiles": [DatasetProfile], "active_profile_id": "..."}` |
| `delete_profile` | `{"profile_id": "..."}` | `{"profiles": [DatasetProfile], "active_profile_id": "..."}` |
| `check_connectivity` | `{"profile_id": "..."}` | `{"dcm2niix": CheckItem, "viewer_app": CheckItem, "relay": CheckItem, "pc": CheckItem, "containers": {"fmriprep": bool, "mriqc": bool, "lesion": bool, "freesurfer_license": bool}, "pc_disk_free_gb": float\|null, "relay_disk_free_gb": float\|null, "all_ready": bool}` |
| `inspect_raw` | `{"dicom_paths": [str], "behavior_path": str\|"", "subject_id": str\|"", "session_id": str\|"" (empty: from the logs, else `"01"`), "population": str\|"stroke", "response_hand": str\|"n/a", "dcm2niix_path": str\|""}` | `IngestPlan` |
| `inspect_bids` | `{"bids_path": str, "subject_id": str\|"", "session_id": str\|"", "population": str\|"stroke", "response_hand": str\|"n/a"}` | `IngestPlan` |
| `revalidate_plan` | `{"plan": IngestPlan}` | `IngestPlan` (recomputes `fmap_pairing`, `bids_relpath`, `warnings`, `errors`, `can_stage` after user edits in UI) |
| `stage_bids` | `{"plan": IngestPlan, "profile_id": "..."}` | `StagedBundle` |
| `push_staged` | `{"profile_id": "...", "bundle": StagedBundle, "confirm_new_session": false, "overwrite_existing": false}` | `{"uploaded_to_relay": bool, "uploaded_to_pc": bool, "remote_rawdata_path": str, "lesion_uploaded": bool, "upload_kind": "new_subject"\|"new_session"\|"resume"\|"replace", "replaced_dirs": [str]}` |
| `remote_plan` | `{"profile_id": "...", "subject_id": "..."}` | `{"subject": str, "passes": [...], "warnings": [...], "lesion_mask": str\|null, "lesion_source": str\|null}` |
| `list_subjects` | `{"profile_id": "..."}` | `{"profile_id": "...", "subjects": [SubjectStatus]}` |
| `start_job` | `{"profile_id": "...", "subject_id": "...", "lesion_mode": "none"\|"auto"\|"reuse", "fast": false, "reuse_preproc": false, "reuse_qc": false, "total_threads": int\|null, "total_mem_mb": int\|null, "allow_concurrent": false}` | `{"started": true, "subject_id": "...", "pid": int\|null, "message": "..."}` |
| `stop_job` | `{"profile_id": "...", "subject_id": "..."}` | `{"stopped": true, "subject_id": "...", "message": "..."}` |
| `job_status` | `{"profile_id": "...", "subject_id": "..."}` | `SubjectStatus` |
| `tail_log` | `{"profile_id": "...", "subject_id": "...", "lines": 200}` | `{"subject_id": "...", "lines": [str], "total_bytes": int}` |
| `upload_reviewed_lesion` | `{"profile_id": "...", "subject_id": "...", "mask_path": "..."}` | `{"subject_id": "...", "sha256": str, "remote_path": str, "relay_path": str, "metrics_updated": bool, "warnings": [str], "backups": [str]}` |
| `sync_results` | `{"profile_id": "...", "subject_id": str\|"", "allow_running": false}` | `{"synced_to_relay": bool, "synced_to_local": bool, "local_derivatives_dir": str, "local_report_path": str, "local_viewer_path": str, "warnings": [str], "machines": [{"machine": "Mac mini"\|"This Mac", "replaced": int, "kept_newer": int, "backup_dir": str}]}` |

**`push_staged`** compares the staged files with the relay and the PC (by content) before writing to either.
- Always refused while the subject is running (`SUBJECT_RUNNING`) or when `bundle.preflight.ok` is false.
- An upload that was cut off resumes without a question: everything stored is identical and only the rest is sent.
- Existing files are never changed, merged or deleted. With `overwrite_existing`, the stored session and its `sourcedata` first go to `<root>/rawdata_replaced/<timestamp>/` on each machine that differs. On both machines, copies of `participants.tsv` and `*_sessions.tsv` go there too and the rows of what is replaced are removed, before anything is uploaded: an upload that is cut off cannot mix two people's rows.
- When the subject has no other session, `derivatives/lesion/sub-<label>/` moves along, since its masks belong to the old scans. The refusal and the log say so. The copy on this Mac stays, and each sync warns about it.
- Afterwards the files on the PC (`UPLOAD_MISMATCH`) and `preprocess.py plan` for the session (`PLAN_MISMATCH`) must equal what was staged. Do not call `start_job` after either error.

**`upload_reviewed_lesion`** (and a mask in a staged bundle) requires a complete `.nii.gz`, 3D, only 0 and 1, not empty, on the grid of the subject's raw T1w on the PC (`INVALID_MASK`), and an idle subject. A mask it replaces is copied to `<root>/lesion_replaced/<timestamp>/` on this Mac, the relay and the PC. When `metrics_updated` is false, `warnings` says that the volume and QC image still describe the previous mask: show it as a warning, not as success.

**`sync_results`** runs `code/sync_from_pc.sh` on every hop, without `--delete`: files newer on the receiving machine are kept, and replaced files go to `sync_backups/<timestamp>/` beside its derivatives folder (`backup_dir`). `machines` has these counts for each hop. `warnings`, each starting with the machine's name, lists trees that now mix versions or no longer exist on the source, reviewed masks that differ from the source's, and files the Mac mini kept, because this Mac then does not get the PC's version.

Remote paths in a profile must be absolute: `~` is not expanded (`CONFIG_ERROR`).

Where `CheckItem` is:
```json
{"ok": true, "label": "Mac mini Relay", "detail": "molins-mac-mini (100.112.173.61)", "path_or_host": "100.112.173.61"}
```
