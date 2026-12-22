#!/usr/bin/env python3
"""Print what the real worker answers to the app, as one JSON object, for the Swift contract test.

Runs every command that needs no scanner files against the stand-in machines of test_relay_local.py:
  replies   command -> its result
  refusals  error code -> the error, for the refusals the app turns into a question
  limits    command -> the engine's own time limits for its steps, added up (seconds)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_relay_local import NEW, OLD, LocalMachines, nifti, put, worker  # noqa: E402
from relay_client import RelayClient, default_runner  # noqa: E402


def samples(machines: LocalMachines) -> dict:
    out: dict = {"replies": {}, "refusals": {}, "limits": {}}
    limits: list[float] = []

    def runner(argv, **kwargs):
        limits.append(kwargs["timeout"])
        return default_runner(argv, **kwargs)

    def ask(cmd, **params):
        limits.clear()
        answer = worker.handle_request_dict(
            {"id": "s", "cmd": cmd, "params": params}, client_factory=lambda profile: RelayClient(profile, runner=runner)
        )
        # A refusal ends early, so only the longest run of a command counts.
        out["limits"][cmd] = max(sum(limits), out["limits"].get(cmd, 0))
        if answer["ok"]:
            out["replies"][cmd] = answer["result"]
        else:
            out["refusals"][answer["error"]["code"]] = answer["error"]
        return answer.get("result")

    root, pc = machines.root, machines.pc
    put(root / "code/config.sh", "image_python() { return 1; }\n")
    for script in Path(machines.profile["pc_code_dir"]).glob("*.py"):
        put(root / "code" / script.name, script.read_text())
    put(root / "code/process_subject.sh", '#!/bin/bash\necho "started (PID 42)"\n').chmod(0o755)
    profile = {**machines.profile, "pc_code_dir": str(root / "code"), "local_staging_dir": str(root / "staging")}
    with mock.patch.object(worker.profiles, "get_profile", return_value=profile):
        first = machines.stage("ana", mask=nifti(values=[1]))
        plan = ask("inspect_bids", bids_path=str(Path(first["staging_dir"]) / "rawdata"), subject_id="P001", session_id="01")
        plan["confirmed_issue_ids"] = [i["id"] for i in plan.get("issues", []) if i.get("overridable")]
        ask("stage_bids", plan=ask("revalidate_plan", plan=plan))

        ask("push_staged", bundle=first)
        ask("push_staged", bundle=machines.stage("ana", ses="02"))
        other = machines.stage("ben", mask=nifti(values=[1, 1]))
        ask("push_staged", bundle=other)
        ask("push_staged", bundle=other, overwrite_existing=True)
        ask("remote_plan", subject_id="P001")
        machines.log("P001", "DONE_REVIEW", time.strftime("%Y-%m-%d %H:%M:%S START sub-P001 ", time.localtime(OLD)))
        ask("list_subjects")
        ask("job_status", subject_id="P001")
        ask("tail_log", subject_id="P001")
        put(root / "edited.nii.gz", nifti(values=[1, 1, 1]))
        ask("upload_reviewed_lesion", subject_id="P001", mask_path=str(root / "edited.nii.gz"))
        table = "rest/sub-P001/sub-P001_desc-fc_summary.tsv"
        put(pc / "derivatives" / table, "older", OLD)
        put(machines.local / table, "newer", NEW)
        put(pc / "derivatives/rest/sub-P001/map.tsv", "new", NEW)
        ask("sync_results", subject_id="P001")
        ask("start_job", subject_id="P001")
        ask("stop_job", subject_id="P001")
        ask("check_connectivity")
        machines.run_lock("P001")
        ask("sync_results", subject_id="P001")
        ask("start_job", subject_id="P002")
    return out


if __name__ == "__main__":
    machines = LocalMachines()
    machines.setUp()
    try:
        print(json.dumps(samples(machines)))
    finally:
        machines.doCleanups()
