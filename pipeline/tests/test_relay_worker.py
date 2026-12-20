#!/usr/bin/env python3
"""Unit and integration tests for profiles.py, relay_client.py, and worker.py."""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import profiles  # noqa: E402
import relay_client  # noqa: E402
import worker  # noqa: E402
from profiles import ProfileError  # noqa: E402
from relay_client import (  # noqa: E402
    CommandResult,
    FMRIPREP_SUB_FILTERS,
    FIRSTLEVEL_SUB_FILTERS,
    FREESURFER_SUB_FILTERS,
    MRIQC_SUB_FILTERS,
    REMOTE_INSPECT_SUBJECTS_SCRIPT,
    REMOTE_LIST_DERIV_DIRS_SCRIPT,
    REMOTE_STOP_JOB_SCRIPT,
    REMOTE_TAIL_LOG_SCRIPT,
    REMOTE_TSV_MERGE_SCRIPT,
    RelayClient,
    RelayError,
    VALIDATION_SUB_FILTERS,
    _remote_rsync_spec,
    default_runner,
    parse_pipeline_log_progress,
    validate_subject_id,
)


class MockRunner:
    """Deterministic fake subprocess runner recording every invocation."""

    def __init__(self, handler=None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler

    def __call__(
        self,
        argv: list[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
        line_cb=None,
        env: dict[str, str] | None = None,
    ) -> CommandResult:
        call = {
            "argv": list(argv),
            "input_text": input_text,
            "timeout": timeout,
            "env": dict(env) if env else None,
        }
        self.calls.append(call)
        if self._handler is not None:
            res = self._handler(call)
        else:
            res = CommandResult(0, "", "")
        if line_cb is not None and res.stdout:
            for ln in res.stdout.splitlines():
                if ln:
                    line_cb(ln)
        return res


class ProfilesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_env = os.environ.get("FMRIPIPELINE_CONFIG_DIR")
        os.environ["FMRIPIPELINE_CONFIG_DIR"] = self._tmpdir.name

    def tearDown(self) -> None:
        if self._orig_env is None:
            os.environ.pop("FMRIPIPELINE_CONFIG_DIR", None)
        else:
            os.environ["FMRIPIPELINE_CONFIG_DIR"] = self._orig_env
        self._tmpdir.cleanup()

    def test_first_load_creates_defaults_with_0600_permissions(self) -> None:
        store = profiles.list_profiles()
        self.assertEqual(store["active_profile_id"], "patients")
        ids = [p["id"] for p in store["profiles"]]
        self.assertEqual(ids, ["patients", "controls"])

        patients = profiles.get_profile("patients")
        self.assertEqual(patients["default_population"], "stroke")
        self.assertTrue(patients["default_lesion"])
        self.assertEqual(patients["transport_mode"], "relay")
        self.assertEqual(patients["relay_host"], "100.112.173.61")
        self.assertEqual(patients["pc_host"], "molinpc-lan")
        self.assertEqual(patients["pc_direct_host"], "molinpc")
        self.assertEqual(patients["pc_project_root"], "/mnt/bigd/patients")
        self.assertEqual(patients["pc_software_root"], "/mnt/bigd/fMRI")
        self.assertTrue(patients["local_derivatives_dir"].endswith("/Documents/fMRI/derivatives-patients"))
        self.assertFalse(patients["local_derivatives_dir"].startswith("~"))

        controls = profiles.get_profile("controls")
        self.assertEqual(controls["default_population"], "nnc")
        self.assertFalse(controls["default_lesion"])
        self.assertEqual(controls["pc_project_root"], "/mnt/bigd/fMRI")

        pfile = profiles.profiles_path()
        self.assertTrue(pfile.is_file())
        mode = stat.S_IMODE(pfile.stat().st_mode)
        self.assertEqual(mode, 0o600)

    def test_profile_crud_and_delete_guards(self) -> None:
        custom = profiles.get_profile("patients")
        custom["id"] = "study2"
        custom["name"] = "Study 2 Direct"
        custom["transport_mode"] = "direct"
        custom["total_threads"] = 8
        custom["total_mem_mb"] = 16000

        saved = profiles.save_profile(custom, set_active=True)
        self.assertEqual(saved["active_profile_id"], "study2")
        self.assertEqual(len(saved["profiles"]), 3)
        self.assertEqual(profiles.get_profile()["id"], "study2")

        # Update existing profile
        custom["total_threads"] = 12
        profiles.save_profile(custom, set_active=False)
        self.assertEqual(profiles.get_profile("study2")["total_threads"], 12)

        # Delete active profile -> falls back to first remaining
        after_del = profiles.delete_profile("study2")
        self.assertEqual(after_del["active_profile_id"], "patients")
        self.assertEqual([p["id"] for p in after_del["profiles"]], ["patients", "controls"])

        # Delete second profile, then refuse deleting the last remaining profile
        profiles.delete_profile("controls")
        with self.assertRaises(ProfileError):
            profiles.delete_profile("patients")

    def test_profile_validation_rejects_bad_inputs(self) -> None:
        base = profiles.get_profile("patients")

        bad_cases = [
            ("id", "bad id with spaces"),
            ("transport_mode", "ssh-magic"),
            ("relay_host", "100.112.173.61\nwhoami"),
            ("pc_host", "-oProxyCommand=evil"),
            ("pc_project_root", "/mnt/bigd/patients\x00evil"),
            ("relay_user", "molin bad"),
            ("total_threads", 0),
            ("total_threads", True),
            ("total_mem_mb", -100),
            ("default_lesion", "yes"),
        ]
        for key, value in bad_cases:
            cand = dict(base)
            cand[key] = value
            with self.subTest(key=key, value=value):
                with self.assertRaises(ProfileError):
                    profiles.validate_profile(cand)


class RelaySecurityAndTransportTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.patients_profile = profiles.default_profiles()[0]
        self.patients_profile["local_derivatives_dir"] = str(Path(self._tmpdir.name) / "deriv-patients")
        self.direct_profile = dict(self.patients_profile)
        self.direct_profile["transport_mode"] = "direct"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_subject_id_validation(self) -> None:
        self.assertEqual(validate_subject_id("P001"), "P001")
        self.assertEqual(validate_subject_id("sub-NNC005"), "NNC005")
        for bad in ("", "sub-", "P001; rm -rf /", "../etc", "P001\nid", "P_001", "P-001", "P 01"):
            with self.subTest(bad=bad):
                with self.assertRaises(RelayError) as ctx:
                    validate_subject_id(bad)
                self.assertEqual(ctx.exception.code, "VALIDATION_ERROR")

    def test_relay_vs_direct_ssh_construction_and_quoting(self) -> None:
        relay_runner = MockRunner(lambda c: CommandResult(0, "ok", ""))
        relay_client_obj = RelayClient(self.patients_profile, runner=relay_runner)
        relay_client_obj.run_on_pc("echo 'hello world'")
        argv = relay_runner.calls[0]["argv"]
        self.assertEqual(argv[0], "ssh")
        self.assertIn("BatchMode=yes", argv)
        self.assertIn("ConnectTimeout=8", argv)
        self.assertIn("ServerAliveInterval=15", argv)
        self.assertEqual(argv[-2], "molin@100.112.173.61")
        inner_tokens = shlex.split(argv[-1])
        self.assertEqual(inner_tokens[0], "ssh")
        self.assertIn("BatchMode=yes", inner_tokens)
        self.assertEqual(inner_tokens[-2], "molin@molinpc-lan")
        self.assertEqual(inner_tokens[-1], "echo 'hello world'")

        direct_runner = MockRunner(lambda c: CommandResult(0, "ok", ""))
        direct_client = RelayClient(self.direct_profile, runner=direct_runner)
        direct_client.run_on_pc("echo safe")
        d_argv = direct_runner.calls[0]["argv"]
        self.assertEqual(d_argv[-2], "molin@molinpc")
        self.assertEqual(d_argv[-1], "echo safe")

        with self.assertRaises(RelayError):
            direct_client.run_on_relay("hostname")

    def test_shlex_quoting_with_special_path_characters(self) -> None:
        prof = dict(self.direct_profile)
        prof["pc_project_root"] = "/mnt/bigd/patients $(touch /tmp/pwn)"
        runner = MockRunner(lambda c: CommandResult(0, '{"subject":"P001","passes":[],"warnings":[]}', ""))
        client = RelayClient(prof, runner=runner)
        client.remote_plan("P001")
        remote_cmd = runner.calls[0]["argv"][-1]
        # Must be single-quoted by shlex.quote, never bare $(...)
        self.assertIn("PROJECT='/mnt/bigd/patients $(touch /tmp/pwn)'", remote_cmd)

    def test_remote_rsync_spec_and_injection_safe_quoting(self) -> None:
        # Direct helper checks
        self.assertEqual(
            _remote_rsync_spec("molin@pc", "/tmp/my dir;id/patients/rawdata/"),
            "molin@pc:'/tmp/my dir;id/patients/rawdata/'",
        )
        self.assertEqual(
            _remote_rsync_spec("molin@pc", "/tmp/my dir;id/patients", trailing_slash=True),
            "molin@pc:'/tmp/my dir;id/patients/'",
        )
        self.assertEqual(
            _remote_rsync_spec("molin@pc", "/tmp/my dir;id/patients/mask.nii.gz"),
            "molin@pc:'/tmp/my dir;id/patients/mask.nii.gz'",
        )

        # End-to-end relay mode push_staged, upload_reviewed_lesion, and sync_results with spaces + ';'
        prof = dict(self.patients_profile)
        prof["relay_root"] = "/tmp/relay dir;id/patients"
        prof["pc_project_root"] = "/tmp/my dir;id/patients"
        prof["local_derivatives_dir"] = str(Path(self._tmpdir.name) / "local_deriv")

        staging = Path(self._tmpdir.name) / "staging" / "sub-P001"
        raw = staging / "rawdata"
        (raw / "sub-P001" / "ses-01" / "anat").mkdir(parents=True)
        (raw / "sourcedata" / "sub-P001").mkdir(parents=True)
        (raw / "dataset_description.json").write_text('{"Name":"test"}', encoding="utf-8")
        (raw / ".bidsignore").write_text("sourcedata/\n", encoding="utf-8")
        (raw / "participants.tsv").write_text("participant_id\tpopulation\nsub-P001\tstroke\n", encoding="utf-8")
        lesion_file = staging / "sub-P001_space-T1w_desc-reviewed_mask.nii.gz"
        lesion_file.write_bytes(b"mask-data")
        lesion_sha = hashlib.sha256(b"mask-data").hexdigest()
        pc_lesion_path = (
            "/tmp/my dir;id/patients/derivatives/lesion/sub-P001/anat/"
            "sub-P001_space-T1w_desc-reviewed_mask.nii.gz"
        )

        def handler(call: dict[str, Any]) -> CommandResult:
            if call["input_text"] and pc_lesion_path in call["input_text"]:
                return CommandResult(0, json.dumps({pc_lesion_path: lesion_sha}), "")
            if call["argv"][0] == "ssh" and '"fs_dirs"' in call["argv"][-1]:
                return CommandResult(
                    0,
                    json.dumps({"subjects": ["P001"], "dirs": ["reports", "fmriprep/sub-P001"], "fs_dirs": []}),
                    "",
                )
            return CommandResult(0, "{}", "")

        runner = MockRunner(handler)
        client = RelayClient(prof, runner=runner)
        client.push_staged(
            {
                "staging_dir": str(staging),
                "subject_id": "P001",
                "lesion_mask_staged": str(lesion_file),
                "lesion_mask_sha256": lesion_sha,
            }
        )
        client.upload_reviewed_lesion("P001", str(lesion_file))
        client.sync_results(subject_id="P001")

        def assert_remote_spec_quoted(spec: str, expected_prefix: str) -> None:
            dest, remote_path_expr = spec.split(":", 1)
            self.assertIn("@", dest)
            # Remote shell parses remote_path_expr into exactly ONE literal argument (zero ';' splitting)
            parsed = shlex.split(remote_path_expr)
            self.assertEqual(len(parsed), 1, f"Unquoted remote rsync path: {spec!r}")
            self.assertTrue(parsed[0].startswith(expected_prefix), f"Unexpected path {parsed[0]!r}")
            self.assertTrue(remote_path_expr.startswith("'") and remote_path_expr.endswith("'"))

        local_rsyncs = [c["argv"] for c in runner.calls if c["argv"][0] == "rsync"]
        self.assertGreater(len(local_rsyncs), 0)
        for rc in local_rsyncs:
            remote_args = [tok for tok in rc if tok.startswith("molin@")]
            self.assertEqual(len(remote_args), 1, f"Expected one remote spec in {rc!r}")
            assert_remote_spec_quoted(remote_args[0], "/tmp/relay dir;id/patients")

        # Relay-executed rsync calls run inside ssh relay <shlex.join(argv)>
        relay_rsync_ssh = [
            c["argv"][-1]
            for c in runner.calls
            if c["argv"][0] == "ssh" and c["argv"][-1].startswith("rsync ")
        ]
        self.assertGreater(len(relay_rsync_ssh), 0)
        for cmd in relay_rsync_ssh:
            # 1. Relay shell parses the command into one argv without executing ';id'
            relay_tokens = shlex.split(cmd)
            self.assertEqual(relay_tokens[0], "rsync")
            self.assertNotIn(";", relay_tokens)
            self.assertNotIn("id", relay_tokens)
            # 2. The PC destination token inside rsync argv is itself quoted for PC's remote shell
            pc_specs = [tok for tok in relay_tokens if tok.startswith("molin@molinpc-lan:")]
            self.assertEqual(len(pc_specs), 1, f"Expected one PC spec in {relay_tokens!r}")
            assert_remote_spec_quoted(pc_specs[0], "/tmp/my dir;id/patients")


class DefaultRunnerStreamingTest(unittest.TestCase):
    def test_streaming_large_stderr_does_not_deadlock(self) -> None:
        script = (
            "import sys\n"
            "sys.stderr.write('E' * 200000)\n"
            "sys.stderr.flush()\n"
            "for i in range(5):\n"
            "    print(f'line-{i}', flush=True)\n"
            "sys.stderr.write('TAIL-ERR')\n"
            "sys.stderr.flush()\n"
        )
        streamed: list[str] = []
        res = default_runner(
            [sys.executable, "-c", script],
            timeout=10.0,
            line_cb=streamed.append,
        )
        self.assertEqual(res.returncode, 0)
        self.assertEqual(streamed, [f"line-{i}" for i in range(5)])
        self.assertEqual(len(res.stderr), 200000 + len("TAIL-ERR"))
        self.assertTrue(res.stderr.endswith("TAIL-ERR"))

    def test_streaming_enforces_wall_clock_timeout(self) -> None:
        # Continuously emits stdout lines so a per-line timeout would never expire.
        script = (
            "import sys, time\n"
            "i = 0\n"
            "while True:\n"
            "    print(f'tick-{i}', flush=True)\n"
            "    i += 1\n"
            "    time.sleep(0.1)\n"
        )
        streamed: list[str] = []
        import time

        t0 = time.monotonic()
        with self.assertRaises(RelayError) as ctx:
            default_runner(
                [sys.executable, "-c", script],
                timeout=0.45,
                line_cb=streamed.append,
            )
        elapsed = time.monotonic() - t0
        self.assertEqual(ctx.exception.code, "TIMEOUT_ERROR")
        self.assertIsInstance(ctx.exception.__cause__, subprocess.TimeoutExpired)
        self.assertLess(elapsed, 3.0)
        self.assertGreaterEqual(len(streamed), 1)


class RemoteScriptsLocalExecutionTest(unittest.TestCase):
    """Run the embedded remote Python scripts directly on real temp directories."""

    def test_tsv_merge_script_preserves_existing_and_upserts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            part_tsv = Path(tmp) / "participants.tsv"
            part_tsv.write_text(
                "participant_id\tpopulation\tresponse_hand\tage\n"
                "sub-P001\tstroke\tright\t64\n"
                "sub-P002\tstroke\tleft\t58\n",
                encoding="utf-8",
            )

            # Upsert: update P001 with new column 'note' and 'n/a' for response_hand (must preserve 'right'!),
            # and append P003.
            payload = {
                "target": str(part_tsv),
                "key_col": "participant_id",
                "columns": ["participant_id", "population", "response_hand", "note"],
                "rows": [
                    {
                        "participant_id": "sub-P001",
                        "population": "stroke",
                        "response_hand": "n/a",
                        "note": "left MCA",
                    },
                    {
                        "participant_id": "sub-P003",
                        "population": "stroke",
                        "response_hand": "right",
                        "note": "new subject",
                    },
                ],
            }
            proc = subprocess.run(
                [sys.executable, "-c", REMOTE_TSV_MERGE_SCRIPT],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                check=True,
            )
            meta = json.loads(proc.stdout)
            self.assertEqual(meta["rows"], 3)

            with part_tsv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual([r["participant_id"] for r in rows], ["sub-P001", "sub-P002", "sub-P003"])
            # P001 preserved existing response_hand='right' and age='64', added note='left MCA'
            self.assertEqual(rows[0]["response_hand"], "right")
            self.assertEqual(rows[0]["age"], "64")
            self.assertEqual(rows[0]["note"], "left MCA")
            # P002 untouched, new column filled with n/a
            self.assertEqual(rows[1]["age"], "58")
            self.assertEqual(rows[1]["note"], "n/a")
            # P003 added, missing age filled with n/a
            self.assertEqual(rows[2]["age"], "n/a")
            self.assertEqual(rows[2]["note"], "new subject")

            # Also verify creating a brand-new sessions.tsv from scratch
            ses_tsv = Path(tmp) / "sub-P003" / "sub-P003_sessions.tsv"
            ses_payload = {
                "target": str(ses_tsv),
                "key_col": "session_id",
                "columns": ["session_id", "acq_date"],
                "rows": [{"session_id": "ses-01", "acq_date": "2026-12-19"}],
            }
            subprocess.run(
                [sys.executable, "-c", REMOTE_TSV_MERGE_SCRIPT],
                input=json.dumps(ses_payload),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(ses_tsv.is_file())
            self.assertIn("ses-01\t2026-12-19", ses_tsv.read_text(encoding="utf-8"))

    def test_inspect_subjects_script_with_real_flock_and_lesion_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "pc_project"
            local_deriv = Path(tmp) / "local_deriv"
            (root / "rawdata" / "sub-P001" / "ses-01").mkdir(parents=True)
            (root / "rawdata" / "sub-P002" / "ses-01").mkdir(parents=True)
            (root / "rawdata" / "sub-P003" / "ses-01").mkdir(parents=True)
            (root / "rawdata" / "sub-P004" / "ses-01").mkdir(parents=True)
            (root / "logs").mkdir(parents=True)
            (root / "derivatives" / "reports").mkdir(parents=True)

            (root / "rawdata" / "participants.tsv").write_text(
                "participant_id\tpopulation\tresponse_hand\tnote\n"
                "sub-P001\tstroke\tright\tactive run\n"
                "sub-P002\tstroke\tleft\tdone run\n"
                "sub-P003\tstroke\tn/a\tcrashed run\n"
                "sub-P004\tstroke\tright\tfresh\n",
                encoding="utf-8",
            )

            # P001: actively locked (RUNNING) at step 2/7 with reviewed lesion mask
            lock_p1 = root / "logs" / "sub-P001_pipeline.lock"
            lock_p1.touch()
            (root / "logs" / "sub-P001_status").write_text("RUNNING\n", encoding="utf-8")
            (root / "logs" / "sub-P001_pipeline.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
            (root / "logs" / "sub-P001_pipeline.log").write_text(
                "=== 2026-12-19 10:00:00 1/7 scan quality (MRIQC)\n"
                "=== 2026-12-19 10:15:00 1.5/7 lesion segmentation (nnU-Net, Truzman et al. 2026)\n"
                "=== 2026-12-19 10:30:00 2/7 preprocessing and run inventory\n",
                encoding="utf-8",
            )
            lesion_p1 = root / "derivatives" / "lesion" / "sub-P001" / "anat"
            lesion_p1.mkdir(parents=True)
            (lesion_p1 / "sub-P001_space-T1w_desc-nnunet_mask.nii.gz").write_bytes(b"nn")
            (lesion_p1 / "sub-P001_space-T1w_desc-reviewed_mask.nii.gz").write_bytes(b"rev")
            (lesion_p1 / "sub-P001_space-T1w_desc-reviewed_metrics.json").write_text(
                json.dumps({"volume_cm3": 34.2123}), encoding="utf-8"
            )

            # P002: DONE with remote + local report and 3D viewer
            (root / "logs" / "sub-P002_status").write_text("DONE\n", encoding="utf-8")
            (root / "logs" / "sub-P002_pipeline.log").write_text(
                "=== 2026-12-19 08:00:00 1/7 scan quality (MRIQC)\n"
                "=== 2026-12-19 11:00:00 7/7 report and output verification\n"
                "=== 2026-12-19 11:05:00 DONE: /mnt/bigd/patients/derivatives/reports/sub-P002.html\n",
                encoding="utf-8",
            )
            (root / "derivatives" / "reports" / "sub-P002.html").write_text("<html/>", encoding="utf-8")
            (local_deriv / "reports").mkdir(parents=True)
            (local_deriv / "reports" / "sub-P002.html").write_text("<html/>", encoding="utf-8")
            (local_deriv / "surface" / "sub-P002").mkdir(parents=True)
            (local_deriv / "surface" / "sub-P002" / "sub-P002_desc-3d_viewer.html").write_text("<html/>", encoding="utf-8")

            # P003: stale RUNNING status with dead PID and unlocked lockfile -> must reconcile as FAILED!
            (root / "logs" / "sub-P003_status").write_text("RUNNING\n", encoding="utf-8")
            (root / "logs" / "sub-P003_pipeline.pid").write_text("9999999\n", encoding="utf-8")
            (root / "logs" / "sub-P003_pipeline.lock").touch()
            (root / "logs" / "sub-P003_pipeline.log").write_text(
                "=== 2026-12-19 09:00:00 1/7 scan quality (MRIQC)\n"
                "=== 2026-12-19 09:10:00 3/7 events\n",
                encoding="utf-8",
            )

            # Hold an exclusive flock on P001's lockfile from this parent process while subprocess inspects
            lock_fd = os.open(str(lock_p1), os.O_RDWR)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                proc = subprocess.run(
                    [sys.executable, "-c", REMOTE_INSPECT_SUBJECTS_SCRIPT, str(root)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)

            prof = profiles.default_profiles()[0]
            prof["pc_project_root"] = str(root)
            prof["local_derivatives_dir"] = str(local_deriv)
            runner = MockRunner(lambda c: CommandResult(0, proc.stdout, ""))
            client = RelayClient(prof, runner=runner)
            subjects = client.list_subjects()

            # RUNNING subject (P001) must be sorted first!
            self.assertEqual(subjects[0]["subject_id"], "P001")
            by_id = {s["subject_id"]: s for s in subjects}

            p1 = by_id["P001"]
            self.assertEqual(p1["state"], "RUNNING")
            self.assertTrue(p1["is_locked"])
            self.assertEqual(p1["step_index"], 2)
            self.assertEqual(p1["step_total"], 7)
            self.assertEqual(p1["step_label"], "2/7 preprocessing and run inventory")
            self.assertEqual(p1["lesion_source"], "reviewed")
            self.assertAlmostEqual(p1["lesion_volume_cm3"], 34.212, places=3)

            p2 = by_id["P002"]
            self.assertEqual(p2["state"], "DONE")
            self.assertEqual(p2["step_index"], 7)
            self.assertTrue(p2["has_report_remote"])
            self.assertTrue(p2["has_report_local"])
            self.assertTrue(p2["local_derivatives_synced"])
            self.assertTrue(p2["local_viewer_path"].endswith("sub-P002_desc-3d_viewer.html"))

            p3 = by_id["P003"]
            self.assertEqual(p3["state"], "FAILED")
            self.assertFalse(p3["is_locked"])
            self.assertEqual(p3["step_index"], 3)

            p4 = by_id["P004"]
            self.assertEqual(p4["state"], "NOT_STARTED")
            self.assertEqual(p4["step_index"], 0)

    def test_tail_log_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "sub-P001_pipeline.log"
            log.write_text("\n".join(f"line {i}" for i in range(1, 51)) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-c", REMOTE_TAIL_LOG_SCRIPT, str(log), "5"],
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(proc.stdout)
            self.assertEqual(data["lines"], ["line 46", "line 47", "line 48", "line 49", "line 50"])
            self.assertEqual(data["total_bytes"], log.stat().st_size)

    def test_stop_job_script_kills_detached_descendant_processes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir(parents=True)
            child_pid_file = root / "child.pid"

            # Parent simulates process_subject.sh; child starts in a NEW session/pgid
            # (just like apptainer/fmriprep) so os.killpg alone would miss it!
            parent_code = (
                "import signal, subprocess, sys, time\n"
                "from pathlib import Path\n"
                "child = subprocess.Popen(\n"
                "    [sys.executable, '-c', 'import time; time.sleep(60)'],\n"
                "    start_new_session=True,\n"
                ")\n"
                "Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')\n"
                "signal.signal(signal.SIGTERM, lambda s, f: sys.exit(143))\n"
                "time.sleep(60)\n"
            )
            parent = subprocess.Popen(
                [sys.executable, "-c", parent_code, str(child_pid_file), "process_subject", "P001"],
                start_new_session=True,
            )
            child_pid: int | None = None
            try:
                import time

                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not child_pid_file.is_file():
                    time.sleep(0.05)
                self.assertTrue(child_pid_file.is_file(), "Child PID file was not created")
                child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())

                (root / "logs" / "sub-P001_pipeline.pid").write_text(f"{parent.pid}\n", encoding="utf-8")

                stop_res = subprocess.run(
                    [sys.executable, "-c", REMOTE_STOP_JOB_SCRIPT, str(root), "P001"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=10,
                )
                payload = json.loads(stop_res.stdout)
                self.assertTrue(payload["stopped"])
                self.assertEqual(payload["pid"], parent.pid)
                self.assertIn(child_pid, payload["descendants"])

                # Both parent and detached child must exit promptly after SIGTERM
                parent.wait(timeout=5)
                child_dead = False
                wait_until = time.monotonic() + 5.0
                while time.monotonic() < wait_until:
                    try:
                        os.kill(child_pid, 0)
                    except ProcessLookupError:
                        child_dead = True
                        break
                    time.sleep(0.05)
                self.assertTrue(child_dead, f"Detached child PID {child_pid} remained alive after stop_job")
            finally:
                if parent.poll() is None:
                    parent.kill()
                    parent.wait(timeout=5)
                if child_pid is not None:
                    try:
                        os.kill(child_pid, 9)
                    except OSError:
                        pass


class LogStepParsingTest(unittest.TestCase):
    def test_parse_all_steps_and_rerun_reset(self) -> None:
        log = (
            "=== 2026-12-18 09:00:00 1/7 scan quality (MRIQC)\n"
            "=== 2026-12-18 09:30:00 2/7 preprocessing and run inventory\n"
            "=== 2026-12-18 10:00:00 FAILED (exit 1). Restoring previous subject outputs.\n"
            "=== 2026-12-19 08:00:00 1/7 scan quality (MRIQC)\n"
            "=== 2026-12-19 08:15:00 1.5/7 lesion segmentation (nnU-Net, Truzman et al. 2026)\n"
            "=== 2026-12-19 09:00:00 5/7 controls, calibration, visit replication and production blocks\n"
            "=== 2026-12-19 09:20:00 Block GLS, repeat runs and known-null simulations\n"
        )
        p = parse_pipeline_log_progress(log)
        self.assertEqual(p["step_index"], 5)
        self.assertEqual(p["step_total"], 7)
        self.assertIn("Block GLS", p["step_label"])
        self.assertEqual(p["terminal_tag"], "")

        failed_log = (
            "=== 2026-12-19 08:00:00 1/7 scan quality (MRIQC)\n"
            "=== 2026-12-19 08:40:00 4/7 task GLMs and resting-state analysis\n"
            "=== 2026-12-19 08:45:00 FAILED (exit 143). Restoring previous subject outputs.\n"
        )
        pf = parse_pipeline_log_progress(failed_log)
        self.assertEqual(pf["step_index"], 4)
        self.assertEqual(pf["terminal_tag"], "FAILED")
        self.assertIn("4/7 task GLMs", pf["step_label"])

        inc_log = (
            "=== 2026-12-19 08:00:00 1/7 scan quality (MRIQC)\n"
            "=== 2026-12-19 10:00:00 7/7 report and output verification\n"
            "=== 2026-12-19 10:02:00 INCOMPLETE_QC: /mnt/bigd/patients/derivatives/reports/sub-P001.html\n"
        )
        pi = parse_pipeline_log_progress(inc_log)
        self.assertEqual(pi["step_index"], 7)
        self.assertEqual(pi["terminal_tag"], "INCOMPLETE_QC")


class OperationsMockTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.prof = profiles.default_profiles()[0]
        self.prof["local_derivatives_dir"] = str(Path(self._tmpdir.name) / "deriv-patients")
        self.prof["viewer_app_path"] = str(Path(self._tmpdir.name) / "fMRIViewer.app")
        Path(self.prof["viewer_app_path"]).mkdir(parents=True)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_start_job_flags_and_conflict_rejection(self) -> None:
        runner = MockRunner(
            lambda c: CommandResult(0, "started sub-P001 in the background (PID 48123)\n", "")
        )
        client = RelayClient(self.prof, runner=runner)

        res = client.start_job(
            "P001",
            lesion_mode="reuse",
            fast=True,
            reuse_preproc=True,
            reuse_qc=True,
            total_threads=8,
            total_mem_mb=16000,
        )
        self.assertTrue(res["started"])
        self.assertEqual(res["pid"], 48123)
        inner_tokens = shlex.split(runner.calls[0]["argv"][-1])
        pc_cmd = inner_tokens[-1]
        self.assertIn("PROJECT=/mnt/bigd/patients", pc_cmd)
        self.assertIn("SOFTWARE=/mnt/bigd/fMRI", pc_cmd)
        self.assertIn("TOTAL_THREADS=8", pc_cmd)
        self.assertIn("TOTAL_MEM_MB=16000", pc_cmd)
        self.assertIn("--reuse-lesion", pc_cmd)
        self.assertIn("--fast", pc_cmd)
        self.assertIn("--reuse-preproc", pc_cmd)
        self.assertIn("--reuse-qc", pc_cmd)

        # Auto lesion + reuse_preproc must fail locally before SSH!
        with self.assertRaises(RelayError) as ctx:
            client.start_job("P001", lesion_mode="auto", reuse_preproc=True)
        self.assertEqual(ctx.exception.code, "CONFLICT_ERROR")
        self.assertEqual(len(runner.calls), 1)

        # Auto lesion alone uses --lesion
        client.start_job("P001", lesion_mode="auto")
        pc_cmd2 = shlex.split(runner.calls[1]["argv"][-1])[-1]
        self.assertIn("--lesion", pc_cmd2)
        self.assertNotIn("--reuse-lesion", pc_cmd2)

    def test_push_staged_relay_no_delete_and_sha_check(self) -> None:
        staging = Path(self._tmpdir.name) / "staging" / "sub-P001"
        raw = staging / "rawdata"
        (raw / "sub-P001" / "ses-01" / "anat").mkdir(parents=True)
        (raw / "sourcedata" / "sub-P001").mkdir(parents=True)
        (raw / "dataset_description.json").write_text('{"Name":"test"}', encoding="utf-8")
        (raw / "participants.tsv").write_text("participant_id\tpopulation\nsub-P001\tstroke\n", encoding="utf-8")
        (raw / "sub-P001" / "sub-P001_sessions.tsv").write_text(
            "session_id\tacq_date\nses-01\t2026-12-19\n", encoding="utf-8"
        )
        (raw / "sub-P001" / "ses-01" / "anat" / "sub-P001_ses-01_T1w.nii.gz").write_bytes(b"t1w")
        (raw / "sourcedata" / "sub-P001" / "notes.txt").write_text("beh", encoding="utf-8")

        lesion_file = staging / "sub-P001_space-T1w_desc-reviewed_mask.nii.gz"
        lesion_file.write_bytes(b"mask-bytes-12345")
        lesion_sha = hashlib.sha256(b"mask-bytes-12345").hexdigest()
        pc_lesion_path = "/mnt/bigd/patients/derivatives/lesion/sub-P001/anat/sub-P001_space-T1w_desc-reviewed_mask.nii.gz"

        def handler(call: dict[str, Any]) -> CommandResult:
            argv = call["argv"]
            if argv[0] == "ssh" and call["input_text"] and pc_lesion_path in call["input_text"]:
                return CommandResult(0, json.dumps({pc_lesion_path: lesion_sha}), "")
            return CommandResult(0, "{}", "")

        runner = MockRunner(handler)
        client = RelayClient(self.prof, runner=runner)
        progress_events: list[tuple[str, float, str]] = []
        result = client.push_staged(
            {
                "staging_dir": str(staging),
                "subject_id": "P001",
                "session_id": "01",
                "lesion_mask_staged": str(lesion_file),
                "lesion_mask_sha256": lesion_sha,
            },
            progress_cb=lambda s, f, m: progress_events.append((s, f, m)),
        )
        self.assertTrue(result["uploaded_to_relay"])
        self.assertTrue(result["uploaded_to_pc"])
        self.assertTrue(result["lesion_uploaded"])
        self.assertEqual(result["remote_rawdata_path"], "/mnt/bigd/patients/rawdata/sub-P001")
        self.assertGreater(len(progress_events), 3)

        # Verify --delete was NEVER passed in any rsync call (local or remote)!
        for c in runner.calls:
            joined = " ".join(c["argv"])
            self.assertNotIn("--delete", joined)

        # Verify --ignore-existing and --include=/.bidsignore were passed for root BIDS metadata
        root_json_calls = [c for c in runner.calls if "--ignore-existing" in " ".join(c["argv"])]
        self.assertEqual(len(root_json_calls), 2)  # once to relay, once relay->PC
        for call in root_json_calls:
            joined = " ".join(call["argv"])
            self.assertIn("--include=/*.json", joined)
            self.assertIn("--include=/.bidsignore", joined)
            self.assertIn("--exclude=*", joined)

        # Verify .bidsignore alone (without root *.json) still triggers root metadata sync in direct mode
        staging_only_bi = Path(self._tmpdir.name) / "staging_bi" / "sub-P002"
        raw_bi = staging_only_bi / "rawdata"
        (raw_bi / "sub-P002" / "ses-01" / "anat").mkdir(parents=True)
        (raw_bi / ".bidsignore").write_text("sourcedata/\n", encoding="utf-8")
        direct_prof = dict(self.prof)
        direct_prof["transport_mode"] = "direct"
        bi_runner = MockRunner(lambda c: CommandResult(0, "{}", ""))
        RelayClient(direct_prof, runner=bi_runner).push_staged(
            {"staging_dir": str(staging_only_bi), "subject_id": "P002"}
        )
        bi_root_calls = [c["argv"] for c in bi_runner.calls if c["argv"][0] == "rsync" and "--ignore-existing" in c["argv"]]
        self.assertEqual(len(bi_root_calls), 1)
        self.assertIn("--include=/.bidsignore", bi_root_calls[0])

        # Verify CHECKSUM_ERROR when PC returns mismatched SHA-256
        bad_runner = MockRunner(
            lambda c: CommandResult(0, json.dumps({pc_lesion_path: "0" * 64}), "")
            if (c["input_text"] and pc_lesion_path in c["input_text"])
            else CommandResult(0, "{}", "")
        )
        bad_client = RelayClient(self.prof, runner=bad_runner)
        with self.assertRaises(RelayError) as ctx:
            bad_client.push_staged(
                {
                    "staging_dir": str(staging),
                    "subject_id": "P001",
                    "lesion_mask_staged": str(lesion_file),
                    "lesion_mask_sha256": lesion_sha,
                }
            )
        self.assertEqual(ctx.exception.code, "CHECKSUM_ERROR")

    def test_upload_reviewed_lesion_copies_locally_verifies_and_refreshes_metrics(self) -> None:
        src_mask = Path(self._tmpdir.name) / "edited_mask.nii.gz"
        src_mask.write_bytes(b"reviewed-mask-data")
        expected_sha = hashlib.sha256(b"reviewed-mask-data").hexdigest()
        pc_path = "/mnt/bigd/patients/derivatives/lesion/sub-P001/anat/sub-P001_space-T1w_desc-reviewed_mask.nii.gz"

        def handler(call: dict[str, Any]) -> CommandResult:
            if call["input_text"] and pc_path in call["input_text"]:
                return CommandResult(0, json.dumps({pc_path: expected_sha}), "")
            return CommandResult(0, "metrics ok", "")

        runner = MockRunner(handler)
        client = RelayClient(self.prof, runner=runner)
        res = client.upload_reviewed_lesion("P001", str(src_mask))
        self.assertEqual(res["sha256"], expected_sha)
        self.assertEqual(res["remote_path"], pc_path)
        self.assertTrue(res["metrics_updated"])
        local_copy = (
            Path(self.prof["local_derivatives_dir"])
            / "lesion"
            / "sub-P001"
            / "anat"
            / "sub-P001_space-T1w_desc-reviewed_mask.nii.gz"
        )
        self.assertTrue(local_copy.is_file())
        self.assertEqual(local_copy.read_bytes(), b"reviewed-mask-data")

    def test_sync_results_relay_preserves_local_reviewed_mask_and_excludes_heavy_files(self) -> None:
        local_deriv = Path(self.prof["local_derivatives_dir"])
        rev_mask = local_deriv / "lesion" / "sub-P001" / "anat" / "sub-P001_space-T1w_desc-reviewed_mask.nii.gz"
        rev_mask.parent.mkdir(parents=True)
        rev_mask.write_bytes(b"local-reviewed-edit")
        relay_mask_path = "/Users/molin/fmri-datasets/patients/derivatives/lesion/sub-P001/anat/sub-P001_space-T1w_desc-reviewed_mask.nii.gz"

        def handler(call: dict[str, Any]) -> CommandResult:
            if call["input_text"] and relay_mask_path in call["input_text"]:
                # Remote differs -> must preserve all local review derivatives!
                return CommandResult(0, json.dumps({relay_mask_path: "different_hash"}), "")
            if call["argv"][0] == "ssh" and '"fs_dirs"' in call["argv"][-1]:
                return CommandResult(
                    0,
                    json.dumps({"dirs": ["reports", "lesion/sub-P001", "firstlevel/sub-P001"], "fs_dirs": []}),
                    "",
                )
            return CommandResult(0, "synced", "")

        runner = MockRunner(handler)
        client = RelayClient(self.prof, runner=runner)
        res = client.sync_results(subject_id="P001")
        self.assertTrue(res["synced_to_relay"])
        self.assertTrue(res["synced_to_local"])

        # Step 1 ran sync_from_pc.sh --no-delete on relay
        first_ssh = runner.calls[0]["argv"][-1]
        self.assertIn("sync_from_pc.sh --no-delete P001", first_ssh)
        self.assertIn("PC_HOST=molinpc-lan", first_ssh)

        # Verify local rsync calls used --update, never --delete, excluded estimates/ and preserved reviewed mask
        rsync_calls = [c["argv"] for c in runner.calls if c["argv"][0] == "rsync"]
        self.assertGreaterEqual(len(rsync_calls), 2)
        for rc in rsync_calls:
            self.assertIn("--update", rc)
            self.assertNotIn("--delete", rc)
        lesion_rsync = [rc for rc in rsync_calls if "lesion/sub-P001/" in rc[-1]][0]
        self.assertIn("--exclude=anat/*_desc-reviewed_*", lesion_rsync)
        self.assertIn("--exclude=anat/*_desc-lesion_qc.png", lesion_rsync)

    def test_sync_results_matching_reviewed_mask_allows_pc_metrics_and_direct_mode(self) -> None:
        local_deriv = Path(self.prof["local_derivatives_dir"])
        rev_mask = local_deriv / "lesion" / "sub-P001" / "anat" / "sub-P001_space-T1w_desc-reviewed_mask.nii.gz"
        rev_mask.parent.mkdir(parents=True)
        rev_mask.write_bytes(b"same-mask-bytes")
        same_sha = hashlib.sha256(b"same-mask-bytes").hexdigest()
        relay_mask_path = "/Users/molin/fmri-datasets/patients/derivatives/lesion/sub-P001/anat/sub-P001_space-T1w_desc-reviewed_mask.nii.gz"

        def handler(call: dict[str, Any]) -> CommandResult:
            if call["input_text"] and relay_mask_path in call["input_text"]:
                return CommandResult(0, json.dumps({relay_mask_path: same_sha}), "")
            if call["argv"][0] == "ssh" and '"fs_dirs"' in call["argv"][-1]:
                return CommandResult(0, json.dumps({"dirs": ["lesion/sub-P001"], "fs_dirs": []}), "")
            return CommandResult(0, "ok", "")

        runner = MockRunner(handler)
        client = RelayClient(self.prof, runner=runner)
        client.sync_results(subject_id="P001")
        lesion_rsync = [c["argv"] for c in runner.calls if c["argv"][0] == "rsync" and "lesion/sub-P001/" in c["argv"][-1]][0]
        self.assertIn("--exclude=anat/sub-P001_space-T1w_desc-reviewed_mask.nii.gz", lesion_rsync)
        self.assertNotIn("--exclude=anat/*_desc-reviewed_*", lesion_rsync)

        # Direct mode with .../derivatives invokes local code/sync_from_pc.sh --no-delete
        direct_prof = dict(self.prof)
        direct_prof["transport_mode"] = "direct"
        direct_prof["local_derivatives_dir"] = str(Path(self._tmpdir.name) / "direct_proj" / "derivatives")
        d_runner = MockRunner(lambda c: CommandResult(0, "ok", ""))
        d_client = RelayClient(direct_prof, runner=d_runner)
        d_res = d_client.sync_results(subject_id="P001")
        self.assertFalse(d_res["synced_to_relay"])
        self.assertTrue(d_res["synced_to_local"])
        self.assertEqual(len(d_runner.calls), 1)
        self.assertTrue(d_runner.calls[0]["argv"][0].endswith("code/sync_from_pc.sh"))
        self.assertEqual(d_runner.calls[0]["argv"][1:], ["--no-delete", "P001"])

    def test_lightweight_sync_derivatives_filters_subject_and_all_modes(self) -> None:
        # Use direct mode with non-'derivatives' basename so _sync_derivatives_via_rsync is invoked directly.
        prof = dict(self.prof)
        prof["transport_mode"] = "direct"
        local_deriv = Path(self._tmpdir.name) / "deriv-lightweight"
        prof["local_derivatives_dir"] = str(local_deriv)

        # Seed a local reviewed lesion mask that differs from remote so SHA preservation is checked too.
        rev_mask = local_deriv / "lesion" / "sub-P001" / "anat" / "sub-P001_space-T1w_desc-reviewed_mask.nii.gz"
        rev_mask.parent.mkdir(parents=True)
        rev_mask.write_bytes(b"local-reviewed")
        pc_rev = "/mnt/bigd/patients/derivatives/lesion/sub-P001/anat/sub-P001_space-T1w_desc-reviewed_mask.nii.gz"

        all_dirs = [
            "reports",
            "firstlevel",
            "fmriprep",
            "mriqc",
            "fmriprep/sub-P001",
            "firstlevel/sub-P001",
            "rest/sub-P001",
            "surface/sub-P001",
            "validation/sub-P001",
            "mriqc/sub-P001",
            "lesion/sub-P001",
        ]

        def handler(call: dict[str, Any]) -> CommandResult:
            if call["input_text"] and pc_rev in call["input_text"]:
                return CommandResult(0, json.dumps({pc_rev: "remote-other-hash"}), "")
            if call["argv"][0] == "ssh" and '"fs_dirs"' in call["argv"][-1]:
                return CommandResult(
                    0,
                    json.dumps({"subjects": ["P001"], "dirs": all_dirs, "fs_dirs": ["sub-P001"]}),
                    "",
                )
            return CommandResult(0, "ok", "")

        for sub_arg in ("P001", ""):
            with self.subTest(subject_id=sub_arg):
                runner = MockRunner(handler)
                client = RelayClient(prof, runner=runner)
                client.sync_results(subject_id=sub_arg)
                rsync_calls = [c["argv"] for c in runner.calls if c["argv"][0] == "rsync"]
                self.assertGreaterEqual(len(rsync_calls), 10)
                for rc in rsync_calls:
                    self.assertIn("--update", rc)
                    self.assertNotIn("--delete", rc)

                by_dst = {rc[-1]: rc for rc in rsync_calls}

                fmriprep_rc = by_dst[f"{local_deriv}/fmriprep/sub-P001/"]
                for flag in (
                    "--exclude=/func/",
                    "--exclude=/fmap/",
                    "--exclude=/figures/",
                    "--exclude=*_space-*",
                    "--exclude=*_boldref*",
                    "--include=*_desc-preproc_T1w.nii.gz",
                    "--include=*_desc-preproc_T1w.json",
                    "--include=*_desc-brain_mask.nii.gz",
                    "--include=*_dseg.nii.gz",
                    "--include=*_from-orig_to-T1w_mode-image_xfm.txt",
                    "--include=*_hemi-*_pial.surf.gii",
                    "--include=*_hemi-*_midthickness.surf.gii",
                    "--include=*_hemi-*_white.surf.gii",
                    "--include=*_hemi-*_smoothwm.surf.gii",
                    "--include=*_hemi-*_inflated.surf.gii",
                    "--include=*_hemi-*_sulc.shape.gii",
                    "--include=*_hemi-*_curv.shape.gii",
                    "--include=*_hemi-*_thickness.shape.gii",
                    "--include=/dataset_description.json",
                    "--exclude=*",
                ):
                    self.assertIn(flag, fmriprep_rc)

                fs_rc = by_dst[f"{local_deriv}/fmriprep/sourcedata/freesurfer/sub-P001/"]
                for flag in (
                    "--include=/surf/*.sulc",
                    "--include=/surf/*.curv",
                    "--include=/surf/*.pial",
                    "--include=/surf/*.white",
                    "--include=/surf/*.inflated",
                    "--include=/surf/*.sphere*",
                    "--include=/label/*.annot",
                    "--include=/label/*.cortex.label",
                    "--include=/mri/aparc+aseg.mgz",
                    "--include=/mri/T1.mgz",
                    "--include=/mri/orig.mgz",
                    "--exclude=*",
                ):
                    self.assertIn(flag, fs_rc)

                fl_rc = by_dst[f"{local_deriv}/firstlevel/sub-P001/"]
                for flag in ("--exclude=estimates/", "--exclude=runs.npz", "--exclude=*_runs.npz", "--exclude=*.npz"):
                    self.assertIn(flag, fl_rc)

                mriqc_rc = by_dst[f"{local_deriv}/mriqc/sub-P001/"]
                self.assertIn("--exclude=*.nii.gz", mriqc_rc)

                val_rc = by_dst[f"{local_deriv}/validation/sub-P001/"]
                self.assertIn("--exclude=*.nii.gz", val_rc)

                lesion_rc = by_dst[f"{local_deriv}/lesion/sub-P001/"]
                self.assertIn("--exclude=anat/*_desc-reviewed_*", lesion_rc)

        # Real local rsync filter smoke test verifying heavy files are actually excluded
        if shutil.which("rsync"):
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "remote_deriv"
                dst = Path(tmp) / "local_deriv"
                # fmriprep files: keep native T1w + surfaces, drop MNI + func + fmap + boldref
                (src / "fmriprep" / "sub-P001" / "anat").mkdir(parents=True)
                (src / "fmriprep" / "sub-P001" / "func").mkdir(parents=True)
                (src / "fmriprep" / "sub-P001" / "anat" / "sub-P001_desc-preproc_T1w.nii.gz").write_bytes(b"ok")
                (src / "fmriprep" / "sub-P001" / "anat" / "sub-P001_hemi-L_pial.surf.gii").write_bytes(b"ok")
                (src / "fmriprep" / "sub-P001" / "anat" / "sub-P001_space-MNI152_desc-preproc_T1w.nii.gz").write_bytes(b"big")
                (src / "fmriprep" / "sub-P001" / "func" / "sub-P001_task-rest_bold.nii.gz").write_bytes(b"huge")
                (dst / "fmriprep" / "sub-P001").mkdir(parents=True)
                subprocess.run(
                    ["rsync", "-a", *FMRIPREP_SUB_FILTERS, f"{src}/fmriprep/sub-P001/", f"{dst}/fmriprep/sub-P001/"],
                    check=True,
                )
                self.assertTrue((dst / "fmriprep" / "sub-P001" / "anat" / "sub-P001_desc-preproc_T1w.nii.gz").is_file())
                self.assertTrue((dst / "fmriprep" / "sub-P001" / "anat" / "sub-P001_hemi-L_pial.surf.gii").is_file())
                self.assertFalse((dst / "fmriprep" / "sub-P001" / "anat" / "sub-P001_space-MNI152_desc-preproc_T1w.nii.gz").exists())
                self.assertFalse((dst / "fmriprep" / "sub-P001" / "func").exists())

                # freesurfer files: keep surf/lh.sulc + mri/aparc+aseg.mgz, drop mri/norm.mgz
                (src / "fs" / "surf").mkdir(parents=True)
                (src / "fs" / "mri").mkdir(parents=True)
                (src / "fs" / "surf" / "lh.sulc").write_bytes(b"ok")
                (src / "fs" / "mri" / "aparc+aseg.mgz").write_bytes(b"ok")
                (src / "fs" / "mri" / "norm.mgz").write_bytes(b"unneeded")
                (dst / "fs").mkdir(parents=True)
                subprocess.run(
                    ["rsync", "-a", *FREESURFER_SUB_FILTERS, f"{src}/fs/", f"{dst}/fs/"],
                    check=True,
                )
                self.assertTrue((dst / "fs" / "surf" / "lh.sulc").is_file())
                self.assertTrue((dst / "fs" / "mri" / "aparc+aseg.mgz").is_file())
                self.assertFalse((dst / "fs" / "mri" / "norm.mgz").exists())

                # firstlevel: drop estimates/ and *.npz, keep z-map
                (src / "fl" / "estimates").mkdir(parents=True)
                (src / "fl" / "estimates" / "beta.npy").write_bytes(b"big")
                (src / "fl" / "sub-P001_runs.npz").write_bytes(b"big")
                (src / "fl" / "sub-P001_stat-z.nii.gz").write_bytes(b"ok")
                (dst / "fl").mkdir(parents=True)
                subprocess.run(
                    ["rsync", "-a", *FIRSTLEVEL_SUB_FILTERS, f"{src}/fl/", f"{dst}/fl/"],
                    check=True,
                )
                self.assertTrue((dst / "fl" / "sub-P001_stat-z.nii.gz").is_file())
                self.assertFalse((dst / "fl" / "estimates").exists())
                self.assertFalse((dst / "fl" / "sub-P001_runs.npz").exists())

                # Verify REMOTE_LIST_DERIV_DIRS_SCRIPT discovers subjects when sub_id is omitted
                probe_proc = subprocess.run(
                    [sys.executable, "-c", REMOTE_LIST_DERIV_DIRS_SCRIPT, str(src)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                probe_data = json.loads(probe_proc.stdout)
                self.assertEqual(probe_data["subjects"], ["P001"])
                self.assertIn("fmriprep/sub-P001", probe_data["dirs"])

    def test_remote_plan_and_stop_job(self) -> None:
        def handler(call: dict[str, Any]) -> CommandResult:
            cmd = call["argv"][-1]
            if "preprocess.py" in cmd:
                return CommandResult(0, json.dumps({"subject": "P001", "passes": [{"key": "00_tasks"}], "warnings": []}), "")
            if "SIGTERM" in cmd:
                return CommandResult(0, json.dumps({"stopped": True, "pid": 48123, "message": "Sent SIGTERM to PID 48123"}), "")
            return CommandResult(0, "{}", "")

        runner = MockRunner(handler)
        client = RelayClient(self.prof, runner=runner)
        plan = client.remote_plan("P001")
        self.assertEqual(plan["subject"], "P001")
        self.assertEqual(len(plan["passes"]), 1)
        self.assertIsNone(plan["lesion_mask"])
        self.assertIsNone(plan["lesion_source"])

        stopped = client.stop_job("P001")
        self.assertTrue(stopped["stopped"])
        self.assertEqual(stopped["subject_id"], "P001")

    def test_check_connectivity_relay_and_direct(self) -> None:
        def handler(call: dict[str, Any]) -> CommandResult:
            argv = call["argv"]
            if argv[0].endswith("dcm2niix"):
                return CommandResult(0, "Chris Rorden's dcm2niiX version v1.0.20241211", "")
            cmd_str = argv[-1]
            if "sync_script_exists" in cmd_str:
                return CommandResult(
                    0,
                    json.dumps({"hostname": "molins-mac-mini", "disk_free_gb": 412.5, "root_exists": True, "sync_script_exists": True}),
                    "",
                )
            if "fmriprep-25.2.8.sif" in cmd_str:
                return CommandResult(
                    0,
                    json.dumps(
                        {
                            "hostname": "molinpc",
                            "disk_free_gb": 1200.0,
                            "project_exists": True,
                            "code_exists": True,
                            "containers": {
                                "fmriprep": True,
                                "mriqc": True,
                                "lesion": True,
                                "freesurfer_license": True,
                            },
                        }
                    ),
                    "",
                )
            return CommandResult(0, "{}", "")

        runner = MockRunner(handler)
        client = RelayClient(self.prof, runner=runner)
        res = client.check_connectivity(dcm2niix_finder=lambda _: "/opt/homebrew/bin/dcm2niix")
        self.assertTrue(res["all_ready"])
        self.assertTrue(res["dcm2niix"]["ok"])
        self.assertTrue(res["viewer_app"]["ok"])
        self.assertTrue(res["relay"]["ok"])
        self.assertTrue(res["pc"]["ok"])
        self.assertEqual(res["relay_disk_free_gb"], 412.5)
        self.assertEqual(res["pc_disk_free_gb"], 1200.0)

    def test_check_connectivity_surfaces_missing_sync_script_and_code_exists(self) -> None:
        def make_handler(*, sync_script_exists: bool, code_exists: bool):
            def handler(call: dict[str, Any]) -> CommandResult:
                argv = call["argv"]
                if argv[0].endswith("dcm2niix"):
                    return CommandResult(0, "dcm2niiX v1.0", "")
                cmd_str = argv[-1]
                if "sync_script_exists" in cmd_str:
                    return CommandResult(
                        0,
                        json.dumps(
                            {
                                "hostname": "molins-mac-mini",
                                "disk_free_gb": 412.5,
                                "root_exists": True,
                                "sync_script_exists": sync_script_exists,
                            }
                        ),
                        "",
                    )
                if "fmriprep-25.2.8.sif" in cmd_str:
                    return CommandResult(
                        0,
                        json.dumps(
                            {
                                "hostname": "molinpc",
                                "disk_free_gb": 1200.0,
                                "project_exists": True,
                                "code_exists": code_exists,
                                "containers": {
                                    "fmriprep": True,
                                    "mriqc": True,
                                    "lesion": True,
                                    "freesurfer_license": True,
                                },
                            }
                        ),
                        "",
                    )
                return CommandResult(0, "{}", "")

            return handler

        # Case 1: relay missing sync_from_pc.sh -> relay ok=False, all_ready=False, PC still probed!
        r1 = RelayClient(self.prof, runner=MockRunner(make_handler(sync_script_exists=False, code_exists=True)))
        res1 = r1.check_connectivity(dcm2niix_finder=lambda _: "/opt/homebrew/bin/dcm2niix")
        self.assertFalse(res1["relay"]["ok"])
        self.assertIn("sync_from_pc.sh not found", res1["relay"]["detail"])
        self.assertTrue(res1["pc"]["ok"])
        self.assertFalse(res1["all_ready"])

        # Case 2: PC missing process_subject.sh -> pc ok=False with explicit path message, all_ready=False
        r2 = RelayClient(self.prof, runner=MockRunner(make_handler(sync_script_exists=True, code_exists=False)))
        res2 = r2.check_connectivity(dcm2niix_finder=lambda _: "/opt/homebrew/bin/dcm2niix")
        self.assertTrue(res2["relay"]["ok"])
        self.assertFalse(res2["pc"]["ok"])
        self.assertIn(f"process_subject.sh not found at {self.prof['pc_code_dir']}", res2["pc"]["detail"])
        self.assertFalse(res2["all_ready"])

        # Case 3: direct mode with PC code_exists=False
        direct_prof = dict(self.prof)
        direct_prof["transport_mode"] = "direct"
        r3 = RelayClient(direct_prof, runner=MockRunner(make_handler(sync_script_exists=False, code_exists=False)))
        res3 = r3.check_connectivity(dcm2niix_finder=lambda _: "/opt/homebrew/bin/dcm2niix")
        self.assertTrue(res3["relay"]["ok"])
        self.assertFalse(res3["pc"]["ok"])
        self.assertIn(f"process_subject.sh not found at {direct_prof['pc_code_dir']}", res3["pc"]["detail"])
        self.assertFalse(res3["all_ready"])


class WorkerIPCTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.worker_py = str(ENGINE_DIR / "worker.py")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_worker_serve_subprocess_round_trip(self) -> None:
        env = os.environ.copy()
        env["FMRIPIPELINE_CONFIG_DIR"] = self._tmpdir.name

        proc = subprocess.Popen(
            [sys.executable, "-u", self.worker_py, "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdin is not None
        assert proc.stdout is not None

        def send(line: str) -> dict[str, Any]:
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
            out = proc.stdout.readline()
            self.assertTrue(out, "Worker exited unexpectedly")
            return json.loads(out)

        try:
            # 1. ping
            r_ping = send(json.dumps({"id": "req-1", "cmd": "ping", "params": {}}))
            self.assertEqual(r_ping["id"], "req-1")
            self.assertTrue(r_ping["ok"])
            self.assertEqual(r_ping["result"]["version"], worker.WORKER_VERSION)
            self.assertIsInstance(r_ping["result"]["known_tasks"], list)

            # 2. list_profiles
            r_list = send(json.dumps({"id": "req-2", "cmd": "list_profiles", "params": {}}))
            self.assertTrue(r_list["ok"])
            self.assertEqual(r_list["result"]["active_profile_id"], "patients")
            self.assertEqual(len(r_list["result"]["profiles"]), 2)

            # 3. save_profile
            new_prof = dict(r_list["result"]["profiles"][0])
            new_prof["id"] = "pilot"
            new_prof["name"] = "Pilot Study"
            r_save = send(
                json.dumps({"id": "req-3", "cmd": "save_profile", "params": {"profile": new_prof, "set_active": True}})
            )
            self.assertTrue(r_save["ok"])
            self.assertEqual(r_save["result"]["active_profile_id"], "pilot")
            self.assertEqual(len(r_save["result"]["profiles"]), 3)

            # 4. unknown command returns structured error without crashing worker
            r_bad_cmd = send(json.dumps({"id": "req-4", "cmd": "nonexistent_cmd", "params": {}}))
            self.assertEqual(r_bad_cmd["id"], "req-4")
            self.assertFalse(r_bad_cmd["ok"])
            self.assertEqual(r_bad_cmd["error"]["code"], "UNKNOWN_COMMAND")

            # 5. malformed JSON returns INVALID_JSON without crashing worker
            r_bad_json = send("{not valid json")
            self.assertFalse(r_bad_json["ok"])
            self.assertEqual(r_bad_json["error"]["code"], "INVALID_JSON")

            # 6. worker still healthy after errors -> delete_profile works
            r_del = send(json.dumps({"id": "req-5", "cmd": "delete_profile", "params": {"profile_id": "pilot"}}))
            self.assertTrue(r_del["ok"])
            self.assertEqual(r_del["result"]["active_profile_id"], "patients")
            self.assertEqual(len(r_del["result"]["profiles"]), 2)
        finally:
            proc.stdin.close()
            proc.wait(timeout=10)
            stderr_out = proc.stderr.read() if proc.stderr else ""
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            self.assertEqual(proc.returncode, 0, f"Worker stderr: {stderr_out}")

    def test_worker_streaming_events_and_error_wrapping(self) -> None:
        orig = os.environ.get("FMRIPIPELINE_CONFIG_DIR")
        os.environ["FMRIPIPELINE_CONFIG_DIR"] = self._tmpdir.name
        try:
            events: list[dict[str, Any]] = []

            class FakeClient(RelayClient):
                def sync_results(self, subject_id="", progress_cb=None, log_cb=None):
                    if progress_cb:
                        progress_cb("sync_relay", 0.5, "Syncing...")
                    if log_cb:
                        log_cb("rsync: transferred sub-P001.html")
                    return {
                        "synced_to_relay": True,
                        "synced_to_local": True,
                        "local_derivatives_dir": self.profile["local_derivatives_dir"],
                        "local_report_path": "",
                        "local_viewer_path": "",
                    }

            resp = worker.handle_request_dict(
                {"id": "req-99", "cmd": "sync_results", "params": {"profile_id": "patients", "subject_id": "P001"}},
                emit_event=events.append,
                client_factory=lambda prof: FakeClient(prof),
            )
            self.assertTrue(resp["ok"])
            self.assertEqual(resp["id"], "req-99")
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0]["event"], "progress")
            self.assertEqual(events[0]["id"], "req-99")
            self.assertEqual(events[0]["stage"], "sync_relay")
            self.assertEqual(events[1]["event"], "log")
            self.assertIn("sub-P001.html", events[1]["line"])

            # Missing required param wraps into INVALID_PARAMS
            bad_resp = worker.handle_request_dict({"id": "req-100", "cmd": "start_job", "params": {}})
            self.assertFalse(bad_resp["ok"])
            self.assertEqual(bad_resp["error"]["code"], "INVALID_PARAMS")
        finally:
            if orig is None:
                os.environ.pop("FMRIPIPELINE_CONFIG_DIR", None)
            else:
                os.environ["FMRIPIPELINE_CONFIG_DIR"] = orig

    def test_worker_cli_mode(self) -> None:
        env = os.environ.copy()
        env["FMRIPIPELINE_CONFIG_DIR"] = self._tmpdir.name
        proc = subprocess.run(
            [sys.executable, self.worker_py, "ping", "--json-params", "{}"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(data["result"]["version"], worker.WORKER_VERSION)


if __name__ == "__main__":
    unittest.main()
