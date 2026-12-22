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
from unittest import mock

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import profiles  # noqa: E402
import relay_client  # noqa: E402
import worker  # noqa: E402
from profiles import ProfileError  # noqa: E402
from relay_client import (  # noqa: E402
    CommandResult,
    REMOTE_INSPECT_SUBJECTS_SCRIPT,
    REMOTE_STOP_JOB_SCRIPT,
    REMOTE_TAIL_LOG_SCRIPT,
    REMOTE_TSV_MERGE_SCRIPT,
    RelayClient,
    RelayError,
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

        # test_relay_local.py runs an upload, a mask upload and a sync through such paths.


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
                lock = os.open(str(root / "logs" / "sub-P001_pipeline.lock"), os.O_RDWR | os.O_CREAT)
                self.addCleanup(os.close, lock)
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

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
        def handler(call: dict[str, Any]) -> CommandResult:
            if "process_subject.sh" in call["argv"][-1]:
                return CommandResult(0, "started sub-P001 in the background (PID 48123)\n", "")
            return CommandResult(0, "[]", "")  # nothing else is running

        runner = MockRunner(handler)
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
        inner_tokens = shlex.split(runner.calls[-1]["argv"][-1])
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
        self.assertEqual(len(runner.calls), 2)

        # Auto lesion alone uses --lesion
        client.start_job("P001", lesion_mode="auto")
        pc_cmd2 = shlex.split(runner.calls[-1]["argv"][-1])[-1]
        self.assertIn("--lesion", pc_cmd2)
        self.assertNotIn("--reuse-lesion", pc_cmd2)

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
                def sync_results(self, subject_id="", progress_cb=None, log_cb=None, allow_running=False):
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

    def test_inspect_raw_leaves_an_unknown_session_to_the_logs(self) -> None:
        """A default of "01" would file every later visit under the first."""
        with mock.patch.dict(os.environ, FMRIPIPELINE_CONFIG_DIR=self._tmpdir.name), \
                mock.patch.object(worker._require_dicom_ingest(), "inspect_raw", return_value={}) as inspect:
            for params, expected in (({}, ""), ({"session_id": "02"}, "02")):
                resp = worker.handle_request_dict(
                    {"id": "r", "cmd": "inspect_raw", "params": {"dicom_paths": ["/scans"], **params}})
                self.assertTrue(resp["ok"], resp)
                self.assertEqual(inspect.call_args.kwargs["session_id"], expected)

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
