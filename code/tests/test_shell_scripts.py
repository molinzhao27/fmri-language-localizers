"""Syntax and behavioral tests for pipeline and viewer shell scripts."""

import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROCESS_SUBJECT = REPO / "code" / "process_subject.sh"
SYNC_FROM_PC = REPO / "code" / "sync_from_pc.sh"


def _write_executable(path, content):
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class ShellSyntaxTests(unittest.TestCase):
    def test_bash_syntax_all_pipeline_and_viewer_scripts(self):
        scripts = (
            sorted((REPO / "code").glob("*.sh"))
            + sorted((REPO / "viewer" / "scripts").glob("*.sh"))
            + [REPO / "viewer" / "engine" / "Relink.command"]
        )
        self.assertGreater(len(scripts), 5)
        for script in scripts:
            with self.subTest(script=str(script.relative_to(REPO))):
                self.assertTrue(script.is_file(), f"Missing script: {script}")
                res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, f"bash -n failed for {script}:\n{res.stderr}")

    def test_zsh_syntax_brainsight_command(self):
        script = REPO / "viewer" / "engine" / "Brainsight.command"
        self.assertTrue(script.is_file(), f"Missing script: {script}")
        zsh = shutil.which("zsh")
        if not zsh:
            self.skipTest("zsh not available")
        res = subprocess.run([zsh, "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"zsh -n failed for {script}:\n{res.stderr}")


class ProcessSubjectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "rawdata" / "sub-SUB01").mkdir(parents=True)
        self.env = {
            **os.environ,
            "PROJECT": str(self.root),
            "SOFTWARE": str(self.root),
        }

    def _run(self, *args):
        return subprocess.run(
            ["bash", str(PROCESS_SUBJECT), *args],
            env=self.env,
            capture_output=True,
            text=True,
        )

    def test_conflicting_lesion_flags_rejected_upfront(self):
        cases = [
            (["--lesion", "--reuse-preproc", "SUB01"], "--reuse-preproc"),
            (["--reuse-preproc", "--lesion", "SUB01"], "--reuse-preproc"),
            (["--lesion", "--reuse-lesion", "SUB01"], "--reuse-lesion"),
            (["--reuse-lesion", "--lesion", "SUB01"], "--reuse-lesion"),
        ]
        for args, expected_msg in cases:
            with self.subTest(args=args):
                res = self._run(*args)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn(expected_msg, res.stderr)
                self.assertIn("ERROR:", res.stderr)

    def test_invalid_subject_labels_rejected(self):
        for bad in ("../evil", "SUB_01", "SUB-01", "SUB01;id", "sub-", "SUB 01"):
            with self.subTest(label=bad):
                res = self._run("--foreground", bad)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("invalid subject label", res.stderr.lower())

    def test_missing_bids_subject_directory_rejected(self):
        res = self._run("--foreground", "NOSUCHSUB")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("sub-NOSUCHSUB", res.stderr)


class StopTests(unittest.TestCase):
    def test_process_that_ignores_term_is_killed(self):
        with tempfile.TemporaryDirectory() as root:
            script = (f'source "{REPO}/code/config.sh"\nset -m\n'
                      "bash -c 'trap \"\" TERM; echo ready; while :; do sleep 0.1; done' >\"$PROJECT/ready\" &\n"
                      'until [[ -s "$PROJECT/ready" ]]; do sleep 0.05; done\nstop_tree $! 1\nwait $!\n')
            res = subprocess.run(["bash", "-c", script], env={**os.environ, "PROJECT": root, "SOFTWARE": root},
                                 capture_output=True, text=True, timeout=20)
        self.assertEqual(res.returncode, 128 + 9, res.stderr)

    def test_each_layer_waits_longer_than_the_one_it_stops(self):
        """Otherwise the outer one kills the inner one while it puts the earlier outputs back."""
        inner = re.search(r"for number in \(signal.SIGTERM, signal.SIGKILL\):\n\s+deadline = time.monotonic\(\) \+ (\d+)",
                          (REPO / "code/preprocess.py").read_text())
        fmriprep, pipeline = (re.search(r"stop_tree \S+ (\d+)", (REPO / "code" / name).read_text())
                              for name in ("run_fmriprep.sh", "process_subject.sh"))
        self.assertLess(2 * int(inner[1]) + 10, int(fmriprep[1]))
        self.assertLess(int(fmriprep[1]) + 10, int(pipeline[1]))


class SyncFromPcTests(unittest.TestCase):
    def setUp(self):
        real_rsync = shutil.which("rsync")
        if not real_rsync:
            self.skipTest("rsync not available")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.remote_deriv = self.root / "remote_deriv"
        self.local_proj = self.root / "local_proj"
        self.local_deriv = self.local_proj / "derivatives"
        self.remote_deriv.mkdir(parents=True)
        self.local_deriv.mkdir(parents=True)

        # Build isolated local mock shims for ssh and rsync so sync_from_pc.sh runs real rsync locally.
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        _write_executable(
            self.bin_dir / "ssh",
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "while (($# > 0)); do\n"
            "  case \"$1\" in\n"
            "    -F|-o) shift 2 ;;\n"
            "    -O) exit 0 ;;\n"
            "    -*) shift ;;\n"
            "    *) shift; break ;;\n"
            "  esac\n"
            "done\n"
            "if (($# == 0)); then exit 0; fi\n"
            "exec /bin/sh -c \"$*\"\n",
        )
        self.mock_rsync = self.bin_dir / "mock_rsync"
        _write_executable(
            self.mock_rsync,
            f"#!/usr/bin/env bash\n"
            f"set -euo pipefail\n"
            f"args=()\n"
            f"while (($# > 0)); do\n"
            f"  if [[ \"$1\" == \"-e\" ]]; then\n"
            f"    shift 2\n"
            f"    continue\n"
            f"  fi\n"
            f"  arg=\"$1\"\n"
            f"  if [[ \"$arg\" == mockpc:* ]]; then\n"
            f"    arg=\"${{arg#mockpc:}}\"\n"
            f"  fi\n"
            f"  args+=(\"$arg\")\n"
            f"  shift\n"
            f"done\n"
            f"exec {real_rsync!r} \"${{args[@]}}\"\n",
        )
        self.env = {
            **os.environ,
            "PATH": f"{self.bin_dir}:{os.environ.get('PATH', '')}",
            "PC_HOST": "mockpc",
            "PC_DERIV": str(self.remote_deriv),
            "LOCAL_PROJECT": str(self.local_proj),
            "RSYNC_BIN": str(self.mock_rsync),
        }

    def _run_sync(self, *args, extra_env=None):
        env = {**self.env, **(extra_env or {})}
        return subprocess.run(
            ["bash", str(SYNC_FROM_PC), *args],
            env=env,
            capture_output=True,
            text=True,
        )

    def test_dry_run_reports_untruncated_deletions_and_preserves_disk(self):
        rem_fl = self.remote_deriv / "firstlevel" / "sub-S1"
        loc_fl = self.local_deriv / "firstlevel" / "sub-S1"
        rem_fl.mkdir(parents=True)
        loc_fl.mkdir(parents=True)

        # 45 remote files to transfer (exceeds the 40-line non-deletion display cap).
        for i in range(45):
            (rem_fl / f"sub-S1_task-t{i:02d}_stat-z.nii.gz").write_text(f"rem-{i}")

        # 50 stale local files that --delete would remove (MUST NOT be truncated at 40!).
        for i in range(50):
            (loc_fl / f"sub-S1_stale_{i:02d}_stat-z.nii.gz").write_text(f"old-{i}")

        res = self._run_sync("--dry-run", "--delete", "S1")
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("would transfer 45 file(s), would delete 50 file(s)", res.stdout)

        del_lines = [line for line in res.stdout.splitlines() if line.startswith("*deleting")]
        self.assertEqual(len(del_lines), 50)
        self.assertIn("... and 5 more", res.stdout)

        # Dry run must leave local disk completely untouched.
        self.assertEqual(len(list(loc_fl.glob("sub-S1_stale_*"))), 50)
        self.assertEqual(len(list(loc_fl.glob("sub-S1_task-*"))), 0)

    def test_extra_local_files_survive_without_delete(self):
        rem_fl = self.remote_deriv / "firstlevel" / "sub-S1"
        loc_fl = self.local_deriv / "firstlevel" / "sub-S1"
        rem_rest = self.remote_deriv / "rest" / "sub-S1"
        loc_rest = self.local_deriv / "rest" / "sub-S1"
        for d in (rem_fl, loc_fl, rem_rest, loc_rest):
            d.mkdir(parents=True)

        (rem_fl / "sub-S1_task-main_stat-z.nii.gz").write_text("remote-z")
        (rem_rest / "sub-S1_seed-A_space-fsnative_desc-fc_stat-r.shape.gii").write_text("remote-fc")

        extra_fl = loc_fl / "sub-S1_local_extra_stat-z.nii.gz"
        extra_rest = loc_rest / "sub-S1_seed-EXTRA_space-fsnative_desc-fc_stat-r.shape.gii"
        extra_fl.write_text("keep-me-z")
        extra_rest.write_text("keep-me-fc")

        res = self._run_sync("--no-delete", "S1")
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual((loc_fl / "sub-S1_task-main_stat-z.nii.gz").read_text(), "remote-z")
        self.assertEqual((loc_rest / "sub-S1_seed-A_space-fsnative_desc-fc_stat-r.shape.gii").read_text(), "remote-fc")
        self.assertTrue(extra_fl.is_file())
        self.assertTrue(extra_rest.is_file())

        # A script that passes neither flag must not lose files either, whether the sync refuses or keeps them.
        for i in range(8):
            (loc_fl / f"sub-S1_extra{i}_stat-z.nii.gz").write_text("extra")
        self._run_sync("S1")
        self.assertTrue(extra_fl.is_file())
        self.assertTrue(extra_rest.is_file())
        self.assertEqual(len(list(loc_fl.glob("sub-S1_extra*"))), 8)

    def test_lesion_only_subject_discovery(self):
        rem_les = self.remote_deriv / "lesion" / "sub-LESONLY" / "anat"
        rem_les.mkdir(parents=True)
        (rem_les / "sub-LESONLY_space-T1w_desc-nnunet_mask.nii.gz").write_text("auto-mask")

        # Omit subject arguments -> must discover LESONLY solely from remote lesion/ directory.
        res = self._run_sync("--no-delete")
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("LESONLY", res.stdout)
        synced = self.local_deriv / "lesion" / "sub-LESONLY" / "anat" / "sub-LESONLY_space-T1w_desc-nnunet_mask.nii.gz"
        self.assertTrue(synced.is_file())
        self.assertEqual(synced.read_text(), "auto-mask")

    def test_reviewed_lesion_mask_preservation_and_matching_sync(self):
        sub = "sub-P1"
        rem_anat = self.remote_deriv / "lesion" / sub / "anat"
        loc_anat = self.local_deriv / "lesion" / sub / "anat"
        rem_anat.mkdir(parents=True)
        loc_anat.mkdir(parents=True)

        # Populate local reviewed mask + review derivatives with older mtimes.
        loc_mask = loc_anat / f"{sub}_space-T1w_desc-reviewed_mask.nii.gz"
        loc_met = loc_anat / f"{sub}_space-T1w_desc-reviewed_metrics.json"
        loc_qc = loc_anat / f"{sub}_space-T1w_desc-lesion_qc.png"
        loc_surf = loc_anat / f"{sub}_hemi-L_desc-lesion_mask.func.gii"
        loc_mask.write_text("LOCAL_MASK_V2")
        loc_met.write_text("LOCAL_METRICS")
        loc_qc.write_text("LOCAL_QC")
        loc_surf.write_text("LOCAL_SURF")
        old_ts = 1_700_000_000
        for p in (loc_mask, loc_met, loc_qc, loc_surf):
            os.utime(p, (old_ts, old_ts))

        # Remote has a DIFFERENT reviewed mask + NEWER timestamps on all review files + auto probseg.
        rem_mask = rem_anat / f"{sub}_space-T1w_desc-reviewed_mask.nii.gz"
        rem_met = rem_anat / f"{sub}_space-T1w_desc-reviewed_metrics.json"
        rem_qc = rem_anat / f"{sub}_space-T1w_desc-lesion_qc.png"
        rem_surf = rem_anat / f"{sub}_hemi-L_desc-lesion_mask.func.gii"
        rem_auto = rem_anat / f"{sub}_space-T1w_desc-nnunet_probseg.nii.gz"
        rem_mask.write_text("REMOTE_MASK_V1")
        rem_met.write_text("PC_METRICS")
        rem_qc.write_text("PC_QC")
        rem_surf.write_text("PC_SURF")
        rem_auto.write_text("PC_AUTO_PROB")
        new_ts = old_ts + 3600
        for p in (rem_mask, rem_met, rem_qc, rem_surf, rem_auto):
            os.utime(p, (new_ts, new_ts))

        # Case 1: Differing reviewed mask -> ALL local review files preserved, non-review auto file synced.
        res1 = self._run_sync("--no-delete", "P1")
        self.assertEqual(res1.returncode, 0, msg=res1.stderr)
        self.assertIn("[preserve]", res1.stdout)
        self.assertEqual(loc_mask.read_text(), "LOCAL_MASK_V2")
        self.assertEqual(loc_met.read_text(), "LOCAL_METRICS")
        self.assertEqual(loc_qc.read_text(), "LOCAL_QC")
        self.assertEqual(loc_surf.read_text(), "LOCAL_SURF")
        self.assertEqual((loc_anat / rem_auto.name).read_text(), "PC_AUTO_PROB")

        # Case 2: Remote reviewed mask now matches local SHA-256 -> PC-computed review derivatives sync cleanly.
        rem_mask.write_text("LOCAL_MASK_V2")
        os.utime(rem_mask, (new_ts, new_ts))
        res2 = self._run_sync("--no-delete", "P1")
        self.assertEqual(res2.returncode, 0, msg=res2.stderr)
        self.assertIn("[reviewed match]", res2.stdout)
        self.assertEqual(loc_mask.read_text(), "LOCAL_MASK_V2")
        self.assertEqual(loc_met.read_text(), "PC_METRICS")
        self.assertEqual(loc_qc.read_text(), "PC_QC")
        self.assertEqual(loc_surf.read_text(), "PC_SURF")


if __name__ == "__main__":
    unittest.main()
