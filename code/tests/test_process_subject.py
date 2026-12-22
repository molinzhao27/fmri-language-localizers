"""process_subject.sh from start to status, with stand-ins for the containers (see pipeline_fakes.py)."""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_fakes import Project


class ProcessSubject(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = Project(temp.name)
        self.p.t1w()
        self.bold = self.p.bold()

    def ok(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def headers(self, text):
        return re.findall(r"^=== \d{4}-\d\d-\d\d \d\d:\d\d:\d\d (.*)$", text, re.M)

    def result(self, name="firstlevel/sub-T01/sub-T01_summary.tsv"):
        path = self.p.deriv / name
        return path.read_text() if path.exists() else None

    def report(self):
        return self.p.deriv / "reports/sub-T01.html"

    def outputs(self):
        """{path: content} of everything in derivatives/ that is in use."""
        files = {str(f.relative_to(self.p.deriv)): f.read_bytes() for f in self.p.deriv.rglob("*") if f.is_file()}
        return {name: content for name, content in files.items() if not name.startswith(".set_aside")}

    def archived(self, where="work/previous"):
        """The runs whose reports are kept."""
        return [f.read_text() for f in sorted((self.p.root / where / "sub-T01").glob("*/reports/sub-T01.html"))]


class Status(ProcessSubject):
    def test_headers_and_done(self):
        self.p.bold("hcprest")
        headers = self.headers(self.ok(self.p.process(stamp="A")))
        self.assertEqual(headers[0], "START sub-T01")
        self.assertEqual(headers[-1], f"DONE: {self.report()}")
        self.assertEqual(self.p.status(), "DONE")
        headers = self.headers(self.ok(self.p.process("--reuse-preproc", "--reuse-qc", "--fast", stamp="B")))
        self.assertEqual(headers[0], "START sub-T01 --fast --reuse-preproc --reuse-qc")

    def test_failed_control_keeps_the_results_for_review(self):
        self.ok(self.p.process(stamp="A"))
        out = self.ok(self.p.process("--reuse-preproc", stamp="B", FAIL_STEP="check_outputs.verify:3"))
        self.assertEqual(self.p.status(), "DONE_REVIEW")
        self.assertEqual(self.headers(out)[-1], f"DONE_REVIEW: {self.report()}")
        self.assertIn("B", self.result())
        self.assertEqual(self.p.steps()[-1], "group_tables")  # the cohort tables include this participant

    def test_review_takes_precedence_over_missing_qc(self):
        self.p.without_apptainer()
        self.ok(self.p.process(stamp="A"))
        self.assertEqual(self.p.status(), "INCOMPLETE_QC")
        out = self.ok(self.p.process(stamp="B", FAIL_STEP="check_outputs.verify:3"))
        self.assertEqual(self.p.status(), "DONE_REVIEW")
        self.assertIn("INCOMPLETE_QC", out)
        self.assertNotIn("INCOMPLETE_QC", " ".join(self.headers(out)))

    def test_integrity_failure_rolls_back(self):
        self.ok(self.p.process(stamp="A"))
        before = self.outputs()
        self.assertLessEqual({"events", "firstlevel", "validation", "rest", "surface", "reports"},
                             {name.split("/")[0] for name in before})
        for step in ("check_outputs.verify:1", "check_outputs.verify:2", "firstlevel:3"):
            with self.subTest(step=step):
                result = self.p.process("--reuse-preproc", stamp="B", FAIL_STEP=step)
                self.assertEqual(result.returncode, int(step[-1]))
                self.assertEqual(self.p.status(), "FAILED")
                self.assertEqual(self.outputs(), before)

    def test_failed_first_run_leaves_no_results(self):
        self.assertEqual(self.p.process(stamp="A", FAIL_STEP="make_report").returncode, 7)
        self.assertEqual({name.split("/")[0] for name in self.outputs()}, {"fmriprep", "mriqc"})
        self.assertTrue(list((self.p.root / "work/previous/sub-T01").glob("*/failed/firstlevel/sub-T01")))

    def test_scan_replaced_during_the_run_is_not_analysed(self):
        self.ok(self.p.process(stamp="A"))
        script = self.p.fakes / "mriqc.py"
        script.write_text(script.read_text() + f"\nPath({str(self.bold)!r}).write_bytes(b'uploaded meanwhile')\n")
        before = self.p.steps()
        result = self.p.process("--reuse-preproc", stamp="B")
        self.assertIn(f"{self.bold.name} has different content now", result.stderr)
        self.assertEqual(self.p.status(), "FAILED")
        self.assertEqual(set(self.p.steps()[len(before):]), set())

    def test_failed_fmriprep_leaves_the_earlier_results(self):
        self.ok(self.p.process(stamp="A"))
        result = self.p.process("--reuse-qc", stamp="B", FAIL_AT="00_tasks:end")
        self.assertEqual(self.p.status(), "FAILED")
        self.assertIn("earlier fMRIPrep outputs are back in place", result.stdout)
        self.assertEqual(self.p.output(self.bold)["stamp"], "A")
        self.assertIn("A", self.result())
        self.ok(self.p.process("--reuse-preproc", "--reuse-qc", stamp="C"))


class Signals(ProcessSubject):
    def stop(self, number, code, *flags, **env):
        """Signal only the script itself while a step sleeps, as `kill PID` does."""
        proc = self.p.start(*flags, STAMP="B", **env)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        self.addCleanup((self.p.root / "sleeping").unlink, missing_ok=True)
        inside = self.p.asleep(proc)
        started = time.time()
        proc.send_signal(number)
        out, _ = proc.communicate(timeout=70)
        self.assertLess(time.time() - started, 15, "it waited for the step to finish")
        self.assertEqual(proc.returncode, code, out)
        self.assertEqual(self.p.alive(inside), [], "the step outlived the script")
        self.assertEqual(self.p.status(), "FAILED")
        (self.p.root / "sleeping").unlink()
        return out

    def test_stop_during_an_analysis_step(self):
        self.ok(self.p.process(stamp="A"))
        for number, code in ((signal.SIGTERM, 143), (signal.SIGINT, 130), (signal.SIGHUP, 129)):
            with self.subTest(signal=number):
                self.stop(number, code, "--reuse-preproc", SLEEP_STEP="firstlevel")
                self.assertIn("A", self.result())
        self.ok(self.p.process("--reuse-preproc", stamp="C"))  # the lock is free again
        self.assertIn("C", self.result())

    def test_stop_during_fmriprep(self):
        self.ok(self.p.process(stamp="A"))
        self.stop(signal.SIGTERM, 143, "--reuse-qc", SLEEP_AT="00_tasks:end")
        self.assertEqual(self.p.output(self.bold)["stamp"], "A")
        self.assertIn("A", self.result())
        self.ok(self.p.process("--reuse-preproc", "--reuse-qc", stamp="C"))


class Interrupted(ProcessSubject):
    """Kills and signals at the worst moments. The files must tell the next start what to put back."""

    def setUp(self):
        super().setUp()
        self.ok(self.p.process(stamp="A"))
        self.before = self.outputs()

    def undo(self):
        """A start that refuses to work, after it has cleaned up."""
        result = self.p.process("--reuse-preproc", FMRIPREP_VERSION="0")
        self.assertIn("not 0", result.stderr)
        return result.stdout

    def stopped_at_move(self, number, how):
        """A run that fails in step 7, and gets the signal `how` when it moves files for the `number`th time."""
        self.p.shim("mv", '#!/usr/bin/env bash\necho >>"$PROJECT/moves"\n'
                          'if (($(wc -l <"$PROJECT/moves") == STOP_AT)); then\n    kill -s "$STOP_WITH" "$PPID"\n'
                          '    [[ $STOP_WITH == TERM ]] || exit\nfi\nexec /bin/mv "$@"\n')
        (self.p.root / "moves").unlink(missing_ok=True)
        return self.p.process("--reuse-preproc", "--reuse-qc", stamp="B", FAIL_STEP="make_report",
                              STOP_AT=str(number), STOP_WITH=how)

    def test_kill_while_files_are_moved(self):
        # Moves 1-6 set the earlier results aside, 7-12 put the unfinished ones away, 13-18 bring the earlier ones back.
        for number in (2, 4, 9, 13, 16):
            with self.subTest(move=number):
                self.assertEqual(self.stopped_at_move(number, "KILL").returncode, -signal.SIGKILL)
                self.assertNotEqual(self.outputs(), self.before)
                self.assertIn("the last run was killed", self.undo())
                self.assertEqual(self.outputs(), self.before)

    def test_signal_while_files_are_moved(self):
        for number, code in ((3, 143), (8, 7), (15, 7)):  # nothing may interrupt the restoring itself
            with self.subTest(move=number):
                self.assertEqual(self.stopped_at_move(number, "TERM").returncode, code)
                self.assertEqual(self.p.status(), "FAILED")
                self.assertEqual(self.outputs(), self.before)

    def test_signal_once_the_run_is_complete(self):
        self.p.shim("rm", '#!/usr/bin/env bash\n[[ "$*" != *.unfinished ]] || kill -TERM "$PPID"\nexec /bin/rm "$@"\n')
        self.ok(self.p.process("--reuse-preproc", "--reuse-qc", stamp="B"))
        self.assertEqual((self.p.status(), self.report().read_text()), ("DONE", "B"))

    def test_power_cut_during_the_analysis(self):
        proc = self.p.start("--reuse-preproc", "--reuse-qc", STAMP="B", SLEEP_STEP="make_report")
        self.p.asleep(proc)
        self.p.power_cut(proc)
        self.assertNotEqual(self.outputs(), self.before)
        for stamp in "CDE":  # each replaces the results of the run before, and run B never becomes one of them
            self.ok(self.p.process("--reuse-preproc", "--reuse-qc", stamp=stamp))
            self.assertEqual(self.archived(), {"C": ["A"], "D": ["A", "C"], "E": ["C", "D"]}[stamp])

    def test_power_cut_during_fmriprep(self):
        proc = self.p.start("--reuse-qc", STAMP="B", SLEEP_AT="00_tasks:end")
        self.p.asleep(proc)
        self.p.power_cut(proc)
        self.assertEqual(self.p.output(self.bold)["stamp"], "B")
        self.ok(self.p.process("--reuse-preproc", "--reuse-qc", stamp="C"))  # without a run in between
        self.assertEqual(self.p.output(self.bold)["stamp"], "A")

    def test_step_of_a_killed_run_keeps_the_next_one_out(self):
        proc = self.p.start("--reuse-preproc", "--reuse-qc", STAMP="B", SLEEP_STEP="make_report")
        inside = self.p.asleep(proc)
        proc.kill()
        proc.wait()
        self.assertIn("lsof", self.p.process("--reuse-preproc", "--reuse-qc", stamp="C").stderr)
        for pid in inside:
            os.kill(pid, signal.SIGKILL)
        proc.communicate()  # they had its output open
        self.undo()
        self.assertEqual(self.outputs(), self.before)

    def test_process_left_behind_does_not_keep_the_next_run_out(self):
        script = self.p.fakes / "step.py"
        script.write_text("import os, subprocess, sys\nleft = subprocess.Popen([sys.executable, '-c', 'import time; "
                          "time.sleep(60)'], start_new_session=True, close_fds=False, stdout=subprocess.DEVNULL, "
                          "stderr=subprocess.DEVNULL)\nprint(left.pid, file=open(os.environ['PROJECT'] + '/left', 'a'))\n"
                          + script.read_text())
        self.addCleanup(lambda: [os.kill(pid, signal.SIGKILL) for pid in left])
        for stamp, fail in (("B", "make_report"), ("C", "")):
            self.p.process("--reuse-preproc", "--reuse-qc", stamp=stamp, FAIL_STEP=fail)
        left = [int(pid) for pid in (self.p.root / "left").read_text().split()]
        self.assertEqual(self.p.alive(left), left)
        self.assertEqual((self.p.status(), self.report().read_text()), ("DONE", "C"))


class Lesion(ProcessSubject):
    def setUp(self):
        super().setUp()
        self.anat = self.p.deriv / "lesion/sub-T01/anat"
        self.ok(self.p.process("--lesion", stamp="A"))
        self.before = self.outputs()

    def used_mask(self):
        return json.loads((self.p.main / ".lesion_registration.json").read_text())["mask_sha256"]

    def test_failure_before_the_mask_is_used_brings_the_old_one_back(self):
        result = self.p.process("--lesion", "--reuse-qc", stamp="B", FAIL_AT="00_tasks:end")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.outputs(), self.before)
        self.ok(self.p.process("--reuse-preproc", "--reuse-qc", stamp="C"))

    def test_full_disk_does_not_stop_the_restore(self):
        for name in ("mv", "cp"):  # no room for the unfinished files, nor for copies of the earlier ones
            self.p.shim(name, '#!/usr/bin/env bash\nfor to; do :; done\n'
                              f'case $to in */failed/*|"$PROJECT"/derivatives/*) exit 1 ;; esac\nexec /bin/{name} "$@"\n')
        self.assertNotEqual(self.p.process("--lesion", "--reuse-qc", stamp="B", FAIL_AT="00_tasks:end").returncode, 0)
        self.assertEqual(self.outputs(), self.before)

    def test_mask_stays_with_the_fmriprep_run_that_used_it(self):
        mask = self.used_mask()
        self.assertNotEqual(self.p.process("--lesion", "--reuse-qc", stamp="B", FAIL_STEP="firstlevel").returncode, 0)
        self.assertNotEqual(self.used_mask(), mask)
        self.assertEqual(self.p.output(self.bold)["stamp"], "B")
        self.assertEqual(self.report().read_text(), "A")
        self.ok(self.p.process("--reuse-preproc", "--reuse-qc", stamp="C"))

    def test_existing_mask_is_used_without_a_flag(self):
        steps = len(self.p.steps())
        self.assertIn("Using the existing lesion mask", self.ok(self.p.process("--reuse-qc", stamp="B")))
        self.assertIn("lesion_seg.metrics", self.p.steps()[steps:])
        self.assertIsNotNone(self.used_mask())

    def test_reviewed_mask_is_never_moved(self):
        for name in ("mask.nii.gz", "metrics.json"):
            (self.anat / f"sub-T01_space-T1w_desc-reviewed_{name}").write_bytes(
                (self.anat / f"sub-T01_space-T1w_desc-nnunet_{name}").read_bytes())
        reviewed = self.anat / "sub-T01_space-T1w_desc-reviewed_mask.nii.gz"
        before, inode = self.outputs(), reviewed.stat().st_ino
        for at in ("start", "end"):
            self.assertNotEqual(self.p.process("--reuse-lesion", "--reuse-qc", stamp="B", FAIL_AT=f"00_tasks:{at}").returncode, 0)
            self.assertEqual(self.outputs(), before)
            self.assertEqual(reviewed.stat().st_ino, inode)

    def test_power_cut_while_a_new_mask_is_made(self):
        proc = self.p.start("--lesion", "--reuse-qc", STAMP="B", SLEEP_AT="00_tasks:start")
        self.p.asleep(proc)
        self.p.power_cut(proc)
        self.assertNotEqual(self.outputs(), self.before)
        self.p.process("--reuse-preproc", FMRIPREP_VERSION="0")
        self.assertEqual(self.outputs(), self.before)

    def test_fmriprep_finishes_after_the_script_was_killed(self):
        script = self.p.fakes / "fmriprep.py"
        script.write_text(script.read_text().replace("time.sleep(60)", "time.sleep(1)"))
        proc = self.p.start("--lesion", "--reuse-qc", STAMP="B", SLEEP_AT="00_tasks:start")
        self.p.asleep(proc)
        proc.kill()
        proc.communicate()  # until run_fmriprep.sh has finished as well
        self.assertEqual(self.p.output(self.bold)["stamp"], "B")
        self.ok(self.p.process("--reuse-preproc", "--reuse-qc", stamp="C"))


class Folders(ProcessSubject):
    def test_work_on_another_disk(self):
        self.p.split_disks()
        self.ok(self.p.process(stamp="A"))
        before = self.outputs()
        self.assertNotEqual(self.p.process("--reuse-qc", stamp="B", FAIL_AT="00_tasks:end").returncode, 0)
        self.assertNotEqual(self.p.process("--reuse-preproc", "--reuse-qc", stamp="B", FAIL_STEP="make_report").returncode, 0)
        self.assertEqual(self.outputs(), before)
        self.ok(self.p.process("--reuse-qc", stamp="C"))
        self.assertEqual((self.archived("derivatives/.set_aside/previous"), self.archived()), (["A"], []))

    def test_participant_folder_that_is_a_link(self):
        folder = self.p.raw / "sub-T01"
        folder.rename(self.p.root / "elsewhere")
        folder.symlink_to(self.p.root / "elsewhere")
        self.ok(self.p.process("--fast", stamp="A"))
        self.assertIn("firstlevel", self.p.steps())
        self.assertIn("production", (self.p.root / "work/mriqc/sub-T01/tasks-T01.json").read_text())


class RestOnly(ProcessSubject):
    def setUp(self):
        super().setUp()
        for f in self.bold.parent.glob("*"):
            f.unlink()
        self.p.bold("hcprest")

    def test_reaches_done_without_task_steps(self):
        self.ok(self.p.process(stamp="A"))
        self.assertEqual(self.p.status(), "DONE")
        steps = self.p.steps()
        for step in ("resting_state", "surface_report", "make_report", "check_outputs.verify"):
            self.assertIn(step, steps)
        for step in ("firstlevel", "surface_glm", "validate", "block_check", "temporal", "temporal_simulation"):
            self.assertNotIn(step, steps)
        self.assertEqual(self.result("rest/sub-T01/rest.txt"), "A")

    def test_fast_is_refused_at_once(self):
        # Without --foreground, so the message must come before the script puts itself in the background.
        result = subprocess.run(["bash", str(Path(__file__).resolve().parents[1] / "process_subject.sh"),
                                 "--fast", "T01"], env=self.p.env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, "resting-state.*--fast")
        self.assertFalse((self.p.root / "logs/sub-T01_status").exists())


class Reuse(ProcessSubject):
    def test_mismatch_is_refused_before_any_work(self):
        self.ok(self.p.process(stamp="A"))
        before = self.p.steps()
        self.p.bold(tag="other")
        for flags, text in ((["--reuse-preproc", "--reuse-qc"], "do not match"),
                            (["--reuse-preproc"], "adopt T01"), (["--reuse-qc"], "MRIQC")):
            with self.subTest(flags=flags):
                result = self.p.process(*flags, stamp="B")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(text, result.stdout + result.stderr)
                self.assertIn(self.bold.name, result.stdout + result.stderr)
        done = self.p.steps()[len(before):]
        self.assertLessEqual(set(done), {"group_tables"})
        self.assertFalse(any((self.p.root / "work/previous/sub-T01").glob("*")))
        self.assertIn("A", self.result())

    def test_other_fmriprep_version_is_refused(self):
        self.ok(self.p.process(stamp="A", FAKE_VERSION="24.1.1"))
        result = self.p.process("--reuse-preproc", "--reuse-qc")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("24.1.1", result.stderr)
        # The owner may knowingly keep it.
        self.assertIn("24.1.1", self.ok(self.p.preprocess("adopt", "--force")))
        self.assertIn("24.1.1", self.ok(self.p.process("--reuse-preproc", "--reuse-qc")))


class Archive(ProcessSubject):
    def test_fast_runs_never_delete_the_only_full_results(self):
        self.p.bold("hcprest")
        previous = self.p.root / "work/previous/sub-T01"
        full = previous / "20010101-000000-1"  # what the first --fast run set aside; two more followed
        for folder in (full / "rest/sub-T01", full / "surface/sub-T01",
                       *(previous / f"2001010{i}-000000-1/firstlevel/sub-T01" for i in (2, 3))):
            folder.mkdir(parents=True)
            (folder / "map.txt").write_text("old")
        self.assertIn("only copy", self.ok(self.p.process("--fast", stamp="A")))
        self.assertEqual(sorted(d.name for d in previous.iterdir()), [full.name, "20010103-000000-1"])
        self.assertEqual((full / "rest/sub-T01/map.txt").read_text(), "old")
        self.ok(self.p.process("--reuse-qc", stamp="B"))  # now derivatives/ has full results again
        self.assertFalse(full.exists())


if __name__ == "__main__":
    unittest.main()
