"""process_subject.sh from start to status, with stand-ins for the containers (see pipeline_fakes.py)."""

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
        for step in ("check_outputs.verify:1", "check_outputs.verify:2", "firstlevel:3"):
            with self.subTest(step=step):
                result = self.p.process("--reuse-preproc", stamp="B", FAIL_STEP=step)
                self.assertEqual(result.returncode, int(step[-1]))
                self.assertEqual(self.p.status(), "FAILED")
                self.assertIn("A", self.result())
                self.assertEqual(self.report().read_text(), "A")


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
