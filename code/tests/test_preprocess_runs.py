"""Re-running preprocessing: nothing stale may survive, and reuse needs a matching completion record."""

import contextlib
import errno
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import preprocess as prep
from pipeline_fakes import CODE, Project


class PreprocessCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = Project(temp.name)

    def ok(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def refused(self, result, *texts):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        for text in texts:
            self.assertIn(text, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result.stdout + result.stderr

    def in_work(self, pattern):
        return list((self.p.root / "work/previous_fmriprep").rglob(pattern))

    def forget(self):
        """Make the subject look as if an older pipeline version had processed it."""
        (self.p.main / prep.MANIFEST).unlink()
        (self.p.deriv / prep.FREESURFER / f".sub-{self.p.sub}_anatomy.json").unlink()

    @contextlib.contextmanager
    def inside(self):
        """preprocess.py working on this project in the test's own process."""
        with patch.object(prep, "RAW", self.p.raw), patch.object(prep, "DERIV", self.p.deriv), \
                patch.object(prep, "ROOT", self.p.root), contextlib.redirect_stdout(io.StringIO()):
            yield

    def outputs(self):
        return {str(f.relative_to(self.p.deriv)): f.read_bytes() for f in self.p.deriv.rglob("*") if f.is_file()}


class Rerun(PreprocessCase):
    def test_corrected_fieldmap_link_reaches_every_run(self):
        self.p.t1w()
        b1, b2, b3 = (self.p.bold(run=r) for r in ("01", "02", "03"))
        self.p.fieldmap("1", [b1])
        self.p.fieldmap("2", [b2, b3])
        self.ok(self.p.preprocess("run", stamp="A"))
        self.p.fieldmap("1", [b1, b2])  # run-02 belonged to the other pair
        self.p.fieldmap("2", [b3])
        self.ok(self.p.preprocess("run", stamp="B"))
        for bold, pair in ((b1, "1"), (b2, "1"), (b3, "2")):
            made = self.p.output(bold)
            self.assertEqual(made["stamp"], "B", bold.name)
            self.assertEqual(len(made["fmaps"]), 2)
            self.assertTrue(all(f"_run-{pair}_" in name for name in made["fmaps"]), (bold.name, made))
        self.assertFalse(self.in_work("*.nii.gz"))  # all regenerated, so nothing is kept twice

    def test_run_removed_from_rawdata_moves_to_work(self):
        self.p.t1w()
        self.p.bold()
        self.p.bold(ses="02")
        gone = self.p.bold(ses="02", run="02")
        self.ok(self.p.preprocess("run", stamp="A"))
        for f in gone.parent.glob("*_run-02_*"):
            f.unlink()
        self.assertIn("run-02", self.refused(self.p.preprocess("verify"), "no longer in rawdata"))
        out = self.ok(self.p.preprocess("run", stamp="B"))
        self.assertIn("previous_fmriprep", out)
        self.assertFalse(list(self.p.deriv.rglob("*ses-02*run-02*")))
        self.assertTrue(self.in_work("*ses-02*run-02*_desc-preproc_bold.nii.gz"))
        self.ok(self.p.preprocess("verify"))

    def test_fast_rerun_leaves_no_old_surfaces_in_use(self):
        self.p.t1w()
        bold = self.p.bold()
        rest = self.p.bold("hcprest")
        self.ok(self.p.preprocess("run", stamp="A"))
        self.ok(self.p.preprocess("verify", "--fast"))  # a full run also serves --fast
        self.p.fieldmap("1", [bold])
        self.ok(self.p.preprocess("run", "--fast", stamp="B"))
        self.assertEqual(self.p.output(bold)["stamp"], "B")
        self.assertFalse(list(self.p.deriv.rglob("sub-*/**/*fsnative*")))
        self.assertFalse(list((self.p.deriv / "fmriprep_hcprest").glob(f"sub-{self.p.sub}")))
        self.assertTrue(self.in_work(rest.name.replace("_bold.nii.gz", "_hemi-L_space-fsnative_bold.func.gii")))
        self.ok(self.p.preprocess("verify", "--fast"))
        self.refused(self.p.preprocess("verify"), "--fast")

    def test_failed_rerun_restores_one_consistent_run(self):
        self.p.t1w()
        b1, b2 = self.p.bold(), self.p.bold(ses="02")
        self.ok(self.p.preprocess("run", stamp="A"))
        self.assertNotEqual(self.p.preprocess("run", stamp="B", FAIL_AT="01_tasks:end").returncode, 0)
        self.assertEqual([self.p.output(b)["stamp"] for b in (b1, b2)], ["A", "A"])
        self.ok(self.p.preprocess("verify"))
        self.ok(self.p.preprocess("run", stamp="C"))
        self.assertEqual([self.p.output(b)["stamp"] for b in (b1, b2)], ["C", "C"])
        self.assertFalse(self.in_work("*.nii.gz"))

    def test_interrupted_run_cannot_be_reused(self):
        self.p.t1w()
        self.p.bold()
        self.p.bold(ses="02")
        self.assertNotEqual(self.p.preprocess("run", stamp="A", FAIL_AT="01_tasks:start").returncode, 0)
        self.refused(self.p.preprocess("verify"), "no completion record")

    def sleeping_run(self, **env):
        """A run B that hangs in its second pass, once a complete run A exists: (raw BOLDs, process, fMRIPrep's PID)."""
        self.p.t1w()
        bolds = self.p.bold(), self.p.bold(ses="02")
        self.ok(self.p.preprocess("run", stamp="A"))
        proc = subprocess.Popen(self.p.command("run"), stdout=subprocess.DEVNULL,
                                env={**self.p.env, "STAMP": "B", "SLEEP_AT": "01_tasks:end"})
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        return bolds, proc, self.p.asleep(proc)

    def test_termination_stops_fmriprep_and_restores(self):
        bolds, proc, inside = self.sleeping_run()
        started = time.time()
        proc.terminate()  # this process only: it must stop fMRIPrep itself
        self.assertEqual(proc.wait(20), 143)
        self.assertLess(time.time() - started, 8)
        self.assertEqual(self.p.alive(inside), [])
        self.assertEqual([self.p.output(b)["stamp"] for b in bolds], ["A", "A"])
        self.ok(self.p.preprocess("verify"))

    def test_termination_while_outputs_change_places(self):
        self.p.t1w()
        bold = self.p.bold()
        self.ok(self.p.preprocess("run", stamp="A"))
        # Before the new run, after it crashed, and once it is complete.
        for step, crash, expected in (("_move", "", "A"), ("_put_away", "00_tasks:end", "A"), ("discard", "", "B")):
            with self.subTest(step):
                stop = ("import os, signal, sys, preprocess as p\n"
                        f"original = p.Previous.{step}\n"
                        "def stopped(*a, **k):\n"
                        f"    p.Previous.{step} = original\n"
                        "    os.kill(os.getpid(), signal.SIGTERM)\n"
                        "    return original(*a, **k)\n"
                        f"p.Previous.{step} = stopped\n"
                        "p.main(sys.argv[1:])")
                command = self.p.command("run")
                command[1:2] = ["-c", stop]
                done = subprocess.run(command, env={**self.p.env, "STAMP": "B", "PYTHONPATH": str(CODE), "FAIL_AT": crash},
                                      capture_output=True, text=True)
                self.assertEqual(done.returncode, 143, done.stderr)
                for command in ("verify", "adopt"):  # adopt also tidies up after a killed run
                    self.ok(self.p.preprocess(command))
                    self.assertEqual(self.p.output(bold)["stamp"], expected)

    def test_killed_run_is_undone_by_the_next_command(self):
        for command in ("adopt", "restore", "run"):
            with self.subTest(command):
                self.setUp()
                bolds, proc, inside = self.sleeping_run()
                self.refused(self.p.preprocess("run"), "in use")
                proc.kill()
                proc.wait()
                # Its fMRIPrep goes on writing, so nobody may put the earlier outputs back yet.
                self.refused(self.p.preprocess(command), "in use", "lsof")
                for pid in inside:
                    os.kill(pid, signal.SIGKILL)
                self.assertEqual(self.p.output(bolds[0])["stamp"], "B")
                self.refused(self.p.preprocess("verify"), "no completion record")
                self.assertIn("killed", self.ok(self.p.preprocess(command, stamp="C")))
                stamp = "C" if command == "run" else "A"
                self.assertEqual([self.p.output(b)["stamp"] for b in bolds], [stamp, stamp])
                self.ok(self.p.preprocess("verify"))

    def test_kill_at_any_moment_can_be_undone(self):
        """Including another one while the first is being undone."""
        self.p.t1w()
        self.p.bold()
        self.p.bold("hcprest")
        self.ok(self.p.preprocess("run", stamp="A"))
        before = self.outputs()

        def failing_run():
            previous = prep.Previous(self.p.sub)
            previous.set_aside()
            self.write(self.p.main / "ses-01/func/new.nii.gz")
            previous.set_aside_surfaces({"T1w": "other"}, None)
            self.write(self.p.deriv / prep.FREESURFER / f"sub-{self.p.sub}_ses-01/surf/new.pial")
            prep.write_record(prep.surfaces_record(self.p.sub), {"T1w": "other"})
            previous.restore()

        def survives(action, moment):
            """Do `action` in a process that dies right before its change number `moment` to the disk."""
            pid = os.fork()
            if pid:
                code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
                self.assertIn(code, (0, -signal.SIGKILL))
                return code == 0
            try:
                changes = iter(range(moment))

                def deadly(change):
                    def changed(*args, **kwargs):
                        if next(changes, None) is None:
                            os.kill(os.getpid(), signal.SIGKILL)
                        return change(*args, **kwargs)
                    return changed

                for owner, name in ((os, "rename"), (os, "unlink"), (os, "rmdir"), (Path, "touch"), (Path, "write_text")):
                    setattr(owner, name, deadly(getattr(owner, name)))
                action()
                os._exit(0)
            finally:
                os._exit(1)

        with self.inside():
            for moment in range(200):
                done = survives(failing_run, moment)
                for again in (moment % 9, 1000):
                    survives(lambda: prep.Previous(self.p.sub), again)
                self.assertEqual(self.outputs(), before, f"killed before change {moment}")
                if done:
                    break
        self.assertTrue(done)
        self.assertGreater(moment, 20)

    @staticmethod
    def write(path, text="B"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def test_full_disk_does_not_stop_the_restore(self):
        self.p.t1w()
        self.p.bold()
        self.ok(self.p.preprocess("run", stamp="A"))
        before = self.outputs()
        failed = self.p.root / f"work/previous_fmriprep/sub-{self.p.sub}/failed"
        real_rename = os.rename

        def no_space(path, *args, exist_ok=False, **kwargs):
            if not (exist_ok and path.is_dir()):
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))

        def no_room_in_failed(source, target):
            if failed in Path(target).parents:
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(target))
            real_rename(source, target)

        for name, full in (("folders", patch.object(Path, "mkdir", no_space)),
                           ("files", patch.object(os, "rename", no_room_in_failed))):
            with self.subTest(name), self.inside():
                previous = prep.Previous(self.p.sub)
                previous.set_aside()
                self.write(self.p.main / "ses-01/func/new.nii.gz")
                with full:
                    previous.restore()
                previous.lock.close()
                self.assertEqual(self.outputs(), before)
                # Their folders were made beforehand, so the unfinished outputs only go if nothing can move there.
                self.assertEqual((failed / f"fmriprep/sub-{self.p.sub}/ses-01/func/new.nii.gz").exists(), name == "folders")

    def test_work_on_another_disk(self):
        self.p.t1w()
        bold = self.p.bold()
        self.p.split_disks()
        self.ok(self.p.preprocess("run", stamp="A"))
        before = self.outputs()
        self.assertNotEqual(self.p.preprocess("run", stamp="B", FAIL_AT="00_tasks:end").returncode, 0)
        self.assertEqual({k: v for k, v in self.outputs().items() if k in before}, before)
        self.assertTrue((self.p.deriv / ".set_aside/previous_fmriprep").is_dir())
        self.assertFalse((self.p.root / "work/previous_fmriprep").exists())
        self.ok(self.p.preprocess("verify"))
        self.ok(self.p.preprocess("run", stamp="C"))
        self.assertEqual(self.p.output(bold)["stamp"], "C")

    def test_process_left_behind_by_fmriprep(self):
        """One in its group is ended. One that got away must not keep the subject locked."""
        self.p.t1w()
        self.p.bold()
        script = self.p.fakes / "fmriprep.py"
        original = script.read_text()
        for ending in ("", "\nsys.exit('crash')"):
            with self.subTest(ending=ending):
                script.write_text(original + "\nimport subprocess\nleft = [subprocess.Popen([sys.executable, '-c', "
                                  "'import time; time.sleep(60)'], start_new_session=away, close_fds=False).pid "
                                  "for away in (False, True)]\nPath(os.environ['PROJECT'], 'left').write_text(' '.join("
                                  f"map(str, left)))\n{ending}")
                result = self.p.preprocess("run", stamp="A")
                self.assertEqual(result.returncode != 0, bool(ending), result.stderr)
                grouped, away = map(int, (self.p.root / "left").read_text().split())
                self.addCleanup(os.kill, away, signal.SIGKILL)
                self.assertEqual(self.p.alive([grouped, away]), [away])
                script.write_text(original)
                self.ok(self.p.preprocess("run", stamp="B"))

    def test_reference_moving_to_another_session_replaces_the_anatomy(self):
        first = self.p.t1w("01")
        self.p.t1w("02")
        self.p.bold(ses="02")
        self.ok(self.p.preprocess("run", stamp="A"))
        subjects = self.p.deriv / "fmriprep/sourcedata/freesurfer"
        annot = subjects / f"sub-{self.p.sub}_ses-01/label/lh.aparc.annot"
        self.assertEqual(json.loads(annot.read_text())["stamp"], "A")
        self.ok(self.p.preprocess("run", stamp="B"))
        self.assertEqual(json.loads(annot.read_text())["stamp"], "A")  # same T1w: hours of recon-all are kept
        first.unlink()
        self.refused(self.p.preprocess("verify"), "ses-02/anat")
        self.ok(self.p.preprocess("run", stamp="C"))
        anat = [f for f in self.p.main.rglob("anat/*") if f.is_file()]
        self.assertTrue(anat)
        self.assertEqual({f.parent.parent.name for f in anat}, {"ses-02"})
        self.assertEqual({json.loads(f.read_text())["stamp"] for f in anat}, {"C"})
        # native_regions.py must not find the surfaces of the other session beside the new ones.
        self.assertEqual([p.parent.parent.name for p in subjects.rglob("lh.aparc.annot")], [f"sub-{self.p.sub}_ses-02"])
        self.assertTrue(self.in_work("ses-01/anat/*"))
        self.assertTrue(self.in_work(f"sub-{self.p.sub}_ses-01/label/lh.aparc.annot"))

    def test_surfaces_in_a_folder_that_fmriprep_would_not_use_are_set_aside(self):
        self.p.t1w()
        self.p.bold()
        self.ok(self.p.preprocess("run", stamp="A"))
        subjects = self.p.deriv / prep.FREESURFER
        for name in (f"sub-{self.p.sub}", f"sub-{self.p.sub}_ses-02"):  # an older fMRIPrep, another session
            with self.subTest(name):
                self.write(subjects / name / "label/lh.aparc.annot")
                time.sleep(1)  # each run names the folder for what it kept by the second
                self.assertIn(f"not {name}", self.ok(self.p.preprocess("run", stamp="B")))
                self.assertEqual([p.name for p in prep.surface_folders(self.p.deriv, self.p.sub)],
                                 [f"sub-{self.p.sub}_ses-01"])
                self.assertTrue(self.in_work(f"{name}/label/lh.aparc.annot"))

    def test_surfaces_belong_to_the_record(self):
        self.p.t1w()
        self.p.bold()
        self.ok(self.p.preprocess("run", stamp="A"))
        annot = next((self.p.deriv / prep.FREESURFER).rglob("lh.aparc.annot"))
        annot.write_text("edited")
        self.refused(self.p.preprocess("verify"), "lh.aparc.annot")

    def surfaces(self):
        """The run whose surfaces are in use."""
        annot = self.p.deriv / prep.FREESURFER / f"sub-{self.p.sub}_ses-01/label/lh.aparc.annot"
        return json.loads(annot.read_text())["stamp"]

    def unproven(self):
        return " ".join(json.loads((self.p.main / prep.MANIFEST).read_text())["unproven"])

    def test_replaced_t1w_replaces_older_surfaces(self):
        self.p.t1w()
        self.p.bold()
        self.ok(self.p.preprocess("run", stamp="A"))
        self.p.t1w(tag="other")
        self.assertNotEqual(self.p.preprocess("run", stamp="C", FAIL_AT="00_tasks:end").returncode, 0)
        self.assertEqual(self.surfaces(), "A")  # all or nothing
        self.assertIn("surfaces are made again", self.ok(self.p.preprocess("run", stamp="D")))
        self.assertEqual(self.surfaces(), "C")  # what run C reconstructed from this T1w saves run D hours
        self.assertFalse(self.in_work("*.annot"))

    def test_surfaces_without_a_record_are_judged_by_what_fmriprep_read(self):
        t1w = self.p.t1w()
        self.p.bold()
        self.ok(self.p.preprocess("run", stamp="A"))
        self.forget()
        content = t1w.read_bytes()
        t1w.unlink()
        t1w.write_bytes(content)  # uploaded again: the same scan with a newer time
        self.assertNotIn("FreeSurfer", self.ok(self.p.preprocess("adopt")))
        self.forget()
        self.assertNotIn("FreeSurfer", self.ok(self.p.preprocess("run", stamp="B")).replace("sourcedata", ""))
        self.assertEqual((self.surfaces(), self.unproven()), ("A", ""))
        self.forget()
        self.p.t1w(tag="other")
        os.utime(t1w, (0, 0))  # another scan with an older time
        self.refused(self.p.preprocess("adopt"), "surfaces belong to another T1w")
        self.assertIn("surfaces are made again", self.ok(self.p.preprocess("run", stamp="C")))
        self.assertEqual((self.surfaces(), self.unproven()), ("C", ""))
        self.assertFalse(self.in_work("*.annot"))
        self.forget()
        self.p.t1w(tag="third")
        self.ok(self.p.preprocess("adopt", "--force"))
        self.assertIn("Not proven: that the FreeSurfer surfaces belong to this T1w (forced)",
                      self.ok(self.p.preprocess("run", stamp="D")))

    def test_assumption_about_the_surfaces_is_not_forgotten(self):
        t1w = self.p.t1w()
        self.p.bold()
        self.ok(self.p.preprocess("run", stamp="A"))
        self.forget()
        shutil.rmtree(self.p.root / "work/passes")
        os.utime(t1w, (0, 0))
        for stamp in "BC":
            self.assertIn("Not proven: which T1w", self.ok(self.p.preprocess("run", stamp=stamp)))
            self.assertEqual(self.surfaces(), "A")
            self.assertIn("which T1w", self.unproven())
        self.assertIn("which T1w", self.ok(self.p.preprocess("verify")))
        (self.p.main / prep.MANIFEST).unlink()
        self.assertIn("NOT PROVEN: which T1w", self.ok(self.p.preprocess("adopt")))
        self.assertIn("Not proven: which T1w", self.ok(self.p.preprocess("run", stamp="D")))

    def test_surfaces_replaced_on_a_guess_are_kept(self):
        t1w = self.p.t1w()
        self.p.bold()
        for case in ("no processing view", "scan edited in place"):
            with self.subTest(case):
                shutil.rmtree(self.p.deriv, ignore_errors=True)
                shutil.rmtree(self.p.root / "work", ignore_errors=True)
                self.ok(self.p.preprocess("run", stamp="A"))
                edit = self.p.deriv / prep.FREESURFER / f"sub-{self.p.sub}_ses-01/mri/brainmask.mgz"
                edit.write_text("edited by hand")
                self.forget()
                if case == "no processing view":
                    shutil.rmtree(self.p.root / "work/passes")
                os.utime(t1w)  # also what an edit in place looks like, which reaches the hard link in the view
                self.refused(self.p.preprocess("adopt"), "seem to belong to another T1w")
                for stamp in "BC":  # the next run cleans up as well
                    time.sleep(1)  # each run names the folder for what it kept by the second
                    self.assertIn("Not proven: that the FreeSurfer surfaces are of another T1w",
                                  self.ok(self.p.preprocess("run", stamp=stamp)))
                    self.assertEqual((self.surfaces(), self.unproven()), ("B", ""))
                    self.assertEqual([f.read_text() for f in self.in_work("brainmask.mgz")], ["edited by hand"])
                    self.assertEqual(len(self.in_work("*.annot")), 2)  # also what the new surfaces have replaced

    def test_verify_rejects_anatomy_of_another_session(self):
        self.p.t1w("01")
        self.p.bold()
        self.ok(self.p.preprocess("run"))
        stray = self.p.main / "ses-00/anat" / f"sub-{self.p.sub}_ses-00_desc-preproc_T1w.nii.gz"
        stray.parent.mkdir(parents=True)
        stray.write_text("old")
        self.refused(self.p.preprocess("verify"), "ses-00")

    def test_two_rest_visits_keep_their_own_reports(self):
        self.p.t1w()
        for ses in ("01", "02"):
            self.p.bold("hcprest", ses=ses)
        self.ok(self.p.preprocess("run", stamp="A"))
        pages = {f.name: f.read_text() for f in self.p.main.parent.glob("sub-*.html")}
        self.assertEqual(len(pages), 2)
        for name, text in pages.items():
            session = "ses-01" if "ses-01" in name else "ses-02"
            self.assertIn(f"_{session}_", text, name)

    def test_rest_only_participant(self):
        self.p.t1w()
        rest = self.p.bold("hcprest")
        self.refused(self.p.preprocess("plan", "--fast"), "resting-state", "--fast")
        self.refused(self.p.preprocess("run", "--fast"), "resting-state", "--fast")
        self.assertFalse(self.p.main.exists())
        self.ok(self.p.preprocess("run", stamp="A"))
        self.ok(self.p.preprocess("verify"))
        self.assertEqual(self.p.output(rest, "hemi-L_space-fsnative_bold.func.gii", "fmriprep_hcprest")["stamp"], "A")
        self.assertTrue(list(self.p.main.rglob("anat/*_pial.surf.gii")))


class Reuse(PreprocessCase):
    def setUp(self):
        super().setUp()
        self.t1w = self.p.t1w()
        self.bold = self.p.bold()
        self.maps = self.p.fieldmap("1", [self.bold])
        self.ok(self.p.preprocess("run", stamp="A"))
        self.ok(self.p.preprocess("verify"))

    def test_edits_that_do_not_reach_fmriprep_are_accepted(self):
        events = self.bold.with_name(self.bold.name.replace("_bold.nii.gz", "_events.tsv"))
        events.write_text("onset\tduration\ttrial_type\n3\t2\tsprod\n")
        os.utime(self.bold)  # copied again, same content
        self.p.bold("hcprest")
        self.ok(self.p.preprocess("verify", "--fast"))  # --fast ignores rest
        self.refused(self.p.preprocess("verify"), "hcprest")

    def test_changed_inputs_are_named(self):
        for change, name in (
            (lambda: self.p.bold(tag="other"), self.bold.name),
            (lambda: self.p.bold(meta={"SliceTiming": [1, 0]}), self.bold.name),
            (lambda: self.p.fieldmap("1", []), "fieldmap"),
            (lambda: self.p.t1w(tag="other"), self.t1w.name),
            (lambda: self.p.image(f"ses-01/anat/sub-{self.p.sub}_ses-01_T2w.nii.gz", {}), "_T2w"),
        ):
            with self.subTest(name=name):
                backup = self.p.root / "keep"
                shutil.copytree(self.p.raw, backup)
                change()
                self.refused(self.p.preprocess("verify"), name, "adopt")
                shutil.rmtree(self.p.raw)
                shutil.move(backup, self.p.raw)
                self.ok(self.p.preprocess("verify"))

    def test_replaced_outputs_and_versions_are_named(self):
        self.refused(self.p.preprocess("verify", "--expect-version", "99.0"), "25.2.8", "99.0")
        self.ok(self.p.preprocess("verify", "--expect-version", "25.2.8"))
        conf = next(self.p.main.rglob("*_desc-confounds_timeseries.tsv"))
        conf.write_text("from somewhere else")
        self.refused(self.p.preprocess("verify"), conf.name)
        conf.unlink()
        self.refused(self.p.preprocess("verify"), conf.name)

    def test_unchanged_images_are_not_hashed_again(self):
        with self.inside(), patch.object(prep, "digest") as digest:
            prep.check_manifest(self.p.sub, prep.plan(self.p.sub))
            digest.assert_not_called()

    def test_damaged_records_count_as_missing(self):
        """A power cut can leave a file empty whose name was already on the disk."""
        manifest = self.p.main / prep.MANIFEST
        surfaces = self.p.deriv / prep.FREESURFER / f".sub-{self.p.sub}_anatomy.json"
        for damage in ("", manifest.read_text()[:100]):
            with self.subTest(size=len(damage)):
                manifest.write_text(damage)
                self.refused(self.p.preprocess("verify"), f"{manifest} is empty or damaged", "no completion record")
                self.assertIn(f"{manifest} is empty or damaged", self.ok(self.p.preprocess("adopt")))
                self.ok(self.p.preprocess("verify"))
                for path in (manifest, surfaces):
                    path.write_text(damage)
                out = self.ok(self.p.preprocess("run", stamp="B"))
                for path in (manifest, surfaces):
                    self.assertIn(f"{path} is empty or damaged", out)
                self.ok(self.p.preprocess("verify"))

    def test_records_are_replaced_in_one_step(self):
        path = self.p.root / "record.json"
        prep.write_record(path, {"n": 1})
        with patch.object(prep.os, "fsync", side_effect=OSError("power cut")), self.assertRaises(OSError):
            prep.write_record(path, {"n": 2})
        self.assertEqual(prep.read_record(path), {"n": 1})
        prep.write_record(path, {"n": 2})
        self.assertEqual(prep.read_record(path), {"n": 2})

    def test_rawdata_changing_during_the_run_is_not_recorded(self):
        script = self.p.fakes / "fmriprep.py"
        script.write_text(script.read_text() + f"\nPath({str(self.bold)!r}).write_bytes(b'uploaded meanwhile')\n")
        self.refused(self.p.preprocess("run", stamp="B"), "changed while")
        self.assertEqual(self.p.output(self.bold)["stamp"], "A")


class Adopt(PreprocessCase):
    def setUp(self):
        super().setUp()
        self.t1w = self.p.t1w()
        self.b1, self.b2 = self.p.bold(), self.p.bold(ses="02")
        self.ok(self.p.preprocess("run", stamp="A"))

    def age(self, hours, pattern):
        for f in self.p.deriv.rglob(pattern):
            if f.is_file():
                stamp = time.time() - 3600 * hours
                os.utime(f, (stamp, stamp))

    def test_consistent_legacy_subject(self):
        self.forget()
        self.refused(self.p.preprocess("verify"), f"preprocess.py adopt {self.p.sub}")
        out = self.ok(self.p.preprocess("adopt"))
        self.assertIn("NOT PROVEN", out)
        self.assertEqual(json.loads((self.p.main / prep.MANIFEST).read_text())["status"], "adopted")
        self.assertIn("adopted", self.ok(self.p.preprocess("verify")))
        # Without the processing views less can be shown, and adopt says so.
        self.forget()
        shutil.rmtree(self.p.root / "work/passes")
        self.assertGreater(self.ok(self.p.preprocess("adopt")).count("NOT PROVEN"), out.count("NOT PROVEN"))

    def test_motion_references_written_before_the_anatomy_are_normal(self):
        self.forget()
        for f in self.p.raw.rglob("*"):
            os.utime(f, (0, 0))
        name = self.b1.name.replace("_bold.nii.gz", "_desc-hmc_boldref.nii.gz")
        (self.p.main / "ses-01/func" / name).write_text("made while the anatomy was still running")
        self.age(1, name)
        self.assertNotIn("PROBLEM", self.ok(self.p.preprocess("adopt")))

    def test_mixed_runs_are_refused(self):
        self.forget()
        shutil.rmtree(self.p.root / "work/passes")
        os.utime(self.b2, (0, 0))
        self.age(48, "*ses-02*")  # session 2 is older than the anatomy it should be aligned to
        out = self.refused(self.p.preprocess("adopt"), "PROBLEM", "ses-02", "--force")
        self.assertNotIn(self.b1.name.split("_bold")[0], out)
        self.assertFalse((self.p.main / prep.MANIFEST).exists())
        self.ok(self.p.preprocess("adopt", "--force"))
        self.assertTrue(json.loads((self.p.main / prep.MANIFEST).read_text())["accepted_problems"])

    def test_old_surfaces_beside_a_fast_rerun_are_refused(self):
        self.forget()
        self.age(48, "*ses-01*fsnative*")
        self.refused(self.p.preprocess("adopt"), "PROBLEM", "fsnative")

    def test_input_replaced_after_processing_is_refused(self):
        self.forget()
        self.p.bold(ses="02", tag="other")
        os.utime(self.b2, (0, 0))  # a copy that kept an old modification time
        self.refused(self.p.preprocess("adopt"), "PROBLEM", self.b2.name)

    def test_removed_run_is_set_aside(self):
        self.forget()
        for f in self.b2.parent.glob("*"):
            f.unlink()
        self.ok(self.p.preprocess("adopt"))
        self.assertFalse(list(self.p.main.rglob("*ses-02*bold*")))
        self.assertTrue(self.in_work("*ses-02*_desc-preproc_bold.nii.gz"))
        self.ok(self.p.preprocess("verify"))


class QcReuse(PreprocessCase):
    def test_mriqc_must_describe_the_current_scans(self):
        self.p.t1w()
        bold = self.p.bold()
        out = self.p.deriv / "mriqc"
        subprocess.run([sys.executable, str(self.p.fakes / "mriqc.py"), str(self.p.raw), str(out), "participant",
                        "--participant-label", self.p.sub], check=True)
        self.ok(self.p.preprocess("check-qc"))
        bold = self.p.bold(tag="other")
        self.refused(self.p.preprocess("check-qc"), bold.name)
        self.p.bold()
        self.ok(self.p.preprocess("check-qc"))
        result = next(out.rglob("*_bold.json"))
        text = result.read_text()
        result.write_text("")
        self.refused(self.p.preprocess("check-qc"), f"{result} is empty or damaged", bold.name)
        result.write_text(text)
        new = self.p.bold(run="02")
        self.refused(self.p.preprocess("check-qc"), new.name)


class View(PreprocessCase):
    def test_sidecars_shared_within_a_folder_reach_the_view(self):
        self.p.t1w()
        bold = self.p.bold()
        pair = self.p.fieldmap("1", [bold])
        shared = bold.with_name(f"sub-{self.p.sub}_ses-01_task-production_bold.json")
        bold.with_suffix("").with_suffix(".json").rename(shared)
        epi = pair[0].with_name(f"sub-{self.p.sub}_ses-01_epi.json")
        epi.write_text(json.dumps({"SliceTiming": [12], "Shared": True}))  # impossible: the maps' TR is 7 s
        with patch.object(prep, "RAW", self.p.raw), patch.object(prep, "DERIV", self.p.deriv), \
                patch.object(prep, "ROOT", self.p.root):
            view = prep.build_view(prep.plan(self.p.sub)["passes"][0], self.p.root / "view")
            rel = bold.relative_to(self.p.raw)
            self.assertEqual(prep.metadata(view / rel, view), prep.metadata(bold))
            for m in pair:
                seen = prep.metadata(view / m.relative_to(self.p.raw), view)
                self.assertTrue(seen["Shared"])
                self.assertNotIn("SliceTiming", seen)
        self.assertEqual(json.loads(epi.read_text())["SliceTiming"], [12])  # rawdata is untouched


if __name__ == "__main__":
    unittest.main()
