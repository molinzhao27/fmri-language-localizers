"""check_outputs.py on small invented participants: which runs, seeds and changes it accepts.

What firstlevel.py, validate.py, motor_events.py and resting_state.py decide is replaced by stand-ins that follow the
agreed interface: usable_runs/filter_usable_runs, block_runs, the `used` column of run_qc.tsv, responded(), and the
seed `status`.
"""

import base64
import contextlib
import gzip
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import nibabel as nib
import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import check_outputs as co
import firstlevel as fl
import motor_events
import preprocess as prep
import resting_state as rs
import validate as val
from pipeline_fakes import CODE, Project

SUB, VOLUMES = "T01", 12
SEEDS = [("ifg_L", "IFG (L)", "L", None, None), ("ifg_R", "IFG (R)", "R", None, None)]


def gifti(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(np.asarray(data, np.float32))]), path)


def tsv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, sep="\t", index=False)


class Participant(unittest.TestCase):
    """Builds the outputs that a run would leave, and patches the pipeline modules to use them."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = Project(temp.name, SUB)
        self.p.t1w()
        self.deriv, self.dropped, self.too_short = self.p.deriv, {}, set()
        self.checks = self.deriv / f"validation/sub-{SUB}"
        self.out = self.deriv / f"firstlevel/sub-{SUB}"
        self.rest = self.deriv / f"rest/sub-{SUB}"
        self.surf = self.deriv / f"surface/sub-{SUB}"
        self.record = dict(status="complete", date="", fast=True, fmriprep="25.2.8", unproven=[], accepted_problems=[])
        self.temporal = Mock()
        for target, name, value in (
            (prep, "ROOT", self.p.root), (prep, "RAW", self.p.raw), (prep, "DERIV", self.deriv), (co, "D", self.deriv),
            (fl, "ROOT", self.p.root), (fl, "FMRIPREP", self.deriv / "fmriprep"), (fl, "OUT", self.deriv / "firstlevel"),
            (fl, "EVENTS", self.deriv / "events"), (val, "OUT", self.deriv / "validation"),
            (rs, "OUT", self.deriv / "rest"), (rs, "seeds_for", lambda sub: SEEDS),
            (fl, "filter_usable_runs", self.filter_usable_runs), (val, "block_runs", self.block_runs),
            (co.temporal_checks, "verify", self.temporal),
            (prep, "verify", Mock()), (prep, "check_manifest", Mock(return_value=self.record)),
        ):
            patcher = patch.object(target, name, value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def filter_usable_runs(self, sub, task, cache=None):
        runs = [(b, self.dropped.get(b.name.split("_space-")[0])) for b in fl.runs_for(sub, task)]
        return [b for b, why in runs if not why], [(b, why) for b, why in runs if why]

    def block_runs(self, sub, task):
        """The usable runs with enough blocks for the block GLS and the shuffled-block tests."""
        return [b for b in fl.usable_runs(sub, task) if b.name.split("_space-")[0] not in self.too_short]

    def preprocessed(self, raw):
        """fMRIPrep's outputs for a raw run."""
        rest = "_task-hcprest_" in raw.name
        folder = self.deriv / ("fmriprep_hcprest" if rest else "fmriprep") / raw.parent.relative_to(self.p.raw)
        stem = folder / raw.name.split("_bold.")[0]
        tsv(Path(f"{stem}_desc-confounds_timeseries.tsv"), {"csf": range(VOLUMES)})
        if not rest:
            nib.save(nib.Nifti1Image(np.ones((2, 2, 2, VOLUMES), np.float32), np.eye(4)),
                     f"{stem}_space-T1w_desc-preproc_bold.nii.gz")

    def task_run(self, task="production", run="01"):
        raw = self.p.bold(task, run=run)
        raw = self.p.image(raw.relative_to(self.p.raw / f"sub-{SUB}"), volumes=VOLUMES)
        self.preprocessed(raw)
        return raw.name.split("_bold.")[0]

    def analyse(self, controls=()):
        """The task outputs of a --fast run, from the usable runs only, and the report."""
        rows, qc = [], []
        for task, spec in fl.TASKS.items():
            kept, dropped = fl.filter_usable_runs(SUB, task)
            qc += [dict(run=b.name.split("_space-")[0], used="yes", exclusion_reason="") for b in kept]
            qc += [dict(run=b.name.split("_space-")[0], used="no", exclusion_reason="; ".join(why)) for b, why in dropped]
            if not kept:
                continue
            for contrast in fl.all_contrasts(spec):
                stem = f"sub-{SUB}_task-{task}_contrast-{contrast}"
                names = [self.out / f"{stem}{x}_stat-z.nii.gz" for x in ("", "_desc-unsmoothed")]
                names += [self.out / "estimates" / f"{stem}_{label}_{stat}.nii.gz"
                          for label in fl.run_labels(kept) for stat in ("effect_size", "effect_variance")]
                for name in names:
                    name.parent.mkdir(parents=True, exist_ok=True)
                    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4)), name)
                if contrast in spec["contrasts"]:
                    rows.append({"subject": SUB, "task": task, "contrast": contrast, "runs": len(kept),
                                 "nvox_z>3.1": 0, "peak_z": 0.0})
            for model in val.NULL_NOISE_MODELS if self.block_runs(SUB, task) else ():
                tsv(self.checks / f"sub-{SUB}_task-{task}_{model}_volume_draws.tsv",
                    dict(draw=range(-1, val.N_PERMUTATIONS), fraction=0.0))
        tsv(self.out / f"sub-{SUB}_summary.tsv", rows)
        tsv(self.out / f"sub-{SUB}_run_qc.tsv", qc)
        tsv(self.checks / f"sub-{SUB}_validation.tsv", [dict(check="hand", result="PASS", detail=""), *controls])
        self.page('<h2 id="temporal"></h2>')
        with contextlib.redirect_stdout(io.StringIO()):
            co.record(SUB, True)

    def page(self, text):
        report = self.deriv / f"reports/sub-{SUB}.html"
        report.parent.mkdir(exist_ok=True)
        report.write_text(text)

    def verify(self, fast=True, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.failed = co.verify(SUB, fast, skip_qc=True, **kwargs)
        return out.getvalue()


class Runs(Participant):
    def test_excluded_run_is_reported_and_accepted(self):
        self.task_run()
        self.dropped[self.task_run(run="02")] = ["cut short: 40 of 420 s", "no evsem blocks scanned"]
        self.analyse()
        out = self.verify()
        self.assertIn("run-02", out)
        self.assertIn("no evsem blocks scanned", out)
        self.assertEqual(self.temporal.call_args.args[1], {"production"})

    def test_task_without_usable_run_is_reported_and_accepted(self):
        self.task_run()
        self.dropped[self.task_run("readinglocalizer")] = ["no nonword blocks scanned"]
        self.analyse()
        self.assertRegex(self.verify(), "readinglocalizer.*no usable run")
        self.assertEqual(self.temporal.call_args.args[1], {"production"})

    def test_usable_run_with_too_few_blocks_to_shuffle(self):
        run = self.task_run()
        self.too_short.add(run)
        self.analyse()
        self.verify()
        self.too_short.clear()
        with self.assertRaisesRegex(FileNotFoundError, "draws"):
            self.verify()

    def test_used_runs_are_not_checked_less(self):
        self.task_run()
        self.dropped[self.task_run(run="02")] = ["cut short"]
        self.analyse()
        path = self.out / f"sub-{SUB}_run_qc.tsv"
        rows = pd.read_csv(path, sep="\t", keep_default_na=False)
        for change, message in (
            (lambda t: t.iloc[:1], "every task run"),  # the excluded run is not mentioned
            (lambda t: t.assign(used="yes", exclusion_reason=""), "usable"),
            (lambda t: t.assign(used="no", exclusion_reason="cut short"), "usable"),
            (lambda t: t.assign(exclusion_reason=""), "exclusion reason"),
            (lambda t: t.drop(columns="used"), "used"),
        ):
            with self.subTest(message=message):
                tsv(path, change(rows.copy()))
                with self.assertRaisesRegex(ValueError, message):
                    self.verify()
        tsv(path, rows)
        self.verify()
        next((self.out / "estimates").glob("*contrast-sprod_gt_wprod_*effect_size.nii.gz")).unlink()
        with self.assertRaises(FileNotFoundError):
            self.verify()

    def test_preprocessing_must_match_its_record_and_the_plan(self):
        self.task_run()
        self.analyse()
        for check in (prep.check_manifest, prep.verify):
            check.side_effect = ValueError("refused")
            with self.assertRaisesRegex(ValueError, "refused"):
                self.verify()
            check.side_effect = None
        self.verify()

    def test_every_task_run_excluded_and_no_rest(self):
        self.dropped[self.task_run()] = ["cut short"]
        self.analyse()
        with self.assertRaisesRegex(ValueError, "usable"):
            self.verify()


class Controls(Participant):
    FAILED = dict(check="motor hand", result="FAIL", detail="inferred left hand")

    def test_failed_control_is_returned_after_the_integrity_checks(self):
        self.task_run()
        self.analyse([self.FAILED, dict(check="null", result="FAIL (known cause)", detail="")])
        self.assertIn("motor hand", self.verify())
        self.assertEqual(len(self.failed), 1)
        self.verify(allow_known_fail=True)
        self.assertFalse(self.failed)
        self.page("no temporal section")
        with self.assertRaisesRegex(ValueError, "temporal"):
            self.verify()

    def test_exit_codes(self):
        self.task_run()
        for controls, flags, code in (([], [], 0), ([self.FAILED], [], 3), ([self.FAILED], ["--allow-known-fail"], 0)):
            self.analyse(controls)
            with self.subTest(code=code), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(co.main(["verify", SUB, "--fast", "--skip-qc", *flags]) or 0, code)
        # Anything else is an integrity failure, whatever the controls say.
        (self.out / f"sub-{SUB}_summary.tsv").unlink()
        result = subprocess.run([sys.executable, str(CODE / "check_outputs.py"), "verify", SUB, "--fast", "--skip-qc"],
                                env=self.p.env, capture_output=True, text=True)
        self.assertNotIn(result.returncode, (0, 3))


class Inventory(Participant):
    def table(self, *rows):
        (self.p.raw / "participants.tsv").write_text("participant_id\tage\tresponse_hand\n" + "".join(rows))

    def test_only_the_own_participants_row_matters(self):
        self.table(f"sub-{SUB}\t40\tright\n")
        self.task_run()
        self.analyse()
        self.table("sub-T00\t30\tleft\n", f"sub-{SUB} \t40\tright\n")  # another participant was added meanwhile
        self.verify()
        self.table(f"sub-{SUB}\t40\tleft\n")
        with self.assertRaisesRegex(ValueError, "participants.tsv"):
            self.verify()

    def test_hashes_the_code_that_ran(self):
        self.task_run()
        stale = self.p.root / "code/check_outputs.py"  # an older copy inside the dataset, which did not run
        stale.parent.mkdir()
        stale.write_text("old")
        self.analyse()
        record = json.loads((self.checks / f"sub-{SUB}_provenance.json").read_text())
        self.assertEqual(record["hashes"]["code/check_outputs.py"], prep.digest(CODE / "check_outputs.py"))
        self.assertIn("code/config.sh", record["hashes"])
        self.assertEqual(record["code_dir"], str(CODE))
        stale.write_text("edited, which changes nothing")
        self.verify()
        with patch.object(prep, "digest", lambda path, *a: "changed" if Path(path).name == "validate.py" else
                          record["hashes"].get(str(Path(path).relative_to(self.p.root)) if self.p.root in Path(path).parents
                                               else f"code/{Path(path).name}")):
            with self.assertRaisesRegex(ValueError, "code/validate.py"):
                self.verify()

    def test_adopted_preprocessing_is_noted(self):
        self.record.update(status="adopted", unproven=["which T1w was used"])
        self.task_run()
        self.analyse()
        record = json.loads((self.checks / f"sub-{SUB}_provenance.json").read_text())
        self.assertEqual(record["preprocessing_record"]["unproven"], ["which T1w was used"])


class Behavior(Participant):
    def test_responses_use_the_shared_rule(self):
        stem = self.task_run()
        events = self.deriv / f"events/sub-{SUB}/ses-01/func/{stem}_events.tsv"
        tsv(events, dict(onset=range(6), duration=1, trial_type="evsem", rt=0.5, correct=1,
                         response=["1!", "2@", "3", "0", "n/a", "t"]))
        self.checks.mkdir(parents=True)
        buttons = lambda series: series.astype(str).str.fullmatch(r"[1-9][!@#$%^&*(]?(\.0)?")
        with patch.object(motor_events, "responded", buttons, create=True):
            co.behavior(SUB)
            row = pd.read_csv(self.checks / f"sub-{SUB}_behavior.tsv", sep="\t").iloc[0]
            self.assertEqual((row.trials, row.responded), (6, 3))
            self.dropped[stem] = ["cut short"]
            co.behavior(SUB)
        self.assertIn("not in the maps", (self.checks / f"sub-{SUB}_behavior.tsv").read_text())


class RestOnly(Participant):
    """Two visits of rest and no task. The left seed is destroyed by a lesion in every run."""

    def setUp(self):
        super().setUp()
        self.runs = []
        for ses in ("01", "02"):
            raw = self.p.bold("hcprest", ses=ses)
            raw = self.p.image(raw.relative_to(self.p.raw / f"sub-{SUB}"), volumes=VOLUMES)
            self.preprocessed(raw)
            for h in "LR":
                name = raw.name.replace("_bold.nii.gz", f"_hemi-{h}_space-fsnative_bold.func.gii")
                (self.deriv / "fmriprep_hcprest" / raw.parent.relative_to(self.p.raw) / name).write_text(
                    f'<GIFTI NumberOfDataArrays="{VOLUMES}">')
            self.runs.append(raw.name.split("_bold.")[0])
        self.cortex = np.array([1] * 8 + [0] * 2)
        self.signal = np.array([0.2] + [1.0] * 9)
        self.maps = {(key, h): np.where(self.cortex, 0.1 * (i + 1), np.nan)
                     for key in ("ifg_L", "ifg_R") for i, h in enumerate("LR")}
        self.valid = {("ifg_L", r): 2 for r in self.runs} | {("ifg_R", r): 6 for r in self.runs}
        self.status = {"ifg_L": "lesioned_empty", "ifg_R": "ok"}
        self.write()

    def write(self, viewer_seeds=None):
        prefix = f"sub-{SUB}"
        for f in self.rest.glob("*"):
            f.unlink()
        for f in self.surf.glob("*"):
            f.unlink()
        counts = {k: sum(self.valid[k, r] >= 5 for r in self.runs) for k in self.status}
        tsv(self.rest / f"{prefix}_rest_runs.tsv", dict(run=self.runs, status="used"))
        tsv(self.rest / f"{prefix}_gsr_sensitivity.tsv", [dict(run=r, seed=k) for r in self.runs for k in self.status])
        tsv(self.rest / f"{prefix}_seed_coverage.tsv", [
            dict(run=r, seed=k, hemi=k[-1], vertices=6, valid=self.valid[k, r], weak=0)
            for r in self.runs for k in self.status])
        tsv(self.rest / f"{prefix}_rest_summary.tsv", [
            dict(subject=SUB, seed=k, title=k, status=s, runs=counts[k]) for k, s in self.status.items()])
        mask = np.arange(10) < 6
        np.savez(self.rest / f"{prefix}_seed_masks.npz", ifg_L=mask, ifg_R=mask, area_L=np.ones(10), area_R=np.ones(10))
        self.estimated = [k for k, s in self.status.items() if s == "ok"]
        for h in "LR":
            gifti(self.rest / f"{prefix}_hemi-{h}_desc-restSignal.shape.gii", self.signal)
            for k in self.estimated:
                gifti(self.rest / f"{prefix}_seed-{k}_hemi-{h}_{rs.SUFFIX}", self.maps[k, h])
            gifti(self.deriv / f"fmriprep/{prefix}/anat/{prefix}_hemi-{h}_desc-cortex_mask.label.gii", self.cortex)
        self.surf.mkdir(parents=True, exist_ok=True)
        for k in self.estimated:
            (self.surf / f"{prefix}_seed-{k}_surface.png").write_text("png")
        self.viewer(self.estimated if viewer_seeds is None else viewer_seeds)
        self.page("<a href='viewer.html'>3D viewer</a>")
        (self.deriv / "reports/viewer.html").write_text("viewer")
        with contextlib.redirect_stdout(io.StringIO()):
            co.record(SUB, False)

    def viewer(self, seeds):
        """An offline viewer page as surface_report.py writes it, without tasks."""
        payload, hemis = b"", {}

        def chunk(data):
            nonlocal payload
            entry = dict(dtype=str(data.dtype), length=len(data), offset=len(payload))
            payload += data.tobytes()
            return entry

        for h in "LR":
            flags = (np.where(self.cortex, 0, 2) + np.where((self.signal < 0.4) & (self.cortex > 0), 4, 0)).astype(np.uint8)
            hemis[h] = dict(weak=chunk(flags.repeat(1)))
            payload += b"\0" * (-len(payload) % 4)
        entries = [dict(key=k, hemis={h: chunk(np.where(np.isfinite(self.maps[k, h]), np.nan_to_num(self.maps[k, h]) * 1000,
                                                        -32768).round().astype(np.int16)) for h in "LR"}) for k in seeds]
        meta = dict(subject=SUB, noData=-32768, tasks=[], hemis=hemis, rest=dict(seeds=entries))
        (self.surf / f"sub-{SUB}_desc-3d_viewer.html").write_text(
            f'<script>const META = {json.dumps(meta)};\n</script><script id="payload" type="application/octet-stream">'
            + base64.b64encode(gzip.compress(payload)).decode() + "</script>")

    def test_rest_only_participant_with_a_destroyed_seed(self):
        out = self.verify(fast=False)
        self.assertRegex(out, "ifg_L.*lesioned_empty")
        self.assertFalse(self.failed)

    def test_estimated_seeds_are_not_checked_less(self):
        stem = f"sub-{SUB}_seed-ifg_R"
        for path in (self.rest / f"{stem}_hemi-L_{rs.SUFFIX}", self.surf / f"{stem}_surface.png"):
            with self.subTest(missing=path.name):
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    self.verify(fast=False)
                self.write()
        self.write(viewer_seeds=[])
        with self.assertRaisesRegex(ValueError, "seed"):
            self.verify(fast=False)
        self.write()
        gifti(self.rest / f"{stem}_hemi-L_{rs.SUFFIX}", np.where(self.cortex, 0.9, np.nan))
        with self.assertRaisesRegex(ValueError, "differ"):
            self.verify(fast=False)

    def test_skipped_seed_leaves_nothing_behind(self):
        gifti(self.rest / f"sub-{SUB}_seed-ifg_L_hemi-L_{rs.SUFFIX}", self.maps["ifg_L", "L"])
        with self.assertRaisesRegex(ValueError, "ifg_L"):
            self.verify(fast=False)
        self.write(viewer_seeds=["ifg_L", "ifg_R"])
        with self.assertRaisesRegex(ValueError, "seed"):
            self.verify(fast=False)

    def test_status_must_agree_with_the_coverage(self):
        self.valid["ifg_L", self.runs[0]] = 6  # enough cortex in one run: this seed should have been estimated
        self.write()
        with self.assertRaisesRegex(ValueError, "ifg_L"):
            self.verify(fast=False)
        self.status["ifg_L"] = "ok"
        self.write()
        self.assertRegex(self.verify(fast=False), "ifg_L.*1 of 2")
        path = self.rest / f"sub-{SUB}_rest_summary.tsv"
        path.write_text(path.read_text().replace("ifg_L\tok\t1", "ifg_L\tok\t2"))
        with self.assertRaisesRegex(ValueError, "ifg_L"):
            self.verify(fast=False)

    def test_fast_has_nothing_to_verify(self):
        with self.assertRaisesRegex(ValueError, "usable"):
            self.verify(fast=True)

    def test_no_usable_run_beside_tasks(self):
        """The resting-state maps are left out, and nothing may look as if there were any."""
        for path in [*self.rest.glob("*"), *self.surf.glob("*")]:
            path.unlink()
        rows = dict(run=self.runs, status="skipped", note="More than 30% censored")
        table = self.rest / f"sub-{SUB}_rest_runs.tsv"
        tsv(table, rows)
        self.signal[:] = 1
        self.viewer([])

        def check(tasks=("production",)):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                co.check_rest(SUB, sorted(self.p.raw.rglob("*_bold.nii.gz")), tasks, True)
                co.verify_viewer(SUB, {})
            return out.getvalue()

        self.assertRegex(check(), "NOTE.*run-01.*More than 30% censored")
        with self.assertRaisesRegex(ValueError, "no usable resting run"):
            check(tasks=())
        for old in (self.rest / f"sub-{SUB}_rest_summary.tsv", self.surf / f"sub-{SUB}_seed-ifg_R_surface.png"):
            old.write_text("from an earlier run")
            with self.assertRaisesRegex(ValueError, old.name):
                check()
            old.unlink()
        self.viewer(["ifg_R"])
        with self.assertRaisesRegex(ValueError, "do not exist"):
            check()
        self.viewer([])
        for change in (dict(note=""), dict(status="lost")):
            tsv(table, {**rows, **change})
            with self.assertRaisesRegex(ValueError, "reason"):
                check()


if __name__ == "__main__":
    unittest.main()
