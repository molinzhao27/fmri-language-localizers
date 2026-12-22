"""Which runs, blocks and voxels count, and what the ALM contrasts are compared with: end-to-end checks
on a made-up subject."""

import contextlib
import io
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd

import block_check
import calibration
import fake_subject as fake
import firstlevel as fl
import surface_glm
import surface_validation
import temporal
import temporal_checks
import temporal_compare
import temporal_model as tm
import temporal_rest
import temporal_simulation
import validate as val
from fake_subject import TR, FakeSubject, response


@contextlib.contextmanager
def captured():
    """Everything a script prints, to either stream."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
        yield text


def validation(s):
    """The validate.py table of a made-up subject, with a single shuffled draw."""
    with s.project(), captured(), patch.object(val, "N_PERMUTATIONS", 1), patch.object(val, "NULL_NOISE_MODELS", ["ar1"]):
        return val.validate("S1").set_index("check")


def coverage(events, seconds, task):
    n = int(seconds / TR)
    ev = events[events.onset < n * TR]
    return fl.run_coverage(fl.blocks(ev, fl.TASKS[task]["conditions"]), fl.TASKS[task],
                           TR * (np.arange(n) + 0.5), n * TR)


class RunSelection(unittest.TestCase):
    def test_a_run_that_stopped_seconds_into_a_condition_does_not_dilute_the_map(self):
        s = FakeSubject(self)
        ev = fake.reading_blocks()
        full = s.run("readinglocalizer", ev, weights={"sentence": 1.5}, run=1)
        cut = s.run("readinglocalizer", ev, weights={"sentence": 1.5}, run=2, seconds=36.0)  # nonword: 4 s
        with s.project(), captured() as text:
            kept, dropped = fl.filter_usable_runs("S1", "readinglocalizer")
            self.assertEqual(kept, [full])
            self.assertEqual([b for b, _ in dropped], [cut])
            self.assertRegex(dropped[0][1][0], r"cut short: design variance of sentence_gt_nonword is \d+")
            self.assertEqual(fl.usable_runs("S1", "readinglocalizer"), [full])
            fl.fit_subject("S1")
        self.assertIn(f"leaving out {cut.name}", text.getvalue())
        z = nib.load(s.out / "sub-S1/sub-S1_task-readinglocalizer_contrast-sentence_gt_nonword_stat-z.nii.gz").get_fdata()
        self.assertGreater(z.mean(), 5)
        # Every preprocessed run has its row, used or not.
        qc = pd.read_csv(s.out / "sub-S1/sub-S1_run_qc.tsv", sep="\t", keep_default_na=False)
        self.assertEqual(list(qc.columns), fl.RUN_QC_COLUMNS)
        rows = qc.set_index("run")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows.used.to_dict(), {full.name.split("_space-")[0]: "yes", cut.name.split("_space-")[0]: "no"})
        used, left = (rows.loc[b.name.split("_space-")[0]] for b in (full, cut))
        self.assertEqual(used.exclusion_reason, "")
        self.assertIn("cut short", left.exclusion_reason)
        self.assertEqual((left.status, left.residual_df, left.aCompCor), ("EXCLUDED", "n/a", "n/a"))
        summary = pd.read_csv(s.out / "sub-S1/sub-S1_summary.tsv", sep="\t")
        self.assertEqual(summary.runs.tolist(), [1])

    def test_full_length_runs_stay_whatever_their_block_order(self):
        # Two orders whose design variances differ almost fivefold although both runs are complete.
        orders = {"a": ["scomp", "wcomp", "evsem", "wprod", "artic", "sprod"],
                  "b": ["sprod", "wcomp", "wprod", "scomp", "artic", "evsem"]}
        runs = {k: coverage(fake.production_blocks(v), 446, "production") for k, v in orders.items()}
        ratio = max(runs["a"][0][c] / runs["b"][0][c] for c in runs["a"][0])
        self.assertGreater(ratio, fl.MAX_VARIANCE_RATIO)
        self.assertEqual(fl.select_runs(runs), (["a", "b"], []))
        # Lying short of the end by a few volumes changes nothing; losing half the run does.
        runs["short"] = coverage(fake.production_blocks(orders["b"]), 436, "production")
        runs["half"] = coverage(fake.production_blocks(orders["b"]), 215, "production")
        kept, dropped = fl.select_runs(runs)
        self.assertEqual(kept, ["a", "b", "short"])
        self.assertEqual([k for k, _ in dropped], ["half"])

    def test_missing_and_inestimable_conditions(self):
        ev = fake.reading_blocks()
        _, scanned, reasons = coverage(ev, 30.0, "readinglocalizer")
        self.assertEqual(reasons, ["no nonword blocks scanned"])
        self.assertEqual(scanned["nonword"], 0)
        # The nonword block starts within the last volume: nothing of its response was scanned.
        blks = fl.blocks(ev[ev.onset < 33], fl.TASKS["readinglocalizer"]["conditions"])
        n = 15
        _, _, reasons = fl.run_coverage(blks, fl.TASKS["readinglocalizer"], TR * np.arange(n), 32.5)
        self.assertRegex(reasons[0], r"nonword can't be estimated \(only 0\.5 s scanned\)")

    def test_only_run_is_kept_with_a_warning(self):
        s = FakeSubject(self)
        only = s.run("readinglocalizer", fake.reading_blocks(), seconds=44.0)
        with s.project(), captured(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(fl.usable_runs("S1", "readinglocalizer"), [only])
            fl.fit_subject("S1")
        self.assertTrue(any("less than one full block scanned of nonword" in str(w.message) for w in caught))
        qc = pd.read_csv(s.out / "sub-S1/sub-S1_run_qc.tsv", sep="\t")
        self.assertEqual((qc.used[0], qc.status[0]), ("yes", "WARN"))

    def test_only_run_that_ended_in_head_motion_does_not_stop_the_other_tasks(self):
        # 4 s of control, both volumes with a spike regressor: nothing is left to estimate control from.
        s = FakeSubject(self)
        s.run("readinglocalizer", fake.reading_blocks())
        bold = s.run("almwordgeneration", fake.alm_blocks(12), seconds=24.0)
        with s.project(), captured():
            self.assertEqual(fl.usable_runs("S1", "almwordgeneration"), [bold])
            confounds = str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv"
            table = pd.read_csv(confounds, sep="\t")
            table.loc[table.index[-2:], "framewise_displacement"] = 1.5
            table.to_csv(confounds, sep="\t", index=False)
            (_, reasons), = fl.filter_usable_runs("S1", "almwordgeneration")[1]
            self.assertRegex(reasons[0], "too short to tell the task from its confounds")
            fl.fit_subject("S1")
        self.assertEqual(set(pd.read_csv(s.out / "sub-S1/sub-S1_summary.tsv", sep="\t").task), {"readinglocalizer"})

    def test_task_without_a_usable_run_is_reported(self):
        s = FakeSubject(self)
        s.run("readinglocalizer", fake.reading_blocks(), seconds=30.0)
        stale = s.out / "sub-S1/sub-S1_task-readinglocalizer_contrast-sentence_gt_nonword_stat-z.nii.gz"
        stale.parent.mkdir(parents=True)
        stale.touch()
        with s.project(), captured() as text:
            fl.fit_subject("S1")
        self.assertIn("readinglocalizer: NO USABLE RUN out of 1", text.getvalue())
        self.assertIn("1 maps of readinglocalizer from an earlier analysis", text.getvalue())
        qc = pd.read_csv(s.out / "sub-S1/sub-S1_run_qc.tsv", sep="\t")
        self.assertEqual((len(qc), qc.used[0]), (1, "no"))
        self.assertEqual(len(pd.read_csv(s.out / "sub-S1/sub-S1_summary.tsv", sep="\t")), 0)  # a header, no rows

    def test_check_design_reports_a_run_without_a_condition(self):
        s = FakeSubject(self)
        ev = fake.reading_blocks()
        s.run("readinglocalizer", ev, run=1)
        s.run("readinglocalizer", ev, run=2, seconds=30.0)
        with s.project(), captured() as text:
            fl.check_design(["S1"])
        full, cut = text.getvalue().splitlines()
        self.assertIn("SE x", full)
        self.assertIn("LEFT OUT: no nonword blocks scanned", cut)


class AlmBaseline(unittest.TestCase):
    """The ALM control blocks are a modelled condition. As an implicit baseline they let 3-9 % of any
    response common to both kinds of block into the contrast."""

    def test_expressions(self):
        alm = {"almsemanticvisual": "language", "almrhymevisual": "language",
               "almsentencecompletion": "task", "almwordgeneration": "task"}
        for task, a in alm.items():
            spec = fl.TASKS[task]
            self.assertEqual(fl.all_contrasts(spec), {f"{a}_gt_control": f"{a} - control"})
            self.assertEqual(fl.pairs(spec), [(a, "control", f"{a}_gt_control", f"{a} - control")])
            self.assertEqual(fl.contrast_conditions(spec), {a, "control"})
            self.assertEqual(calibration.SPECS[task], (a, "control"))
            self.assertEqual(list(fl.block_conditions(spec)), [a, "control"])
            self.assertEqual(fl.nuisance_conditions(spec), {})
        # The tasks with fixation or rest keep it as the implicit baseline.
        reading = fl.TASKS["readinglocalizer"]
        self.assertEqual(fl.all_contrasts(reading), {
            "sentence_gt_nonword": "sentence - nonword", "sentence_gt_fix": "sentence", "nonword_gt_fix": "nonword"})
        for task in set(fl.TASKS) - set(alm):
            spec = fl.TASKS[task]
            self.assertNotIn(spec["baseline"][0], spec["conditions"])
            self.assertEqual(list(fl.block_conditions(spec)), list(spec["labels"]))
            for a, b, _, expr in fl.pairs(spec):
                self.assertEqual(expr, a if b == spec["baseline"][0] else f"{a} - {b}")

    def leak(self, task, events):
        """Share of a response common to all blocks that ends up in the AR(1) and the GLS contrast."""
        s = FakeSubject(self)
        s.run(task, events)
        with s.project():
            (r,), _ = temporal.designs("S1", task)
        common = r.b.sum(axis=1)
        x, c = r.x, r.c[0]
        cov = 0.4 ** np.abs(np.subtract.outer(np.arange(r.n), np.arange(r.n)))
        W = np.linalg.inv(np.linalg.cholesky(cov))
        op = tm.operators(x, r.b, r.c, W, r.groups.values())
        return r, op, c @ np.linalg.pinv(x) @ common, (op[0] @ common)[0], op[1] @ common

    def test_common_response_stays_out_of_the_contrast(self):
        for task, events, df in (("almsemanticvisual", fake.alm_trials(20), 18),
                                 ("almsentencecompletion", fake.alm_blocks(12), 10)):
            with self.subTest(task=task):
                r, op, ols, gls, residual = self.leak(task, events)
                self.assertLess(abs(ols), 1e-10)
                self.assertLess(abs(gls), 1e-10)
                np.testing.assert_allclose(residual, 0, atol=1e-9)
                self.assertEqual(op[1].shape[0], df)  # one block mean per condition, neither counted twice

    def test_volume_map_ignores_a_common_response(self):
        s = FakeSubject(self)
        half = np.zeros(s.shape, bool)
        half[3:] = True

        def common_only(data):  # half the voxels answer to every block alike
            n = data.shape[-1]
            data[half] += 100.0 * fake.response(ev, {"task": 1.0, "control": 1.0}, n)
            return data

        ev = fake.alm_blocks(12)
        for run in (1, 2):
            s.run("almwordgeneration", ev, run=run, edit=common_only)
        with s.project(), captured():
            fl.fit_subject("S1")
        z = nib.load(s.out / "sub-S1/sub-S1_task-almwordgeneration_contrast-task_gt_control_desc-unsmoothed_stat-z.nii.gz")
        # 10 % common response in noise of 1 %: the implicit baseline gave a mean z above 2 here.
        self.assertLess(abs(z.get_fdata()[half].mean()), 0.5)

    def test_shuffled_blocks_keep_control_as_a_real_condition(self):
        s = FakeSubject(self)
        s.run("almsentencecompletion", fake.alm_blocks(12))
        with s.project():
            run = val.Run(fl.usable_runs("S1", "almsentencecompletion")[0])
            spec = run.spec
            ev = val.shuffled(run, fl.block_conditions(spec), calibration.SPECS["almsentencecompletion"],
                              np.random.default_rng(0), fl.nuisance_conditions(spec))
        self.assertEqual(set(ev.trial_type), {"real_task", "real_control", "null"})
        null = ev[ev.trial_type == "null"]
        self.assertEqual((len(null), null.modulation.sum()), (12, 0))

    def test_simulation_exposes_an_unmodelled_control_condition(self):
        s = FakeSubject(self)
        s.run("almsentencecompletion", fake.alm_blocks(12))
        with s.project():
            (r,), _ = temporal.designs("S1", "almsentencecompletion")
        rng = np.random.default_rng(3)
        y = temporal_simulation.simulate(r, "AR40", rng, 4000)
        W = np.linalg.inv(temporal_simulation._ar1_cholesky(r.n, 0.4))

        def mean_z(x, c):
            return tm.combine([tm.fit(tm.operators(x, r.b, c, W, r.groups.values()), y)])[3].mean()

        self.assertLess(abs(mean_z(r.x, r.c[0])), 0.1)
        implicit = [i for i, name in enumerate(r.x_cols) if not name.startswith("control")]
        task = np.array([float(r.x_cols[i] == "task") for i in implicit])
        self.assertGreater(mean_z(r.x[:, implicit], task), 0.5)

    def test_simulation_runs_for_every_task(self):
        s = FakeSubject(self)
        reading = fake.reading_blocks()
        kinds = {"auditorylocalizer": ("intact", "degraded"), "syllableseq": ("repeat_sequence", "repeat_unit")}
        s.run("readinglocalizer", reading)
        for task, (a, b) in kinds.items():
            s.run(task, reading.assign(trial_type=reading.trial_type.replace({"sentence": a, "nonword": b})))
        s.run("production", fake.production_blocks())
        s.run("almsemanticvisual", fake.alm_trials())
        s.run("almrhymevisual", fake.alm_trials())
        s.run("almsentencecompletion", fake.alm_blocks(12))
        s.run("almwordgeneration", fake.alm_blocks(12))
        with s.project(), captured(), patch.object(temporal_simulation, "SCENARIOS", ["AR40"]), patch.object(
                temporal_simulation, "N_TRAIN", 200):
            for task in fl.TASKS:
                temporal_simulation.run("S1", task, n=2000)
                table = pd.read_csv(s.checks / f"temporal/simulation/{task}.tsv", sep="\t")
                gls = table[table.method == "block_gls"].iloc[0]
                self.assertAlmostEqual(gls.recovered_effect, temporal_simulation.INJECTION, delta=0.05, msg=task)
                self.assertAlmostEqual(gls.central95, 0.95, delta=0.03, msg=task)


class BlockScaleRuns(unittest.TestCase):
    """The AR(1) maps can use a shorter run than the block GLS and the shuffled-block tests."""

    def test_checks_expect_the_runs_that_were_analysed(self):
        s = FakeSubject(self)
        ev = fake.reading_blocks()
        for run in (1, 2):
            s.run("readinglocalizer", ev, run=run, weights={"sentence": 1.0})
        unusable = s.run("readinglocalizer", ev, run=3, seconds=30.0)  # stopped before any nonwords
        with s.project(), captured() as text, patch.object(temporal, "DRAWS", 2), patch.object(
                val, "N_PERMUTATIONS", 2), patch.object(temporal_checks, "SCENARIOS", ["AR40"]), patch.object(
                temporal_checks, "N_TEST", 500), patch.object(temporal_simulation, "SCENARIOS", ["AR40"]):
            self.assertEqual(len(fl.runs_for("S1", "readinglocalizer")), 3)
            temporal.analyze("S1", "readinglocalizer", "volume", {})
            temporal_simulation.run("S1", "readinglocalizer", n=500)
            temporal_checks.verify("S1", ["readinglocalizer"], fast=True)
        self.assertIn("Checked 6 temporal map files", text.getvalue())
        archive = np.load(s.out / "sub-S1/temporal/volume/readinglocalizer/runs.npz")
        self.assertNotIn(unusable.name.split("_space-")[0], archive["runs"])

    def test_production_run_cut_after_its_first_half(self):
        s = FakeSubject(self)
        n = s.surfaces()
        ev = fake.production_blocks()
        whole = [s.run("production", ev, run=1, surface=n), s.run("production", ev, run=2, surface=n),
                 s.run("production", ev, ses="ses-02", run=1, surface=n)]
        # One block of each condition and a bit more: informative for the mean, not for the spread.
        half = s.run("production", ev, ses="ses-02", run=2, seconds=242.0, surface=n)
        few = [patch.object(temporal, "DRAWS", 2), patch.object(val, "N_PERMUTATIONS", 2)]
        few += [patch.object(m, "SCENARIOS", ["AR40"]) for m in (temporal_checks, temporal_simulation)]
        few += [patch.object(temporal_checks, "N_TEST", 500)]
        with s.project(), captured() as text, contextlib.ExitStack() as stack:
            for p in few:
                stack.enter_context(p)
            self.assertEqual(fl.usable_runs("S1", "production"), [*whole, half])
            self.assertEqual(val.block_runs("S1", "production"), whole)
            surface_glm.fit_subject("S1")
            surface_validation.check("S1")
            for domain in ("volume", "surface"):
                temporal.analyze("S1", "production", domain, {})
            temporal_compare.comparison("S1")
            temporal_simulation.run("S1", "production", n=500)
            temporal_checks.verify("S1", ["production"])
        self.assertIn("too few to estimate block-to-block variation", text.getvalue())
        n_maps = 2 * len(fl.all_contrasts(fl.TASKS["production"]))
        self.assertIn(f"Checked {3 * n_maps} temporal map files", text.getvalue())
        for domain in ("volume", "surface"):
            summary = pd.read_csv(s.checks / f"temporal/{domain}/production/summary.tsv", sep="\t")
            self.assertEqual(set(summary.runs), {3})
        table = pd.read_csv(s.checks / "sub-S1_surface_calibration.tsv", sep="\t")
        self.assertIn("1 of 4 usable runs left out (too few blocks)", table.detail[0])

    def test_three_spare_blocks_are_enough_and_two_are_not(self):
        # Blocks scanned, minus conditions, is what remains for the residual and the shuffled regressor.
        s = FakeSubject(self)
        ev = fake.production_blocks()
        ninth = ev.onset[8]
        s.run("production", ev, run=1, seconds=ninth + 20)
        with s.project(), captured(), patch.object(temporal, "DRAWS", 5), patch.object(val, "N_PERMUTATIONS", 5):
            self.assertEqual(len(val.block_runs("S1", "production")), 1)
            temporal.analyze("S1", "production", "volume", {})
        s = FakeSubject(self)
        s.run("production", ev, run=1, seconds=ninth - 10)
        with s.project(), captured() as text:
            self.assertEqual(val.block_runs("S1", "production"), [])
            temporal.analyze("S1", "production", "volume", {})
        self.assertIn("no run has enough blocks for the block GLS", text.getvalue())
        self.assertFalse((s.out / "sub-S1/temporal").exists())

    def test_rest_challenge_keeps_a_task_whose_headers_round_the_tr_differently(self):
        s = FakeSubject(self)
        ev = fake.alm_blocks(12)
        s.run("almwordgeneration", ev, run=1)
        s.run("almwordgeneration", ev, run=2, tr=TR + 2e-7)
        cortex = SimpleNamespace(darrays=[SimpleNamespace(data=np.ones(40))])
        rng = np.random.default_rng(0)
        recording = [np.concatenate([fake.ar1(rng, 260, 40)])] * 2
        with s.project(), captured(), patch.object(
                temporal_rest.rs, "rest_runs", return_value=[(s.root / "rest_hemi-L.gii", s.root / "rest_hemi-R.gii")]), patch.object(
                temporal_rest.rs, "run_tr", return_value=TR), patch.object(
                temporal_rest.sg, "smoother", return_value=None), patch.object(
                temporal_rest.sf, "anat", side_effect=lambda sub, name: name), patch.object(
                temporal_rest.lesion_seg, "active_surface_lesion_mask", return_value=None), patch.object(
                temporal_rest, "_startup_frames", return_value=0), patch.object(
                temporal_rest, "_extract_psc", side_effect=lambda *a: recording[0]), patch.object(
                temporal_rest, "resample_series", side_effect=lambda y, src, tr: y), patch.object(
                temporal_rest, "_valid_vertices", return_value=np.ones(40, bool)), patch.object(
                temporal_rest.nib, "load", side_effect=self.fake_load(cortex, nib.load)):
            temporal_rest.run("S1")
        table = pd.read_csv(s.checks / "temporal/rest_challenge.tsv", sep="\t")
        self.assertEqual(set(table.method), {"legacy_ar1", "block_gls", "run_t"})

    @staticmethod
    def fake_load(cortex, real):
        rest = SimpleNamespace(darrays=[SimpleNamespace(data=np.ones(40))] * 300)
        return lambda path: cortex if "cortex" in str(path) else rest if "rest_hemi" in str(path) else real(path)

    def test_rest_challenge_leaves_out_scans_that_are_unusable_or_too_short(self):
        # The task run has 100 frames of 2 s. Rest at 0.8 s loses 10 frames at the start, then 10 of 2 s at each edge.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        designs = {"production": [SimpleNamespace(tr=2.0, n=100), SimpleNamespace(tr=2.0, n=110)]}
        scans, frames = [], {}
        for name, n in (("moved", 400), ("tiny", 8), ("short", 60), ("almost", 307), ("fits", 308)):
            pair = tuple(root / f"sub-S1_task-hcprest_run-{name}_hemi-{h}_space-fsnative_bold.func.gii" for h in "LR")
            scans.append(pair)
            frames[pair[0]] = SimpleNamespace(darrays=[None] * n)
        table = root / "sub-S1/sub-S1_rest_runs.tsv"
        table.parent.mkdir()
        table.write_text("run\tstatus\tnote\n"
                         "sub-S1_task-hcprest_run-moved\tskipped\tMore than 30% censored\n"
                         "sub-S1_task-hcprest_run-fits\tused\t\n")
        with patch.object(temporal_rest.rs, "OUT", root), patch.object(
                temporal_rest.rs, "run_tr", return_value=0.8), patch.object(
                temporal_rest.nib, "load", side_effect=frames.get), captured() as text:
            self.assertEqual(temporal_rest.usable_scans("S1", scans, designs), [scans[-1]])
            for scan, kept in ((scans[-2], False), (scans[-1], True)):
                y = np.random.default_rng(0).normal(size=(len(frames[scan[0]].darrays) - 10, 2))
                self.assertEqual(len(temporal_rest.resample_series(y, 0.8, 2.0)) >= 100, kept)
        self.assertIn("run-moved: More than 30% censored", text.getvalue())
        for name in ("tiny", "short", "almost"):
            self.assertIn(f"run-{name}: shorter than every task run", text.getvalue())

    def test_no_usable_rest_scan_is_no_failure(self):
        s = FakeSubject(self)
        s.run("almwordgeneration", fake.alm_blocks(12), run=1)
        scan = (s.root / "rest_hemi-L.gii", s.root / "rest_hemi-R.gii")
        rest = SimpleNamespace(darrays=[None] * 60)
        real = nib.load
        with s.project(), captured() as text, patch.object(temporal_rest.rs, "rest_runs", return_value=[scan]), \
                patch.object(temporal_rest.rs, "run_tr", return_value=0.8), patch.object(
                temporal_rest.nib, "load", side_effect=lambda path: rest if "rest_hemi" in str(path) else real(path)):
            temporal_rest.run("S1")
        self.assertIn("no usable resting scan, so there is no rest challenge", text.getvalue())
        self.assertFalse((s.checks / "temporal/rest_challenge.tsv").exists())


class ProductionBlocks(unittest.TestCase):
    """block_check.py on runs whose scan ended inside a block."""

    def check(self, *seconds, **weights):
        s = FakeSubject(self)
        n = s.surfaces(side=6)
        for i, length in enumerate(seconds, 1):
            s.run("production", fake.production_blocks(), ses=f"ses-0{i}", seconds=length, surface=n, weights=weights)
        rois = ({"motor": np.arange(36) < 18, "frontal": np.arange(36) >= 18}, np.ones(36))
        with s.project(), captured() as text, patch.object(block_check, "regions", return_value=rois):
            block_check.check("S1")
        read = lambda name: pd.read_csv(s.checks / f"sub-S1_{name}.tsv", sep="\t")
        return read("blocks"), read("block_visits"), text.getvalue()

    def test_a_barely_scanned_last_block_is_left_out(self):
        ev = fake.production_blocks()
        last = ev.onset.iloc[-1]
        # Ending in the first volume of the last block used to stop the whole subject.
        for extra, scanned in ((1.0, "1"), (6.0, "6")):
            blocks, visits, text = self.check(446, last + extra, artic=1.0, sprod=1.0)
            cut = blocks[(blocks.visit == "ses-02") & (blocks.position == 12)]
            self.assertEqual(set(cut.used), {"no"})
            self.assertTrue(cut.beta_pct.isna().all())
            self.assertTrue((cut.scanned_s < 10).all())
            self.assertEqual((blocks.used == "no").sum(), len(cut))
            self.assertEqual(set(visits.excluded_blocks), {1})
            self.assertEqual(text.count("leaving out block 12 (artic)"), 1)
            # Its condition still has the block from the first half, so no contrast is lost.
            self.assertEqual(set(visits.visits), {2})
            self.assertTrue(visits.family_sign_p.notna().all())
            found = visits.set_index(["hemi", "region", "contrast"]).loc[("L", "motor", "artic_gt_fix")]
            self.assertAlmostEqual(found["ses-02"], found["ses-01"], delta=0.6)

    def test_a_cut_block_touches_no_other_estimate(self):
        """The same noise with and without a strong response in the cut block."""
        ev = fake.production_blocks()
        found = []
        for weight in (0.0, 30.0):
            with patch.object(fake, "response", lambda events, weights, n, tr: response(ev[-1:], {"artic": weight}, n, tr)):
                blocks, *_ = self.check(ev.onset.iloc[-1] + 10, artic=1.0)
            found.append(blocks[blocks.used == "yes"].beta_pct.to_numpy())
        self.assertEqual(len(found[0]), 11 * 4)
        np.testing.assert_allclose(found[1], found[0], atol=0.05)

    def test_a_spike_in_the_only_volume_of_the_last_block(self):
        s = FakeSubject(self)
        n = s.surfaces(side=6)
        bold = s.run("production", fake.production_blocks(), surface=n, seconds=fake.production_blocks().onset.iloc[-1] + 1)
        confounds = str(bold).split("_space-")[0] + "_desc-confounds_timeseries.tsv"
        table = pd.read_csv(confounds, sep="\t")
        table.loc[table.index[-1], "framewise_displacement"] = 1.2
        table.to_csv(confounds, sep="\t", index=False)
        with s.project(), captured() as text, patch.object(block_check, "regions", return_value=(
                {"motor": np.arange(n) < 18}, np.ones(n))):
            block_check.check("S1")
        self.assertIn("leaving out block 12", text.getvalue())

    def test_a_block_seen_for_half_its_length_counts(self):
        last = fake.production_blocks().onset.iloc[-1]
        blocks, visits, text = self.check(last + 18)
        self.assertEqual(set(blocks.used), {"yes"})
        self.assertEqual(set(visits.excluded_blocks), {0})
        self.assertNotIn("leaving out", text)

    def test_condition_whose_only_block_was_cut_has_no_p_value(self):
        # Two runs that stopped in their sixth block, the only one of its condition; one saw too little of it.
        sixth = fake.production_blocks().onset.iloc[5]
        blocks, visits, _ = self.check(sixth + 22, sixth + 12)
        lost = visits.contrast == "artic_gt_wcomp"
        self.assertTrue(visits.family_sign_p[lost].isna().all())
        self.assertEqual(set(visits.visits[lost]), {1})
        self.assertTrue(visits.family_sign_p[~lost].notna().all())


class ConstantVoxels(unittest.TestCase):
    def test_voxels_without_signal_are_zero_and_change_nothing_else(self):
        maps = {}
        for flat in (False, True):
            s = FakeSubject(self)

            def edit(data, flat=flat):
                if flat:
                    data[0, 0, 0] = 700.0  # constant
                    data[5, 5, 5] = 0.0
                return data

            for run in (1, 2):
                s.run("almwordgeneration", fake.alm_blocks(12), run=run, weights={"task": 1.0}, edit=edit if run == 2 else None)
            with s.project(), captured() as text, patch.object(fl, "SMOOTHING_FWHM", 0.01):
                fl.fit_subject("S1")
            maps[flat] = [nib.load(p).get_fdata() for p in sorted((s.out / "sub-S1").rglob("*.nii.gz"))]
        self.assertIn("2 brain voxels with a constant signal", text.getvalue())
        for before, after in zip(maps[False], maps[True]):
            self.assertTrue(np.isfinite(after).all())
            self.assertEqual((after[0, 0, 0], after[5, 5, 5]), (0, 0))
            rest = np.ones(after.shape, bool)
            rest[0, 0, 0] = rest[5, 5, 5] = False
            np.testing.assert_allclose(after[rest], before[rest], rtol=1e-5, atol=1e-5)

    def test_constant_voxels_are_not_sampled(self):
        s = FakeSubject(self)

        def edit(data):
            data[:3] = 500.0
            return data

        s.run("readinglocalizer", fake.reading_blocks(), edit=edit, weights={"sentence": 1.0, "nonword": 1.0})
        with patch.object(fl, "SMOOTHING_FWHM", None):
            validation(s)
        ids = np.load(s.checks / "sub-S1_task-readinglocalizer_volume_mask_indices.npy")
        self.assertEqual(len(ids), 108)
        self.assertGreaterEqual(ids.min(), 108)

    def test_has_signal(self):
        rng = np.random.default_rng(0)
        y = np.column_stack([100 + rng.normal(size=50), np.full(50, 100.0), np.zeros(50),
                             np.r_[np.nan, rng.normal(size=49)], np.full(50, 100.0) + 1e-6 * rng.normal(size=50)])
        np.testing.assert_array_equal(fl.has_signal(y), [True, False, False, False, False])


class TimingTest(unittest.TestCase):
    def curve(self, best, height=6.0, width=3.0, floor=3.2):
        return floor + height * np.exp(-0.5 * ((np.array(val.SHIFTS) - best) / width) ** 2)

    def test_verdicts(self):
        flat = 3.4 + 0.1 * np.sin(np.arange(9))
        self.assertEqual(val.timing_status(flat)[0], "INDETERMINATE")
        self.assertEqual(val.timing_status(0.1 * flat)[0], "INDETERMINATE")
        self.assertEqual(val.timing_status(self.curve(-1.0))[0], "PASS")
        self.assertEqual(val.timing_status(self.curve(2.0))[0], "WARN")
        self.assertEqual(val.timing_status(self.curve(-4.5))[0], "FAIL")
        self.assertEqual(val.timing_status(self.curve(4.5))[0], "FAIL")
        # Mean scores of a single simulated run with 18-s blocks, on time and 2.25 s late: a broad peak.
        self.assertEqual(val.timing_status([6.9, 7.8, 8.6, 8.8, 8.6, 8.0, 7.0, 6.0, 4.9])[0], "PASS")
        self.assertEqual(val.timing_status([4.0, 4.9, 5.9, 6.9, 7.8, 8.5, 8.7, 8.5, 7.8])[0], "WARN")
        # Weak scores can form a peak by chance.
        self.assertEqual(val.timing_status(self.curve(2.0, height=3.0, floor=2.0))[0], "INDETERMINATE")
        # A strong response that hardly depends on the shift doesn't show the timing either.
        self.assertEqual(val.timing_status(8.0 + 0.1 * np.sin(np.arange(9)))[0], "INDETERMINATE")

    def test_search_covers_the_accepted_window_at_any_tr(self):
        self.assertLessEqual(min(val.SHIFTS), val.TIMING_MIN_S - 1)
        self.assertGreaterEqual(max(val.SHIFTS), val.TIMING_MAX_S + 1)
        # Inside the window means inside the grid, so an expected shift can never be called a boundary hit.
        for best in np.arange(val.TIMING_MIN_S, val.TIMING_MAX_S + 0.1, 0.5):
            nearest = min(val.SHIFTS, key=lambda s: abs(s - best))
            self.assertEqual(val.timing_status(self.curve(nearest))[0] in ("PASS", "WARN"), True)

    def test_noise_is_indeterminate_and_a_response_passes(self):
        for weight, result in ((0.0, "INDETERMINATE"), (2.0, "PASS")):
            s = FakeSubject(self)
            # A short TR: half-TR steps used to stop at 1.6 s, inside the accepted window.
            s.run("readinglocalizer", fake.reading_blocks(), tr=0.8, weights={"sentence": weight, "nonword": weight})
            table = validation(s)
            self.assertEqual(table.result["timing: readinglocalizer"], result, table.detail["timing: readinglocalizer"])

    def test_run_too_short_to_shift_is_left_out_of_the_timing_test(self):
        s = FakeSubject(self)
        ev = fake.alm_blocks(12)
        s.run("almwordgeneration", ev, weights={"task": 2.0}, seconds=23.5)  # 3.5 s of control
        table = validation(s)
        self.assertEqual(table.result["timing: almwordgeneration"], "INDETERMINATE")
        self.assertIn("no run covers every condition", table.detail["timing: almwordgeneration"])
        self.assertEqual(table.result["null: almwordgeneration (ar1)"], "SKIP")


if __name__ == "__main__":
    unittest.main()
