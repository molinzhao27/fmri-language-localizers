"""Which runs, blocks and voxels count, and what the ALM contrasts are compared with: end-to-end checks
on a made-up subject."""

import contextlib
import io
import unittest
import warnings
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
from fake_subject import TR, FakeSubject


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


if __name__ == "__main__":
    unittest.main()
