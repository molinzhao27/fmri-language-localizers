"""Synthetic tests of the resting-state Z null, per-seed status, and the text generated from the tables."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd

import make_report
import resting_state as rest
import surface_report as report

VERTS = 200


def colored(rng, series, n, tr, knee, white=0.0):
    """Gaussian series whose power falls off above `knee` Hz, on an optional white floor."""
    f = np.fft.rfftfreq(4 * n, tr)  # generated longer than the run, so its ends do not match up
    x = np.fft.irfft(np.fft.rfft(rng.normal(size=(series, 4 * n))) / np.sqrt(1 + (f / knee) ** 2))[:, :n]
    return x / x.std(1, keepdims=True) + white * rng.normal(size=x.shape)


class NullCalibration(unittest.TestCase):
    """Independent series must pass |z| > 1.96 about 5% of the time, whatever their spectra."""

    def spectra(self, rng, n, tr):
        half = VERTS // 2
        return {
            "white": lambda: rng.normal(size=(VERTS, n)),
            "low-frequency": lambda: colored(rng, VERTS, n, tr, 0.02),
            "low-frequency on a white floor": lambda: colored(rng, VERTS, n, tr, 0.03, 1.0),
            "mixed": lambda: np.vstack([colored(rng, half, n, tr, 0.02), rng.normal(size=(half, n))]),
        }

    def rates(self, n, tr, low_pass_hz, noise, rng, sessions=4):
        """Share of null seed-vertex pairs beyond 1.96 and 3.1 after pooling two censored, denoised runs."""
        valid = {h: np.ones(VERTS, bool) for h in "LR"}
        z = []
        for _ in range(sessions):
            entries, dofs = [], []
            for _ in range(2):
                bad = np.zeros(n, bool)
                bad[:3] = True
                bad[rng.choice(n, 12, replace=False)] = True
                nuisance = colored(rng, 30, n, tr, 0.03).T
                q = rest.band_basis(n, tr, nuisance, bad, low_pass_hz=low_pass_hz)
                unit = rest.clean_timeseries({"L": noise(), "R": noise()}, valid, q, bad, tr)
                bands = rest.spectral_bands(q)
                seeds, power = (rest.band_powers(unit[h], bands) for h in "LR")
                np.testing.assert_allclose(power.sum(1), 1, atol=1e-4)
                weight = max(rest.effective_dof(unit, q) - 3, 1)
                entries.append((weight, {"R": np.arctanh(unit["L"] @ unit["R"].T)}))
                dofs.append({"R": np.stack([rest.pair_dof(s, power, bands, q.shape[1]) for s in seeds])})
            z.append(np.abs(rest.fisher_z_stat(entries, dofs, "R")))
        return np.mean(np.array(z) > 1.96), np.mean(np.array(z) > 3.1)

    def test_false_positive_rate_in_both_filter_modes(self):
        for n, tr, low_pass_hz in ((1100, 1.079, 0.1), (1100, 1.079, None), (488, 0.8, 0.1), (488, 0.8, None)):
            rng = np.random.default_rng(11)
            for name, noise in self.spectra(rng, n, tr).items():
                with self.subTest(frames=n, low_pass_hz=low_pass_hz, noise=name):
                    p05, p002 = self.rates(n, tr, low_pass_hz, noise, rng)
                    self.assertGreater(p05, 0.035)
                    self.assertLess(p05, 0.06)
                    self.assertLess(p002, 0.004)  # nominal 0.0019

    def test_dof_equals_the_residual_dimension_for_white_noise(self):
        rng = np.random.default_rng(3)
        q = rest.band_basis(488, 0.8, colored(rng, 20, 488, 0.8, 0.03).T, np.zeros(488, bool), low_pass_hz=None)
        bands = rest.spectral_bands(q)
        unit = rest.clean_timeseries({h: rng.normal(size=(300, 488)) for h in "LR"},
                                     {h: np.ones(300, bool) for h in "LR"}, q, np.zeros(488, bool), 0.8)
        power = rest.band_powers(unit["L"], bands)
        dof = rest.pair_dof(power.mean(0), power, bands, q.shape[1])
        self.assertAlmostEqual(dof.mean() / q.shape[1], 1.0, delta=0.02)
        self.assertLessEqual(dof.max(), q.shape[1] + 1e-6)


def gii(path, *arrays):
    nib.save(nib.gifti.GiftiImage(
        darrays=[nib.gifti.GiftiDataArray(np.asarray(a, dtype="f4")) for a in arrays]), path)


class SeedStatus(unittest.TestCase):
    """Seed "partial" (vertices 0-5) and seed "intact" (6-11), 14 cortical vertices, medial wall at 14-15."""

    seeds = [("partial_L", "Partial (L)", "L", ("aparc", ["one"]), ("R", "aparc", ["one"])),
             ("intact_L", "Intact (L)", "L", ("aparc", ["two"]), ("R", "aparc", ["two"]))]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.func = self.root / "derivatives/fmriprep/sub-X/func"
        self.func.mkdir(parents=True)
        self.out = self.root / "derivatives/rest/sub-X"
        self.rng = np.random.default_rng(5)
        self.anatomy, self.cortex = self.root / "anat.gii", self.root / "mask.gii"
        gii(self.anatomy, np.ones((16, 3)))
        gii(self.cortex, [1] * 14 + [0, 0])

    def run_input(self, label, pe="j", dropout=False, n=400):
        """One run; `dropout` removes the signal from the vertices of the first seed."""
        stem = f"sub-X_task-hcprest_run-{label}"
        conf = pd.DataFrame(self.rng.normal(size=(n, 6)), columns=[f"{p}{a}" for p in ("trans_", "rot_") for a in "xyz"])
        conf["framewise_displacement"], conf["std_dvars"] = 0.1, 1.0
        conf["a_comp_cor_00"] = self.rng.normal(size=n)
        conf.to_csv(self.func / f"{stem}_desc-confounds_timeseries.tsv", sep="\t", index=False)
        (self.func / f"{stem}_desc-confounds_timeseries.json").write_text(
            json.dumps({"a_comp_cor_00": {"Mask": "combined"}}))
        shared = self.rng.normal(size=n)
        paths = []
        for h in "LR":
            y = 100 + shared + self.rng.normal(size=(16, n))
            if dropout and h == "L":
                y[:6] = 1.0
            path = self.func / f"{stem}_hemi-{h}_space-fsnative_bold.func.gii"
            gii(path, *y.T)
            path.with_name(path.name.replace(".func.gii", ".json")).write_text(
                json.dumps({"RepetitionTime": 1.0, "PhaseEncodingDirection": pe}))
            paths.append(path)
        return tuple(paths)

    def fit(self, runs, **options):
        names = [b"unknown", b"one", b"two", b"precentral", b"bankssts", b"entorhinal", b"fusiform",
                 b"inferiortemporal", b"middletemporal", b"parahippocampal", b"superiortemporal",
                 b"temporalpole", b"transversetemporal"]
        labels = np.array([1] * 6 + [2] * 6 + [0] * 4)
        errors = io.StringIO()
        with ExitStack() as s:
            s.enter_context(redirect_stderr(errors))
            s.enter_context(redirect_stdout(io.StringIO()))
            for target, name, value in (
                (rest.fl, "ROOT", self.root), (rest, "OUT", self.out.parent), (rest, "CORROB_TASKS", []),
                (rest, "freesurfer_dir", lambda sub: self.root), (rest, "seeds_for", lambda sub: self.seeds),
                (rest, "regions", lambda sub, h: ({}, np.ones(16))),
                (rest, "read_annot", lambda path: (labels, None, names)),
                (rest, "buffered_masks", lambda sub, h, masks: masks),
                (rest.sf, "anat", lambda sub, name: self.cortex if "mask" in name else self.anatomy),
                (rest.surface_glm, "smoother", lambda *a: (None, None)),
                (rest.surface_glm, "smooth", lambda y, *a: y),
                (rest.lesion_seg, "surface_lesion", lambda *a: None),
                (rest, "rest_runs", lambda sub: runs),
            ):
                s.enter_context(patch.object(target, name, value))
            rest.fit_subject("X", **options)
        summary = pd.read_csv(self.out / "sub-X_rest_summary.tsv", sep="\t").set_index("seed")
        return summary, errors.getvalue()

    def maps(self, key):
        return sorted(p.name for p in self.out.glob(f"sub-X_seed-{key}_hemi-*.gii"))

    def section(self):
        with patch.object(make_report, "DERIV", self.root / "derivatives"):
            return "".join(make_report.rest_section("X"))

    def test_seed_lost_in_one_run_is_estimated_from_the_others(self):
        summary, errors = self.fit([self.run_input("01"), self.run_input("02", dropout=True), self.run_input("03")])
        self.assertEqual(summary.status.tolist(), ["ok", "ok"])
        self.assertEqual(summary.hemi.tolist(), ["L", "L"])
        self.assertEqual(summary.runs.tolist(), [2, 3])
        self.assertEqual(summary.loc["partial_L", "lost_runs"], "sub-X_task-hcprest_run-02")
        self.assertTrue(np.isnan(summary.loc["intact_L", "lost_runs"]))
        self.assertAlmostEqual(summary.loc["partial_L", "total_min"], 2 / 3 * summary.loc["intact_L", "total_min"], 1)
        self.assertIn("skipping seed partial_L in sub-X_task-hcprest_run-02", errors)
        coverage = pd.read_csv(self.out / "sub-X_seed_coverage.tsv", sep="\t")
        self.assertEqual(len(coverage), 6)
        self.assertEqual(coverage.query("estimated == 'no'")[["run", "seed", "valid"]].values.tolist(),
                         [["sub-X_task-hcprest_run-02", "partial_L", 0]])
        self.assertEqual(len(self.maps("partial_L")), 6)

    def test_seed_lost_in_every_run_leaves_no_maps(self):
        self.fit([self.run_input("01")])
        self.assertEqual(len(self.maps("partial_L")), 6)
        summary, _ = self.fit([self.run_input("01", dropout=True)])  # the same subject, refitted
        self.assertEqual(summary.status.to_dict(), {"partial_L": "empty", "intact_L": "ok"})
        self.assertEqual((summary.loc["partial_L", "runs"], summary.loc["partial_L", "total_min"]), (0, 0))
        self.assertEqual(self.maps("partial_L"), [])
        self.assertEqual(len(self.maps("intact_L")), 6)
        with patch.object(rest.fl, "ROOT", self.root), patch.object(rest, "seeds_for", lambda sub: self.seeds):
            hemis = {h: {"cortex": np.ones(16, bool)} for h in "LR"}
            self.assertEqual([key for key, *_ in report.rest_maps_for("X", hemis)], ["intact_L"])
        surface = self.root / "derivatives/surface/sub-X"
        surface.mkdir(parents=True)
        for key in ("partial_L", "intact_L"):
            (surface / f"sub-X_seed-{key}_surface.png").write_bytes(b"png")
        page = self.section()
        self.assertIn("sub-X_seed-intact_L_surface.png", page)
        self.assertNotIn("sub-X_seed-partial_L_surface.png", page)  # an old panel of a seed without maps
        self.assertRegex(page, r"(?s)class='warning'>.*Partial \(L\).*empty")
        self.assertIn("<th>status</th>", page)

    def test_every_seed_lost_still_reports(self):
        self.seeds = self.seeds[:1]
        summary, _ = self.fit([self.run_input("01", dropout=True)])
        self.assertEqual(summary.status.tolist(), ["empty"])
        self.assertIn("Partial (L)", self.section())
        with patch.object(rest.fl, "ROOT", self.root), patch.object(rest, "seeds_for", lambda sub: self.seeds):
            self.assertEqual(report.rest_maps_for("X", {}), [])

    def test_report_text_follows_the_recorded_method(self):
        runs = [self.run_input(f"{i:02d}", pe) for i, pe in enumerate(("j", "j-", "j", "j-"), 1)]
        summary, _ = self.fit(runs, low_pass_hz=None)
        self.assertEqual(summary.method_version.tolist(), [rest.METHOD_VERSION] * 2)
        page = self.section()
        self.assertIn("high-pass only at 0.01 Hz", page)
        self.assertIn("phase encoding j (2 run(s)) vs j- (2 run(s))", page)
        self.assertNotIn("first two usable runs", page)
        weights = pd.read_csv(self.out / "sub-X_rest_runs.tsv", sep="\t").run_weight
        self.assertIn(f"sub-X_task-hcprest_run-04 {weights.iloc[3]}", page)
        self.assertIn(f"Method version {rest.METHOD_VERSION}", page)

        self.fit(runs[::2] + [self.run_input("05")])
        page = self.section()
        self.assertIn("0.01–0.1 Hz band-pass", page)
        self.assertIn("alternate runs (2 vs 1)", page)

        self.fit(runs[:1])
        page = self.section()
        self.assertIn("One usable run", page)
        self.assertNotIn("weighted by", page)

    def test_report_text_names_fallbacks_and_skipped_runs(self):
        runs = [self.run_input("01"), self.run_input("02"), self.run_input("03")]
        for path, spikes in ((runs[1][0], 110), (runs[2][0], 200)):  # 27% of frames, then 50%
            tsv = path.with_name(path.name.split("_hemi-")[0] + "_desc-confounds_timeseries.tsv")
            conf = pd.read_csv(tsv, sep="\t")
            conf.loc[conf.index[5:5 + 2 * spikes:2] if spikes < 190 else conf.index[:spikes],
                     "framewise_displacement"] = 2.0
            conf.to_csv(tsv, sep="\t", index=False)
        self.fit(runs, low_pass_hz=None)
        page = self.section()
        self.assertRegex(page, r"Fallback models: sub-X_task-hcprest_run-02 \(Fallback without padding")
        self.assertRegex(page, r"Runs without data in the maps: sub-X_task-hcprest_run-03 \(More than 30% censored")

    def test_report_text_of_older_tables(self):
        self.out.mkdir(parents=True)
        (self.out / "sub-X_rest_summary.tsv").write_text(
            "seed\ttitle\truns\ttotal_min\tsplit_half_r\nintact_L\tIntact (L)\t2\t10\t0.5\n")
        head = "run\tpe\tstatus\tcensor_mode\tmotion_terms\tacompcor_terms\tresidual_dim\tnote"
        rows = [f"run-0{i}\t{pe}\tused\tspikes ±1\t24\t10\t30" for i, pe in ((1, "j"), (2, "j-"))]
        table = self.out / "sub-X_rest_runs.tsv"
        table.write_text("\n".join([head] + [r + "\t" for r in rows]) + "\n")
        page = self.section()
        self.assertIn("weighted by residual dimensions", page)
        self.assertIn("the first two usable runs", page)
        self.assertIn("Method version not recorded", page)
        self.assertNotIn("whole cortex, which overstates Z", page)
        table.write_text("\n".join([head + "\teffective_dof\tlow_pass_hz"] + [r + "\t\t25.0\t" for r in rows]) + "\n")
        page = self.section()
        self.assertIn("high-pass only", page)
        self.assertIn("phase encoding j vs j-", page)
        self.assertIn("whole cortex, which overstates Z", page)


if __name__ == "__main__":
    unittest.main()
