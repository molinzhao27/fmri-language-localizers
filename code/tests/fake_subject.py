"""A made-up fMRIPrep subject on disk for the end-to-end tests: invented schedules, noise and names."""

import contextlib
import json
import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.glm.first_level import make_first_level_design_matrix
from scipy.signal import lfilter

import block_check
import firstlevel as fl
import validate as val

TR = 2.26
PRODUCTION = ["artic", "sprod", "evsem", "wprod", "scomp", "wcomp"]


def table(rows):
    return pd.DataFrame(rows, columns=["onset", "duration", "trial_type"])


def alm_blocks(n_blocks=20, names=("task", "control")):
    """20-s blocks that alternate without rest, as in the ALM completion and generation tasks."""
    return table([(20.0 * i, 20.0, names[i % 2]) for i in range(n_blocks)])


def alm_trials(n_blocks=20):
    """The matching tasks log 5-s trials with a button answer."""
    kinds = [("language_match", "language_mismatch"), ("control_match", "control_mismatch")]
    ev = table([(20.0 * i + 5.0 * j, 5.0, kinds[i % 2][j % 2]) for i in range(n_blocks) for j in range(4)])
    # Slow, irregular answers, so that the press column is not a copy of the trial onsets.
    rt = 0.8 + 0.35 * (np.arange(len(ev)) * 7 % 11)
    return ev.assign(response="1!", rt=rt.round(2))


def reading_blocks():
    """16 blocks of 18 s in groups of four, with fixation in between."""
    rows, t = [(0.0, 14.0, "fixation")], 14.0
    for quad in ("SNNS", "NSNS", "SNSN", "NSSN"):
        for kind in quad:
            rows.append((t, 18.0, {"S": "sentence", "N": "nonword"}[kind]))
            t += 18.0
        rows.append((t, 14.0, "fixation"))
        t += 14.0
    return table(rows)


def production_blocks(order=PRODUCTION):
    """Twelve 32-s blocks, the second half in mirrored order."""
    rows, t = [], 14.0
    for half in (list(order), list(order)[::-1]):
        for name in half:
            rows.append((t, 32.0, name))
            t += 34.0
        t += 12.0
    return table(rows)


def ar1(rng, n, m, rho=0.3):
    noise = rng.standard_normal((n + 30, m))
    return lfilter([np.sqrt(1 - rho**2)], [1.0, -rho], noise, axis=0)[30:]


def response(events, weights, n_vols, tr=TR):
    """Predicted signal: each named trial type with its weight."""
    ev = events[events.trial_type.isin(weights)][["onset", "duration", "trial_type"]]
    x = make_first_level_design_matrix(tr * (np.arange(n_vols) + 0.5), ev, hrf_model="spm", drift_model=None)
    return sum(w * x[name].to_numpy() for name, w in weights.items() if name in x)


class FakeSubject:
    """Writes runs under a temporary project folder; `with subject.project():` points the code at it."""

    shape = (6, 6, 6)
    affine = np.diag([3.0, 3.0, 3.0, 1.0])

    def __init__(self, test, sub="S1"):
        tmp = tempfile.TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        self.sub = sub
        self.root = Path(tmp.name)
        self.deriv = self.root / "derivatives"
        self.out = self.deriv / "firstlevel"
        self.checks = self.deriv / "validation" / f"sub-{sub}"
        self.rng = np.random.default_rng(20)

    def folder(self, *parts, ses="ses-01"):
        path = self.root.joinpath(*parts, f"sub-{self.sub}", ses, "func")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def run(self, task, events, n_vols=None, seconds=None, weights=None, run=1, ses="ses-01", tr=TR, edit=None,
            surface=None, noise=1.0):
        """Add a run that was scanned for `n_vols` volumes (or `seconds`). `weights` are responses in %
        of the baseline signal per trial type; `edit(data)` can change the volume series. `surface`
        is the number of fsnative vertices per hemisphere."""
        n = int(n_vols or np.ceil((seconds or (events.onset + events.duration).max()) / tr))
        stem = f"sub-{self.sub}_{ses}_task-{task}_run-{run:02d}"
        func = self.folder("derivatives", "fmriprep", ses=ses)
        signal = response(events, weights or {}, n, tr) if weights else np.zeros(n)
        data = 1000.0 + 10.0 * (noise * ar1(self.rng, n, int(np.prod(self.shape))).T.reshape(*self.shape, n) + signal)
        if edit is not None:
            data = edit(data)
        bold = func / f"{stem}_space-T1w_desc-preproc_bold.nii.gz"
        nib.save(nib.Nifti1Image(data.astype(np.float32), self.affine), bold)
        nib.save(nib.Nifti1Image(np.ones(self.shape, np.uint8), self.affine),
                 func / f"{stem}_space-T1w_desc-brain_mask.nii.gz")
        (func / f"{stem}_space-T1w_desc-preproc_bold.json").write_text(
            json.dumps({"RepetitionTime": tr, "SliceTimingCorrected": True, "StartTime": tr / 2}))
        pd.DataFrame({"trans_x": self.rng.normal(size=n).cumsum() / 100, "framewise_displacement": np.zeros(n)}).to_csv(
            func / f"{stem}_desc-confounds_timeseries.tsv", sep="\t", index=False)
        # shift_events.py drops the trials that start after the end of the scan and keeps the rest whole.
        kept = events[events.onset < n * tr]
        for tree in (("derivatives", "events"), ("rawdata",)):
            kept.to_csv(self.folder(*tree, ses=ses) / f"{stem}_events.tsv", sep="\t", index=False)
        nib.save(nib.Nifti1Image(np.zeros((1, 1, 1, n), np.uint8), np.eye(4)),
                 self.folder("rawdata", ses=ses) / f"{stem}_bold.nii.gz")
        for hemi in "LR" if surface else "":
            y = 1000.0 + 10.0 * (noise * ar1(self.rng, n, surface) + signal[:, None])
            nib.save(nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(
                frame.astype(np.float32), intent="NIFTI_INTENT_TIME_SERIES") for frame in y]),
                func / f"{stem}_hemi-{hemi}_space-fsnative_bold.func.gii")
        return bold

    def surfaces(self, side=8):
        """A flat square mesh of side x side vertices for both hemispheres, all of it cortex."""
        anat = self.deriv / "fmriprep" / f"sub-{self.sub}" / "anat"
        anat.mkdir(parents=True)
        i, j = (a.ravel() for a in np.indices((side - 1, side - 1)))
        corner = i * side + j
        faces = np.concatenate([np.column_stack([corner, corner + side, corner + side + 1]),
                                np.column_stack([corner, corner + side + 1, corner + 1])])
        points = np.column_stack([2.0 * np.indices((side, side)).reshape(2, -1).T, np.zeros(side**2)])
        for hemi in "LR":
            nib.save(nib.gifti.GiftiImage(darrays=[
                nib.gifti.GiftiDataArray(points.astype(np.float32), intent="NIFTI_INTENT_POINTSET"),
                nib.gifti.GiftiDataArray(faces.astype(np.int32), intent="NIFTI_INTENT_TRIANGLE")]),
                anat / f"sub-{self.sub}_hemi-{hemi}_midthickness.surf.gii")
            nib.save(nib.gifti.GiftiImage(darrays=[
                nib.gifti.GiftiDataArray(np.ones(side**2, np.int32), intent="NIFTI_INTENT_LABEL")]),
                anat / f"sub-{self.sub}_hemi-{hemi}_desc-cortex_mask.label.gii")
        return side**2

    @contextlib.contextmanager
    def project(self):
        checks = self.deriv / "validation"
        with patch.object(fl, "ROOT", self.root), patch.object(fl, "FMRIPREP", self.deriv / "fmriprep"), patch.object(
            fl, "EVENTS", self.deriv / "events"
        ), patch.object(fl, "OUT", self.out), patch.object(val, "OUT", checks), patch.object(
            block_check, "OUT", checks
        ), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", FutureWarning)
            yield self
