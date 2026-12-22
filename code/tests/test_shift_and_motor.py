"""Synthetic unit tests for shift_events.py and motor_events.py."""

import contextlib
import csv
import gzip
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.io import savemat

import motor_events
import shift_events


def _nifti1_header(dims, order="<"):
    """Build a minimal valid 348-byte NIfTI-1 header with the given dim tuple."""
    buf = bytearray(348)
    struct.pack_into(order + "i", buf, 0, 348)
    dim = [len(dims), *dims, *([1] * (7 - len(dims)))]
    struct.pack_into(order + "8h", buf, 40, *dim[:8])
    return bytes(buf)


def _nifti2_header(dims, order="<"):
    """Build a minimal valid 540-byte NIfTI-2 header with the given dim tuple."""
    buf = bytearray(540)
    struct.pack_into(order + "i", buf, 0, 540)
    dim = [len(dims), *dims, *([1] * (7 - len(dims)))]
    struct.pack_into(order + "8q", buf, 16, *dim[:8])
    return bytes(buf)


class ShiftEventsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_n_volumes_nifti1_and_nifti2_endian_and_gzip(self):
        cases = [
            ("nifti1_le.nii", _nifti1_header((4, 4, 4, 25), "<"), False, 25),
            ("nifti1_le.nii.gz", _nifti1_header((4, 4, 4, 37), "<"), True, 37),
            ("nifti1_be.nii", _nifti1_header((4, 4, 4, 41), ">"), False, 41),
            ("nifti1_be.nii.gz", _nifti1_header((4, 4, 4, 19), ">"), True, 19),
            ("nifti2_le.nii", _nifti2_header((4, 4, 4, 512), "<"), False, 512),
            ("nifti2_le.nii.gz", _nifti2_header((4, 4, 4, 600), "<"), True, 600),
            ("nifti2_be.nii", _nifti2_header((4, 4, 4, 128), ">"), False, 128),
            ("nifti2_be.nii.gz", _nifti2_header((4, 4, 4, 73), ">"), True, 73),
            ("nifti1_3d.nii", _nifti1_header((4, 4, 4), "<"), False, 1),
            ("nifti2_3d.nii.gz", _nifti2_header((4, 4, 4), ">"), True, 1),
        ]
        for name, raw, gz, expected in cases:
            with self.subTest(name=name):
                path = self.root / name
                path.write_bytes(gzip.compress(raw) if gz else raw)
                self.assertEqual(shift_events.n_volumes(path), expected)

        # Truncated and malformed headers must fail loudly.
        trunc1 = self.root / "trunc1.nii"
        trunc1.write_bytes(b"\x00" * 100)
        with self.assertRaises(ValueError):
            shift_events.n_volumes(trunc1)

        trunc2 = self.root / "trunc2.nii"
        buf2 = bytearray(400)
        struct.pack_into("<i", buf2, 0, 540)
        trunc2.write_bytes(bytes(buf2))
        with self.assertRaises(ValueError):
            shift_events.n_volumes(trunc2)

        bad_magic = self.root / "bad.nii"
        bad_magic.write_bytes(b"\x01" * 348)
        with self.assertRaises(ValueError):
            shift_events.n_volumes(bad_magic)

    def test_repetition_time_bids_inheritance(self):
        bids = self.root / "rawdata"
        func = bids / "sub-01" / "ses-01" / "func"
        func.mkdir(parents=True)
        bold = func / "sub-01_ses-01_task-readinglocalizer_run-01_bold.nii.gz"
        bold.write_bytes(gzip.compress(_nifti1_header((2, 2, 2, 10), "<")))

        # Missing everywhere raises KeyError.
        with self.assertRaises(KeyError):
            shift_events.repetition_time(bold, bids)

        # Dataset root bold.json provides base TR.
        (bids / "bold.json").write_text(json.dumps({"RepetitionTime": 2.0, "PhaseEncodingDirection": "j-"}))
        self.assertAlmostEqual(shift_events.repetition_time(bold, bids), 2.0)

        # Task-level JSON at dataset root overrides generic bold.json.
        (bids / "task-readinglocalizer_bold.json").write_text(json.dumps({"RepetitionTime": 1.5}))
        self.assertAlmostEqual(shift_events.repetition_time(bold, bids), 1.5)

        # Unrelated task JSON is ignored.
        (bids / "task-production_bold.json").write_text(json.dumps({"RepetitionTime": 9.9}))
        self.assertAlmostEqual(shift_events.repetition_time(bold, bids), 1.5)

        # Subject-level JSON overrides root task JSON while retaining inherited keys.
        (bids / "sub-01" / "sub-01_task-readinglocalizer_bold.json").write_text(
            json.dumps({"RepetitionTime": 1.25})
        )
        meta = shift_events.bids_metadata(bold, bids)
        self.assertAlmostEqual(meta["RepetitionTime"], 1.25)
        self.assertEqual(meta["PhaseEncodingDirection"], "j-")

        # Run-level JSON takes highest precedence.
        bold.with_name("sub-01_ses-01_task-readinglocalizer_run-01_bold.json").write_text(
            json.dumps({"RepetitionTime": 0.8})
        )
        self.assertAlmostEqual(shift_events.repetition_time(bold, bids), 0.8)

    def test_main_shift_truncation_na_empty_atomic_and_sidecars(self):
        bids = self.root / "rawdata"
        out = self.root / "derivatives" / "events"
        func = bids / "sub-01" / "ses-01" / "func"
        func.mkdir(parents=True)
        # Inherited TR = 2.0 s at dataset root.
        (bids / "bold.json").write_text(json.dumps({"RepetitionTime": 2.0}))

        # 1) Reading localizer run: 10 volumes => scan_end = 20.0 s, OnsetShiftAdded_s = 2.0
        rl_bold = func / "sub-01_ses-01_task-readinglocalizer_run-01_bold.nii.gz"
        rl_bold.write_bytes(gzip.compress(_nifti1_header((2, 2, 2, 10), "<")))
        rl_ev = func / "sub-01_ses-01_task-readinglocalizer_run-01_events.tsv"
        rl_ev.write_text(
            "onset\tduration\ttrial_type\n"
            "0.5\t1.0\tfixation\n"        # shifted -> -1.5.. -0.5 => dropped (end <= 0)
            "1.5\t2.0\tsentence\n"        # shifted -> -0.5.. 1.5 => kept (overlaps scan start)
            "n/a\t3.0\tsentence\n"        # n/a onset => dropped
            "10.0\tn/a\tnonword\n"        # shifted -> 8.0, dur 0.0 => kept
            "1.0\t0.0\tfix\n"             # shifted -> -1.0, dur 0.0 => dropped (onset < 0)
            "20.0\t4.0\tnonword\n"        # shifted -> 18.0..22.0 => kept (cut short at scan_end)
            "22.0\t2.0\tsentence\n"       # shifted -> 20.0 => dropped (onset >= scan_end)
        )
        rl_ev.with_suffix(".json").write_text(json.dumps({"OnsetShiftAdded_s": 2.0}))

        # 2) Non-reading task (production) with uncompressed .nii and empty events.tsv
        prod_bold = func / "sub-01_ses-01_task-production_run-01_bold.nii"
        prod_bold.write_bytes(_nifti1_header((2, 2, 2, 5), "<"))
        prod_ev = func / "sub-01_ses-01_task-production_run-01_events.tsv"
        prod_ev.write_text("onset\tduration\ttrial_type\n")

        # 3) Second subject excluded by --subject 01
        other_func = bids / "sub-02" / "func"
        other_func.mkdir(parents=True)
        (other_func / "sub-02_task-production_bold.nii.gz").write_bytes(
            gzip.compress(_nifti1_header((2, 2, 2, 5), "<"))
        )
        (other_func / "sub-02_task-production_events.tsv").write_text(
            "onset\tduration\ttrial_type\n0.0\t2.0\tsprod\n"
        )

        buf = io.StringIO()
        with patch.object(shift_events, "ROOT", self.root), patch.object(
            sys, "argv", ["shift_events.py", str(bids), str(out), "--subject", "sub-01"]
        ):
            with contextlib.redirect_stdout(buf):
                shift_events.main()

        # No leftover atomic temp files anywhere under output directory.
        self.assertEqual(list(out.rglob("*.tmp")), [])

        # dataset_description.json exists and is valid derivative BIDS JSON.
        desc = json.loads((out / "dataset_description.json").read_text())
        self.assertEqual(desc["DatasetType"], "derivative")
        self.assertEqual(desc["GeneratedBy"][0]["Name"], "code/shift_events.py")

        # Excluded subject was not written.
        self.assertFalse((out / "sub-02").exists())

        # Verify shifted readinglocalizer events and provenance sidecar (with probe-relative rt note).
        out_rl = out / "sub-01" / "ses-01" / "func" / rl_ev.name
        with out_rl.open(newline="") as f:
            kept_rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual([r["trial_type"] for r in kept_rows], ["sentence", "nonword", "nonword"])
        self.assertEqual([r["onset"] for r in kept_rows], ["-0.5000", "8.0000", "18.0000"])

        rl_sidecar = json.loads(out_rl.with_suffix(".json").read_text())
        self.assertEqual(rl_sidecar["OnsetShiftAdded_s"], 0)
        self.assertAlmostEqual(rl_sidecar["SourceOnsetCorrection_s"], -2.0)
        self.assertAlmostEqual(rl_sidecar["SourceOnsetShiftUndone_s"], 2.0)
        self.assertAlmostEqual(rl_sidecar["RepetitionTime_s"], 2.0)
        self.assertIn("rt", rl_sidecar)

        # Verify non-reading task (empty events.tsv) writes valid header + provenance sidecar without reading-only rt note.
        out_prod = out / "sub-01" / "ses-01" / "func" / prod_ev.name
        with out_prod.open(newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            self.assertEqual(reader.fieldnames, ["onset", "duration", "trial_type"])
            self.assertEqual(list(reader), [])

        prod_sidecar = json.loads(out_prod.with_suffix(".json").read_text())
        self.assertEqual(prod_sidecar["OnsetShiftAdded_s"], 0)
        self.assertAlmostEqual(prod_sidecar["SourceOnsetCorrection_s"], 0.0)
        self.assertAlmostEqual(prod_sidecar["SourceOnsetShiftUndone_s"], 0.0)
        self.assertAlmostEqual(prod_sidecar["RepetitionTime_s"], 2.0)
        self.assertNotIn("rt", prod_sidecar)

        # stdout should flag task events lost on the truncated readinglocalizer run.
        self.assertIn("TASK EVENTS LOST", buf.getvalue())

    def test_lost_control_blocks_are_reported_as_task_events(self):
        # The ALM control blocks are a modelled condition; only fixation can go missing quietly.
        bids = self.root / "rawdata"
        func = bids / "sub-01" / "func"
        func.mkdir(parents=True)
        (bids / "bold.json").write_text(json.dumps({"RepetitionTime": 2.0}))
        for task, last in (("almwordgeneration", "control"), ("almrhymevisual", "control_match"), ("production", "fixation")):
            (func / f"sub-01_task-{task}_bold.nii.gz").write_bytes(gzip.compress(_nifti1_header((2, 2, 2, 10), "<")))
            (func / f"sub-01_task-{task}_events.tsv").write_text(
                f"onset\tduration\ttrial_type\n0.0\t20.0\tx\n20.0\t20.0\t{last}\n")
        buf = io.StringIO()
        with patch.object(shift_events, "ROOT", self.root), patch.object(
            sys, "argv", ["shift_events.py", str(bids), str(self.root / "derivatives" / "events")]
        ), contextlib.redirect_stdout(buf):
            shift_events.main()
        lost = {line.split("_task-")[1].split()[0] for line in buf.getvalue().splitlines() if "TASK EVENTS LOST" in line}
        self.assertEqual(lost, {"almwordgeneration", "almrhymevisual"})


class MotorEventsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "rawdata"
        self.func = self.raw / "sub-S1" / "ses-01" / "func"
        self.func.mkdir(parents=True)
        self.logs = self.raw / "sourcedata" / "sub-S1" / "ses-01" / "behavior" / "func"
        self.logs.mkdir(parents=True)

    def _write_reading_mat(self, name, run_onset, trial_onsets, probe_onset, probe_response):
        savemat(
            self.logs / name,
            {
                "subj_data": {
                    "run_onset": float(run_onset),
                    "trial_onsets": np.asarray(trial_onsets, dtype=float),
                    "probe_onset": np.asarray(probe_onset, dtype=float),
                    "probe_response": np.asarray(probe_response, dtype=float),
                }
            },
        )

    def test_reading_truncated_prefix_matching_and_non_hit_na_rt(self):
        raw = self.func / "sub-S1_ses-01_task-readinglocalizer_run-01_events.tsv"
        raw.with_suffix(".json").write_text(json.dumps({"TriggerGetSecs": 100.0}))

        # Full .mat has 5 trials, but the scan ended after 3 trials.
        self._write_reading_mat(
            "kan_langloc_S1_fmri_run1_set1_data.mat",
            run_onset=100.0,
            trial_onsets=[102.0, 108.0, 114.0, 120.0, 126.0],
            probe_onset=[106.5, 112.5, 118.5, 124.5, 130.5],
            probe_response=[106.9, 0.0, 118.85, 124.9, 130.9],
        )

        # Truncated events.tsv has 3 trials, with 2AFC button "2", "1!", and non-hit "n/a" RT.
        ev = pd.DataFrame(
            {
                "onset": [2.0, 8.0, 14.0],
                "duration": [5.0, 5.0, 5.0],
                "trial_type": ["sentence", "nonword", "sentence"],
                "response": ["1!", "0", 2],
                "rt": ["0.40", "n/a", "0.35"],
            }
        )
        attached = motor_events.attach(ev.copy(), raw)
        self.assertEqual(attached.attrs["motor_source"], "recorded probe key time")
        np.testing.assert_allclose(attached.attrs["motor_onsets"], [6.9, 18.85])
        np.testing.assert_allclose(motor_events.design_events(attached).onset, [6.9, 18.85])

    def test_reading_truncated_prefix_rejects_non_monotonic_tail(self):
        raw = self.func / "sub-S1_ses-01_task-readinglocalizer_run-02_events.tsv"
        # Remaining trial onset (105.0) is NOT > last recorded trial onset (8.0 -> 108.0).
        self._write_reading_mat(
            "kan_langloc_S1_fmri_run2_set1_data.mat",
            run_onset=100.0,
            trial_onsets=[102.0, 108.0, 105.0],
            probe_onset=[106.5, 112.5, 109.5],
            probe_response=[106.8, 0.0, 0.0],
        )
        ev = pd.DataFrame(
            {
                "onset": [2.0, 8.0],
                "duration": [5.0, 5.0],
                "trial_type": ["sentence", "nonword"],
                "response": [1, 0],
                "rt": [0.3, "n/a"],
            }
        )
        attached = motor_events.attach(ev.copy(), raw)
        self.assertEqual(attached.attrs["motor_source"], "missing probe clock")
        self.assertEqual(attached.attrs["motor_onsets"], [])

    def test_reading_runless_filename_fallback(self):
        # No _run-XX entity in BIDS filename -> searches across all run* .mat files.
        raw = self.func / "sub-S1_ses-01_task-readinglocalizer_events.tsv"
        raw.with_suffix(".json").write_text(json.dumps({"TriggerGetSecs": 200.0}))

        # Distractor .mat with different run_onset and different onsets.
        self._write_reading_mat(
            "kan_langloc_S1_fmri_run1_set1_data.mat",
            run_onset=50.0,
            trial_onsets=[55.0, 61.0],
            probe_onset=[59.5, 65.5],
            probe_response=[59.8, 65.9],
        )
        # Matching .mat under run3.
        self._write_reading_mat(
            "kan_langloc_S1_fmri_run3_set2_data.mat",
            run_onset=200.0,
            trial_onsets=[201.0, 207.0],
            probe_onset=[205.5, 211.5],
            probe_response=[205.95, 211.80],
        )

        ev = pd.DataFrame(
            {
                "onset": [1.0, 7.0],
                "duration": [5.0, 5.0],
                "trial_type": ["sentence", "nonword"],
                "response": ["1!", 2],
                "rt": [0.45, 0.30],
            }
        )
        attached = motor_events.attach(ev.copy(), raw)
        self.assertEqual(attached.attrs["motor_source"], "recorded probe key time")
        np.testing.assert_allclose(attached.attrs["motor_onsets"], [5.95, 11.80])

    def test_logged_presses_follow_onsets_corrected_at_import(self):
        """AlignmentCorrection_s is already in the onsets, but not in the logs."""
        raw = self.func / "sub-S1_ses-01_task-readinglocalizer_run-01_events.tsv"
        self._write_reading_mat("kan_langloc_S1_fmri_run1_set1_data.mat", run_onset=100.0,
                                trial_onsets=[102.0, 108.0, 114.0, 120.0], probe_onset=[106.5, 112.5, 118.5, 124.5],
                                probe_response=[106.9, 0.0, 118.85, 124.9])
        logged = pd.DataFrame({"onset": [2.0, 8.0, 14.0, 20.0], "duration": 5.0,
                               "trial_type": ["sentence", "nonword", "sentence", "nonword"],
                               "response": ["1!", 0, "2@", 1], "rt": [0.40, np.nan, 0.35, 0.40]})
        # (correction, trials that shift_events.py keeps): moved later, moved earlier, and so early that the
        # first two trials end before the first volume.
        for moved, kept in ((1.25, slice(0, 4)), (-1.5, slice(0, 4)), (-13.5, slice(2, 4)), (1.25, slice(0, 3))):
            with self.subTest(moved=moved, kept=kept):
                raw.with_suffix(".json").write_text(json.dumps({"TriggerGetSecs": 100.0, "AlignmentCorrection_s": moved}))
                ev = logged.assign(onset=logged.onset + moved)[kept].reset_index(drop=True)
                attached = motor_events.attach(ev, raw)
                self.assertEqual(attached.attrs["motor_source"], "recorded probe key time")
                presses = np.array([6.9, np.nan, 18.85, 24.9])[kept] + moved
                np.testing.assert_allclose(attached.attrs["motor_onsets"], presses[np.isfinite(presses)])
        # Without the note in the sidecar, the times contradict each other: no presses rather than wrong ones.
        raw.with_suffix(".json").write_text(json.dumps({"TriggerGetSecs": 100.0}))
        attached = motor_events.attach(logged.assign(onset=logged.onset - 9.5), raw)
        self.assertEqual(attached.attrs["motor_source"], "missing probe clock")

    def test_scored_2afc_multi_button_and_na_rt_safety(self):
        ev = pd.DataFrame(
            {
                "onset": [1.0, 5.0, 9.0, 13.0, 17.0, 21.0],
                "duration": [2.0] * 6,
                "response": ["1!", 2, "2@", 0, "n/a", 2],
                "rt": ["0.4", 0.55, "0.25", "n/a", "0.3", "n/a"],
            }
        )
        # Rows 0 ("1!", 0.4), 1 (2, 0.55), 2 ("2@", 0.25) are valid; 0/n/a response and n/a RT are skipped safely.
        np.testing.assert_allclose(motor_events.scored(ev), [1.4, 5.55, 9.25])

    def test_alm_run_id_zero_and_empty_scored_diary_recovery(self):
        raw = self.func / "sub-S1_ses-01_task-almsemanticvisual_run-01_events.tsv"
        # AlmRunId == 0 is falsy in Python and must still trigger diary matching.
        raw.with_suffix(".json").write_text(json.dumps({"AlmRunId": 0}))
        (self.logs / "alm_diary.txt").write_text(
            "runId 0 time 1.250 keyDown 1!\n"
            "runId 0 time 4.500 keyDown 2\n"
            "runId 0 time 6.000 keyDown 0\n"       # keyDown 0 is not a button press
            "runId 0 time 25.000 keyDown 2@\n"     # beyond scan max_t (12.0) => excluded
            "runId 1 time 2.000 keyDown 1!\n"      # different runId => ignored
        )

        # Empty-scored events (no responses recorded in events.tsv, non-numeric n/a RT)
        ev_empty_scored = pd.DataFrame(
            {
                "onset": [0.0, 6.0],
                "duration": [6.0, 6.0],
                "trial_type": ["language_match", "control_match"],
                "response": ["n/a", 0],
                "rt": ["n/a", "n/a"],
            }
        )
        attached = motor_events.attach(ev_empty_scored.copy(), raw)
        self.assertEqual(attached.attrs["motor_source"], "ALM diary including extra presses")
        np.testing.assert_allclose(attached.attrs["motor_onsets"], [1.25, 4.50])

        # Also verify non-empty 2AFC scored events match diary and pull extra presses.
        ev_2afc = pd.DataFrame(
            {
                "onset": [0.0, 4.0],
                "duration": [6.0, 8.0],
                "trial_type": ["language_match", "language_mismatch"],
                "response": ["1!", 2],
                "rt": [1.25, 0.50],
            }
        )
        attached2 = motor_events.attach(ev_2afc.copy(), raw)
        self.assertEqual(attached2.attrs["motor_source"], "ALM diary including extra presses")
        np.testing.assert_allclose(attached2.attrs["motor_onsets"], [1.25, 4.50])

    def test_every_button_name_counts_and_triggers_do_not(self):
        pressed = ["1", "1!", "2", "2@", "3", "3#", "4", "4$", "5%", "9(", 3, 2.0, "1.0", " 4$ "]
        other = [0, "0", "0)", 0.0, "0.0", "n/a", np.nan, None, "", "t", "T", "5t", "11", "12!", "space", "1.5", -1]
        got = motor_events.responded(pd.Series(pressed + other, index=range(5, 5 + len(pressed + other)), dtype=object))
        self.assertEqual(got.dtype, bool)
        self.assertEqual(got.tolist(), [True] * len(pressed) + [False] * len(other))
        self.assertEqual(got.index[0], 5)
        # Numeric columns as pandas reads them, with and without gaps.
        self.assertEqual(motor_events.responded(pd.Series([1, 0, 4])).tolist(), [True, False, True])
        self.assertEqual(motor_events.responded(pd.Series([1.0, np.nan, 0.0])).tolist(), [True, False, False])
        self.assertEqual(motor_events.responded(pd.Series([], dtype=object)).tolist(), [])
        ev = pd.DataFrame({"onset": [0.0, 5.0, 10.0, 15.0, 20.0], "duration": 5.0,
                           "response": ["2@", "3#", "4$", "t", "n/a"], "rt": [0.5] * 5})
        np.testing.assert_allclose(motor_events.scored(ev), [0.5, 5.5, 10.5])

    def _alm_run(self, run_id=7):
        raw = self.func / "sub-S1_ses-01_task-almrhymevisual_run-01_events.tsv"
        raw.with_suffix(".json").write_text(json.dumps({"AlmRunId": run_id}))
        return raw, pd.DataFrame({"onset": [0.0, 5.0], "duration": [5.0, 5.0],
                                  "trial_type": ["language_match", "control_match"],
                                  "response": ["2@", "3#"], "rt": [1.0, 0.75]})

    def test_diary_presses_with_shifted_key_names(self):
        raw, ev = self._alm_run()
        (self.logs / "a_diary.txt").write_text(
            "runId 7 time 0.000 keyDown t\n"
            "runId 7 time 1.000 keyDown 2@\n"
            "runId 7 time 2.260 keyDown T\n"
            "runId 7 time 3.100 keyDown 4$\n"  # an extra, unscored press
            "runId 7 time 5.750 keyDown 3#\n"
            "runId 71 time 6.000 keyDown 1!\n"
        )
        attached = motor_events.attach(ev, raw)
        self.assertEqual(attached.attrs["motor_source"], "ALM diary including extra presses")
        np.testing.assert_allclose(attached.attrs["motor_onsets"], [1.0, 3.1, 5.75])

    def test_diary_presses_follow_onsets_corrected_at_import(self):
        raw, ev = self._alm_run()
        raw.with_suffix(".json").write_text(json.dumps({"AlmRunId": 7, "AlignmentCorrection_s": -2.0}))
        (self.logs / "a_diary.txt").write_text(
            "runId 7 time 1.000 keyDown 2@\n"  # before the first volume
            "runId 7 time 3.100 keyDown 4$\n"
            "runId 7 time 5.750 keyDown 3#\n"
        )
        attached = motor_events.attach(ev.assign(onset=ev.onset - 2.0)[1:].reset_index(drop=True), raw)
        self.assertEqual(attached.attrs["motor_source"], "ALM diary including extra presses")
        np.testing.assert_allclose(attached.attrs["motor_onsets"], [1.1, 3.75])

    def test_diaries_that_disagree_about_a_run_stop_the_analysis(self):
        raw, ev = self._alm_run()
        log = "runId 7 time 1.000 keyDown 2@\nrunId 7 time 5.750 keyDown 3#\n"
        (self.logs / "a_diary.txt").write_text(log)
        (self.logs / "b_diary.txt").write_text("header of a copy\n" + log)  # the same presses: no conflict
        (self.logs / "c_diary.txt").write_text("runId 7 time 0.000 keyDown t\n")  # never got to a press
        np.testing.assert_allclose(motor_events.attach(ev.copy(), raw).attrs["motor_onsets"], [1.0, 5.75])
        # Another session's program restarted its run numbers.
        (self.logs / "b_diary.txt").write_text("runId 7 time 2.500 keyDown 1!\n")
        with self.assertRaisesRegex(ValueError, r"run 7 has different button presses in 2 diaries \(a_diary.txt, b_diary.txt\)"):
            motor_events.attach(ev.copy(), raw)


if __name__ == "__main__":
    unittest.main()
