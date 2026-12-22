"""Unit and integration tests for pipeline.engine.bids_schema and pipeline.engine.dicom_ingest."""

from __future__ import annotations

import csv
import gzip
import itertools
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.engine import bids_schema, dicom_ingest  # noqa: E402


# ---------------------------------------------------------------------------
# Pure-Python synthetic NIfTI-1 / NIfTI-2 builders (no nibabel needed)
# ---------------------------------------------------------------------------


def make_nifti1_bytes(
    dims: tuple[int, ...],
    *,
    order: str = "<",
    voxel_sizes: tuple[float, float, float] = (2.0, 2.0, 2.0),
    origin: tuple[float, float, float] = (-90.0, -126.0, -72.0),
) -> bytes:
    """Build a valid 348-byte NIfTI-1 header + minimal 4-byte payload with RAS+ sform affine."""
    buf = bytearray(352)
    struct.pack_into(order + "i", buf, 0, 348)
    dim_arr = [len(dims), *dims, *([1] * (7 - len(dims)))]
    struct.pack_into(order + "8h", buf, 40, *dim_arr[:8])
    struct.pack_into(order + "h", buf, 70, 2)  # datatype = uint8
    struct.pack_into(order + "h", buf, 72, 8)  # bitpix = 8
    pixdim = [1.0, voxel_sizes[0], voxel_sizes[1], voxel_sizes[2], 1.0, 0.0, 0.0, 0.0]
    struct.pack_into(order + "8f", buf, 76, *pixdim)
    struct.pack_into(order + "f", buf, 108, 352.0)  # vox_offset
    struct.pack_into(order + "2h", buf, 252, 0, 1)  # qform_code=0, sform_code=1
    struct.pack_into(order + "4f", buf, 280, voxel_sizes[0], 0.0, 0.0, origin[0])
    struct.pack_into(order + "4f", buf, 296, 0.0, voxel_sizes[1], 0.0, origin[1])
    struct.pack_into(order + "4f", buf, 312, 0.0, 0.0, voxel_sizes[2], origin[2])
    buf[344:348] = b"n+1\x00"
    return bytes(buf)


def make_nifti2_bytes(dims: tuple[int, ...], *, order: str = "<") -> bytes:
    """Build a valid 540-byte NIfTI-2 header with RAS+ sform affine."""
    buf = bytearray(544)
    struct.pack_into(order + "i", buf, 0, 540)
    buf[4:12] = b"n+2\x00\r\n\x1a\n"
    dim_arr = [len(dims), *dims, *([1] * (7 - len(dims)))]
    struct.pack_into(order + "8q", buf, 16, *dim_arr[:8])
    pixdim = [1.0, 2.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0]
    struct.pack_into(order + "8d", buf, 104, *pixdim)
    struct.pack_into(order + "2i", buf, 344, 0, 1)  # qform=0, sform=1
    struct.pack_into(order + "4d", buf, 400, 2.0, 0.0, 0.0, -90.0)
    struct.pack_into(order + "4d", buf, 432, 0.0, 2.0, 0.0, -126.0)
    struct.pack_into(order + "4d", buf, 464, 0.0, 0.0, 2.0, -72.0)
    return bytes(buf)


def write_nifti_pair(
    folder: Path,
    stem: str,
    dims: tuple[int, ...],
    meta: dict,
    *,
    compressed: bool = True,
    voxel_sizes: tuple[float, float, float] = (2.0, 2.0, 2.0),
) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    raw = make_nifti1_bytes(dims, voxel_sizes=voxel_sizes)
    nii_path = folder / f"{stem}.nii.gz" if compressed else folder / f"{stem}.nii"
    nii_path.write_bytes(gzip.compress(raw) if compressed else raw)
    json_path = folder / f"{stem}.json"
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return nii_path, json_path


def write_events_pair(
    folder: Path,
    stem: str,
    rows: list[tuple[float, float, str]],
    meta: dict,
) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    tsv_path = folder / f"{stem}_events.tsv"
    lines = ["onset\tduration\ttrial_type"]
    for onset, dur, ttype in rows:
        lines.append(f"{onset}\t{dur}\t{ttype}")
    tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path = folder / f"{stem}_events.json"
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return tsv_path, json_path


def issue_kinds(plan: dict, *, severity: str = "error") -> list[str]:
    """Kinds of the unconfirmed issues of a plan (the part of the id before the first colon)."""
    return sorted(i["id"].split(":")[0] for i in plan["issues"] if i["severity"] == severity and not i["confirmed"])


def confirm(plan: dict, *kinds: str) -> dict:
    """Confirm the plan's issues of the given kinds, as the app does after the user has looked at them."""
    ids = [i["id"] for i in plan["issues"] if i["id"].split(":")[0] in kinds]
    return dicom_ingest.revalidate_plan({**plan, "confirmed_issue_ids": [*plan["confirmed_issue_ids"], *ids]})


def run_repo_preprocess_plan(staging_dir: Path, subject_id: str) -> dict:
    """Invoke code/preprocess.py plan directly as a subprocess against a staged bundle."""
    env = os.environ.copy()
    env["PROJECT"] = str(staging_dir)
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "code" / "preprocess.py"), "plan", subject_id],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# 1. BIDS Schema tests
# ---------------------------------------------------------------------------


class BidsSchemaTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_nifti_headers_nifti1_and_nifti2_endian_and_gzip(self):
        cases = [
            ("n1_le.nii", make_nifti1_bytes((64, 64, 36, 177), order="<"), False, (64, 64, 36, 177)),
            ("n1_le.nii.gz", make_nifti1_bytes((64, 64, 36, 488), order="<"), True, (64, 64, 36, 488)),
            ("n1_be.nii.gz", make_nifti1_bytes((64, 64, 36, 42), order=">"), True, (64, 64, 36, 42)),
            ("n1_3d.nii.gz", make_nifti1_bytes((176, 256, 256), order="<"), True, (176, 256, 256, 1)),
            ("n2_le.nii.gz", make_nifti2_bytes((104, 104, 72, 488), order="<"), True, (104, 104, 72, 488)),
            ("n2_be.nii", make_nifti2_bytes((80, 80, 50, 120), order=">"), False, (80, 80, 50, 120)),
        ]
        for name, raw, gz, expected in cases:
            with self.subTest(name=name):
                p = self.root / name
                p.write_bytes(gzip.compress(raw) if gz else raw)
                self.assertEqual(bids_schema.nifti_shape_4d(p), expected)
                self.assertEqual(bids_schema.n_volumes(p), expected[3])

        # Truncated header must raise ValueError
        bad = self.root / "bad.nii"
        bad.write_bytes(b"\x00" * 100)
        with self.assertRaises(ValueError):
            bids_schema.n_volumes(bad)

    def test_id_normalization_and_validation(self):
        self.assertEqual(bids_schema.normalize_subject_id("sub-nnc004"), "NNC004")
        self.assertEqual(bids_schema.normalize_subject_id("sub-nnc004", uppercase=False), "nnc004")
        self.assertEqual(bids_schema.normalize_subject_id(" p001 "), "P001")
        self.assertEqual(bids_schema.normalize_session_id("ses-02"), "02")
        self.assertEqual(bids_schema.normalize_session_id(""), "01")

        for bad in ("", "sub-", "../P001", "P001/../../etc", "P_001", "P 001", "P-001"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    bids_schema.normalize_subject_id(bad)

    def test_bootstrap_rawdata_root_does_not_overwrite_existing(self):
        rawdata = self.root / "rawdata"
        rawdata.mkdir()
        custom_desc = {"Name": "Custom Clinical Study", "BIDSVersion": "1.9.0"}
        (rawdata / "dataset_description.json").write_text(json.dumps(custom_desc), encoding="utf-8")

        created = bids_schema.bootstrap_rawdata_root(rawdata)
        self.assertNotIn(rawdata / "dataset_description.json", created)
        self.assertEqual(json.loads((rawdata / "dataset_description.json").read_text())["Name"], "Custom Clinical Study")
        self.assertTrue((rawdata / "participants.json").is_file())
        self.assertEqual((rawdata / ".bidsignore").read_text(), bids_schema.BIDSIGNORE)
        for task in bids_schema.ALL_TASKS:
            tf = rawdata / f"task-{task}_bold.json"
            self.assertTrue(tf.is_file(), f"Missing {tf.name}")
            meta = json.loads(tf.read_text())
            self.assertEqual(meta["TaskName"], task)
            self.assertTrue(meta["TaskDescription"])
            self.assertTrue(meta["Instructions"])

    def test_atomic_tsv_upserts_preserve_other_rows_and_custom_columns(self):
        rawdata = self.root / "rawdata"
        rawdata.mkdir()
        (rawdata / "participants.tsv").write_text(
            "participant_id\tpopulation\tcustom_site\tresponse_hand\n"
            "sub-NNC001\tnnc\tUCD\tright\n",
            encoding="utf-8",
        )
        bids_schema.upsert_participants_tsv(
            rawdata, "P001", population="stroke", session_date="2026-12-19", response_hand="left", note="aphasia"
        )
        # Update P001 without touching NNC001 or custom_site
        bids_schema.upsert_participants_tsv(rawdata, "P001", note="updated note")

        with (rawdata / "participants.tsv").open(newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["participant_id"], "sub-NNC001")
        self.assertEqual(rows[0]["custom_site"], "UCD")
        self.assertEqual(rows[0]["response_hand"], "right")
        self.assertEqual(rows[1]["participant_id"], "sub-P001")
        self.assertEqual(rows[1]["population"], "stroke")
        self.assertEqual(rows[1]["response_hand"], "left")
        self.assertEqual(rows[1]["note"], "updated note")

        # Sessions upsert preserves prior sessions
        bids_schema.upsert_sessions_tsv(rawdata, "P001", "01", acq_time="2026-12-19", response_hand="left")
        bids_schema.upsert_sessions_tsv(rawdata, "P001", "02", acq_time="2027-01-10", response_hand="right")
        sess_tsv = rawdata / "sub-P001" / "sub-P001_sessions.tsv"
        with sess_tsv.open(newline="") as f:
            srows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual([r["session_id"] for r in srows], ["ses-01", "ses-02"])
        self.assertEqual(srows[0]["response_hand"], "left")
        self.assertEqual(srows[1]["response_hand"], "right")


# ---------------------------------------------------------------------------
# 2. Series Classification Tests
# ---------------------------------------------------------------------------


class SeriesClassificationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_full_series_classification_and_dc_preference(self):
        conv = self.root / "converted"
        # Scouts / ignored
        write_nifti_pair(conv, "1_AAHead_Scout", (160, 160, 128), {
            "SeriesNumber": 1, "SeriesDescription": "AAHead_Scout", "RepetitionTime": 0.003,
        })
        write_nifti_pair(conv, "2_localizer", (256, 256, 3), {
            "SeriesNumber": 2, "SeriesDescription": "localizer", "RepetitionTime": 0.008,
        })
        write_nifti_pair(conv, "3_t1_fl2d_sag", (256, 256, 20), {
            "SeriesNumber": 3, "SeriesDescription": "t1_fl2d_sag_loc", "RepetitionTime": 0.25,
        })
        write_nifti_pair(conv, "4_ep2d_diff_TRACEW", (128, 128, 60), {
            "SeriesNumber": 4, "SeriesDescription": "ep2d_diff_TRACEW", "RepetitionTime": 4.0,
        })
        write_nifti_pair(conv, "5_PhoenixZIPReport", (10, 10, 1), {
            "SeriesNumber": 5, "SeriesDescription": "PhoenixZIPReport", "RepetitionTime": 1.0,
        })
        write_nifti_pair(conv, "6_ep2d_bold_MoCo", (64, 64, 36, 177), {
            "SeriesNumber": 6, "SeriesDescription": "ep2d_bold_task_MoCoSeries", "RepetitionTime": 2.26,
        })
        # T1w raw vs NORM/DIS2D
        write_nifti_pair(conv, "7_3D_SAG_T1_MPR_raw", (176, 256, 256), {
            "SeriesNumber": 7, "SeriesDescription": "3D SAG T1 MPR",
            "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND"], "RepetitionTime": 2.25,
            "AcquisitionDate": "2026-12-15", "AcquisitionTime": "14:29:00.000000",
        }, voxel_sizes=(1.0, 1.0, 1.0))
        write_nifti_pair(conv, "8_3D_SAG_T1_MPR_NORM", (176, 256, 256), {
            "SeriesNumber": 8, "SeriesDescription": "3D SAG T1 MPR",
            "ImageType": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"], "RepetitionTime": 2.25,
            "AcquisitionDate": "2026-12-15", "AcquisitionTime": "14:29:37.000000",
        }, voxel_sizes=(1.0, 1.0, 1.0))
        # T2w SPACE NORM vs raw
        write_nifti_pair(conv, "9_T2_SPC_raw", (176, 256, 256), {
            "SeriesNumber": 9, "SeriesDescription": "T2_SPC_SAG",
            "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND"], "RepetitionTime": 3.2,
        }, voxel_sizes=(1.0, 1.0, 1.0))
        write_nifti_pair(conv, "10_T2_SPC_NORM", (176, 256, 256), {
            "SeriesNumber": 10, "SeriesDescription": "T2_SPC_SAG",
            "ImageType": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS3D"], "RepetitionTime": 3.2,
        }, voxel_sizes=(1.0, 1.0, 1.0))
        # Task fmaps (AP / PA)
        write_nifti_pair(conv, "11_ep2d_se_FMAP_AP", (64, 64, 36, 1), {
            "SeriesNumber": 11, "SeriesDescription": "ep2d_se_FMAP_AP",
            "RepetitionTime": 8.0, "PhaseEncodingDirection": "j-", "AcquisitionTime": "14:35:00.000000",
        })
        write_nifti_pair(conv, "12_ep2d_se_FMAP_PA", (64, 64, 36, 1), {
            "SeriesNumber": 12, "SeriesDescription": "ep2d_se_FMAP_PA",
            "RepetitionTime": 8.0, "PhaseEncodingDirection": "j", "AcquisitionTime": "14:35:20.000000",
        })
        # HCP rest fmaps (AP / PA)
        write_nifti_pair(conv, "13_REST_SE_AP", (104, 104, 72, 1), {
            "SeriesNumber": 13, "SeriesDescription": "REST_SE_AP",
            "RepetitionTime": 7.2, "PhaseEncodingDirection": "j-", "AcquisitionTime": "14:36:00.000000",
        })
        write_nifti_pair(conv, "14_REST_SE_PA", (104, 104, 72, 1), {
            "SeriesNumber": 14, "SeriesDescription": "REST_SE_PA",
            "RepetitionTime": 7.2, "PhaseEncodingDirection": "j", "AcquisitionTime": "14:36:20.000000",
        })
        # Task BOLD normal + reading_localizer + short untriggered (<40) + short warning (45)
        write_nifti_pair(conv, "15_ep2d_bold_task_reading_localizer", (64, 64, 36, 159), {
            "SeriesNumber": 15, "SeriesDescription": "ep2d_bold_task_reading_localizer",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-", "AcquisitionTime": "14:40:00.000000",
        })
        write_nifti_pair(conv, "16_ep2d_bold_task_short20", (64, 64, 36, 20), {
            "SeriesNumber": 16, "SeriesDescription": "ep2d_bold_task_ALM",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-", "AcquisitionTime": "14:48:00.000000",
        })
        write_nifti_pair(conv, "17_ep2d_bold_task_warn45", (64, 64, 36, 45), {
            "SeriesNumber": 17, "SeriesDescription": "ep2d_bold_task_ALM",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-", "AcquisitionTime": "14:50:00.000000",
        })
        # HCP resting-state BOLD
        write_nifti_pair(conv, "18_Rest_fMRI_AP", (104, 104, 72, 488), {
            "SeriesNumber": 18, "SeriesDescription": "Rest_fMRI_AP",
            "RepetitionTime": 0.80, "PhaseEncodingDirection": "j-", "AcquisitionTime": "15:00:00.000000",
        })

        plan = dicom_ingest.inspect_raw(conv, subject_id="P001", session_id="01")
        by_num = {s["series_number"]: s for s in plan["series"]}

        # Ignored series
        for num in (1, 2, 3, 4, 5, 6):
            self.assertEqual(by_num[num]["modality"], "ignore", f"series {num}")
            self.assertFalse(by_num[num]["include"], f"series {num}")

        # T1w & T2w distortion-corrected preference
        self.assertEqual(by_num[7]["modality"], "T1w")
        self.assertFalse(by_num[7]["include"])
        self.assertTrue(any("Raw" in w for w in by_num[7]["warnings"]))
        self.assertEqual(by_num[8]["modality"], "T1w")
        self.assertTrue(by_num[8]["include"])
        self.assertEqual(by_num[8]["bids_relpath"], "anat/sub-P001_ses-01_T1w.nii.gz")

        self.assertEqual(by_num[9]["modality"], "T2w")
        self.assertFalse(by_num[9]["include"])
        self.assertEqual(by_num[10]["modality"], "T2w")
        self.assertTrue(by_num[10]["include"])
        self.assertEqual(by_num[10]["bids_relpath"], "anat/sub-P001_ses-01_T2w.nii.gz")

        # Fieldmaps
        self.assertEqual(by_num[11]["modality"], "fmap_task")
        self.assertEqual(by_num[11]["fmap_acq"], "task")
        self.assertEqual(by_num[11]["pe_label"], "AP")
        self.assertEqual(by_num[12]["modality"], "fmap_task")
        self.assertEqual(by_num[12]["pe_label"], "PA")
        self.assertTrue(plan["fmap_summary"]["task_pair_valid"])

        self.assertEqual(by_num[13]["modality"], "fmap_hcp")
        self.assertEqual(by_num[13]["fmap_acq"], "hcp")
        self.assertEqual(by_num[14]["modality"], "fmap_hcp")
        self.assertTrue(plan["fmap_summary"]["hcp_pair_valid"])

        # Reading localizer BOLD is NOT treated as an anatomical localizer
        self.assertEqual(by_num[15]["modality"], "bold_task")
        self.assertTrue(by_num[15]["include"])
        self.assertEqual(by_num[15]["task"], "readinglocalizer")
        self.assertEqual(by_num[15]["fmap_pairing"], "pepolar")

        # Short BOLD handling
        self.assertEqual(by_num[16]["modality"], "bold_task")
        self.assertFalse(by_num[16]["include"])
        self.assertTrue(any("Short/untriggered" in w for w in by_num[16]["warnings"]))

        self.assertEqual(by_num[17]["modality"], "bold_task")
        self.assertTrue(by_num[17]["include"])
        self.assertTrue(any("Short task BOLD" in w for w in by_num[17]["warnings"]))

        # HCP rest BOLD
        self.assertEqual(by_num[18]["modality"], "bold_rest")
        self.assertTrue(by_num[18]["include"])
        self.assertEqual(by_num[18]["task"], "hcprest")
        self.assertEqual(by_num[18]["fmap_pairing"], "pepolar")


# ---------------------------------------------------------------------------
# 3. Broken Fieldmap Detection Tests (NNC007-style same-PE & orthogonal axes)
# ---------------------------------------------------------------------------


class BrokenFieldmapTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _build_session(self, pe_a: str, pe_b: str, bold_pe: str = "j-", subject: str = "NNC007") -> tuple[Path, Path]:
        conv = self.root / f"conv_{pe_a}_{pe_b}_{bold_pe}"
        beh = self.root / f"beh_{pe_a}_{pe_b}_{bold_pe}"
        write_nifti_pair(conv, "1_T1w_MPRAGE", (64, 64, 64), {
            "SeriesNumber": 1, "SeriesDescription": "3D SAG T1 MPR",
            "ImageType": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"], "RepetitionTime": 2.25,
        })
        write_nifti_pair(conv, "2_ep2d_se_FMAP_1", (64, 64, 36, 1), {
            "SeriesNumber": 2, "SeriesDescription": "ep2d_se_FMAP_1",
            "RepetitionTime": 8.0, "PhaseEncodingDirection": pe_a,
        })
        write_nifti_pair(conv, "3_ep2d_se_FMAP_2", (64, 64, 36, 1), {
            "SeriesNumber": 3, "SeriesDescription": "ep2d_se_FMAP_2",
            "RepetitionTime": 8.0, "PhaseEncodingDirection": pe_b,
        })
        write_nifti_pair(conv, "4_ep2d_bold_task_ALM", (64, 64, 36, 177), {
            "SeriesNumber": 4, "SeriesDescription": "ep2d_bold_task_ALM",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": bold_pe,
            "AcquisitionTime": "15:00:00.000000",
        })
        write_events_pair(
            beh,
            f"sub-{subject}_ses-01_task-almsemanticvisual_run-01",
            [(0.0, 20.0, "language_match"), (20.0, 20.0, "control")],
            {
                "TaskName": "almsemanticvisual",
                "Run": 1,
                "Status": "completed",
                "TriggerWallClock": "2026-12-15T15:00:01.000-08:00",
                "OnsetShiftAdded_s": 0.0,
            },
        )
        return conv, beh

    def test_same_pe_direction_i_i_falls_back_to_syn_and_passes_preprocess_plan(self):
        conv, beh = self._build_session("i", "i", bold_pe="j-")
        plan = dicom_ingest.inspect_raw(conv, behavior_path=beh, subject_id="NNC007", session_id="01")
        plan = confirm(plan, "match-ambiguous")  # a single run cannot be cross-checked

        self.assertFalse(plan["fmap_summary"]["task_pair_valid"])
        self.assertEqual(plan["fmap_summary"]["task_pair_dirs"], ["i", "i"])
        bold = next(s for s in plan["series"] if s["modality"] == "bold_task")
        self.assertEqual(bold["fmap_pairing"], "syn_fallback")
        self.assertTrue(any("SyN fallback" in w for w in bold["warnings"]))
        self.assertTrue(plan["can_stage"])

        bundle = dicom_ingest.stage_bids(plan, self.root / "staging", profile_id="controls")
        self.assertTrue(bundle["preflight"]["ok"])
        self.assertEqual(bundle["preflight"]["passes"][0]["correction"], "SyN")
        self.assertEqual(bundle["preflight"]["passes"][0]["fieldmaps"], [])

        # Confirm NO IntendedFor was written into any staged fmap JSON
        fmap_dir = Path(bundle["staging_dir"]) / "rawdata" / "sub-NNC007" / "ses-01" / "fmap"
        for jf in fmap_dir.glob("*.json"):
            meta = json.loads(jf.read_text())
            self.assertNotIn("IntendedFor", meta)

        # Cross-check live with code/preprocess.py plan CLI
        recipe = run_repo_preprocess_plan(Path(bundle["staging_dir"]), "NNC007")
        self.assertEqual(len(recipe["passes"]), 1)
        self.assertEqual(recipe["passes"][0]["correction"], "SyN")

    def test_orthogonal_pe_axes_j_minus_and_i_falls_back_to_syn(self):
        conv, beh = self._build_session("j-", "i", bold_pe="j-", subject="NNC008")
        plan = dicom_ingest.inspect_raw(conv, behavior_path=beh, subject_id="NNC008", session_id="01")
        plan = confirm(plan, "match-ambiguous")  # a single run cannot be cross-checked

        self.assertFalse(plan["fmap_summary"]["task_pair_valid"])
        self.assertTrue(any("orthogonal" in m.lower() or "mismatched" in m.lower() for m in plan["fmap_summary"]["messages"]))
        bold = next(s for s in plan["series"] if s["modality"] == "bold_task")
        self.assertEqual(bold["fmap_pairing"], "syn_fallback")

        bundle = dicom_ingest.stage_bids(plan, self.root / "staging", profile_id="controls")
        self.assertTrue(bundle["preflight"]["ok"])
        recipe = run_repo_preprocess_plan(Path(bundle["staging_dir"]), "NNC008")
        self.assertEqual(recipe["passes"][0]["correction"], "SyN")

    def test_valid_fmap_pair_on_wrong_axis_for_bold_is_not_linked(self):
        # Fieldmaps are valid reversed pair (i / i-), but BOLD is j- -> MUST NOT link!
        conv, beh = self._build_session("i", "i-", bold_pe="j-", subject="NNC009")
        plan = dicom_ingest.inspect_raw(conv, behavior_path=beh, subject_id="NNC009", session_id="01")
        plan = confirm(plan, "match-ambiguous")  # a single run cannot be cross-checked

        self.assertTrue(plan["fmap_summary"]["task_pair_valid"])
        bold = next(s for s in plan["series"] if s["modality"] == "bold_task")
        self.assertEqual(bold["fmap_pairing"], "syn_fallback")

        bundle = dicom_ingest.stage_bids(plan, self.root / "staging", profile_id="controls")
        self.assertTrue(bundle["preflight"]["ok"])
        recipe = run_repo_preprocess_plan(Path(bundle["staging_dir"]), "NNC009")
        self.assertEqual(recipe["passes"][0]["correction"], "SyN")


# ---------------------------------------------------------------------------
# 4. Stim-PC Clock Offset Matching + Aborted Exclusion + Sourcedata Preservation
# ---------------------------------------------------------------------------


class BehaviorMatchingAndStagingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_clock_offset_45s_aborted_exclusion_and_sourcedata_layout(self):
        conv = self.root / "conv"
        beh = self.root / "behavior"

        # Anatomy + valid task & HCP fieldmaps
        write_nifti_pair(conv, "1_T1w_NORM", (64, 64, 64), {
            "SeriesNumber": 1, "SeriesDescription": "3D SAG T1 MPR",
            "ImageType": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"], "RepetitionTime": 2.25,
            "AcquisitionDate": "2026-12-19",
        })
        write_nifti_pair(conv, "2_FMAP_AP", (64, 64, 36, 1), {
            "SeriesNumber": 2, "SeriesDescription": "ep2d_se_FMAP_AP",
            "RepetitionTime": 8.0, "PhaseEncodingDirection": "j-",
        })
        write_nifti_pair(conv, "3_FMAP_PA", (64, 64, 36, 1), {
            "SeriesNumber": 3, "SeriesDescription": "ep2d_se_FMAP_PA",
            "RepetitionTime": 8.0, "PhaseEncodingDirection": "j",
        })
        write_nifti_pair(conv, "4_REST_SE_AP", (104, 104, 72, 1), {
            "SeriesNumber": 4, "SeriesDescription": "REST_SE_AP",
            "RepetitionTime": 7.2, "PhaseEncodingDirection": "j-",
        })
        write_nifti_pair(conv, "5_REST_SE_PA", (104, 104, 72, 1), {
            "SeriesNumber": 5, "SeriesDescription": "REST_SE_PA",
            "RepetitionTime": 7.2, "PhaseEncodingDirection": "j",
        })

        # 4 Task BOLD runs + 1 Resting BOLD (scanner clock is 45 seconds BEHIND Stim-PC clock)
        write_nifti_pair(conv, "6_ep2d_bold_task_ALM", (64, 64, 36, 177), {
            "SeriesNumber": 6, "SeriesDescription": "ep2d_bold_task_ALM",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-", "AcquisitionTime": "15:10:00.000000",
        })
        write_nifti_pair(conv, "7_ep2d_bold_task_reading", (64, 64, 36, 159), {
            "SeriesNumber": 7, "SeriesDescription": "ep2d_bold_task_reading",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-", "AcquisitionTime": "15:20:00.000000",
        })
        write_nifti_pair(conv, "8_ep2d_bold_task_ProdLoc_1", (64, 64, 36, 239), {
            "SeriesNumber": 8, "SeriesDescription": "ep2d_bold_task_ProdLoc",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-", "AcquisitionTime": "15:30:00.000000",
        })
        write_nifti_pair(conv, "9_ep2d_bold_task_ProdLoc_2", (64, 64, 36, 239), {
            "SeriesNumber": 9, "SeriesDescription": "ep2d_bold_task_ProdLoc",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-", "AcquisitionTime": "15:42:00.000000",
        })
        write_nifti_pair(conv, "10_Rest_fMRI_AP", (104, 104, 72, 488), {
            "SeriesNumber": 10, "SeriesDescription": "Rest_fMRI_AP",
            "RepetitionTime": 0.80, "PhaseEncodingDirection": "j-", "AcquisitionTime": "15:55:00.000000",
        })

        # Behavior files with +45s offset (plus tiny 0.5-1.2s jitter)
        write_events_pair(
            beh / "func",
            "sub-P010_ses-01_task-almsemanticvisual_run-01",
            [(0.0, 20.0, "language_match"), (20.0, 20.0, "control")],
            {
                "Subject": "P010", "Session": "01", "TaskName": "almsemanticvisual",
                "Run": 1, "Attempt": 1, "Status": "completed",
                "TriggerWallClock": "2026-12-19T15:10:45.400-08:00",
                "OnsetShiftAdded_s": 2.26,
            },
        )
        write_events_pair(
            beh / "func",
            "sub-P010_ses-01_task-readinglocalizer_run-01",
            [(0.0, 18.0, "sentence"), (18.0, 18.0, "nonword")],
            {
                "Subject": "P010", "Session": "01", "TaskName": "readinglocalizer",
                "Run": 1, "Attempt": 1, "Status": "completed",
                "TriggerWallClock": "2026-12-19T15:20:44.800-08:00",
                "OnsetShiftAdded_s": 0.0,
            },
        )
        write_events_pair(
            beh / "func",
            "sub-P010_ses-01_task-production_run-01",
            [(0.0, 16.0, "sprod"), (16.0, 16.0, "wprod")],
            {
                "Subject": "P010", "Session": "01", "TaskName": "production",
                "Run": 1, "Attempt": 1, "Status": "completed",
                "TriggerWallClock": "2026-12-19T15:30:45.900-08:00",
                "OnsetShiftAdded_s": 0.0,
            },
        )
        write_events_pair(
            beh / "func",
            "sub-P010_ses-01_task-production_run-02",
            [(0.0, 16.0, "sprod"), (16.0, 16.0, "artic")],
            {
                "Subject": "P010", "Session": "01", "TaskName": "production",
                "Run": 2, "Attempt": 1, "Status": "completed",
                "TriggerWallClock": "2026-12-19T15:42:45.100-08:00",
                "OnsetShiftAdded_s": 0.0,
            },
        )
        # Aborted run in aborted/ subdirectory at nearly same time as run 1 (must NOT match!)
        write_events_pair(
            beh / "aborted",
            "sub-P010_ses-01_task-almsemanticvisual_run-01_attempt-1",
            [(0.0, 5.0, "language_match")],
            {
                "Subject": "P010", "Session": "01", "TaskName": "almsemanticvisual",
                "Run": 1, "Attempt": 1, "Status": "completed",
                "TriggerWallClock": "2026-12-19T15:10:45.000-08:00",
                "OnsetShiftAdded_s": 0.0,
            },
        )
        # Auxiliary behavioral artifacts (flat in beh/ to also test automatic placement under behavior/func/)
        (beh / "ProdLoc_P010_run1_keypresses.csv").write_text("time,key\n1.2,1\n", encoding="utf-8")
        (beh / "kan_langloc_P010_fmri_run1_set1_data.mat").write_bytes(b"MATLAB_FAKE_MAT")
        (beh / "alm_P010_diary.txt").write_text("runId 1 time 2.50 keyDown 1\n", encoding="utf-8")
        (beh / "P010_session_log.tsv").write_text("subject\tsession\ttask\tstatus\nP010\t01\tproduction\tcompleted\n", encoding="utf-8")
        (beh / "P010_registry.json").write_text(json.dumps({"subject": "P010", "session": "01"}), encoding="utf-8")

        # Notice subject_id="" -> should auto-detect P010 and acq_date="2026-12-19"
        plan = dicom_ingest.inspect_raw(conv, behavior_path=beh, subject_id="", session_id="", response_hand="right")

        self.assertEqual(plan["subject_id"], "P010")
        self.assertEqual(plan["session_id"], "01")
        self.assertEqual(plan["acq_date"], "2026-12-19")
        self.assertIsNotNone(plan["clock_offset_s"])
        self.assertAlmostEqual(plan["clock_offset_s"], 45.25, delta=1.0)
        self.assertTrue(plan["can_stage"])

        # Check aborted run was marked aborted and not matched
        aborted_runs = [b for b in plan["behavior_runs"] if b["status"] == "aborted"]
        self.assertEqual(len(aborted_runs), 1)
        self.assertEqual(aborted_runs[0]["matched_series_id"], "")

        # Check all 4 task BOLDs matched with exact confidence & auto-numbered runs
        by_num = {s["series_number"]: s for s in plan["series"]}
        self.assertEqual(by_num[6]["task"], "almsemanticvisual")
        self.assertEqual(by_num[6]["match_confidence"], "exact")
        self.assertLessEqual(by_num[6]["clock_residual_s"], 1.5)
        self.assertEqual(by_num[7]["task"], "readinglocalizer")
        self.assertEqual(by_num[8]["task"], "production")
        self.assertEqual(by_num[8]["bids_relpath"], "func/sub-P010_ses-01_task-production_run-01_bold.nii.gz")
        self.assertEqual(by_num[9]["task"], "production")
        self.assertEqual(by_num[9]["bids_relpath"], "func/sub-P010_ses-01_task-production_run-02_bold.nii.gz")

        # Stage and verify against code/preprocess.py plan (both task & hcprest PEPOLAR passes!)
        bundle = dicom_ingest.stage_bids(plan, self.root / "staging", profile_id="patients")
        self.assertTrue(bundle["preflight"]["ok"])
        self.assertEqual(len(bundle["preflight"]["passes"]), 2)
        self.assertEqual(bundle["sourcedata_count"], 5)

        sd_behavior = Path(bundle["staging_dir"]) / "rawdata" / "sourcedata" / "sub-P010" / "ses-01" / "behavior"
        self.assertTrue((sd_behavior / "func" / "ProdLoc_P010_run1_keypresses.csv").is_file())
        self.assertTrue((sd_behavior / "func" / "kan_langloc_P010_fmri_run1_set1_data.mat").is_file())
        self.assertTrue((sd_behavior / "func" / "alm_P010_diary.txt").is_file())
        self.assertTrue((sd_behavior / "P010_session_log.tsv").is_file())
        self.assertTrue((sd_behavior / "P010_registry.json").is_file())

        # Verify IntendedFor paths are relative to sub-P010/
        fmap_ap_json = Path(bundle["staging_dir"]) / "rawdata" / "sub-P010" / "ses-01" / "fmap" / "sub-P010_ses-01_acq-task_dir-AP_epi.json"
        fmap_meta = json.loads(fmap_ap_json.read_text())
        self.assertEqual(len(fmap_meta["IntendedFor"]), 4)
        self.assertTrue(all(p.startswith("ses-01/func/sub-P010_ses-01_") for p in fmap_meta["IntendedFor"]))

        # Verify live CLI code/preprocess.py plan matches both PEPOLAR passes
        recipe = run_repo_preprocess_plan(Path(bundle["staging_dir"]), "P010")
        self.assertEqual(len(recipe["passes"]), 2)
        self.assertEqual([p["correction"] for p in recipe["passes"]], ["PEPOLAR", "PEPOLAR"])
        self.assertEqual([p["rest"] for p in recipe["passes"]], [False, True])

        # Verify originals were NEVER modified (no IntendedFor injected into source JSON)
        orig_fmap_meta = json.loads((conv / "2_FMAP_AP.json").read_text())
        self.assertNotIn("IntendedFor", orig_fmap_meta)


# ---------------------------------------------------------------------------
# 5. Pre-BIDSified Import & revalidate_plan User Overrides + Lesion Mask
# ---------------------------------------------------------------------------


class PreBidsAndRevalidateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_inspect_bids_normalizes_lowercase_id_and_preserves_metadata_and_sourcedata(self):
        src_bids = self.root / "incoming_bids"
        ses_dir = src_bids / "sub-nnc004" / "ses-01"
        ses_dir.mkdir(parents=True, exist_ok=True)
        (src_bids / "participants.tsv").write_text(
            "participant_id\tpopulation\tsession_date\tresponse_hand\tnote\n"
            "sub-nnc004\tnnc\t2026-11-20\tleft\tpilot control\n",
            encoding="utf-8",
        )
        (src_bids / "sub-nnc004" / "sub-nnc004_sessions.tsv").write_text(
            "session_id\tacq_time\tresponse_hand\tnote\n"
            "ses-01\t2026-11-20T10:00:00\tleft\tsession 1 ok\n",
            encoding="utf-8",
        )
        write_nifti_pair(ses_dir / "anat", "sub-nnc004_ses-01_T1w", (64, 64, 64), {
            "RepetitionTime": 2.25, "ImageType": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"],
        }, voxel_sizes=(1.0, 1.0, 1.0))
        write_nifti_pair(ses_dir / "fmap", "sub-nnc004_ses-01_acq-task_dir-AP_epi", (64, 64, 36, 1), {
            "RepetitionTime": 8.0, "PhaseEncodingDirection": "j-",
        })
        write_nifti_pair(ses_dir / "fmap", "sub-nnc004_ses-01_acq-task_dir-PA_epi", (64, 64, 36, 1), {
            "RepetitionTime": 8.0, "PhaseEncodingDirection": "j",
        })
        write_nifti_pair(ses_dir / "func", "sub-nnc004_ses-01_task-auditorylocalizer_run-01_bold", (64, 64, 36, 155), {
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-", "TaskName": "auditorylocalizer",
        })
        write_events_pair(
            ses_dir / "func",
            "sub-nnc004_ses-01_task-auditorylocalizer_run-01",
            [(0.0, 18.0, "intact"), (18.0, 18.0, "degraded")],
            {"TaskName": "auditorylocalizer", "OnsetShiftAdded_s": 0.0},
        )
        # Unmatched second BOLD (no events.tsv) to test revalidate_plan overrides
        write_nifti_pair(ses_dir / "func", "sub-nnc004_ses-01_task-syllableseq_run-01_bold", (64, 64, 36, 159), {
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-", "TaskName": "syllableseq",
        })
        # Sibling sourcedata
        sd = src_bids / "sourcedata" / "sub-nnc004" / "ses-01" / "behavior" / "func"
        sd.mkdir(parents=True)
        (sd / "alm_diary.txt").write_text("runId 1 time 1.0 keyDown 1\n", encoding="utf-8")

        plan = dicom_ingest.inspect_bids(src_bids / "sub-nnc004")
        self.assertEqual(plan["mode"], "pre_bids")
        self.assertEqual(plan["subject_id"], "NNC004")
        self.assertEqual(plan["session_id"], "01")
        self.assertEqual(plan["population"], "nnc")
        self.assertEqual(plan["response_hand"], "left")
        self.assertEqual(plan["acq_date"], "2026-11-20")
        self.assertEqual(len(plan["sourcedata_files"]), 1)
        self.assertTrue(plan["fmap_summary"]["task_pair_valid"])

        # Missing events on syllableseq blocks staging
        self.assertFalse(plan["can_stage"])
        self.assertTrue(any("events.tsv" in e for e in plan["errors"]))

        # User override 1: exclude the unmatched syllableseq BOLD -> now can_stage=True
        syll = next(s for s in plan["series"] if s["task"] == "syllableseq")
        syll["include"] = False
        plan2 = dicom_ingest.revalidate_plan(plan)
        self.assertTrue(plan2["can_stage"])
        self.assertEqual(plan2["errors"], [])

        # User override 2: re-include syllableseq and manually assign an events.tsv -> match_confidence="manual"
        manual_tsv, _ = write_events_pair(
            self.root / "manual_events",
            "syllableseq_manual",
            [(0.0, 10.0, "repeat_sequence")],
            {"TaskName": "syllableseq"},
        )
        syll2 = next(s for s in plan2["series"] if s["task"] == "syllableseq")
        syll2["include"] = True
        syll2["matched_events_tsv"] = str(manual_tsv)
        plan3 = dicom_ingest.revalidate_plan(plan2)
        self.assertTrue(plan3["can_stage"])
        syll3 = next(s for s in plan3["series"] if s["task"] == "syllableseq")
        self.assertEqual(syll3["match_confidence"], "manual")

        # User override 3: lesion mask with mismatched grid blocks staging; matching grid succeeds
        bad_mask = self.root / "bad_lesion.nii.gz"
        bad_mask.write_bytes(gzip.compress(make_nifti1_bytes((32, 32, 32), voxel_sizes=(2.0, 2.0, 2.0))))
        plan3["lesion_mask_path"] = str(bad_mask)
        plan_bad_mask = dicom_ingest.revalidate_plan(plan3)
        self.assertFalse(plan_bad_mask["can_stage"])
        self.assertTrue(any("grid/affine" in e for e in plan_bad_mask["errors"]))

        good_mask = self.root / "good_lesion.nii.gz"
        good_mask.write_bytes(gzip.compress(make_nifti1_bytes((64, 64, 64), voxel_sizes=(1.0, 1.0, 1.0))))
        plan3["lesion_mask_path"] = str(good_mask)
        plan_good_mask = dicom_ingest.revalidate_plan(plan3)
        self.assertTrue(plan_good_mask["can_stage"])

        # Stage and verify both lesion mask SHA-256 and code/preprocess.py plan output
        bundle = dicom_ingest.stage_bids(plan_good_mask, self.root / "staging", profile_id="controls")
        self.assertTrue(bundle["preflight"]["ok"])
        self.assertTrue(Path(bundle["lesion_mask_staged"]).is_file())
        self.assertEqual(bundle["lesion_mask_sha256"], bids_schema.sha256_file(good_mask))

        recipe = run_repo_preprocess_plan(Path(bundle["staging_dir"]), "NNC004")
        self.assertEqual(recipe["subject"], "NNC004")
        self.assertEqual(recipe["passes"][0]["correction"], "PEPOLAR")
        self.assertEqual(recipe["lesion_source"], "reviewed")
        self.assertIn("desc-reviewed_mask.nii.gz", recipe["lesion_mask"])

        # Also verify inspect_bids accepts dataset root and ses-* folder directly,
        # and revalidate_plan is strictly idempotent.
        plan_from_root = dicom_ingest.inspect_bids(src_bids)
        self.assertEqual(plan_from_root["subject_id"], "NNC004")
        plan_from_ses = dicom_ingest.inspect_bids(ses_dir)
        self.assertEqual(plan_from_ses["subject_id"], "NNC004")
        self.assertEqual(plan_from_ses["session_id"], "01")
        self.assertEqual(dicom_ingest.revalidate_plan(plan_good_mask), plan_good_mask)

    def test_uncompressed_nii_compressed_on_stage_and_allow_no_t1w(self):
        conv = self.root / "uncompressed_conv"
        write_nifti_pair(conv, "1_T1w_MPRAGE", (32, 32, 32), {
            "SeriesNumber": 1, "SeriesDescription": "3D SAG T1 MPR",
            "ImageType": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"], "RepetitionTime": 2.25,
        }, compressed=False)
        write_nifti_pair(conv, "2_Rest_fMRI", (32, 32, 20, 80), {
            "SeriesNumber": 2, "SeriesDescription": "Rest_fMRI",
            "RepetitionTime": 0.80, "PhaseEncodingDirection": "j-",
        }, compressed=False)

        plan = dicom_ingest.inspect_raw(conv, subject_id="P020", session_id="01")
        self.assertTrue(plan["can_stage"])
        bundle = dicom_ingest.stage_bids(plan, self.root / "staging", profile_id="patients")
        self.assertTrue(bundle["preflight"]["ok"])
        recipe = run_repo_preprocess_plan(Path(bundle["staging_dir"]), "P020")
        self.assertEqual(recipe["passes"][0]["correction"], "SyN")

        # Removing T1w blocks staging unless allow_no_t1w=True
        t1 = next(s for s in plan["series"] if s["modality"] == "T1w")
        t1["include"] = False
        plan_no_t1 = dicom_ingest.revalidate_plan(plan)
        self.assertFalse(plan_no_t1["can_stage"])
        plan_no_t1["allow_no_t1w"] = True
        plan_allowed = dicom_ingest.revalidate_plan(plan_no_t1)
        self.assertTrue(plan_allowed["can_stage"])


# ---------------------------------------------------------------------------
# 6. Mocked dcm2niix & Zip Archive Safety Tests
# ---------------------------------------------------------------------------


class MockedDcm2niixAndZipTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_find_dcm2niix_explicit_path(self):
        fake_bin = self.root / "fake_dcm2niix"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        self.assertEqual(dicom_ingest.find_dcm2niix(str(fake_bin)), str(fake_bin.resolve()))

    def test_zip_dicom_extraction_and_mocked_dcm2niix_invocation(self):
        # Create a .zip containing a fake .dcm file
        zip_path = self.root / "dicoms.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("study/IM0001.dcm", b"\x00" * 128 + b"DICM" + b"\x00" * 16)

        progress_events: list[tuple[str, float, str]] = []
        captured_cmds: list[list[str]] = []

        def fake_run(cmd, capture_output=True, text=True, check=False):
            captured_cmds.append(list(cmd))
            out_idx = cmd.index("-o") + 1
            out_dir = Path(cmd[out_idx])
            write_nifti_pair(out_dir, "3_3D_SAG_T1_MPR", (64, 64, 64), {
                "SeriesNumber": 3, "SeriesDescription": "3D SAG T1 MPR",
                "ImageType": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"], "RepetitionTime": 2.25,
            })
            write_nifti_pair(out_dir, "4_Rest_fMRI_AP", (64, 64, 36, 120), {
                "SeriesNumber": 4, "SeriesDescription": "Rest_fMRI_AP",
                "RepetitionTime": 0.80, "PhaseEncodingDirection": "j-",
            })
            return subprocess.CompletedProcess(cmd, 0, stdout="Converted 2 series", stderr="")

        with (
            patch.object(dicom_ingest, "find_dcm2niix", return_value="/mock/bin/dcm2niix"),
            patch.object(dicom_ingest.subprocess, "run", side_effect=fake_run),
        ):
            plan = dicom_ingest.inspect_raw(
                zip_path,
                subject_id="P099",
                session_id="01",
                progress_cb=lambda stage, frac, msg: progress_events.append((stage, frac, msg)),
            )

        self.addCleanup(shutil.rmtree, plan["work_dir"])

        self.assertEqual(len(captured_cmds), 1)
        cmd = captured_cmds[0]
        self.assertEqual(cmd[:9], ["/mock/bin/dcm2niix", "-z", "y", "-b", "y", "-ba", "y", "-f", "%s_%p_%d"])
        self.assertTrue(any(stage == "dcm2niix" for stage, _, _ in progress_events))
        self.assertTrue(plan["can_stage"])
        self.assertEqual(len(plan["series"]), 2)
        self.assertEqual({s["modality"] for s in plan["series"]}, {"T1w", "bold_rest"})

    def test_zip_slip_is_rejected(self):
        evil_zip = self.root / "evil.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../../outside.dcm", b"evil")
        with self.assertRaises(ValueError) as ctx:
            dicom_ingest.inspect_raw(evil_zip, subject_id="P001")
        self.assertIn("Zip-slip", str(ctx.exception))


# ---------------------------------------------------------------------------
# 7. Review Fixes Regression Tests
# ---------------------------------------------------------------------------


class ReviewFixesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_allow_no_t1w_followup_staging_preflight_and_strict_checks(self):
        conv = self.root / "followup_ses02"
        beh = self.root / "followup_beh"
        write_nifti_pair(conv, "1_FMAP_AP", (64, 64, 36, 1), {
            "SeriesNumber": 1, "SeriesDescription": "ep2d_se_FMAP_AP",
            "RepetitionTime": 8.0, "PhaseEncodingDirection": "j-",
        })
        write_nifti_pair(conv, "2_FMAP_PA", (64, 64, 36, 1), {
            "SeriesNumber": 2, "SeriesDescription": "ep2d_se_FMAP_PA",
            "RepetitionTime": 8.0, "PhaseEncodingDirection": "j",
        })
        write_nifti_pair(conv, "3_ep2d_bold_reading", (64, 64, 36, 159), {
            "SeriesNumber": 3, "SeriesDescription": "ep2d_bold_task_reading",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-",
            "AcquisitionTime": "11:00:00.000000",
        })
        write_events_pair(
            beh,
            "sub-P030_ses-02_task-readinglocalizer_run-01",
            [(0.0, 18.0, "sentence"), (18.0, 18.0, "nonword")],
            {
                "Subject": "P030", "Session": "02", "TaskName": "readinglocalizer",
                "Run": 1, "Status": "completed",
                "TriggerWallClock": "2026-12-20T11:00:01.000-08:00",
            },
        )

        plan = dicom_ingest.inspect_raw(conv, behavior_path=beh)
        # Explicit Bool field must always be present for Swift Codable
        self.assertIn("allow_no_t1w", plan)
        self.assertIs(plan["allow_no_t1w"], False)
        self.assertFalse(plan["can_stage"])

        # Revalidating a plan dict missing allow_no_t1w must still populate it as bool
        plan_missing_key = dict(plan)
        plan_missing_key.pop("allow_no_t1w", None)
        reval_default = dicom_ingest.revalidate_plan(plan_missing_key)
        self.assertIn("allow_no_t1w", reval_default)
        self.assertIs(reval_default["allow_no_t1w"], False)

        # Enable allow_no_t1w -> revalidate & stage succeeds, skips repo preprocess.py cross-check
        plan["allow_no_t1w"] = True
        plan_ok = confirm(plan, "match-ambiguous")  # a single run cannot be cross-checked
        self.assertTrue(plan_ok["can_stage"])
        self.assertIs(plan_ok["allow_no_t1w"], True)

        with patch.object(
            dicom_ingest,
            "_try_verify_with_repo_preprocess",
            side_effect=AssertionError("repo preprocess.py should be skipped when no local T1w exists"),
        ):
            bundle = dicom_ingest.stage_bids(plan_ok, self.root / "staging", profile_id="patients")

        pf = bundle["preflight"]
        self.assertTrue(pf["ok"], pf)
        self.assertEqual(pf["errors"], [])
        self.assertEqual(len(pf["passes"]), 1)
        self.assertEqual(pf["passes"][0]["correction"], "PEPOLAR")
        self.assertEqual(pf["passes"][0]["anatomy"], "(existing prior-session T1w on PC)")
        self.assertTrue(
            any("No T1w in this session; PC will reuse an existing session's T1w" in w for w in pf["warnings"]),
            pf["warnings"],
        )

        rawdata_dir = Path(bundle["staging_dir"]) / "rawdata"
        # Default preflight_check (allow_no_t1w=False) still rejects missing T1w
        pf_strict = dicom_ingest.preflight_check(rawdata_dir, "P030", allow_no_t1w=False)
        self.assertFalse(pf_strict["ok"])
        self.assertTrue(any("No structural reference" in e for e in pf_strict["errors"]))

        # Even with allow_no_t1w=True, missing events.tsv must fail preflight
        ev_file = rawdata_dir / "sub-P030" / "ses-02" / "func" / "sub-P030_ses-02_task-readinglocalizer_run-01_events.tsv"
        ev_backup = ev_file.read_text(encoding="utf-8")
        ev_file.unlink()
        pf_no_ev = dicom_ingest.preflight_check(rawdata_dir, "P030", allow_no_t1w=True)
        self.assertFalse(pf_no_ev["ok"])
        self.assertTrue(any("Missing events" in e for e in pf_no_ev["errors"]))
        ev_file.write_text(ev_backup, encoding="utf-8")

        # Broken fieldmap linkage must fail preflight even with allow_no_t1w=True
        fmap_pa_json = rawdata_dir / "sub-P030" / "ses-02" / "fmap" / "sub-P030_ses-02_acq-task_dir-PA_epi.json"
        pa_meta = json.loads(fmap_pa_json.read_text(encoding="utf-8"))
        pa_meta["PhaseEncodingDirection"] = "j-"  # same as AP -> broken pair
        fmap_pa_json.write_text(json.dumps(pa_meta), encoding="utf-8")
        pf_bad_fmap = dicom_ingest.preflight_check(rawdata_dir, "P030", allow_no_t1w=True)
        self.assertFalse(pf_bad_fmap["ok"])
        self.assertTrue(any("reversed pair" in e for e in pf_bad_fmap["errors"]))

    def test_revalidate_preserves_manual_run_edits_and_clears_hcprest_on_bold_task(self):
        conv = self.root / "manual_runs_conv"
        beh = self.root / "manual_runs_beh"
        write_nifti_pair(conv, "1_T1w_NORM", (32, 32, 32), {
            "SeriesNumber": 1, "SeriesDescription": "3D SAG T1 MPR",
            "ImageType": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"], "RepetitionTime": 2.25,
        })
        write_nifti_pair(conv, "2_ProdLoc_1", (32, 32, 20, 100), {
            "SeriesNumber": 2, "SeriesDescription": "ep2d_bold_task_ProdLoc",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-",
            "AcquisitionTime": "10:00:00.000000",
        })
        write_nifti_pair(conv, "3_ProdLoc_2", (32, 32, 20, 100), {
            "SeriesNumber": 3, "SeriesDescription": "ep2d_bold_task_ProdLoc",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-",
            "AcquisitionTime": "10:15:00.000000",
        })
        write_nifti_pair(conv, "4_Rest_fMRI", (32, 32, 20, 100), {
            "SeriesNumber": 4, "SeriesDescription": "Rest_fMRI_AP",
            "RepetitionTime": 0.80, "PhaseEncodingDirection": "j-",
            "AcquisitionTime": "10:30:00.000000",
        })
        write_events_pair(
            beh,
            "sub-P040_ses-01_task-production_run-01",
            [(0.0, 16.0, "sprod")],
            {"TaskName": "production", "Run": 1, "TriggerWallClock": "2026-12-20T10:00:01.000-08:00"},
        )
        write_events_pair(
            beh,
            "sub-P040_ses-01_task-production_run-02",
            [(0.0, 16.0, "wprod")],
            {"TaskName": "production", "Run": 2, "TriggerWallClock": "2026-12-20T10:15:01.000-08:00"},
        )

        plan = dicom_ingest.inspect_raw(conv, behavior_path=beh, subject_id="P040", session_id="01")
        self.assertTrue(plan["can_stage"])
        prod_runs = [s for s in plan["series"] if s["task"] == "production"]
        self.assertEqual([s["run"] for s in prod_runs], [1, 2])

        # Step 1: User increments run 1 -> 2 (temporary collision with row 2's run=2)
        prod_runs[0]["run"] = 2
        plan_collide = dicom_ingest.revalidate_plan(plan)
        prod_collide = [s for s in plan_collide["series"] if s["task"] == "production"]
        # Must NOT snap stepper back to [1, 2]!
        self.assertEqual([s["run"] for s in prod_collide], [2, 2])
        self.assertFalse(plan_collide["can_stage"])
        self.assertTrue(any("Duplicate BIDS output path" in e for e in plan_collide["errors"]))

        # Step 2: User increments row 2 from 2 -> 3 -> resolves cleanly to [2, 3]
        prod_collide[1]["run"] = 3
        plan_resolved = dicom_ingest.revalidate_plan(plan_collide)
        prod_resolved = [s for s in plan_resolved["series"] if s["task"] == "production"]
        self.assertEqual([s["run"] for s in prod_resolved], [2, 3])
        self.assertEqual(
            [s["bids_relpath"] for s in prod_resolved],
            [
                "func/sub-P040_ses-01_task-production_run-02_bold.nii.gz",
                "func/sub-P040_ses-01_task-production_run-03_bold.nii.gz",
            ],
        )
        # The logs still say runs 1 and 2, and button presses are looked up by run number
        self.assertEqual(issue_kinds(plan_resolved), ["run-mismatch", "run-mismatch"])
        plan_resolved = confirm(plan_resolved, "run-mismatch")
        self.assertTrue(plan_resolved["can_stage"])
        prod_resolved = [s for s in plan_resolved["series"] if s["task"] == "production"]

        # Step 3: Missing / <=0 run defaults sequentially without overwriting explicit positive run
        prod_resolved[0]["run"] = 0
        plan_fill = dicom_ingest.revalidate_plan(plan_resolved)
        prod_fill = [s for s in plan_fill["series"] if s["task"] == "production"]
        self.assertEqual([s["run"] for s in prod_fill], [1, 3])

        # Step 4: Switching bold_rest -> bold_task clears "hcprest" and emits error/warning
        rest_item = next(s for s in plan_resolved["series"] if s["modality"] == "bold_rest")
        self.assertEqual(rest_item["task"], "hcprest")
        rest_item["modality"] = "bold_task"
        plan_switched = dicom_ingest.revalidate_plan(plan_resolved)
        switched_item = next(s for s in plan_switched["series"] if s["id"] == rest_item["id"])
        self.assertEqual(switched_item["task"], "")
        self.assertEqual(switched_item["bids_relpath"], "")
        self.assertFalse(plan_switched["can_stage"])
        self.assertTrue(any("hcprest" in w for w in switched_item["warnings"]))
        self.assertTrue(any("missing a task name" in e for e in switched_item["errors"]))
        # Revalidating again is idempotent
        self.assertEqual(dicom_ingest.revalidate_plan(plan_switched), plan_switched)
        # Picking a valid task clears the hcprest warning
        switched_item["task"] = "readinglocalizer"
        plan_fixed_task = dicom_ingest.revalidate_plan(plan_switched)
        fixed_item = next(s for s in plan_fixed_task["series"] if s["id"] == rest_item["id"])
        self.assertFalse(any("hcprest" in w for w in fixed_item["warnings"]))

    def test_empty_session_id_auto_detection_in_inspect_bids_and_inspect_raw(self):
        # 1. Pre-BIDS folder with ONLY ses-02
        bids_root = self.root / "bids_ses02"
        sub_dir = bids_root / "sub-NNC005"
        ses02_dir = sub_dir / "ses-02"
        (sub_dir / "sub-NNC005_sessions.tsv").parent.mkdir(parents=True, exist_ok=True)
        (sub_dir / "sub-NNC005_sessions.tsv").write_text(
            "session_id\tacq_time\tresponse_hand\tnote\n"
            "ses-02\t2026-12-18\tright\tfollow-up visit\n",
            encoding="utf-8",
        )
        write_nifti_pair(ses02_dir / "anat", "sub-NNC005_ses-02_T1w", (32, 32, 32), {
            "RepetitionTime": 2.25, "ImageType": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"],
        })
        write_nifti_pair(ses02_dir / "func", "sub-NNC005_ses-02_task-hcprest_run-01_bold", (32, 32, 20, 80), {
            "RepetitionTime": 0.80, "PhaseEncodingDirection": "j-", "TaskName": "hcprest",
        })

        # Dropping sub-NNC005/ses-02 directly with empty session_id=""
        plan_from_ses = dicom_ingest.inspect_bids(ses02_dir, session_id="")
        self.assertEqual(plan_from_ses["subject_id"], "NNC005")
        self.assertEqual(plan_from_ses["session_id"], "02")
        self.assertIn("allow_no_t1w", plan_from_ses)
        self.assertIs(plan_from_ses["allow_no_t1w"], False)
        bold_s = next(s for s in plan_from_ses["series"] if s["modality"] == "bold_rest")
        self.assertEqual(bold_s["bids_relpath"], "func/sub-NNC005_ses-02_task-hcprest_run-01_bold.nii.gz")

        # Dropping sub-NNC005/ containing only ses-02 with empty session_id=""
        plan_from_sub = dicom_ingest.inspect_bids(sub_dir, session_id="")
        self.assertEqual(plan_from_sub["subject_id"], "NNC005")
        self.assertEqual(plan_from_sub["session_id"], "02")
        self.assertEqual(plan_from_sub["acq_date"], "2026-12-18")

        # Dropping sub-NNC005/ses-02 even when ses-01 also exists alongside it
        ses01_dir = sub_dir / "ses-01"
        write_nifti_pair(ses01_dir / "anat", "sub-NNC005_ses-01_T1w", (32, 32, 32), {"RepetitionTime": 2.25})
        plan_from_ses02_multi = dicom_ingest.inspect_bids(ses02_dir, session_id="")
        self.assertEqual(plan_from_ses02_multi["session_id"], "02")

        # 2. inspect_raw with empty session_id="" (and default omitted) uses detected_ses or "01"
        conv = self.root / "raw_ses02_conv"
        beh = self.root / "raw_ses02_beh"
        write_nifti_pair(conv, "1_T1w_NORM", (32, 32, 32), {
            "SeriesNumber": 1, "SeriesDescription": "3D SAG T1 MPR",
            "ImageType": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"], "RepetitionTime": 2.25,
        })
        write_nifti_pair(conv, "2_ep2d_bold_reading", (32, 32, 20, 100), {
            "SeriesNumber": 2, "SeriesDescription": "ep2d_bold_task_reading",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-",
            "AcquisitionTime": "12:00:00.000000",
        })
        write_events_pair(
            beh,
            "sub-NNC005_ses-02_task-readinglocalizer_run-01",
            [(0.0, 18.0, "sentence")],
            {
                "Subject": "NNC005", "Session": "02", "TaskName": "readinglocalizer",
                "Run": 1, "Status": "completed",
                "TriggerWallClock": "2026-12-18T12:00:01.000-08:00",
            },
        )
        raw_plan_empty = dicom_ingest.inspect_raw(conv, behavior_path=beh, subject_id="", session_id="")
        self.assertEqual(raw_plan_empty["subject_id"], "NNC005")
        self.assertEqual(raw_plan_empty["session_id"], "02")

        raw_plan_default = dicom_ingest.inspect_raw(conv, behavior_path=beh)
        self.assertEqual(raw_plan_default["session_id"], "02")

        raw_plan_fallback = dicom_ingest.inspect_raw(conv, subject_id="NNC005", session_id="")
        self.assertEqual(raw_plan_fallback["session_id"], "01")

    def test_bold_missing_phase_encoding_direction_not_linked_to_pepolar(self):
        conv = self.root / "missing_pe_conv"
        beh = self.root / "missing_pe_beh"
        write_nifti_pair(conv, "1_T1w_NORM", (32, 32, 32), {
            "SeriesNumber": 1, "SeriesDescription": "3D SAG T1 MPR",
            "ImageType": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"], "RepetitionTime": 2.25,
        })
        # Valid reversed-PE task fieldmaps (j- / j)
        write_nifti_pair(conv, "2_FMAP_TASK_AP", (32, 32, 20, 1), {
            "SeriesNumber": 2, "SeriesDescription": "ep2d_se_FMAP_AP",
            "RepetitionTime": 8.0, "PhaseEncodingDirection": "j-",
        })
        write_nifti_pair(conv, "3_FMAP_TASK_PA", (32, 32, 20, 1), {
            "SeriesNumber": 3, "SeriesDescription": "ep2d_se_FMAP_PA",
            "RepetitionTime": 8.0, "PhaseEncodingDirection": "j",
        })
        # Valid reversed-PE HCP fieldmaps (j- / j)
        write_nifti_pair(conv, "4_FMAP_HCP_AP", (32, 32, 20, 1), {
            "SeriesNumber": 4, "SeriesDescription": "REST_SE_AP",
            "RepetitionTime": 7.2, "PhaseEncodingDirection": "j-",
        })
        write_nifti_pair(conv, "5_FMAP_HCP_PA", (32, 32, 20, 1), {
            "SeriesNumber": 5, "SeriesDescription": "REST_SE_PA",
            "RepetitionTime": 7.2, "PhaseEncodingDirection": "j",
        })
        # Task BOLD #1 WITH PhaseEncodingDirection -> PEPOLAR
        write_nifti_pair(conv, "6_ep2d_bold_reading_with_pe", (32, 32, 20, 100), {
            "SeriesNumber": 6, "SeriesDescription": "ep2d_bold_task_reading",
            "RepetitionTime": 2.26, "PhaseEncodingDirection": "j-",
            "AcquisitionTime": "14:00:00.000000",
        })
        # Task BOLD #2 WITHOUT PhaseEncodingDirection -> MUST be syn_fallback (NOT pepolar!)
        write_nifti_pair(conv, "7_ep2d_bold_auditory_no_pe", (32, 32, 20, 100), {
            "SeriesNumber": 7, "SeriesDescription": "ep2d_bold_task_auditory",
            "RepetitionTime": 2.26,
            "AcquisitionTime": "14:15:00.000000",
        })
        # Rest BOLD WITHOUT PhaseEncodingDirection -> MUST be syn_fallback (NOT pepolar!)
        write_nifti_pair(conv, "8_Rest_fMRI_no_pe", (32, 32, 20, 100), {
            "SeriesNumber": 8, "SeriesDescription": "Rest_fMRI_AP",
            "RepetitionTime": 0.80,
            "AcquisitionTime": "14:30:00.000000",
        })
        write_events_pair(
            beh,
            "sub-P050_ses-01_task-readinglocalizer_run-01",
            [(0.0, 18.0, "sentence")],
            {"TaskName": "readinglocalizer", "Run": 1, "TriggerWallClock": "2026-12-20T14:00:01.000-08:00"},
        )
        write_events_pair(
            beh,
            "sub-P050_ses-01_task-auditorylocalizer_run-01",
            [(0.0, 18.0, "intact")],
            {"TaskName": "auditorylocalizer", "Run": 1, "TriggerWallClock": "2026-12-20T14:15:01.000-08:00"},
        )

        plan = dicom_ingest.inspect_raw(conv, behavior_path=beh, subject_id="P050", session_id="01")
        self.assertTrue(plan["fmap_summary"]["task_pair_valid"])
        self.assertTrue(plan["fmap_summary"]["hcp_pair_valid"])
        self.assertTrue(plan["can_stage"])

        by_num = {s["series_number"]: s for s in plan["series"]}
        self.assertEqual(by_num[6]["fmap_pairing"], "pepolar")
        self.assertEqual(by_num[7]["fmap_pairing"], "syn_fallback")
        self.assertTrue(
            any("Missing PhaseEncodingDirection in BOLD JSON; falling back to SyN SDC (not linking fieldmaps)" in w
                for w in by_num[7]["warnings"]),
            by_num[7]["warnings"],
        )
        self.assertEqual(by_num[8]["fmap_pairing"], "syn_fallback")
        self.assertTrue(
            any("Missing PhaseEncodingDirection in BOLD JSON; falling back to SyN SDC (not linking fieldmaps)" in w
                for w in by_num[8]["warnings"]),
            by_num[8]["warnings"],
        )

        # Stage and verify IntendedFor & code/preprocess.py plan
        bundle = dicom_ingest.stage_bids(plan, self.root / "staging", profile_id="patients")
        self.assertTrue(bundle["preflight"]["ok"], bundle["preflight"])

        fmap_dir = Path(bundle["staging_dir"]) / "rawdata" / "sub-P050" / "ses-01" / "fmap"
        for task_jf in sorted(fmap_dir.glob("*_acq-task_*_epi.json")):
            meta = json.loads(task_jf.read_text(encoding="utf-8"))
            self.assertEqual(
                meta.get("IntendedFor"),
                ["ses-01/func/sub-P050_ses-01_task-readinglocalizer_run-01_bold.nii.gz"],
            )
        for hcp_jf in sorted(fmap_dir.glob("*_acq-hcp_*_epi.json")):
            meta = json.loads(hcp_jf.read_text(encoding="utf-8"))
            self.assertNotIn("IntendedFor", meta)

        # Cross-check with live code/preprocess.py plan
        recipe = run_repo_preprocess_plan(Path(bundle["staging_dir"]), "P050")
        by_bold = {p["bold"][0]: p["correction"] for p in recipe["passes"]}
        self.assertEqual(
            by_bold["sub-P050/ses-01/func/sub-P050_ses-01_task-readinglocalizer_run-01_bold.nii.gz"],
            "PEPOLAR",
        )
        self.assertEqual(
            by_bold["sub-P050/ses-01/func/sub-P050_ses-01_task-auditorylocalizer_run-01_bold.nii.gz"],
            "SyN",
        )
        self.assertEqual(
            by_bold["sub-P050/ses-01/func/sub-P050_ses-01_task-hcprest_run-01_bold.nii.gz"],
            "SyN",
        )


# ---------------------------------------------------------------------------
# 8. A whole synthetic visit: nine task runs, the Stim-PC clock 350 s ahead, one trigger 9.5 s early
# ---------------------------------------------------------------------------

ALM, EVLAB, PRODLOC = "ep2d_bold_task_ALM", "ep2d_bold_task_EVLAB", "ep2d_bold_task_ProdLoc"
# (task, behavior run, scanner name, seconds after the previous scan started, trigger jitter in s)
VISIT = [
    ("almsemanticvisual", 1, ALM, 0.0, 0.1),
    ("readinglocalizer", 1, EVLAB, 412.4, -0.3),
    ("auditorylocalizer", 1, EVLAB, 437.1, 0.45),
    ("production", 1, PRODLOC, 405.8, 0.0),
    ("almrhymevisual", 1, ALM, 428.6, -0.2),
    ("readinglocalizer", 2, EVLAB, 400.9, 0.35),
    ("auditorylocalizer", 2, EVLAB, 433.3, -0.45),
    ("almsentencecompletion", 1, ALM, 418.0, 0.25),
    ("production", 2, PRODLOC, 421.7, -0.1),
]
EARLY_RUN = 6
FIRST_SCAN_S = 14 * 3600 + 45 * 60 + 7.8675
PC_AHEAD_S = 350.0
SCAN_STARTS = [FIRST_SCAN_S + sum(gap for _, _, _, gap, _ in VISIT[: i + 1]) for i in range(len(VISIT))]


def clock(seconds: float, *, padded: bool = False) -> str:
    """Time of day as dcm2niix writes it ('14:45:7.867500'), or zero-padded for ISO timestamps."""
    h, m, s = int(seconds // 3600), int(seconds % 3600 // 60), seconds % 60
    return f"{h:02d}:{m:02d}:{s:09.6f}" if padded else f"{h}:{m}:{s:.6f}"


def log_name(i: int, sub: str = "P050", ses: str = "01") -> str:
    return f"sub-{sub}_ses-{ses}_task-{VISIT[i][0]}_run-{VISIT[i][1]:02d}"


def write_visit_scans(folder: Path, runs=range(len(VISIT)), *, times: bool = True, **meta) -> None:
    """T1w plus one task BOLD per run; series 10 + i holds VISIT[i]."""
    write_nifti_pair(folder, "1_T1w", (32, 32, 32), {
        "SeriesNumber": 1, "SeriesDescription": "3D SAG T1 MPR", "RepetitionTime": 2.25,
        "ImageType": ["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"], **meta,
    }, voxel_sizes=(1.0, 1.0, 1.0))
    for i in runs:
        write_nifti_pair(folder, f"{10 + i}_{VISIT[i][2]}", (64, 64, 36, 170), {
            "SeriesNumber": 10 + i, "SeriesDescription": VISIT[i][2], "RepetitionTime": 2.26,
            "PhaseEncodingDirection": "j-", **({"AcquisitionTime": clock(SCAN_STARTS[i])} if times else {}), **meta,
        })


def write_visit_logs(
    folder: Path, runs=range(len(VISIT)), *, early: int = EARLY_RUN, sub="P050", ses="01", day="2026-12-20", **extra
) -> None:
    for i in runs:
        task, run, _, _, jitter = VISIT[i]
        trigger = SCAN_STARTS[i] + PC_AHEAD_S + jitter - (9.5 if i == early else 0.0)
        meta = {
            "Subject": sub, "Session": ses, "TaskName": task, "Run": run, "Status": "completed",
            "TriggerWallClock": f"{day}T{clock(trigger, padded=True)}", "OnsetShiftAdded_s": 0.0, **extra,
        }
        rows = [(20.0, 18.0, f"cond{i}"), (60.0, 18.0, "fixation"), (300.0 + i, 18.0, "last")]
        write_events_pair(folder, log_name(i, sub, ses), rows, {k: v for k, v in meta.items() if v is not None})


def assigned(plan: dict) -> dict[int, str]:
    """{index into VISIT: name of the events file given to that scan ('' if none)}."""
    return {
        s["series_number"] - 10: Path(s["matched_events_tsv"]).name.removesuffix("_events.tsv")
        for s in plan["series"]
        if s["modality"] == "bold_task"
    }


def by_number(plan: dict) -> dict[int, dict]:
    return {s["series_number"]: s for s in plan["series"]}


class WholeVisitMatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.scans = Path(tmp.name) / "scans"
        write_visit_scans(cls.scans)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _inspect(self, name: str, runs=range(len(VISIT)), scans: Path | None = None, **kwargs) -> dict:
        write_visit_logs(self.root / name, runs, **kwargs)
        return dicom_ingest.inspect_raw(
            scans or self.scans, behavior_path=self.root / name, subject_id="P050", session_id="01"
        )

    def test_complete_visit_matches_every_run_and_flags_the_early_trigger(self):
        plan = self._inspect("all")
        self.assertEqual(assigned(plan), {i: log_name(i) for i in range(9)})
        self.assertAlmostEqual(plan["clock_offset_s"], PC_AHEAD_S, delta=0.5)
        for i in range(9):
            s = by_number(plan)[10 + i]
            self.assertEqual((s["task"], s["run"], s["behavior_run"]), (VISIT[i][0], VISIT[i][1], VISIT[i][1]))
            self.assertEqual(s["match_confidence"], "clock" if i == EARLY_RUN else "exact")
        early = by_number(plan)[10 + EARLY_RUN]
        self.assertAlmostEqual(early["clock_residual_signed_s"], -9.95, delta=0.5)
        self.assertEqual(early["clock_residual_s"], abs(early["clock_residual_signed_s"]))
        self.assertEqual(issue_kinds(plan), ["clock-residual"])
        issue = next(i for i in plan["issues"] if i["severity"] == "error")
        self.assertEqual((issue["series_id"], issue["overridable"]), (early["id"], True))
        self.assertFalse(plan["can_stage"])
        self.assertTrue(confirm(plan, "clock-residual")["can_stage"])

    def test_no_omission_of_one_or_two_logs_gives_a_scan_another_scans_events(self):
        for lost in [c for n in (1, 2) for c in itertools.combinations(range(9), n)]:
            with self.subTest(lost=lost):
                kept = [i for i in range(9) if i not in lost]
                plan = self._inspect("lost_" + "_".join(map(str, lost)), kept)
                self.assertEqual(assigned(plan), {i: log_name(i) if i in kept else "" for i in range(9)})
                missing = [i for i in plan["issues"] if i["id"].startswith("events-missing:")]
                numbers = {s["id"]: s["series_number"] - 10 for s in plan["series"]}
                self.assertEqual(sorted(numbers[i["series_id"]] for i in missing), list(lost))
                self.assertFalse(any(i["overridable"] for i in missing))
                for i, issue in zip(lost, missing):
                    self.assertIn(f"Series {10 + i} ", issue["message"])
                    self.assertIn(clock(SCAN_STARTS[i] + PC_AHEAD_S, padded=True)[:5], issue["message"])
                others = {numbers[i["series_id"]] for i in plan["issues"] if i["severity"] == "error"} - set(lost)
                self.assertLessEqual(others, {EARLY_RUN})

    def test_any_early_run_and_any_lost_log_or_scan(self):
        """The same for each run being the early one, and with a scan left out as well as a log."""
        write_visit_logs(self.root / "logs", early=-1)
        logs = dicom_ingest.parse_behavior_folder(self.root / "logs")["behavior_runs"]
        order = {Path(b["events_tsv"]).name.removesuffix("_events.tsv"): b for b in logs}
        scans = [dicom_ingest._classify_single_series(*p) for p in dicom_ingest._find_nifti_json_pairs(self.scans)]
        scans = sorted((s for s in scans if s["modality"] == "bold_task"), key=lambda s: s["series_number"])
        for early in range(9):
            for no_log, no_scan in itertools.product(range(-1, 9), repeat=2):
                with self.subTest(early=early, no_log=no_log, no_scan=no_scan):
                    runs = []
                    for i in (i for i in range(9) if i != no_log):
                        run = dict(order[log_name(i)])
                        if i == early:
                            t = SCAN_STARTS[i] + PC_AHEAD_S - 9.5
                            run["trigger_wallclock"] = f"2026-12-20T{clock(t, padded=True)}"
                        runs.append(run)
                    left = [dict(s, warnings=[]) for i, s in enumerate(scans) if i != no_scan]
                    offset = dicom_ingest._match_bold_to_behavior(left, runs)
                    self.assertAlmostEqual(offset, PC_AHEAD_S, delta=0.5)
                    self.assertEqual(
                        assigned({"series": left}),
                        {i: "" if i == no_log else log_name(i) for i in range(9) if i != no_scan},
                    )

    def test_as_many_early_as_other_runs_is_a_question_without_a_correction(self):
        """Nothing says which half of the runs is off, so neither is called exact or offered a shift."""
        for runs, early in (((1, 3), (3,)), ((0, 3), (0,)), ((1, 3, 4, 6), (3, 6))):
            with self.subTest(runs=runs, early=early):
                name = "tie_" + "_".join(map(str, runs + early))
                for i in early:
                    write_visit_logs(self.root / name, [i], early=i)
                write_visit_scans(self.root / f"{name}_scans", runs)
                plan = self._inspect(name, set(runs) - set(early), scans=self.root / f"{name}_scans")
                self.assertEqual(assigned(plan), {i: log_name(i) for i in runs})
                tie = next(i for i in plan["issues"] if i["id"].startswith("clock-tie:"))
                self.assertEqual((tie["severity"], tie["overridable"], tie["series_id"]), ("error", True, ""))
                self.assertIn("Two groups of runs disagree by ", tie["message"])
                for i in runs:
                    self.assertIn(f"Series {10 + i} ", tie["message"])
                    s = by_number(plan)[10 + i]
                    self.assertNotEqual(s["match_confidence"], "exact")
                    self.assertIsNone(s["clock_residual_signed_s"])
                self.assertFalse({"clock-residual", "clock-mismatch"} & set(issue_kinds(plan)))
                self.assertFalse(plan["can_stage"])
                self.assertTrue(confirm(plan, "clock-tie", "match-ambiguous")["can_stage"])

    def _equally_spaced(self) -> dict:
        """Four ALM runs exactly 420 s apart with the first log lost."""
        tasks = ["almsemanticvisual", "almrhymevisual", "almsentencecompletion", "almwordgeneration"]
        for i, task in enumerate(tasks):
            start = FIRST_SCAN_S + 420.0 * i
            write_nifti_pair(self.root / "scans", f"{10 + i}_ALM", (64, 64, 36, 170), {
                "SeriesNumber": 10 + i, "SeriesDescription": ALM, "RepetitionTime": 2.26,
                "PhaseEncodingDirection": "j-", "AcquisitionTime": clock(start),
            })
            if i:
                write_events_pair(self.root / "logs", f"sub-P050_ses-01_task-{task}_run-01", [(0.0, 20.0, "a")], {
                    "TaskName": task, "Run": 1,
                    "TriggerWallClock": f"2026-12-20T{clock(start - 650.0, padded=True)}",
                })
        return dicom_ingest.inspect_raw(self.root / "scans", self.root / "logs", subject_id="P050", session_id="01")

    def test_the_clock_offset_follows_logs_assigned_by_hand(self):
        """The offset is -650 s, but the matcher prefers the smaller -230 s and gives each log to the scan before its own."""
        plan = self._equally_spaced()
        logs = {b["task"]: b for b in plan["behavior_runs"]}
        self.assertAlmostEqual(plan["clock_offset_s"], -230.0, delta=0.1)
        plan["allow_no_t1w"] = True
        by_number(plan)[10]["include"] = False
        for number, task in ((11, "almrhymevisual"), (12, "almsentencecompletion"), (13, "almwordgeneration")):
            s, b = by_number(plan)[number], logs[task]
            s.update(matched_events_tsv=b["events_tsv"], matched_events_json=b["events_json"], task=task, run=1)
            s["match_confidence"] = "manual"
            plan = dicom_ingest.revalidate_plan(plan)
        self.assertAlmostEqual(plan["clock_offset_s"], -650.0, delta=0.1)
        self.assertTrue(plan["can_stage"], plan["errors"])
        self.assertIn("clock-offset", issue_kinds(plan, severity="warning"))

    def test_equal_spacing_is_ambiguous_instead_of_shifted_by_one(self):
        """Two offsets explain the three logs that are left."""
        plan = self._equally_spaced()
        given = [s for s in plan["series"] if s["matched_events_tsv"]]
        self.assertEqual({s["match_confidence"] for s in given}, {"ambiguous"})
        self.assertEqual(issue_kinds(plan).count("match-ambiguous"), len(given))
        self.assertTrue(all(i["overridable"] for i in plan["issues"] if i["id"].startswith("match-ambiguous")))
        self.assertIn("events-missing", issue_kinds(plan))
        self.assertNotIn("trigger time near", " ".join(plan["errors"]), "the wrong offset would point to the wrong log")

    def test_one_pair_is_no_exact_evidence(self):
        plan = self._inspect("one", [3])
        self.assertEqual(by_number(plan)[13]["match_confidence"], "ambiguous")
        self.assertIn("match-ambiguous", issue_kinds(plan))

    def test_aborted_run_and_its_short_scan_confirm_the_clock_offset(self):
        """One completed run, plus an aborted one whose scan was stopped: two pairs that agree."""
        write_visit_scans(self.root / "scans", [3])
        write_nifti_pair(self.root / "scans", "9_short", (64, 64, 36, 20), {
            "SeriesNumber": 9, "SeriesDescription": PRODLOC, "RepetitionTime": 2.26,
            "PhaseEncodingDirection": "j-", "AcquisitionTime": clock(SCAN_STARTS[3] - 200.0),
        })
        write_events_pair(self.root / "one" / "aborted", log_name(3) + "_attempt-1", [(20.0, 18.0, "a")], {
            "Subject": "P050", "TaskName": "production", "Run": 1,
            "TriggerWallClock": f"2026-12-20T{clock(SCAN_STARTS[3] - 200.0 + PC_AHEAD_S, padded=True)}",
        })
        plan = self._inspect("one", [3], scans=self.root / "scans")
        self.assertEqual(by_number(plan)[13]["match_confidence"], "exact")
        self.assertEqual(by_number(plan)[9]["matched_events_tsv"], "")
        self.assertTrue(plan["can_stage"], plan["errors"])

        # A scan that was long enough to be kept is not asked for a log that will never come
        by_number(plan)[9]["include"] = True
        plan = dicom_ingest.revalidate_plan(plan)
        message = next(i["message"] for i in plan["issues"] if i["id"].startswith("events-missing:"))
        self.assertIn(f"aborted during this scan (aborted/{log_name(3)}_attempt-1_events.tsv). Exclude this scan.", message)
        self.assertNotIn("assign events", message)

    def test_a_visit_past_midnight_is_one_visit(self):
        """The first three runs start before midnight and the rest after it; the scanner may keep the first date."""
        shift = 86400 - SCAN_STARTS[3] + 100.0
        for name, scan_day in (("scanner_changes_date", 21), ("scanner_keeps_date", 20)):
            with self.subTest(name):
                scans, logs = self.root / f"{name}_scans", self.root / name
                write_visit_scans(scans, AcquisitionDate="2026-12-20")
                write_visit_logs(logs, early=-1)
                for i in range(9):
                    scan, log = next(scans.glob(f"{10 + i}_*.json")), logs / f"{log_name(i)}_events.json"
                    at = SCAN_STARTS[i] + shift
                    meta = {"AcquisitionTime": clock(at % 86400), "AcquisitionDate": f"2026-12-{20 if at < 86400 else scan_day}"}
                    scan.write_text(json.dumps({**json.loads(scan.read_text()), **meta}))
                    trigger = at + PC_AHEAD_S
                    stamp = f"2026-12-{20 if trigger < 86400 else 21}T{clock(trigger % 86400, padded=True)}"
                    log.write_text(json.dumps({**json.loads(log.read_text()), "TriggerWallClock": stamp}))
                plan = dicom_ingest.inspect_raw(scans, logs, subject_id="P050", session_id="01")
                self.assertEqual(assigned(plan), {i: log_name(i) for i in range(9)})
                self.assertEqual((plan["errors"], plan["can_stage"]), ([], True))
                self.assertFalse([w for w in plan["warnings"] if "2026-12-2" in w or "visit" in w], plan["warnings"])

    def test_order_fallback_uses_trigger_order_within_a_task_family_and_must_be_confirmed(self):
        """Scans without times. By file name 'almrhyme' and 'auditory' would come before 'almsemantic'."""
        write_visit_scans(self.root / "scans", times=False)
        plan = self._inspect("logs", scans=self.root / "scans")
        self.assertEqual(assigned(plan), {i: log_name(i) for i in range(9)})
        self.assertEqual({s["match_confidence"] for s in plan["series"] if s["modality"] == "bold_task"}, {"order"})
        self.assertEqual(issue_kinds(plan), ["match-order"] * 9)
        self.assertFalse(plan["can_stage"])
        self.assertTrue(confirm(plan, "match-order")["can_stage"])

    def test_order_fallback_stops_when_a_log_is_missing(self):
        write_visit_scans(self.root / "scans", times=False)
        for lost in range(9):
            with self.subTest(lost=lost):
                kept = [i for i in range(9) if i != lost]
                plan = self._inspect(f"lost_{lost}", kept, scans=self.root / "scans")
                for i, name in assigned(plan).items():
                    # The other scans of the lost log's family cannot be told apart either
                    self.assertEqual(name, "" if VISIT[i][2] == VISIT[lost][2] else log_name(i))

    def test_logs_without_trigger_times_are_placed_by_session_log_order(self):
        """Triggers of the ALM runs were not recorded, but the session log lists the runs in order."""
        alm = [i for i in range(9) if VISIT[i][2] == ALM]
        beh = self.root / "logs"
        write_visit_logs(beh, [i for i in range(9) if i not in alm])
        write_visit_logs(beh, alm, TriggerWallClock=None)
        lines = ["subject\tsession\ttask\trun\tstatus\ttrigger_wallclock"]
        lines += [f"P050\t01\t{VISIT[i][0]}\t{VISIT[i][1]}\tcompleted\t" for i in range(9)]
        (beh / "P050_session_log.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        plan = dicom_ingest.inspect_raw(self.scans, beh, subject_id="P050", session_id="01")
        self.assertEqual(assigned(plan), {i: log_name(i) for i in range(9)})
        for i in range(9):
            confidence = by_number(plan)[10 + i]["match_confidence"]
            self.assertEqual(confidence, "order" if i in alm else "clock" if i == EARLY_RUN else "exact")

        # Without the session log nothing says which ALM task ran when
        (beh / "P050_session_log.tsv").unlink()
        plan = dicom_ingest.inspect_raw(self.scans, beh, subject_id="P050", session_id="01")
        self.assertEqual({assigned(plan)[i] for i in alm}, {""})

    def test_unreadable_times_are_reported(self):
        write_visit_scans(self.root / "scans", [3], AcquisitionTime="about noon")
        write_visit_logs(self.root / "logs", [3], TriggerWallClock="2026-12-20 quarter past")
        plan = dicom_ingest.inspect_raw(self.root / "scans", self.root / "logs", subject_id="P050", session_id="01")
        self.assertTrue(any("'about noon' could not be read" in w for w in plan["warnings"]), plan["warnings"])
        self.assertTrue(any("quarter past" in w for w in plan["warnings"]), plan["warnings"])

    def test_time_formats(self):
        for text, seconds in {
            "14:45:7.867500": 53107.8675, "9:5:3": 32703.0, "144507.867500": 53107.8675, "090503": 32703.0,
            "14:45:07.8675": 53107.8675, "": None, "24:00:00": None, "14:61:00": None, "1445": None, "noon": None,
        }.items():
            with self.subTest(text=text):
                self.assertEqual(dicom_ingest._parse_hms_seconds(text), seconds)

    def test_task_hints_keep_the_families_apart(self):
        for name, tasks in {
            ALM: {"almsemanticvisual", "almrhymevisual", "almsentencecompletion", "almwordgeneration"},
            EVLAB: {"readinglocalizer", "auditorylocalizer"},
            PRODLOC: {"production"},
            "ep2d_bold_task": set(),
        }.items():
            with self.subTest(name=name):
                self.assertEqual(dicom_ingest._infer_task_hints(name, name), tasks)


class EventChecksTests(unittest.TestCase):
    """Problems with who, when, and which events, on a visit that matches cleanly."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write_visit_scans(self.root / "scans", [1, 2, 3], AcquisitionDate="2026-12-20")

    def _inspect(self, *, subject_id="P050", session_id="01", **kwargs) -> dict:
        write_visit_logs(self.root / "logs", [1, 2, 3], **kwargs)
        return dicom_ingest.inspect_raw(
            self.root / "scans", self.root / "logs", subject_id=subject_id, session_id=session_id
        )

    def _overwrite_events(self, i: int, rows: list[tuple]) -> None:
        text = "onset\tduration\ttrial_type\n" + "".join(f"{o}\t{d}\t{t}\n" for o, d, t in rows)
        (self.root / "logs" / f"{log_name(i)}_events.tsv").write_text(text, encoding="utf-8")

    def _assert_overridable(self, plan: dict, kind: str) -> None:
        self.assertEqual(set(issue_kinds(plan)), {kind}, plan["errors"])
        self.assertFalse(plan["can_stage"])
        accepted = confirm(plan, kind)
        self.assertTrue(accepted["can_stage"], accepted["errors"])
        self.assertEqual(accepted["errors"], [])
        self.assertTrue(all(i["confirmed"] for i in accepted["issues"] if i["severity"] == "error"))

    def _assert_final(self, plan: dict, kind: str) -> None:
        self.assertIn(kind, issue_kinds(plan))
        self.assertFalse(confirm(plan, kind)["can_stage"])

    def test_clean_visit_has_no_errors(self):
        plan = self._inspect()
        self.assertTrue(plan["can_stage"], plan["errors"])
        self.assertEqual(
            (plan["behavior_subject_id"], plan["behavior_session_id"], plan["behavior_date"], plan["scan_date"]),
            ("P050", "01", "2026-12-20", "2026-12-20"),
        )

    def test_logs_of_another_person_session_or_day(self):
        self._assert_overridable(self._inspect(subject_id="P051"), "behavior-subject")
        self._assert_overridable(self._inspect(session_id="02"), "behavior-session")
        self._assert_overridable(self._inspect(day="2026-12-13"), "behavior-date")

    def test_confirmation_lapses_when_the_facts_change(self):
        accepted = confirm(self._inspect(subject_id="P051"), "behavior-subject")
        self.assertTrue(accepted["can_stage"])
        self.assertTrue(dicom_ingest.revalidate_plan(accepted)["can_stage"])
        self.assertFalse(dicom_ingest.revalidate_plan({**accepted, "subject_id": "P052"})["can_stage"])

    def test_same_events_on_two_scans(self):
        plan = self._inspect()
        first, second = by_number(plan)[11], by_number(plan)[12]
        second["matched_events_tsv"], second["match_confidence"] = first["matched_events_tsv"], "manual"
        self._assert_final(dicom_ingest.revalidate_plan(plan), "events-duplicate")

    def test_two_logs_of_one_run_need_a_choice_when_they_differ(self):
        write_visit_logs(self.root / "logs" / "backup", [2])
        plan = self._inspect()
        self.assertTrue(plan["can_stage"], plan["errors"])
        self.assertFalse(any("not matched" in w for w in plan["warnings"]), "a plain copy needs no word")

        copy = self.root / "logs" / "backup" / f"{log_name(2)}_events.tsv"
        copy.write_text(copy.read_text().replace("20.0\t", "21.0\t"))
        plan = self._inspect()
        for name in (f"{log_name(2)}_events.tsv", f"backup/{log_name(2)}_events.tsv"):
            self.assertIn(f" {name} ", plan["errors"][0])
        self._assert_overridable(plan, "log-versions")

        # The answer holds for these two files as they are, and for the one that is used
        accepted = confirm(plan, "log-versions")
        used = by_number(accepted)[12]
        other = next(b for b in accepted["behavior_runs"] if b["task"] == used["task"] and not b["matched_series_id"])
        used.update(
            matched_events_tsv=other["events_tsv"], matched_events_json=other["events_json"], match_confidence="manual"
        )
        self.assertFalse(dicom_ingest.revalidate_plan(accepted)["can_stage"])

    def test_events_of_another_task(self):
        plan = self._inspect()
        reading, production = by_number(plan)[11], by_number(plan)[13]
        keys = ("matched_events_tsv", "matched_events_json", "task")
        mine, theirs = [reading[k] for k in keys], [production[k] for k in keys]
        reading.update(zip(keys, theirs))
        production.update(zip(keys, mine))
        swapped = dicom_ingest.revalidate_plan(plan)
        self.assertEqual(issue_kinds(swapped), ["clock-tie", "task-mismatch", "task-mismatch"])
        self.assertIsNone(swapped["clock_offset_s"], "no two of the three runs agree any more")
        self.assertFalse(swapped["can_stage"])

    def test_empty_events_file(self):
        self._inspect()
        for rows in ([], [("n/a", 18.0, "a")]):
            with self.subTest(rows=rows):
                self._overwrite_events(2, rows)
                plan = dicom_ingest.inspect_raw(
                    self.root / "scans", self.root / "logs", subject_id="P050", session_id="01"
                )
                self._assert_final(plan, "events-empty")

    def test_events_that_outlast_the_scan(self):
        plan = self._inspect()  # each scan lasts 384.2 s
        self._overwrite_events(2, [(0.0, 18.0, "a"), (385.0, 18.0, "b"), (403.0, 60.0, "fixation")])
        self.assertTrue(dicom_ingest.revalidate_plan(plan)["can_stage"], "one block over, plus rest, is normal")
        self._overwrite_events(2, [(0.0, 18.0, "a"), (430.0, 18.0, "b")])
        self._assert_overridable(dicom_ingest.revalidate_plan(plan), "events-overrun")

    def test_staged_run_differs_from_the_logged_run(self):
        plan = self._inspect()
        by_number(plan)[12]["run"] = 2
        self._assert_overridable(dicom_ingest.revalidate_plan(plan), "run-mismatch")

    def test_run_number_comes_from_the_log(self):
        """Only the second reading run was scanned: it stays run 2, where motor_events.py finds its presses."""
        write_visit_scans(self.root / "second", [3, 5, 8])
        write_visit_logs(self.root / "logs2", [3, 5, 8])
        (self.root / "logs2" / "kan_langloc_P050_fmri_run2_set1_data.mat").write_bytes(b"run 2")
        plan = dicom_ingest.inspect_raw(self.root / "second", self.root / "logs2", subject_id="P050", session_id="01")
        reading = by_number(plan)[15]
        self.assertEqual((reading["run"], reading["behavior_run"]), (2, 2))
        bundle = dicom_ingest.stage_bids(plan, self.root / "staging")
        raw = Path(bundle["staging_dir"]) / "rawdata"
        self.assertTrue(
            (raw / "sub-P050" / "ses-01" / "func" / "sub-P050_ses-01_task-readinglocalizer_run-02_events.tsv").is_file()
        )
        func = raw / "sourcedata" / "sub-P050" / "ses-01" / "behavior" / "func"
        self.assertEqual([p.read_bytes() for p in func.glob("kan_langloc_*_fmri_run2_set*_data.mat")], [b"run 2"])

    def test_session_comes_from_the_matched_logs(self):
        """A stick with both visits on it and no session typed: the logs that fit the scans decide."""
        write_visit_logs(self.root / "logs", [0, 1, 2, 3], ses="01", day="2026-11-02")
        write_visit_logs(self.root / "logs", [1, 2, 3], ses="02")
        plan = dicom_ingest.inspect_raw(self.root / "scans", self.root / "logs", subject_id="P050")
        self.assertEqual((plan["session_id"], plan["behavior_session_id"]), ("02", "02"))
        self.assertEqual(assigned(plan), {i: log_name(i, ses="02") for i in (1, 2, 3)})
        self.assertTrue(plan["can_stage"], plan["errors"])
        self.assertTrue(any("another visit" in w for w in plan["warnings"]), plan["warnings"])

    def test_unknown_session_is_said_out_loud(self):
        write_visit_logs(self.root / "logs", [1, 2, 3], Session=None)
        for p in list((self.root / "logs").iterdir()):
            p.rename(p.with_name(p.name.replace("_ses-01", "")))
        plan = dicom_ingest.inspect_raw(self.root / "scans", self.root / "logs", subject_id="P050")
        self.assertEqual(plan["session_id"], "01")
        self.assertTrue(any("ses-01 was filled in" in w for w in plan["warnings"]), plan["warnings"])

    def test_plan_survives_the_app_and_revalidation(self):
        """The app decodes contract keys only, so nothing else may matter, and checking twice changes nothing."""
        write_visit_logs(self.root / "logs", [1, 2, 3], early=2)
        plan = dicom_ingest.inspect_raw(self.root / "scans", self.root / "logs", subject_id="P050", session_id="01")
        self.assertEqual(issue_kinds(plan), ["clock-residual"])
        for s in plan["series"]:
            self.assertFalse([k for k in s if k.startswith("_")])
        again = dicom_ingest.revalidate_plan(json.loads(json.dumps(plan)))
        self.assertEqual(again, plan)
        accepted = confirm(plan, "clock-residual")
        self.assertEqual(dicom_ingest.revalidate_plan(accepted), accepted)
        for issue in plan["issues"]:
            self.assertEqual(
                sorted(issue), ["confirmed", "id", "message", "overridable", "series_id", "severity"]
            )
            self.assertIn(issue["severity"], ("error", "warning"))
        self.assertEqual(plan["errors"], [i["message"] for i in plan["issues"] if i["severity"] == "error"])
        self.assertLessEqual(
            {"clock_residual_signed_s", "apply_onset_correction", "behavior_run"}, set(plan["series"][0])
        )

    def test_windows_text_files(self):
        """Stim-PC files with a byte-order mark or in cp1252 read and stage like any other."""
        self._inspect()
        tsv = self.root / "logs" / f"{log_name(1)}_events.tsv"
        tsv.write_bytes(b"\xef\xbb\xbf" + tsv.read_bytes())
        sidecar = tsv.with_suffix(".json")
        sidecar.write_bytes(sidecar.read_bytes().replace(b'"Status"', b'"Note": "caf\xe9", "Status"'))
        plan = dicom_ingest.inspect_raw(self.root / "scans", self.root / "logs", subject_id="P050", session_id="01")
        self.assertTrue(plan["can_stage"], plan["errors"])
        bundle = dicom_ingest.stage_bids(plan, self.root / "staging")
        staged = next(Path(bundle["staging_dir"]).rglob("*task-readinglocalizer_run-01_events.tsv"))
        self.assertTrue(staged.read_bytes().startswith(b"onset\t"))
        self.assertEqual(json.loads(staged.with_suffix(".json").read_text(encoding="utf-8"))["Note"], "café")


class OnsetCorrectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write_visit_scans(self.root / "scans", [2, 3, 6])

    def _stage(self, **extra) -> tuple[Path, float]:
        write_visit_logs(self.root / "logs", [2, 3, 6], **extra)
        plan = dicom_ingest.inspect_raw(self.root / "scans", self.root / "logs", subject_id="P050", session_id="01")
        early = by_number(plan)[10 + EARLY_RUN]
        early["apply_onset_correction"] = True
        plan = dicom_ingest.revalidate_plan(plan)
        self.assertTrue(plan["can_stage"], plan["errors"])
        bundle = dicom_ingest.stage_bids(plan, self.root / "staging")
        self.assertTrue(bundle["preflight"]["ok"], bundle["preflight"])
        self.assertTrue(any("onsets moved by" in w for w in bundle["preflight"]["warnings"]))
        return Path(bundle["staging_dir"]), by_number(plan)[10 + EARLY_RUN]["clock_residual_signed_s"]

    @staticmethod
    def _onsets(path: Path) -> list[float]:
        with path.open(newline="") as f:
            return [float(r["onset"]) for r in csv.DictReader(f, delimiter="\t")]

    def test_correction_moves_onsets_and_survives_shift_events(self):
        for number, extra in enumerate(({}, {"OnsetShiftAdded_s": 2.26})):
            with self.subTest(**extra):
                staged, shift = self._stage(**extra)
                self.assertAlmostEqual(shift, -9.5, delta=1.0)
                func = staged / "rawdata" / "sub-P050" / "ses-01" / "func"
                logged = self._onsets(self.root / "logs" / f"{log_name(EARLY_RUN)}_events.tsv")
                corrected = self._onsets(func / f"{log_name(EARLY_RUN)}_events.tsv")
                moved = [round(a - b, 3) for a, b in zip(corrected, logged)]
                self.assertEqual(moved, [round(shift, 3)] * len(logged))
                meta = json.loads((func / f"{log_name(EARLY_RUN)}_events.json").read_text())
                self.assertAlmostEqual(meta["AlignmentCorrection_s"], shift, places=3)
                self.assertIn("already include AlignmentCorrection_s", meta["AlignmentCorrectionNote"])
                self.assertEqual(meta["OnsetShiftAdded_s"], extra.get("OnsetShiftAdded_s", 0.0))
                other = json.loads((func / f"{log_name(3)}_events.json").read_text())
                self.assertNotIn("AlignmentCorrection_s", other)

                out = self.root / f"shifted_{number}"
                subprocess.run(
                    [sys.executable, str(REPO_ROOT / "code" / "shift_events.py"), str(staged / "rawdata"), str(out)],
                    check=True, capture_output=True, text=True,
                )
                final = self._onsets(out / "sub-P050" / "ses-01" / "func" / f"{log_name(EARLY_RUN)}_events.tsv")
                undone = extra.get("OnsetShiftAdded_s", 0.0)
                for onset, raw in zip(final, logged):
                    self.assertAlmostEqual(onset, raw - undone + shift, places=3)

    def test_an_earlier_correction_is_not_made_twice(self):
        """Re-importing a corrected dataset: the onsets already include AlignmentCorrection_s."""
        staged, _ = self._stage()
        plan = dicom_ingest.inspect_bids(staged / "rawdata", subject_id="P050")
        self.assertTrue(plan["can_stage"], plan["errors"])
        early = next(s for s in plan["series"] if s["task"] == "auditorylocalizer" and s["run"] == 2)
        self.assertLess(early["clock_residual_s"], 1.0)


# ---------------------------------------------------------------------------
# 9. Fieldmap links, checked with code/preprocess.py plan
# ---------------------------------------------------------------------------

TASK_EPI = {"RepetitionTime": 2.26, "TotalReadoutTime": 0.05}
REST_EPI = {"RepetitionTime": 0.8, "TotalReadoutTime": 0.06, "MultibandAccelerationFactor": 8}


class FieldmapLinkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.number = 0
        self._scan("3D SAG T1 MPR", (32, 32, 32), ImageType=["ORIGINAL", "PRIMARY", "M", "NORM", "DIS2D"])

    def _scan(self, name: str, dims=(64, 64, 36, 1), pe: str = "", at: float = 0.0, **meta) -> int:
        self.number += 1
        write_nifti_pair(self.root / "scans", f"{self.number}_scan", dims, {
            "SeriesNumber": self.number, "SeriesDescription": name,
            **({"PhaseEncodingDirection": pe} if pe else {}), **({"AcquisitionTime": clock(at)} if at else {}), **meta,
        })
        return self.number

    def _pair(self, name: str, at: float, dims=(64, 64, 36, 1), **meta) -> list[int]:
        meta = {"RepetitionTime": 8.0, "TotalReadoutTime": 0.05, **meta}
        return [self._scan(f"{name}_AP", dims, "j-", at, **meta), self._scan(f"{name}_PA", dims, "j", at + 20, **meta)]

    def _rest(self, at: float, **meta) -> int:
        return self._scan("Rest_fMRI_AP", (104, 104, 72, 488), "j-", at, **{**REST_EPI, **meta})

    def _task(self, i: int) -> int:
        return self._scan(VISIT[i][2], (64, 64, 36, 170), "j-", SCAN_STARTS[i], **TASK_EPI)

    def _stage(self, runs: list[int]) -> tuple[dict, dict]:
        """Inspect, stage, and return (plan, {(series number of the fieldmaps): [BOLD paths]}) as preprocessing sees it."""
        write_visit_logs(self.root / "logs", runs, early=-1)
        plan = dicom_ingest.inspect_raw(self.root / "scans", self.root / "logs", subject_id="P050", session_id="01")
        self.assertTrue(plan["can_stage"], plan["errors"])
        bundle = dicom_ingest.stage_bids(plan, self.root / "staging")
        self.assertTrue(bundle["preflight"]["ok"], bundle["preflight"])
        number = {f"sub-P050/ses-01/{s['bids_relpath']}": s["series_number"] for s in plan["series"] if s["include"]}
        recipe = run_repo_preprocess_plan(Path(bundle["staging_dir"]), "P050")
        passes = {}
        for p in recipe["passes"]:
            passes[tuple(sorted(number[f] for f in p["fieldmaps"]))] = sorted(number[b] for b in p["bold"])
        return plan, passes

    def test_repeated_pairs_go_to_the_nearest_runs(self):
        first = self._pair("ep2d_se_FMAP", SCAN_STARTS[1] - 90)
        early = [self._task(1), self._task(2)]
        second = self._pair("ep2d_se_FMAP", SCAN_STARTS[5] - 90)
        late = [self._task(5), self._task(6)]
        plan, passes = self._stage([1, 2, 5, 6])
        self.assertEqual(passes, {tuple(first): early, tuple(second): late})
        self.assertTrue(any("nearest matching pair" in w for w in plan["warnings"]))

    def test_pair_with_another_matrix_or_readout_is_not_linked(self):
        for name, dims, readout in (("matrix", (80, 80, 36, 1), 0.05), ("readout", (64, 64, 36, 1), 0.09)):
            with self.subTest(name=name):
                self.number = 1
                shutil.rmtree(self.root / "scans", ignore_errors=True)
                self._scan("3D SAG T1 MPR", (32, 32, 32))
                self._pair("ep2d_se_FMAP", SCAN_STARTS[1] - 90, dims, TotalReadoutTime=readout)
                bolds = [self._task(1), self._task(2)]
                plan, passes = self._stage([1, 2])
                self.assertEqual(passes, {(): bolds})
                self.assertTrue(any("matrix, voxel size and readout" in w for w in plan["warnings"]), plan["warnings"])

    def test_generic_fieldmap_names_are_sorted_by_what_they_fit(self):
        """HCP Lifespan protocols name the rest pair SpinEchoFieldMap, and its TR is 8 s."""
        rest_dims = (104, 104, 72, 1)
        task_pair = self._pair("ep2d_se_FMAP", SCAN_STARTS[1] - 90)
        bolds = [self._task(1), self._task(2)]
        rest_pair = self._pair("SpinEchoFieldMap", SCAN_STARTS[4], rest_dims, TotalReadoutTime=0.06)
        rest = self._rest(SCAN_STARTS[4] + 60)
        plan, passes = self._stage([1, 2])
        self.assertEqual(passes, {tuple(task_pair): bolds, tuple(rest_pair): [rest]})
        self.assertEqual({by_number(plan)[n]["modality"] for n in rest_pair}, {"fmap_hcp"})
        self.assertEqual({by_number(plan)[n]["modality"] for n in task_pair}, {"fmap_task"})

    def test_equal_geometry_is_decided_by_the_neighbouring_scan(self):
        same = {"TotalReadoutTime": 0.05}
        task_pair = self._pair("SpinEchoFieldMap", SCAN_STARTS[1] - 90)
        bolds = [self._task(1), self._task(2)]
        rest_pair = self._pair("SpinEchoFieldMap", SCAN_STARTS[4])
        rest = self._scan("Rest_fMRI_AP", (64, 64, 36, 488), "j-", SCAN_STARTS[4] + 60, RepetitionTime=0.8, **same)
        plan, passes = self._stage([1, 2])
        self.assertEqual(passes, {tuple(task_pair): bolds, tuple(rest_pair): [rest]})
        self.assertTrue(any("acquired next to" in w for n in rest_pair for w in by_number(plan)[n]["warnings"]))


class FieldmapSourceLinkTests(unittest.TestCase):
    """Links that the source dataset already has."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ses = self.root / "source" / "sub-P050" / "ses-01"
        write_nifti_pair(self.ses / "anat", "sub-P050_ses-01_T1w", (32, 32, 32), {"RepetitionTime": 2.25})
        for run in (1, 2):
            stem = f"sub-P050_ses-01_task-production_run-{run:02d}"
            write_nifti_pair(self.ses / "func", f"{stem}_bold", (64, 64, 36, 170), {
                "PhaseEncodingDirection": "j-", "RepetitionTime": 2.26, "SeriesNumber": 10 + run,
                "AcquisitionTime": clock(50000.0 + 600 * run),
            })
            write_events_pair(self.ses / "func", stem, [(20.0, 18.0, "a")], {
                "TriggerWallClock": f"2026-12-20T{clock(50000.0 + 600 * run, padded=True)}",
            })

    def _pair(self, run: int, at: float, ap: dict, pa: dict) -> None:
        for label, pe, extra in (("AP", "j-", ap), ("PA", "j", pa)):
            write_nifti_pair(self.ses / "fmap", f"sub-P050_ses-01_dir-{label}_run-{run}_epi", (64, 64, 36, 1), {
                "PhaseEncodingDirection": pe, "RepetitionTime": 8.0, "AcquisitionTime": clock(at), **extra,
            })

    def _passes(self) -> tuple[dict, dict]:
        plan = dicom_ingest.inspect_bids(self.root / "source")
        self.assertTrue(plan["can_stage"], plan["errors"])
        bundle = dicom_ingest.stage_bids(plan, self.root / "staging")
        self.assertTrue(bundle["preflight"]["ok"], bundle["preflight"])
        recipe = run_repo_preprocess_plan(Path(bundle["staging_dir"]), "P050")
        links = {}
        for p in recipe["passes"]:
            for b in p["bold"]:
                links[int(re.search(r"run-(\d+)_bold", b)[1])] = sorted(re.search(r"run-(\d+)_epi", f)[1] for f in p["fieldmaps"])
        return plan, links

    def test_intended_for_beats_nearness(self):
        """The dataset links the second pair to run 1 although the first pair is nearer in time."""
        bold = "ses-01/func/sub-P050_ses-01_task-production_run-{:02d}_bold.nii.gz"
        for run, target, at in ((1, 2, 50500.0), (2, 1, 51100.0)):
            link = {"IntendedFor": [bold.format(target)]}
            self._pair(run, at, link, {"IntendedFor": f"bids::sub-P050/{bold.format(target)}"})
        _, links = self._passes()
        self.assertEqual(links, {1: ["02", "02"], 2: ["01", "01"]})

    def test_b0field_tags(self):
        for run, at in ((1, 50500.0), (2, 51100.0)):
            self._pair(run, at, {"B0FieldIdentifier": f"pair{run}"}, {"B0FieldIdentifier": [f"pair{run}"]})
        for run, source in ((1, "pair2"), (2, "pair1")):
            sidecar = self.ses / "func" / f"sub-P050_ses-01_task-production_run-{run:02d}_bold.json"
            sidecar.write_text(json.dumps({**json.loads(sidecar.read_text()), "B0FieldSource": source}))
        _, links = self._passes()
        self.assertEqual(links, {1: ["02", "02"], 2: ["01", "01"]})

    def test_half_a_link_falls_back_to_the_nearest_pair_and_says_so(self):
        bold = "ses-01/func/sub-P050_ses-01_task-production_run-01_bold.nii.gz"
        self._pair(1, 50500.0, {}, {})
        self._pair(2, 51100.0, {"IntendedFor": [bold]}, {})
        plan, links = self._passes()
        self.assertEqual(links, {1: ["01", "01"], 2: ["02", "02"]})
        self.assertTrue(any("not a reversed pair" in w for w in plan["warnings"]), plan["warnings"])

    def test_inherited_metadata_reaches_the_staged_files(self):
        """TR at the root, phase encoding for the subject: the staged tree has neither of those files."""
        root = self.root / "source"
        (root / "task-production_bold.json").write_text(json.dumps({"RepetitionTime": 2.26, "EchoTime": 0.03}))
        (root / "sub-P050" / "sub-P050_task-production_bold.json").write_text(
            json.dumps({"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05})
        )
        (root / "task-production_events.json").write_text(json.dumps({"OnsetShiftAdded_s": 2.26}))
        for run in (1, 2):
            stem = self.ses / "func" / f"sub-P050_ses-01_task-production_run-{run:02d}"
            Path(f"{stem}_bold.json").write_text(json.dumps({"SeriesNumber": 10 + run, "FlipAngle": 80}))
            Path(f"{stem}_events.json").unlink()
        plan = dicom_ingest.inspect_bids(root)
        bundle = dicom_ingest.stage_bids(plan, self.root / "staging")
        func = Path(bundle["staging_dir"]) / "rawdata" / "sub-P050" / "ses-01" / "func"
        for run in (1, 2):
            meta = json.loads((func / f"sub-P050_ses-01_task-production_run-{run:02d}_bold.json").read_text())
            self.assertEqual(
                [meta.get(k) for k in ("RepetitionTime", "EchoTime", "PhaseEncodingDirection", "TotalReadoutTime", "FlipAngle")],
                [2.26, 0.03, "j-", 0.05, 80],
            )
            events = json.loads((func / f"sub-P050_ses-01_task-production_run-{run:02d}_events.json").read_text())
            self.assertEqual(events["OnsetShiftAdded_s"], 2.26)


# ---------------------------------------------------------------------------
# 10. Repeat visits in a pre-BIDS folder, stray files, privacy, clean-up
# ---------------------------------------------------------------------------


class RepeatVisitImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "source"
        for ses in ("01", "02"):
            folder = self.root / "sub-P050" / f"ses-{ses}"
            write_nifti_pair(folder / "anat", f"sub-P050_ses-{ses}_T1w", (32, 32, 32), {"RepetitionTime": 2.25})
            write_nifti_pair(folder / "func", f"sub-P050_ses-{ses}_task-hcprest_run-01_bold", (32, 32, 20, 80), {
                "RepetitionTime": 0.8, "PhaseEncodingDirection": "j-",
            })
        self.behavior = self.root / "sourcedata" / "sub-P050" / "ses-01" / "behavior" / "func"
        self.behavior.mkdir(parents=True)
        (self.behavior / "kan_langloc_P050_fmri_run1_set1_data.mat").write_bytes(b"visit 1")

    def test_several_sessions_need_a_choice(self):
        for folder in (self.root, self.root / "sub-P050"):
            with self.subTest(folder=folder.name), self.assertRaisesRegex(ValueError, "ses-01, ses-02"):
                dicom_ingest.inspect_bids(folder)
        self.assertEqual(dicom_ingest.inspect_bids(self.root, session_id="02")["session_id"], "02")

    def test_behavior_of_the_first_visit_stays_out_of_the_second(self):
        first = dicom_ingest.inspect_bids(self.root, session_id="01")
        self.assertEqual(len(first["sourcedata_files"]), 1)
        second = dicom_ingest.inspect_bids(self.root, session_id="02")
        self.assertEqual(second["sourcedata_files"], [])
        self.assertTrue(any("other sessions were left out" in w for w in second["warnings"]), second["warnings"])


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_fast_series_are_rest_only_when_nothing_says_task(self):
        for number, (name, tr, modality) in enumerate([
            ("Rest_fMRI_AP", 0.8, "bold_rest"),
            ("rfMRI_AP", 0.8, "bold_rest"),
            ("resting_state", 3.0, "bold_rest"),
            ("ep2d_bold_mb8", 0.8, "bold_rest"),
            ("tfMRI_motor_AP", 0.8, "bold_task"),
            ("ep2d_bold_task_EVLAB", 1.0, "bold_task"),
            ("ep2d_bold_task_reading", 1.0, "bold_task"),
            ("ep2d_perf_relCBF", 1.4, "ignore"),
            ("asl_pcasl_3d", 1.2, "ignore"),
            ("dti_64dir", 1.4, "ignore"),
            ("dynamic_vibe", 1.2, "ignore"),
        ], start=1):
            with self.subTest(name=name):
                pair = write_nifti_pair(self.root, f"{number}_x", (64, 64, 36, 100), {
                    "SeriesNumber": number, "SeriesDescription": name, "RepetitionTime": tr,
                })
                got = dicom_ingest._classify_single_series(*pair)
                self.assertEqual(got["modality"], modality)
                if name in ("ep2d_bold_mb8", "dynamic_vibe"):  # a guess, or a long series left out
                    self.assertTrue(got["warnings"])


class StagingHygieneTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write_visit_scans(
            self.root / "scans", [1, 2, 3], EchoTime=0.03, PatientName="TEST^PERSON", PatientID="MRN0000",
            PatientBirthDate="1950-01-01", AccessionNumber="ACC1", StudyInstanceUID="1.2.3", OperatorsName="OP",
            ReferringPhysicianName="DR", InstitutionAddress="Street 1", PatientPosition="HFS",
            AcquisitionDateTime="2026-12-20T14:45:07", Nested={"PatientWeight": 70, "Kept": 1},
        )
        write_visit_logs(self.root / "logs", [1, 2, 3])

    def _plan(self, **kwargs) -> dict:
        return dicom_ingest.inspect_raw(
            self.root / "scans", self.root / "logs", **{"subject_id": "P050", "session_id": "01", **kwargs}
        )

    def _stage(self) -> tuple[dict, Path]:
        bundle = dicom_ingest.stage_bids(self._plan(), self.root / "staging")
        return bundle, Path(bundle["staging_dir"]) / "rawdata" / "sourcedata" / "sub-P050" / "ses-01" / "behavior"

    def test_staged_sidecars_hold_no_identifiers(self):
        bundle, _ = self._stage()
        images = Path(bundle["staging_dir"]) / "rawdata" / "sub-P050"
        sidecars = [p for p in images.rglob("*.json") if not p.name.endswith("_events.json")]
        self.assertEqual(len(sidecars), 4)
        for p in sidecars:
            text = p.read_text()
            for private in ("PERSON", "MRN0000", "1950", "ACC1", "1.2.3", "Operator", "Physician", "Street", "Weight", "2026-12-20"):
                self.assertNotIn(private, text, p.name)
            meta = json.loads(text)
            self.assertEqual((meta["EchoTime"], meta["PatientPosition"], meta["Nested"]), (0.03, "HFS", {"Kept": 1}))
            self.assertIn("RepetitionTime", meta)

    def test_staged_behavior_files_do_not_name_the_staff(self):
        staff = {"Experimenter": "Jane Roe", "Setup": {"operator_name": "Jane Roe", "Screen": "BOLD"}}
        write_visit_logs(self.root / "logs", [1, 2, 3], **staff)
        registry = {"experimenter": "Jane Roe", "created": "2026-12-20", "sessions": [{"Operator": "Jane Roe", "id": 1}]}
        (self.root / "logs" / "P050_registry.json").write_text(json.dumps(registry))
        bundle, behavior = self._stage()
        staged = list(Path(bundle["staging_dir"]).rglob("*.json"))
        self.assertFalse([p.name for p in staged if "Jane Roe" in p.read_text()])
        events = [json.loads(p.read_text()) for p in staged if p.name.endswith("_events.json")]
        self.assertEqual(len(events), 3)
        for meta in events:
            self.assertTrue(meta["TriggerWallClock"].startswith("2026-12-20T"), "matches the clocks")
            self.assertEqual(meta["Setup"], {"Screen": "BOLD"})
        kept = json.loads(next(behavior.rglob("P050_registry.json")).read_text())
        self.assertEqual(kept, {"created": "2026-12-20", "sessions": [{"id": 1}]})

    def test_a_failed_stage_leaves_nothing_behind(self):
        plan = self._plan()
        with patch.object(dicom_ingest, "preflight_check", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                dicom_ingest.stage_bids(plan, self.root / "staging")
        self.assertEqual(list((self.root / "staging" / "default").iterdir()), [])

    def test_same_named_behavior_files_are_both_kept(self):
        for folder, content in (("a", b"one"), ("b", b"two"), ("c", b"one")):
            (self.root / "logs" / folder).mkdir()
            (self.root / "logs" / folder / "alm_P050_diary.txt").write_bytes(content)
        bundle, behavior = self._stage()
        kept = {p.name: p.read_bytes() for p in (behavior / "func").iterdir()}
        self.assertEqual(kept, {"alm_P050_diary.txt": b"one", "alm_P050_diary_copy2.txt": b"two"})
        self.assertEqual(bundle["sourcedata_count"], 2)
        self.assertTrue(any("Two different behavior files" in w for w in bundle["preflight"]["warnings"]))

    def test_logs_of_an_aborted_run_stay_apart(self):
        aborted = self.root / "logs" / "aborted"
        aborted.mkdir()
        name = "kan_langloc_P050_fmri_run1_set1_data.mat"
        (aborted / name).write_bytes(b"aborted")
        (self.root / "logs" / name).write_bytes(b"complete")
        _, behavior = self._stage()
        self.assertEqual((behavior / "func" / name).read_bytes(), b"complete")
        self.assertEqual((behavior / "aborted" / name).read_bytes(), b"aborted")

    def test_unknown_behavior_files_are_listed(self):
        (self.root / "logs" / "notes.docx").write_bytes(b"x")
        self.assertTrue(any("notes.docx" in w for w in self._plan()["warnings"]))

    def test_confirmed_issues_are_reported_at_staging(self):
        plan = confirm(self._plan(subject_id="P051"), "behavior-subject")
        bundle = dicom_ingest.stage_bids(plan, self.root / "staging")
        self.assertTrue(any(w.startswith("Confirmed by the user: ") for w in bundle["preflight"]["warnings"]))

    def test_lowercase_id_is_normalized_by_revalidation(self):
        plan = dicom_ingest.revalidate_plan({**self._plan(), "subject_id": "p050"})
        self.assertEqual(plan["subject_id"], "P050")
        self.assertTrue(all("p050" not in s["bids_relpath"] for s in plan["series"]))

    def test_the_finished_attempt_supplies_the_trigger_time(self):
        """Run 1 was started twice; both attempts are in the session log and the file is the second one."""
        beh = self.root / "attempts"
        write_visit_logs(beh, [1, 2])
        write_visit_logs(beh, [3], TriggerWallClock=None, Attempt=2)
        good = f"2026-12-20T{clock(SCAN_STARTS[3] + PC_AHEAD_S, padded=True)}"
        (beh / "P050_session_log.tsv").write_text(
            "subject\tsession\ttask\trun\tattempt\tstatus\ttrigger_wallclock\n"
            f"P050\t01\tproduction\t1\t2\tcompleted\t{good}\n"
            "P050\t01\tproduction\t1\t1\taborted\t2026-12-20T14:00:00\n",
            encoding="utf-8",
        )
        runs = dicom_ingest.parse_behavior_folder(beh)["behavior_runs"]
        production = next(b for b in runs if b["task"] == "production")
        self.assertEqual((production["trigger_wallclock"], production["attempt"]), (good, 2))


# ---------------------------------------------------------------------------
# 11. DICOM input: whose scans, and what is left on disk
# ---------------------------------------------------------------------------

EXPLICIT_LE, IMPLICIT_LE = "1.2.840.10008.1.2.1", "1.2.840.10008.1.2"
EXPLICIT_BE, DEFLATED = "1.2.840.10008.1.2.2", "1.2.840.10008.1.2.1.99"
MR_IMAGE = "1.2.840.10008.5.1.4.1.1.4"


def dicom_bytes(elements: list[tuple[int, int, bytes, object]], syntax: str = EXPLICIT_LE, preamble: bool = True) -> bytes:
    """Write (group, element, VR, value) items as a DICOM file. A list value is a sequence of item lists."""

    def encode(items, order: str, explicit: bool) -> bytes:
        out = b""
        for group, elem, vr, value in sorted(items, key=lambda e: e[:2]):
            head = struct.pack(order + "HH", group, elem)
            if isinstance(value, list):  # undefined length, as Siemens writes it
                body = b"".join(
                    struct.pack(order + "HHI", 0xFFFE, 0xE000, 0xFFFFFFFF) + encode(item, order, explicit)
                    + struct.pack(order + "HHI", 0xFFFE, 0xE00D, 0)
                    for item in value
                ) + struct.pack(order + "HHI", 0xFFFE, 0xE0DD, 0)
                length = 0xFFFFFFFF
            else:
                if vr in (b"US", b"UL"):
                    body = struct.pack(order + ("H" if vr == b"US" else "I"), value)
                else:
                    body = value if isinstance(value, bytes) else str(value).encode("latin-1")
                body += (b"\0" if vr in (b"UI", b"OB", b"OW") else b" ") * (len(body) % 2)
                length = len(body)
            if not explicit:
                out += head + struct.pack(order + "I", length) + body
            elif vr in (b"OB", b"OW", b"SQ", b"UN", b"UT"):
                out += head + vr + b"\0\0" + struct.pack(order + "I", length) + body
            else:
                out += head + vr + struct.pack(order + "H", length) + body
        return out

    data = encode(elements, ">" if syntax == EXPLICIT_BE else "<", syntax != IMPLICIT_LE)
    if not preamble:
        return data
    if syntax == DEFLATED:
        packer = zlib.compressobj(wbits=-15)
        data = packer.compress(data) + packer.flush()
    meta = encode([(2, 1, b"OB", b"\0\1"), (2, 2, b"UI", MR_IMAGE), (2, 0x10, b"UI", syntax)], "<", True)
    return b"\0" * 128 + b"DICM" + encode([(2, 0, b"UL", len(meta))], "<", True) + meta + data


def identity_elements(pid: str, study: str = "1.2.3", *, name="TEST^PERSON", born="19500101", day="20261220", series=1):
    nested = [(8, 0x1150, b"UI", "1.9"), (0x10, 0x20, b"LO", "NESTED"), (8, 0x1140, b"SQ", [[(8, 0x1155, b"UI", "1.8")]])]
    return [
        (8, 0x16, b"UI", MR_IMAGE), (8, 0x20, b"DA", day), (8, 0x1140, b"SQ", [nested, []]),
        (0x10, 0x10, b"PN", name), (0x10, 0x20, b"LO", pid), (0x10, 0x30, b"DA", born),
        (0x20, 0x0D, b"UI", study), (0x20, 0x11, b"IS", series), (0x7FE0, 0x10, b"OW", b"\0" * 64),
    ]


class DicomIdentityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Everything the engine leaves in the temporary folder stays inside this test
        self.temp = self.root / "temp"
        self.temp.mkdir()
        patcher = patch.object(tempfile, "tempdir", str(self.temp))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.messages: list[str] = []
        self.conversions: list[list[str]] = []

    def _dicom(self, rel: str, *args, syntax: str = EXPLICIT_LE, preamble: bool = True, **kwargs) -> Path:
        path = self.root / "dicom" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(dicom_bytes(identity_elements(*args, **kwargs), syntax, preamble))
        return path

    def _inspect(self, *inputs, returncode: int = 0, wrote=(1,), **kwargs) -> dict:
        def convert(cmd, **_):
            self.conversions.append(cmd)
            for number in wrote:
                write_nifti_pair(Path(cmd[cmd.index("-o") + 1]), f"{number}_scan", (32, 32, 32), {
                    "SeriesNumber": number, "SeriesDescription": "3D SAG T1 MPR", "AcquisitionTime": "14:45:7.5",
                })
            return subprocess.CompletedProcess(cmd, returncode, "", "conversion failed")

        with patch.object(dicom_ingest, "find_dcm2niix", return_value="dcm2niix"), \
                patch.object(dicom_ingest.subprocess, "run", side_effect=convert):
            return dicom_ingest.inspect_raw(
                list(inputs) or [self.root / "dicom"], subject_id="P050", session_id="01",
                progress_cb=lambda stage, fraction, message: self.messages.append(message), **kwargs,
            )

    def _work_dirs(self) -> list[Path]:
        return [p.resolve() for p in self.temp.glob("fmripipeline_inspect_*")]

    def test_header_reader_handles_every_transfer_syntax(self):
        for syntax, preamble in itertools.product((EXPLICIT_LE, IMPLICIT_LE, EXPLICIT_BE, DEFLATED), (True, False)):
            if not preamble and syntax in (EXPLICIT_BE, DEFLATED):
                continue  # neither can be told without the file header
            with self.subTest(syntax=syntax, preamble=preamble):
                header = dicom_ingest._read_dicom_header(self._dicom("x", "ID1", syntax=syntax, preamble=preamble))
                self.assertEqual(
                    header,
                    {"sop_class": MR_IMAGE, "study_date": "20261220", "name": "TEST^PERSON", "patient_id": "ID1",
                     "birth_date": "19500101", "study_uid": "1.2.3", "series_number": "1"},
                )
        for junk in (b"", b"not a dicom", b"\x08\x00", b"\0" * 128 + b"DICM", b"\x08\x00\x05\x00CS\xff\xff" + b"A" * 9):
            with self.subTest(junk=junk[:12]):
                (self.root / "junk").write_bytes(junk)
                self.assertIsNone(dicom_ingest._read_dicom_header(self.root / "junk"))

    def test_one_patient_is_counted_without_keeping_who(self):
        self._dicom("a/1.dcm", "SECRETID", name="SECRET^NAME")
        plan = self._inspect()
        self.assertEqual(plan["input_identity"], {"patients": 1, "studies": 1, "scan_dates": ["2026-12-20"]})
        self.assertEqual((plan["scan_date"], plan["acq_date"]), ("2026-12-20", "2026-12-20"))
        self.assertEqual(plan["series"][0]["acquisition_date"], "2026-12-20")
        self.assertNotIn("SECRET", json.dumps(plan) + "".join(self.messages))

    def test_two_patients_stop_the_import_before_conversion(self):
        self._dicom("a/1.dcm", "SECRETA", "1.2.3")
        self._dicom("b/1.dcm", "SECRETB", "1.2.4", syntax=IMPLICIT_LE, name="SECRET^OTHER", born="19600101")
        plan = self._inspect()
        self.assertEqual(plan["input_identity"]["patients"], 2)
        self.assertEqual(issue_kinds(plan), ["several-patients"])
        self.assertFalse(confirm(plan, "several-patients")["can_stage"])
        self.assertEqual((self.conversions, plan["series"], self._work_dirs()), ([], [], []))
        self.assertNotIn("SECRET", json.dumps(plan) + "".join(self.messages))

    def test_patients_in_separate_inputs_and_a_reused_id(self):
        one, two = self._dicom("a/1.dcm", "ID1").parent, self._dicom("b/1.dcm", "ID2", "1.2.4").parent
        self.assertIn("several-patients", issue_kinds(self._inspect(one, two)))
        self._dicom("a/2.dcm", "ID1", "1.2.4", name="ANOTHER^NAME", born="19701231")
        self.assertIn("several-patients", issue_kinds(self._inspect(one)))

    def test_console_restart_warns_and_two_days_need_confirmation(self):
        self._dicom("a/1.dcm", "ID1", "1.2.3")
        self._dicom("b/1.dcm", "ID1", "1.2.4")
        plan = self._inspect()
        self.assertEqual(plan["input_identity"]["studies"], 2)
        self.assertIn("several-studies", issue_kinds(plan, severity="warning"))
        self.assertFalse({"several-studies", "several-patients"} & set(issue_kinds(plan)))

        self._dicom("b/1.dcm", "ID1", "1.2.4", day="20261113")
        plan = self._inspect()
        self.assertEqual((plan["input_identity"]["scan_dates"], plan["scan_date"]), (["2026-11-13", "2026-12-20"], ""))
        self.assertIn("several-dates", issue_kinds(plan))
        self.assertNotIn("several-dates", issue_kinds(confirm(plan, "several-dates")))

    def test_unzipped_dicoms_are_deleted_and_failures_leave_nothing(self):
        archive = self.root / "export.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.write(self._dicom("a/1.dcm", "ID1"), "a/1.dcm")
        plan = self._inspect(archive)
        work = Path(plan["work_dir"])
        self.assertEqual([p.name for p in work.iterdir()], ["converted"])
        self.assertTrue(Path(plan["series"][0]["source_nifti"]).is_file())
        with self.assertRaisesRegex(RuntimeError, "input 1/1"):
            self._inspect(archive, returncode=1, wrote=())
        self.assertEqual(self._work_dirs(), [work])

    def test_conversions_go_once_staged_and_the_next_visit_starts(self):
        self._dicom("a/1.dcm", "ID1")
        first = Path(self._inspect()["work_dir"])
        second = Path(self._inspect()["work_dir"])
        self.assertTrue(first.is_dir(), "a plan that was not staged yet keeps its images")
        (first / dicom_ingest._STAGED_MARKER).touch()
        self._inspect()
        self.assertFalse(first.exists())
        self.assertTrue(second.is_dir())

    def test_staging_marks_its_conversions(self):
        write_visit_scans(self.root / "scans", [1, 2, 3])
        write_visit_logs(self.root / "logs", [1, 2, 3])
        plan = dicom_ingest.inspect_raw(self.root / "scans", self.root / "logs", subject_id="P050", session_id="01")
        self.assertEqual((plan["work_dir"], self._work_dirs()), ("", []))  # converted beforehand: nothing to keep
        work = self.temp / "fmripipeline_inspect_x"
        work.mkdir()
        dicom_ingest.stage_bids({**plan, "work_dir": str(work)}, self.root / "staging")
        self.assertTrue((work / dicom_ingest._STAGED_MARKER).exists())

    def test_deep_folders_are_converted_or_refused(self):
        self._dicom("/".join("abcdefg") + "/1.dcm", "ID1")
        self._inspect()
        self.assertEqual(self.conversions[0][self.conversions[0].index("-d") + 1], "9")
        self._dicom("/".join("abcdefghijk") + "/1.dcm", "ID1")
        with self.assertRaisesRegex(ValueError, "11 folder levels"):
            self._inspect()

    def test_series_without_an_image_are_named(self):
        for number in (1, 4):
            self._dicom(f"{number}/1.dcm", "ID1", series=number)
        plan = self._inspect()
        self.assertTrue(any("no NIfTI for series 4" in w for w in plan["warnings"]), plan["warnings"])


class RealDcm2niixTests(unittest.TestCase):
    """The same with the real converter, when there is one (DCM2NIIX=/path/to/dcm2niix or on PATH)."""

    def setUp(self):
        self.binary = dicom_ingest.find_dcm2niix(os.environ.get("DCM2NIIX", ""))
        if not self.binary:
            self.skipTest("dcm2niix is not installed")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patcher = patch.object(tempfile, "tempdir", str(self.root))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _series(self, folder: Path, number: int, name: str, start: float, volumes: int, syntax: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        size, slices = 16, 3
        for v, z in itertools.product(range(volumes), range(slices)):
            instance = v * slices + z + 1
            at = clock(start + v * 2.26, padded=True).replace(":", "")
            (folder / f"IM{instance:05d}").write_bytes(dicom_bytes([
                *(e for e in identity_elements("SECRETID", name="SECRET^NAME", series=number) if e[0] != 0x7FE0),
                (8, 8, b"CS", "ORIGINAL\\PRIMARY\\M\\ND"), (8, 0x18, b"UI", f"1.2.{number}.{instance}"),
                (8, 0x21, b"DA", "20261220"), (8, 0x22, b"DA", "20261220"), (8, 0x31, b"TM", at), (8, 0x32, b"TM", at),
                (8, 0x60, b"CS", "MR"), (8, 0x70, b"LO", "SIEMENS"), (8, 0x103E, b"LO", name),
                (0x18, 0x20, b"CS", "EP"), (0x18, 0x21, b"CS", "SK"), (0x18, 0x23, b"CS", "2D"),
                (0x18, 0x50, b"DS", 3), (0x18, 0x80, b"DS", 2260), (0x18, 0x81, b"DS", 30), (0x18, 0x87, b"DS", 3),
                (0x18, 0x1030, b"LO", name), (0x18, 0x1312, b"CS", "COL"),
                (0x20, 0x0E, b"UI", f"1.3.{number}"), (0x20, 0x12, b"IS", v + 1), (0x20, 0x13, b"IS", instance),
                (0x20, 0x32, b"DS", f"-24\\-24\\{z * 3}"), (0x20, 0x37, b"DS", "1\\0\\0\\0\\1\\0"),
                (0x20, 0x52, b"UI", "1.4"), (0x28, 2, b"US", 1), (0x28, 4, b"CS", "MONOCHROME2"),
                (0x28, 0x10, b"US", size), (0x28, 0x11, b"US", size), (0x28, 0x30, b"DS", "3\\3"),
                (0x28, 0x100, b"US", 16), (0x28, 0x101, b"US", 12), (0x28, 0x102, b"US", 11), (0x28, 0x103, b"US", 0),
                (0x7FE0, 0x10, b"OW", struct.pack("<H", instance % 4000) * size * size),
            ], syntax))

    def test_deep_dicoms_to_a_matched_plan(self):
        deep = self.root / "export" / "/".join("abcdefg")
        for i, syntax in ((1, EXPLICIT_LE), (3, IMPLICIT_LE)):
            self._series(deep / str(i), 10 + i, VISIT[i][2], SCAN_STARTS[i], 50, syntax)
        write_visit_logs(self.root / "logs", [1, 3])
        plan = dicom_ingest.inspect_raw(
            self.root / "export", self.root / "logs", subject_id="P050", session_id="01", dcm2niix_path=self.binary
        )
        self.assertEqual(assigned(plan), {i: log_name(i) for i in (1, 3)})
        self.assertEqual({s["match_confidence"] for s in plan["series"]}, {"exact"})
        self.assertEqual({s["n_volumes"] for s in plan["series"]}, {50})
        self.assertEqual(plan["scan_date"], "2026-12-20")
        for p in Path(plan["work_dir"]).rglob("*.json"):
            self.assertNotIn("SECRET", p.read_text())


if __name__ == "__main__":
    unittest.main()
