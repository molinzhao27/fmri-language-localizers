"""Unit and integration tests for pipeline.engine.bids_schema and pipeline.engine.dicom_ingest."""

from __future__ import annotations

import csv
import gzip
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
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

    def _build_session(self, pe_a: str, pe_b: str, bold_pe: str = "j-") -> tuple[Path, Path]:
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
            "sub-NNC007_ses-01_task-almsemanticvisual_run-01",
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
        conv, beh = self._build_session("j-", "i", bold_pe="j-")
        plan = dicom_ingest.inspect_raw(conv, behavior_path=beh, subject_id="NNC008", session_id="01")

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
        conv, beh = self._build_session("i", "i-", bold_pe="j-")
        plan = dicom_ingest.inspect_raw(conv, behavior_path=beh, subject_id="NNC009", session_id="01")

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
        plan_ok = dicom_ingest.revalidate_plan(plan)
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
        self.assertTrue(plan_resolved["can_stage"])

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


if __name__ == "__main__":
    unittest.main()
