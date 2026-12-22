#!/usr/bin/env python3
"""What the relay client does to files on the relay, the PC and this Mac.

The three machines are folders: a stub ssh runs every "remote" command here, and rsync, the remote
scripts, sync_from_pc.sh and preprocess.py are the real ones. All scans and IDs are synthetic.
"""

from __future__ import annotations

import fcntl
import gzip
import itertools
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO / "pipeline" / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import dicom_ingest  # noqa: E402
import profiles  # noqa: E402
import worker  # noqa: E402
from relay_client import RelayClient, RelayError, default_runner  # noqa: E402

SSH = """#!/bin/bash
echo "$*" >> "$SSH_LOG"
while (($# > 0)); do
  case "$1" in -F|-o) shift 2 ;; -O) exit 0 ;; -*) shift ;; *) shift; break ;; esac
done
(($# == 0)) || exec /bin/sh -c "$*"
"""
IDENTITY = ((1.0, 0, 0, -4.0), (0, 1.0, 0, -4.0), (0, 0, 1.0, -4.0))
OLD, NEW = 1_700_000_000, 1_700_009_000


# Bytes of a small NIfTI-1 image.
def nifti(shape=(8, 8, 8), values=None, affine=IDENTITY, datatype=2, magic=348):
    code, bits = {2: ("B", 8), 4: ("h", 16), 16: ("f", 32)}[datatype]
    n = 1
    for d in shape:
        n *= d
    values = list(values if values is not None else [0] * n)
    values += [0] * (n - len(values))
    header = bytearray(352)
    struct.pack_into("<i", header, 0, magic)
    struct.pack_into("<8h", header, 40, len(shape), *shape, *([1] * (7 - len(shape))))
    struct.pack_into("<2h", header, 70, datatype, bits)
    struct.pack_into("<8f", header, 76, 1, 1, 1, 1, 1, 1, 1, 1)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<2h", header, 252, 0, 1)
    for i, row in enumerate(affine):
        struct.pack_into("<4f", header, 280 + 16 * i, *row)
    header[344:348] = b"n+1\0"
    return bytes(header) + struct.pack(f"<{n}{code}", *values)


def put(path, data, when=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.endswith(".gz") and data[:2] != b"\x1f\x8b" and not isinstance(data, str):
        data = gzip.compress(data, mtime=0)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    if when is not None:
        os.utime(path, (when, when))
    return path


def files(root):
    root = Path(root)
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()} if root.is_dir() else {}


@unittest.skipUnless(shutil.which("rsync"), "rsync not available")
class LocalMachines(unittest.TestCase):
    transport = "relay"
    names = ("relay", "pc", "mac")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.relay, self.pc, mac = (self.root / name for name in self.names)
        self.local = mac / "derivatives-patients"
        for d in (self.relay, self.pc / "rawdata", self.pc / "logs", self.local, self.root / "bin"):
            d.mkdir(parents=True)
        (self.root / "bin" / "ssh").write_text(SSH)
        (self.root / "bin" / "ssh").chmod(0o755)
        (self.root / "bin" / "python3").symlink_to(sys.executable)
        env = mock.patch.dict(os.environ, {
            "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}", "SSH_LOG": str(self.root / "ssh.log"),
            "PYTHONDONTWRITEBYTECODE": "1"})
        env.start()
        self.addCleanup(env.stop)
        self.profile = {
            **profiles.default_profiles()[0], "transport_mode": self.transport,
            "relay_root": str(self.relay), "relay_code_dir": str(REPO / "code"),
            "pc_project_root": str(self.pc), "pc_software_root": str(self.pc),
            "pc_code_dir": str(REPO / "code"), "local_derivatives_dir": str(self.local),
        }
        self.client = RelayClient(self.profile)

    # A staged participant, laid out as dicom_ingest.stage_bids leaves it.
    def stage(self, person, sub="P001", ses="01", tasks=("lang", "motor"), mask=None, name="staged"):
        staging = self.root / f"{name}-{person}-{sub}-{ses}"
        raw = staging / "rawdata"
        folder = raw / f"sub-{sub}" / f"ses-{ses}"
        stem = f"sub-{sub}_ses-{ses}"
        put(raw / "dataset_description.json", '{"Name": "test"}')
        put(raw / "participants.tsv", f"participant_id\tnote\nsub-{sub}\t{person}\n")
        put(raw / f"sub-{sub}" / f"sub-{sub}_sessions.tsv", f"session_id\tacq_date\nses-{ses}\t2031-02-03\n")
        seed = sum(map(ord, person))
        put(folder / "anat" / f"{stem}_T1w.nii.gz", nifti(values=[seed % 251] * 9))
        put(folder / "anat" / f"{stem}_T1w.json", json.dumps({"person": person}))
        for i, task in enumerate(tasks):
            bold = folder / "func" / f"{stem}_task-{task}_bold.nii.gz"
            put(bold, nifti((4, 4, 4, 3), [seed % 241 + i], datatype=4))
            put(bold.with_name(bold.name.replace(".nii.gz", ".json")),
                json.dumps({"TaskName": task, "RepetitionTime": 1.5, "PhaseEncodingDirection": "j"}))
            put(bold.with_name(bold.name.replace("_bold.nii.gz", "_events.tsv")),
                f"onset\tduration\ttrial_type\n{i}\t2\t{person}\n")
        put(raw / "sourcedata" / f"sub-{sub}" / f"ses-{ses}" / "behavior" / f"{person}.csv", person)
        bundle = {"staging_dir": str(staging), "subject_id": sub, "session_id": ses, "population": "stroke",
                  "lesion_mask_staged": "", "lesion_mask_sha256": "",
                  "preflight": dicom_ingest.preflight_check(raw, sub)}
        if mask is not None:
            bundle["lesion_mask_staged"] = str(put(
                staging / "derivatives" / "lesion" / f"sub-{sub}" / "anat"
                / f"sub-{sub}_space-T1w_desc-reviewed_mask.nii.gz", mask))
        self.assertTrue(bundle["preflight"]["ok"], bundle["preflight"])
        return bundle

    def push(self, bundle, **flags):
        return self.client.push_staged(bundle, **flags)

    def refused(self, code, call, *args, **kwargs):
        with self.assertRaises(RelayError) as ctx:
            call(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code, ctx.exception.message + ctx.exception.detail)
        return ctx.exception.message + "\n" + ctx.exception.detail

    # Hold a subject's lock the way a running process_subject.sh does.
    def run_lock(self, sub):
        fd = os.open(str(self.pc / "logs" / f"sub-{sub}_pipeline.lock"), os.O_RDWR | os.O_CREAT)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd

    def log(self, sub, status, *steps):
        put(self.pc / "logs" / f"sub-{sub}_status", status + "\n")
        put(self.pc / "logs" / f"sub-{sub}_pipeline.log", "".join(f"\n=== {s}\nsome output\n" for s in steps))

    def scans(self, machine, sub="P001", ses="01"):
        return files(machine / "rawdata" / f"sub-{sub}" / f"ses-{ses}")


class UploadSafetyTest(LocalMachines):
    def test_new_subject_is_uploaded_and_checked_on_the_pc(self):
        bundle = self.stage("ana")
        put(Path(bundle["staging_dir"]) / "rawdata/.bidsignore", "sourcedata/\n")
        put(self.pc / "rawdata/dataset_description.json", '{"Name": "the study"}')
        res = self.push(bundle)
        self.assertEqual((self.pc / "rawdata/.bidsignore").read_text(), "sourcedata/\n")
        self.assertEqual((self.pc / "rawdata/dataset_description.json").read_text(), '{"Name": "the study"}')
        staged = files(Path(bundle["staging_dir"]) / "rawdata" / "sub-P001" / "ses-01")
        self.assertEqual(self.scans(self.pc), staged)
        self.assertEqual(files(self.pc / "rawdata/sourcedata/sub-P001"), {"ses-01/behavior/ana.csv": b"ana"})
        self.assertEqual(res["upload_kind"], "new_subject")
        self.assertEqual(res["replaced_dirs"], [])

    def test_second_person_under_the_same_id_changes_nothing_without_confirmation(self):
        self.push(self.stage("ana", tasks=("lang", "motor", "audio")))
        before = {m: files(m) for m in (self.relay, self.pc)}
        text = self.refused("EXISTING_DATA", self.push, self.stage("ben", tasks=("lang", "read")))
        for fact in ("sub-P001", "ses-01"):
            self.assertIn(fact, text)
        # ben's scans would change the T1w, its JSON, and the lang BOLD and events (the lang JSON is identical),
        # and leave behind motor and audio (3 files each) and the behaviour file.
        self.assertRegex(text, r"\b4 files? would change")
        self.assertRegex(text, r"\b7 files? would be left behind")
        # A confirmed new session is a different question and does not allow this either.
        self.refused("EXISTING_DATA", self.push, self.stage("ben", tasks=("lang", "read"), name="b2"),
                     confirm_new_session=True)
        self.assertEqual(before, {m: files(m) for m in (self.relay, self.pc)})

    def test_confirmed_overwrite_moves_the_old_session_aside_on_both_machines(self):
        first, second = self.stage("ana", tasks=("lang", "audio")), self.stage("ben", tasks=("lang", "read"))
        self.push(first)
        for m in (self.relay, self.pc):
            put(m / "rawdata/participants.tsv", "participant_id\tnote\tage\nsub-P001\tana\t64\n")
        old = {m: files(m / "rawdata") for m in (self.relay, self.pc)}
        res = self.push(second, overwrite_existing=True)
        new = files(Path(second["staging_dir"]) / "rawdata" / "sub-P001" / "ses-01")
        for machine in (self.relay, self.pc):
            self.assertEqual(self.scans(machine), new)
            self.assertEqual(list(files(machine / "rawdata/sourcedata/sub-P001")), ["ses-01/behavior/ben.csv"])
            stamps = list((machine / "rawdata_replaced").iterdir())
            self.assertEqual(len(stamps), 1)
            kept = files(stamps[0] / "rawdata")
            kept.pop("sub-P001/sub-P001_sessions.tsv")
            for name, data in kept.items():
                self.assertEqual(old[machine][name], data)
            self.assertEqual({n for n in kept if "ses-01" in n}, {n for n in old[machine] if "ses-01/" in n})
            self.assertIn("participants.tsv", kept)
            # ana's age does not become ben's.
            self.assertEqual((machine / "rawdata/participants.tsv").read_text(),
                             "participant_id\tnote\tage\nsub-P001\tben\tn/a\n")
        self.assertEqual(len(res["replaced_dirs"]), 2)

    def test_a_replacement_that_was_cut_off_keeps_no_rows_of_the_person_before(self):
        stamps = map(str, itertools.count())
        for cut in range(1, 9):  # the old files put aside on two machines, then three transfers to each
            sub = f"P00{cut}"
            participants, sessions = "rawdata/participants.tsv", f"rawdata/sub-{sub}/sub-{sub}_sessions.tsv"
            steps = []

            def lose_connection(argv, **kwargs):
                if "--ignore-existing" in " ".join(argv) or "rawdata_replaced/" in str(kwargs.get("input_text")):
                    steps.append(argv)
                    if len(steps) == cut:
                        return subprocess.CompletedProcess(argv, 255, "", "Broken pipe")
                return default_runner(argv, **kwargs)

            with self.subTest(cut=cut), mock.patch("relay_client.time.strftime", side_effect=stamps):
                self.client = RelayClient(self.profile)
                self.push(self.stage("ana", sub=sub))
                for m in (self.relay, self.pc):
                    put(m / participants, f"participant_id\tnote\tage\nsub-X\tcai\t50\nsub-{sub}\tana\t64\n")
                    put(m / sessions, "session_id\tacq_date\thand\nses-01\t2031-02-03\tleft\n")
                ben = self.stage("ben", sub=sub)
                self.client = RelayClient(self.profile, runner=lose_connection)
                with self.assertRaises(RelayError):
                    self.push(ben, overwrite_existing=True)
                self.client = RelayClient(self.profile)
                self.push(ben, overwrite_existing=True)
                for m in (self.relay, self.pc):
                    self.assertEqual((m / participants).read_text(),
                                     f"participant_id\tnote\tage\nsub-X\tcai\t50\nsub-{sub}\tben\tn/a\n")
                    self.assertEqual((m / sessions).read_text(), "session_id\tacq_date\thand\nses-01\t2031-02-03\tn/a\n")
                    kept = [p.read_text() for p in (m / "rawdata_replaced").glob("*/" + participants)]
                    self.assertTrue(any(f"sub-{sub}\tana\t64" in text for text in kept), "ana's row can be looked up")

    def test_replacing_a_whole_subject_takes_the_lesion_masks_along(self):
        """Another person's reviewed mask would be used for the new scans without a word."""
        self.push(self.stage("ana", mask=nifti(values=[1])))
        folder = "derivatives/lesion/sub-P001"
        for m in (self.relay, self.pc):
            put(m / folder / "anat/sub-P001_space-T1w_desc-nnunet_mask.nii.gz", b"ana's, automatic")
        old = files(self.pc / folder)
        ben = self.stage("ben")
        self.assertIn("all lesion masks of sub-P001", self.refused("EXISTING_DATA", self.push, ben))
        log = []
        self.push(ben, overwrite_existing=True, log_cb=log.append)
        for m, name in ((self.relay, "Mac mini"), (self.pc, "PC")):
            self.assertFalse((m / folder).exists())
            self.assertEqual(files(next((m / "rawdata_replaced").iterdir()) / folder), old)
            self.assertTrue(any(line.startswith(f"{name}: ") and folder in line for line in log), log)
        # With another session the masks are still this person's.
        put(self.pc / folder / "anat/sub-P001_space-T1w_desc-nnunet_mask.nii.gz", b"ben's")
        self.push(self.stage("ben", ses="02"), confirm_new_session=True)
        other = self.stage("cai", ses="02")
        self.assertNotIn("lesion", self.refused("EXISTING_DATA", self.push, other))
        with mock.patch("relay_client.time.strftime", return_value="later"):
            self.push(other, overwrite_existing=True)
        self.assertTrue((self.pc / folder).is_dir())

    def test_new_session_needs_confirmation_and_leaves_the_others_alone(self):
        self.push(self.stage("ana"))
        first = self.scans(self.pc)
        second = self.stage("ana", ses="02")
        text = self.refused("CONFIRM_NEW_SESSION", self.push, second)
        for fact in ("sub-P001", "ses-02", "ses-01"):
            self.assertIn(fact, text)
        self.assertEqual(self.scans(self.pc, ses="02"), {})
        res = self.push(second, confirm_new_session=True)
        self.assertEqual(res["upload_kind"], "new_session")
        self.assertEqual(self.scans(self.pc), first)
        self.assertEqual(len(self.scans(self.pc, ses="02")), len(first))
        self.assertFalse((self.pc / "rawdata_replaced").exists())

    def test_results_without_scans_also_mean_the_id_is_taken(self):
        put(self.pc / "derivatives/fmriprep/sub-P001/anat/sub-P001_desc-preproc_T1w.nii.gz", b"someone")
        self.assertIn("results", self.refused("CONFIRM_NEW_SESSION", self.push, self.stage("ben")))

    def test_interrupted_upload_resumes_without_confirmation(self):
        bundle = self.stage("ana")
        self.push(bundle)
        # The PC lost the connection part way, leaving an rsync temporary file.
        func = self.pc / "rawdata/sub-P001/ses-01/func"
        whole = (func / "sub-P001_ses-01_task-motor_bold.nii.gz").read_bytes()
        (func / "sub-P001_ses-01_task-motor_bold.nii.gz").unlink()
        put(func / ".sub-P001_ses-01_task-motor_bold.nii.gz.Ab12Cd", whole[:40])
        res = self.push(bundle)
        self.assertEqual(res["upload_kind"], "resume")
        self.assertEqual(self.scans(self.pc),
                         files(Path(bundle["staging_dir"]) / "rawdata" / "sub-P001" / "ses-01"))
        # Uploading a complete session again changes nothing, not even the dates "needs processing" goes by.
        os.utime(func, (OLD, OLD))
        self.assertEqual(self.push(bundle)["upload_kind"], "resume")
        self.assertEqual(func.stat().st_mtime, OLD)

    def test_restaged_scans_with_the_same_content_are_the_same_scans(self):
        self.push(self.stage("ana"))
        before = files(self.pc / "rawdata/sub-P001/ses-01")
        again = self.stage("ana", name="again")
        for p in Path(again["staging_dir"]).rglob("*.nii.gz"):
            p.write_bytes(gzip.compress(gzip.decompress(p.read_bytes()), 1, mtime=12345))
        self.assertEqual(self.push(again)["upload_kind"], "resume")
        self.assertEqual(files(self.pc / "rawdata/sub-P001/ses-01"), before)

    def test_running_subject_always_refuses(self):
        bundle = self.stage("ana")
        self.run_lock("P001")
        self.refused("SUBJECT_RUNNING", self.push, bundle, overwrite_existing=True, confirm_new_session=True)
        self.assertEqual(files(self.relay), {})
        self.assertEqual(files(self.pc / "rawdata"), {})

    def test_a_different_plan_on_the_pc_fails_the_upload(self):
        bundle = self.stage("ana")
        bundle["preflight"]["passes"][0]["bold"].pop()
        text = self.refused("PLAN_MISMATCH", self.push, bundle)
        self.assertIn("task-motor_bold.nii.gz", text)

    def test_file_damaged_on_the_way_fails_the_upload(self):
        bundle = self.stage("ana")

        def runner(argv, **kwargs):
            res = default_runner(argv, **kwargs)
            for bold in (self.pc / "rawdata/sub-P001").rglob("*task-lang_bold.nii.gz"):
                bold.write_bytes(bold.read_bytes()[:-1])
            return res

        self.client = RelayClient(self.profile, runner=runner)
        self.assertIn("task-lang_bold.nii.gz", self.refused("UPLOAD_MISMATCH", self.push, bundle))

    def test_bundle_without_a_good_preflight_is_refused(self):
        bundle = self.stage("ana")
        bundle["preflight"] = {"ok": False, "passes": [], "warnings": [], "errors": ["No BOLDs"]}
        self.assertIn("No BOLDs", self.refused("VALIDATION_ERROR", self.push, bundle))
        self.assertEqual(files(self.pc / "rawdata"), {})

    def test_staged_lesion_mask_is_checked_and_never_replaces_another(self):
        self.refused("INVALID_MASK", self.push, self.stage("ana", mask=nifti((8, 8, 9), [1])))
        self.assertEqual(files(self.pc / "rawdata"), {})
        res = self.push(self.stage("ana", mask=nifti(values=[1]), name="ok"))
        self.assertTrue(res["lesion_uploaded"])
        rel = "derivatives/lesion/sub-P001/anat/sub-P001_space-T1w_desc-reviewed_mask.nii.gz"
        old = (self.pc / rel).read_bytes()
        changed = self.stage("ana", mask=nifti(values=[0, 1]), name="other")
        self.assertIn("1 file would change", self.refused("EXISTING_DATA", self.push, changed))
        self.assertEqual((self.pc / rel).read_bytes(), old)
        self.push(changed, overwrite_existing=True)
        self.assertNotEqual((self.pc / rel).read_bytes(), old)
        self.assertEqual([p.read_bytes() for p in (self.pc / "rawdata_replaced").rglob("*_mask.nii.gz")], [old])


class DirectUploadSafetyTest(LocalMachines):
    transport = "direct"

    def test_direct_mode_has_the_same_protection(self):
        self.push(self.stage("ana"))
        before = self.scans(self.pc)
        self.refused("EXISTING_DATA", self.push, self.stage("ben"))
        self.assertEqual(self.scans(self.pc), before)
        self.push(self.stage("ben", name="b"), overwrite_existing=True)
        self.assertEqual(files(next((self.pc / "rawdata_replaced").iterdir()) / "rawdata/sub-P001/ses-01"), before)
        self.assertEqual(files(self.relay), {})


class ReviewedMaskTest(LocalMachines):
    rel = "lesion/sub-P001/anat/sub-P001_space-T1w_desc-reviewed_mask.nii.gz"

    def setUp(self):
        super().setUp()
        put(self.pc / "rawdata/sub-P001/ses-01/anat/sub-P001_ses-01_T1w.nii.gz", nifti(values=[7] * 20))
        self.mask = self.root / "edited.nii.gz"

    def upload(self, data):
        return self.client.upload_reviewed_lesion("P001", str(put(self.mask, data)))

    def test_bad_masks_are_refused_before_anything_is_replaced(self):
        good = put(self.pc / "derivatives" / self.rel, nifti(values=[1, 1]))
        mine = put(self.local / self.rel, nifti(values=[1, 1]))
        before = good.read_bytes()
        shifted = ((1.0, 0, 0, -4.0), (0, 1.0, 0, -4.0), (0, 0, 1.0, -3.0))
        raw = nifti(values=[1])
        cases = {
            "uncompressed": b"\x1f\x8b" + raw,
            "truncated": gzip.compress(nifti(values=range(200)))[:-30],
            "not NIfTI": gzip.compress(nifti(values=[1], magic=1)),
            "short image": gzip.compress(raw[:-9]),
            "4D": nifti((8, 8, 8, 2), [1]),
            "other shape": nifti((8, 8, 9), [1]),
            "shifted": nifti(values=[1], affine=shifted),
            "empty": nifti(),
            "0/255": nifti(values=[255]),
            "labels": nifti(values=[1, 2]),
            "fractions": nifti(values=[0.5, 1], datatype=16),
            "NaN": nifti(values=[float("nan"), 1], datatype=16),
        }
        for name, data in cases.items():
            with self.subTest(name):
                self.refused("INVALID_MASK", self.upload, data)
                self.assertEqual(good.read_bytes(), before)
                self.assertEqual(mine.read_bytes(), before)

    def test_replaced_masks_are_backed_up_everywhere_and_failed_metrics_are_a_warning(self):
        old = {}
        for root in (self.relay / "derivatives", self.pc / "derivatives", self.local):
            old[root.parent] = put(root / self.rel, nifti(values=[1] * (3 + len(old)))).read_bytes()
        res = self.upload(nifti(values=[1], datatype=16))
        for root, data in old.items():
            self.assertEqual([p.read_bytes() for p in (root / "lesion_replaced").rglob("*.nii.gz")], [data])
        self.assertEqual((self.pc / "derivatives" / self.rel).read_bytes(), self.mask.read_bytes())
        self.assertEqual((self.local / self.rel).read_bytes(), self.mask.read_bytes())
        # There is no container here, so the metrics cannot be refreshed.
        self.assertFalse(res["metrics_updated"])
        self.assertRegex(res["warnings"][0], "previous mask")
        # The same mask again replaces nothing.
        self.upload(nifti(values=[1], datatype=16))
        self.assertEqual(len(list((self.pc / "lesion_replaced").iterdir())), 1)

    def test_metrics_are_refreshed_with_the_new_mask(self):
        put(self.root / "code/config.sh", 'image_python() { echo "$@" > "$PROJECT/metrics_args"; }\n')
        self.client = RelayClient({**self.profile, "pc_code_dir": str(self.root / "code")})
        res = self.upload(nifti(values=[1]))
        self.assertEqual((res["metrics_updated"], res["warnings"], res["backups"]), (True, [], []))
        self.assertIn("metrics P001", (self.pc / "metrics_args").read_text())

    def test_needs_the_subject_scan_and_an_idle_subject(self):
        with self.assertRaises(RelayError) as ctx:
            self.client.upload_reviewed_lesion("P404", str(put(self.mask, nifti(values=[1]))))
        self.assertEqual(ctx.exception.code, "NOT_FOUND")
        self.run_lock("P001")
        self.refused("SUBJECT_RUNNING", self.upload, nifti(values=[1]))
        self.assertEqual(files(self.local), {})


class JobStateTest(LocalMachines):
    def status(self, sub="P001"):
        return self.client.job_status(sub)

    def session(self, ses, when, sub="P001"):
        put(self.pc / f"rawdata/sub-{sub}/ses-{ses}/func/sub-{sub}_ses-{ses}_task-lang_bold.nii.gz", b"bold")
        for d in (f"ses-{ses}/func", f"ses-{ses}"):
            os.utime(self.pc / f"rawdata/sub-{sub}" / d, (when, when))

    @staticmethod
    def at(when):
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(when))

    def test_sessions_added_or_replaced_after_the_last_run_need_processing(self):
        run = OLD + 1000
        self.session("01", OLD)
        self.log("P001", "DONE", f"{self.at(run)} START sub-P001 --fast", f"{self.at(run + 5)} 1/7 scan quality",
                 f"{self.at(run + 60)} DONE: report.html")
        put(self.pc / "logs/sub-P001_plan.json", json.dumps({"passes": [{"session": "01"}]}))
        self.assertEqual(self.status()["unprocessed_sessions"], [])
        # An old copy of a session keeps its old dates, so the last plan decides.
        self.session("02", OLD)
        self.assertEqual(self.status()["unprocessed_sessions"], ["02"])
        # A session replaced since the run.
        self.session("01", run + 500)
        self.assertEqual(self.status()["unprocessed_sessions"], ["01", "02"])
        self.assertEqual(self.status()["state"], "DONE")

    def test_a_session_staged_before_the_last_run_and_uploaded_after_it_needs_processing(self):
        ana, ben = self.stage("ana"), self.stage("ben")
        for bundle in (ana, ben):
            for p in Path(bundle["staging_dir"]).rglob("*"):
                os.utime(p, (OLD, OLD))
        self.push(ana)
        for p in (self.pc / "rawdata/sub-P001").rglob("*"):
            os.utime(p, (OLD, OLD))
        self.log("P001", "DONE", f"{self.at(NEW)} START sub-P001 ", f"{self.at(NEW + 60)} DONE: report.html")
        put(self.pc / "logs/sub-P001_plan.json", json.dumps({"passes": [{"session": "01"}]}))
        self.push(ana)
        self.assertEqual(self.status()["unprocessed_sessions"], [], "uploading the same scans again is no change")
        self.push(ben, overwrite_existing=True)
        self.assertEqual(self.status()["unprocessed_sessions"], ["01"])

    def test_the_lock_decides_what_is_running_not_a_reused_pid(self):
        self.session("01", OLD)
        self.log("P001", "RUNNING", f"{self.at(OLD)} 1/7 scan quality", f"{self.at(OLD + 9)} 3/7 events")
        put(self.pc / "logs/sub-P001_pipeline.pid", f"{os.getpid()}\n")
        status = self.status()
        self.assertEqual((status["state"], status["step_index"], status["pid"]), ("FAILED", 3, None))
        self.run_lock("P001")
        self.assertEqual((self.status()["state"], self.status()["pid"]), ("RUNNING", os.getpid()))

    def test_progress_starts_over_with_each_run(self):
        done = [f"{self.at(OLD)} 1/7 scan quality", f"{self.at(OLD + 9)} DONE: report.html"]
        self.session("01", OLD)
        # Failed before its first step, with and without the START header.
        for start in ([], [f"{self.at(NEW)} START sub-P001 "]):
            self.log("P001", "FAILED", *done, *start, f"{self.at(NEW)} FAILED (exit 1). Restoring outputs.")
            status = self.status()
            self.assertEqual((status["state"], status["step_index"]), ("FAILED", 0), status)
            self.assertNotIn("7/7", status["step_label"])
        # Launched, nothing logged yet.
        self.run_lock("P001")
        for start in ([], [f"{self.at(NEW)} START sub-P001 "]):
            self.log("P001", "RUNNING", *done, *start)
            status = self.status()
            self.assertEqual((status["state"], status["step_index"]), ("RUNNING", 0), status)
            self.assertNotIn("7/7", status["step_label"])

    def test_run_with_failed_checks_is_finished_but_marked(self):
        self.session("01", OLD)
        self.log("P001", "DONE_REVIEW", f"{self.at(OLD)} START sub-P001 ", f"{self.at(OLD)} 1/7 scan quality",
                 f"{self.at(OLD + 9)} DONE_REVIEW: report.html")
        status = self.status()
        self.assertEqual((status["state"], status["step_index"], status["step_total"]), ("DONE_REVIEW", 7, 7))
        self.assertEqual(status["step_label"], "7/7 complete (review failed checks)")

    def test_one_bad_byte_does_not_hide_the_list(self):
        self.session("01", OLD)
        put(self.pc / "rawdata/participants.tsv", b"participant_id\tpopulation\tnote\nsub-P001\tstroke\tl\xe9sion\n")
        listed = self.client.list_subjects()
        self.assertEqual([(s["subject_id"], s["population"]) for s in listed], [("P001", "stroke")])
        # Merging a new row keeps the byte as it was.
        self.push(self.stage("ben", sub="P002"))
        self.assertIn(b"l\xe9sion", (self.pc / "rawdata/participants.tsv").read_bytes())

    def spawn(self, *words):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *words])
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        put(self.pc / "logs/sub-P001_pipeline.pid", f"{proc.pid}\n")
        time.sleep(0.2)
        return proc

    def test_stop_signals_only_this_subjects_run(self):
        # The PID in the file belongs to something else: another program, another subject, a longer ID.
        for words in (["P001"], ["process_subject.sh", "P002"], ["process_subject.sh", "P0011"]):
            with self.subTest(words):
                proc = self.spawn(*words)
                fd = self.run_lock("P001")
                self.refused("REMOTE_ERROR", self.client.stop_job, "P001")
                self.assertIsNone(proc.poll())
                fcntl.flock(fd, fcntl.LOCK_UN)
        # Without the lock nothing is running, whatever the PID says.
        proc = self.spawn("process_subject.sh", "--fast", "P001")
        self.assertFalse(self.client.stop_job("P001")["stopped"])
        self.assertIsNone(proc.poll())
        self.run_lock("P001")
        self.assertTrue(self.client.stop_job("P001")["stopped"])
        proc.wait(timeout=5)

    def test_second_subject_needs_confirmation_while_one_runs(self):
        put(self.root / "code/process_subject.sh", '#!/bin/bash\necho "$*" >> "$(dirname "$0")/started"\n'
            'echo "started (PID 42)"\n').chmod(0o755)
        client = RelayClient({**self.profile, "pc_code_dir": str(self.root / "code")})
        started = self.root / "code/started"
        self.run_lock("P002")
        self.assertIn("sub-P002", self.refused("OTHER_JOB_RUNNING", client.start_job, "P001"))
        self.assertFalse(started.exists())
        self.assertEqual(client.start_job("P001", allow_concurrent=True)["pid"], 42)
        self.assertEqual(started.read_text(), "P001\n")


class SyncResultsTest(LocalMachines):
    table = "rest/sub-P001/sub-P001_desc-fc_summary.tsv"

    def test_newer_and_replaced_files_are_safe_on_this_mac(self):
        put(self.pc / "derivatives" / self.table, "14 seeds", OLD)
        put(self.pc / "derivatives/reports/sub-P001.html", "rerun", NEW)
        put(self.pc / "derivatives/fmriprep/sub-P001/figures/sub-P001_dseg.svg", "<svg/>")
        put(self.local / self.table, "24 seeds", NEW)
        put(self.local / "reports/sub-P001.html", "earlier", OLD)
        res = self.client.sync_results("P001")
        self.assertEqual((self.local / self.table).read_text(), "24 seeds")
        self.assertEqual((self.local / "reports/sub-P001.html").read_text(), "rerun")
        self.assertEqual((self.local / "fmriprep/sub-P001/figures/sub-P001_dseg.svg").read_text(), "<svg/>")
        relay, mac = res["machines"]
        self.assertEqual(relay, {"machine": "Mac mini", "replaced": 0, "kept_newer": 0, "backup_dir": ""})
        self.assertEqual((mac["machine"], mac["kept_newer"], mac["replaced"]), ("This Mac", 1, 1))
        self.assertEqual(files(mac["backup_dir"]), {"reports/sub-P001.html": b"earlier"})
        self.assertNotIn(self.local, Path(mac["backup_dir"]).parents)

    def test_what_happened_on_the_mac_mini_is_reported_too(self):
        put(self.pc / "derivatives" / self.table, "14 seeds, rerun", OLD)
        put(self.relay / "derivatives" / self.table, "24 seeds", NEW)
        put(self.pc / "derivatives/reports/sub-P001.html", "rerun", NEW)
        put(self.relay / "derivatives/reports/sub-P001.html", "earlier", OLD)
        mask = "lesion/sub-P001/anat/sub-P001_space-T1w_desc-reviewed_mask.nii.gz"
        put(self.pc / "derivatives" / mask, b"new review", NEW)
        put(self.relay / "derivatives" / mask, b"older review", OLD)
        res = self.client.sync_results("P001")
        self.assertEqual((self.local / self.table).read_text(), "24 seeds")
        relay, mac = res["machines"]
        self.assertEqual((relay["machine"], relay["kept_newer"], relay["replaced"]), ("Mac mini", 1, 1))
        self.assertEqual(files(relay["backup_dir"]), {"reports/sub-P001.html": b"earlier"})
        self.assertEqual((mac["kept_newer"], mac["replaced"], mac["backup_dir"]), (0, 0, ""))
        for fact in ("does not get the PC's version", "reviewed lesion mask of sub-P001"):
            self.assertTrue(any(w.startswith("Mac mini: ") and fact in w for w in res["warnings"]), res["warnings"])

    def test_large_files_stay_and_reviewed_masks_are_not_replaced(self):
        mask = "lesion/sub-P001/anat/sub-P001_space-T1w_desc-reviewed_mask.nii.gz"
        put(self.pc / "derivatives" / mask, b"older review", NEW)
        put(self.local / mask, b"my review", OLD)
        kept = (self.local / mask).read_bytes()
        put(self.pc / "derivatives/fmriprep/sub-P001/func/sub-P001_task-lang_bold.nii.gz", b"huge")
        put(self.pc / "derivatives/firstlevel/sub-P001/estimates/a.npz", "huge")
        self.client.sync_results("P001")
        self.assertEqual(files(self.local), {mask: kept})

    def test_warnings_reach_the_app(self):
        put(self.pc / "derivatives" / self.table, "14 seeds", OLD)
        put(self.pc / "derivatives/rest/sub-P001/sub-P001_desc-fc_other.tsv", "new", NEW)
        put(self.local / self.table, "24 seeds", NEW)
        put(self.local / "surface/sub-P001/view.html", "local")
        warnings = self.client.sync_results("P001")["warnings"]
        self.assertTrue(any("different versions" in w for w in warnings), warnings)
        self.assertTrue(any("surface/sub-P001" in w for w in warnings), warnings)

    def test_unknown_subject_fails(self):
        put(self.pc / "derivatives" / self.table, "t")
        self.assertIn("P404", self.refused("RSYNC_ERROR", self.client.sync_results, "P404"))

    def test_running_subject_needs_confirmation(self):
        put(self.pc / "derivatives" / self.table, "half written")
        self.run_lock("P001")
        for sub in ("P001", ""):
            self.assertIn("sub-P001", self.refused("SUBJECT_RUNNING", self.client.sync_results, sub))
        self.assertEqual(files(self.local), {})
        self.client.sync_results("P001", allow_running=True)
        self.assertEqual((self.local / self.table).read_text(), "half written")

    def test_outdated_script_on_the_relay_is_not_run(self):
        put(self.root / "oldcode/sync_from_pc.sh", "#!/bin/bash\ntouch \"$LOCAL_PROJECT/ran\"\n").chmod(0o755)
        client = RelayClient({**self.profile, "relay_code_dir": str(self.root / "oldcode")})
        self.assertIn("older version", self.refused("RSYNC_ERROR", client.sync_results, "P001"))
        self.assertFalse((self.relay / "ran").exists())
        relay = client.check_connectivity(dcm2niix_finder=lambda _: "")["relay"]
        self.assertFalse(relay["ok"])
        self.assertIn("older version", relay["detail"])


class OddPathsTest(LocalMachines):
    names = ("relay dir;touch oops", "pc's $(touch oops)", "my mac")

    def test_every_transfer_takes_paths_literally(self):
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.root)
        self.push(self.stage("ana"))
        self.assertTrue(self.scans(self.pc))
        mask = put(self.root / "my mask.nii.gz", nifti(values=[1]))
        self.client.upload_reviewed_lesion("P001", str(mask))
        put(self.pc / "derivatives/rest/sub-P001/a b.tsv", "a")
        self.client.sync_results("P001")
        self.assertEqual((self.local / "rest/sub-P001/a b.tsv").read_text(), "a")
        self.assertEqual(sorted(p.name for p in self.root.iterdir() if p.name != "ssh.log"),
                         sorted([*self.names, "bin", "my mask.nii.gz", "staged-ana-P001-01"]))


class ProfilePathTest(LocalMachines):
    def test_remote_paths_must_be_absolute(self):
        for key in ("relay_root", "relay_code_dir", "pc_project_root", "pc_software_root", "pc_code_dir"):
            with self.subTest(key):
                self.assertIn(key, self.refused("CONFIG_ERROR", RelayClient, {**self.profile, key: "~/data"}))


class WorkerFlagsTest(LocalMachines):
    def test_confirmation_flags_pass_through_the_worker(self):
        def call(cmd, **params):
            with mock.patch.object(worker.profiles, "get_profile", return_value=self.profile):
                return worker.dispatch(cmd, params)

        first = self.stage("ana")
        call("push_staged", bundle=first)
        with self.assertRaises(RelayError):
            call("push_staged", bundle=self.stage("ana", ses="02"))
        self.assertEqual(call("push_staged", bundle=self.stage("ana", ses="02", name="b"),
                              confirm_new_session=True)["upload_kind"], "new_session")
        self.assertEqual(call("push_staged", bundle=self.stage("ben"),
                              overwrite_existing=True)["upload_kind"], "replace")
        put(self.pc / "derivatives/rest/sub-P001/a.tsv", "a")
        self.run_lock("P001")
        self.assertEqual(call("sync_results", subject_id="P001", allow_running=True)["warnings"], [])


if __name__ == "__main__":
    unittest.main()
