"""A throwaway BIDS project and stand-ins for Apptainer, fMRIPrep, MRIQC and flock. Invented data only.

The stand-ins write small text files whose content says which attempt (STAMP), fieldmaps and T1w made them,
so a test can tell a fresh output from a leftover one.
"""

import contextlib
import gzip
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]

FAKE_FMRIPREP = r'''
import json, os, re, sys, time
from pathlib import Path

a = sys.argv[1:]
bids, out = Path(a[0]), Path(a[1])
sub = a[a.index("--participant-label") + 1]
fast, stamp = "--fs-no-reconall" in a, os.environ.get("STAMP", "")


def hook(when):  # FAIL_AT / SLEEP_AT = "<text in the view's path>:<start|end>"
    for name in ("FAIL_AT", "SLEEP_AT"):
        key, _, moment = os.environ.get(name, "").partition(":")
        if key and key in str(bids) and moment == when:
            if name == "FAIL_AT":
                sys.exit("crash")
            Path(os.environ["PROJECT"], "sleeping").write_text(str(os.getpid()))
            time.sleep(60)


def put(path, text):  # like fMRIPrep, unlink a file before writing it anew
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    path.write_text(text)


hook("start")
put(out / "dataset_description.json", json.dumps({"GeneratedBy": [
    {"Name": "fMRIPrep", "Version": os.environ.get("FAKE_VERSION", "25.2.8")}]}))
sd = out / f"sub-{sub}"
t1w = sorted(bids.rglob("*_T1w.nii.gz"))[0]
put(sd / f"ses-{t1w.name.split('_ses-')[1].split('_')[0]}/log/run/fmriprep.toml",
    f'[environment]\nversion = "{os.environ.get("FAKE_VERSION", "25.2.8")}"\n')
if "--derivatives" not in a:
    anat = out / t1w.relative_to(bids).parent
    stem = t1w.name.removesuffix("_T1w.nii.gz")
    source = json.dumps({"stamp": stamp, "t1w": t1w.read_bytes().hex()})
    put(anat / f"{stem}_desc-preproc_T1w.nii.gz", source)
    put(anat / f"{stem}_from-orig_to-T1w_mode-image_xfm.txt", source)
    if not fast:
        subjects = Path(a[a.index("--fs-subjects-dir") + 1])
        for hemi, h in (("L", "lh"), ("R", "rh")):
            annot = subjects / re.match("sub-[^_]+(_ses-[^_]+)?", stem)[0] / "label" / f"{h}.aparc.annot"
            if not annot.exists():  # recon-all keeps whatever is there
                put(annot, source)
                put(annot.parents[1] / "mri/orig/001.mgz", "")
            put(anat / f"{stem}_hemi-{hemi}_pial.surf.gii", annot.read_text())
fmaps = [p.name for p in sorted(bids.rglob("*_epi.nii.gz"))]
runs = []
for bold in sorted(bids.rglob("*_bold.nii.gz")):
    stem = bold.name.split("_bold.")[0]
    runs.append(stem)
    names = ["_desc-confounds_timeseries.tsv", "_desc-confounds_timeseries.json"]
    if "T1w" in a:
        names += ["_space-T1w_desc-preproc_bold.nii.gz", "_space-T1w_desc-brain_mask.nii.gz",
                  "_space-T1w_desc-preproc_bold.json", "_space-T1w_boldref.nii.gz"]
    if not fast:
        names += [f"_hemi-{h}_space-fsnative_bold.func.gii" for h in "LR"]
    for name in names:
        put(out / bold.relative_to(bids).parent / (stem + name), json.dumps({"stamp": stamp, "fmaps": fmaps}))
    method = "PEB/PEPOLAR" if "--use-syn-sdc" not in a else 'FLB ("fieldmap-less", SyN)'
    put(sd / "figures" / f"{stem}_desc-summary_bold.html",
        f"<li>Susceptibility distortion correction: {method}</li>")
put(sd / "figures" / f"sub-{sub}_desc-about_T1w.html", stamp)
hook("end")
(out / f"sub-{sub}.html").write_text(f"{stamp} report on " + " ".join(runs))  # in place, as fMRIPrep does
print("fMRIPrep finished successfully!")
'''

FAKE_MRIQC = r'''
import hashlib, json, sys
from pathlib import Path

bids, out, level = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
if level == "participant":
    sub = sys.argv[sys.argv.index("--participant-label") + 1]
    for scan in (bids / f"sub-{sub}").rglob("*.nii.gz"):
        if scan.name.endswith(("_bold.nii.gz", "_T1w.nii.gz")):
            dest = out / scan.relative_to(bids).with_suffix("").with_suffix(".json")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps({"provenance": {"md5sum": hashlib.md5(scan.read_bytes()).hexdigest()}}))
            (out / scan.name.replace(".nii.gz", ".html")).write_text("mriqc")
'''

# Stands in for every analysis script run inside the fMRIPrep image. FAIL_STEP=name[:exit code],
# SLEEP_STEP=name, where name is the script's stem, with the action for check_outputs and lesion_seg.
FAKE_STEP = r'''
import os, subprocess, sys, time
from pathlib import Path

script, args = Path(sys.argv[1]), sys.argv[2:]
name = script.stem + (f".{args[0]}" if script.stem in ("check_outputs", "lesion_seg") else "")
deriv, stamp = Path(os.environ["PROJECT"]) / "derivatives", os.environ.get("STAMP", "")
sub = next((x.removeprefix("sub-") for x in args if (deriv / f"../rawdata/sub-{x.removeprefix('sub-')}").is_dir()), "")
with open(Path(os.environ["PROJECT"]) / "steps.log", "a") as f:
    print(name, *args, file=f)


def put(rel, text=stamp):
    path = deriv / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


if name == "make_report":
    put(f"reports/sub-{sub}.html")
if name == "shift_events":
    put(f"events/sub-{sub}/events.tsv")
if name == "check_outputs.record":
    put(f"validation/sub-{sub}/inventory.tsv")
if name == "lesion_seg.metrics":
    put(f"lesion/sub-{sub}/anat/sub-{sub}_desc-lesion_qc.png")
if name == "firstlevel":
    put(f"firstlevel/sub-{sub}/sub-{sub}_summary.tsv", f"subject\ttask\n{sub}\t{stamp}\n")
if name == "surface_report":
    put(f"surface/sub-{sub}/panels.txt")
if name == "resting_state":
    put(f"rest/sub-{sub}/rest.txt")
if os.environ.get("SLEEP_STEP") == name:  # a container whose worker outlives a killed parent
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    Path(os.environ["PROJECT"], "sleeping").write_text(f"{os.getpid()} {child.pid}")
    time.sleep(60)
fail, _, code = os.environ.get("FAIL_STEP", "").partition(":")
if fail == name:
    sys.exit(int(code or 7))
'''

# Stands in for lesion_seg.py run in the nnU-Net image: a mask on the T1w's grid that depends on STAMP, and its metrics.
FAKE_LESION = r'''
import gzip, hashlib, json, os
from pathlib import Path

root = Path(os.environ["PROJECT"])
t1w = sorted(root.glob("rawdata/sub-*/**/anat/*_T1w.nii.gz"))[0]
sub = t1w.name.split("_")[0]
image = bytearray(gzip.decompress(t1w.read_bytes()))
image[400:440] = os.environ["STAMP"].encode().ljust(40)
stem = root / f"derivatives/lesion/{sub}/anat/{sub}_space-T1w_desc-nnunet"
stem.parent.mkdir(parents=True, exist_ok=True)
Path(f"{stem}_mask.nii.gz").write_bytes(gzip.compress(bytes(image), mtime=0))
Path(f"{stem}_metrics.json").write_text(json.dumps({
    "mask_sha256": hashlib.sha256(Path(f"{stem}_mask.nii.gz").read_bytes()).hexdigest(),
    "input_t1w": str(t1w), "input_t1w_sha256": hashlib.sha256(t1w.read_bytes()).hexdigest()}))
'''

# work/ on another disk than derivatives/, as far as Python can tell.
OTHER_DISK = r'''
import errno, os, pathlib

work = pathlib.Path(os.environ["PROJECT"], "work")
stat, rename = pathlib.Path.stat, os.rename


def other_stat(self, **how):
    found = stat(self, **how)
    return os.stat_result((*found[:2], found.st_dev + 1, *found[3:])) if self == work else found


def other_rename(source, target):
    if (work in pathlib.Path(source).parents) != (work in pathlib.Path(target).parents):
        raise OSError(errno.EXDEV, os.strerror(errno.EXDEV), str(source), None, str(target))
    rename(source, target)


pathlib.Path.stat, os.rename = other_stat, other_rename
'''

# The host's python3: the pipeline's own preprocess.py and lesion_seg.py run for real.
PYTHON = r'''#!/usr/bin/env bash
case "$(basename -- "$1")" in
    shift_events.py|make_report.py|group_tables.py) exec "$FAKE_PYTHON" "$FAKES/step.py" "$@" ;;
esac
exec "$FAKE_PYTHON" "$@"
'''

APPTAINER = r'''#!/usr/bin/env bash
mode=$1; shift
while [[ "$1" == -* ]]; do case $1 in -B) shift 2 ;; *) shift ;; esac; done
image=$(basename "$1"); shift
case "$image" in
    mriqc*) exec "$FAKE_PYTHON" "$FAKES/mriqc.py" "$@" ;;
    nnunet*) exec "$FAKE_PYTHON" "$FAKES/lesion.py" ;;
esac
if [[ $mode == run ]]; then exec "$FAKE_PYTHON" "$FAKES/fmriprep.py" "$@"; fi
shift 4  # sh -c '...' _
exec "$FAKE_PYTHON" "$FAKES/step.py" "$@"
'''

FLOCK = r'''#!{python}
"""flock(1) for machines without util-linux: flock [-n] (FD | FILE COMMAND...), flock -u FD"""
import fcntl, os, subprocess, sys

args = sys.argv[1:]
if args[0] == "-u":
    sys.exit(fcntl.flock(int(args[1]), fcntl.LOCK_UN))
wait = args[0] != "-n"
args = args if wait else args[1:]
try:
    fd = int(args[0]) if len(args) == 1 else os.open(args[0], os.O_RDWR | os.O_CREAT, 0o666)
    fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
except BlockingIOError:
    sys.exit(1)
sys.exit(subprocess.call(args[1:]) if len(args) > 1 else 0)
'''


def nifti(volumes=100, tag=""):
    """Bytes of a gzipped file with a valid 4D NIfTI-1 header; `tag` changes the content, not the length."""
    header = bytearray(540)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 4, 2, 2, 2, volumes, 1, 1, 1)
    header[400:400 + len(tag)] = tag.encode()
    return gzip.compress(bytes(header), mtime=0)


class Project:
    """An invented dataset under `root`, run with the stand-ins above."""

    def __init__(self, root, sub="T01"):
        self.root, self.sub = Path(root), sub
        self.raw, self.deriv = self.root / "rawdata", self.root / "derivatives"
        self.main = self.deriv / "fmriprep" / f"sub-{sub}"
        self.raw.mkdir(parents=True, exist_ok=True)
        (self.raw / "dataset_description.json").write_text('{"Name": "invented", "BIDSVersion": "1.8.0"}')
        self.fakes = self.root / "fakes"
        self.fakes.mkdir()
        for name, text in (("fmriprep.py", FAKE_FMRIPREP), ("mriqc.py", FAKE_MRIQC), ("step.py", FAKE_STEP),
                           ("lesion.py", FAKE_LESION)):
            (self.fakes / name).write_text(text)
        image = self.root / "software/containers/nnunet-lesion.sif"
        image.parent.mkdir(parents=True)
        image.touch()
        shims = self.root / "bin"
        shims.mkdir()
        for name, text in (("apptainer", APPTAINER), ("flock", FLOCK.replace("{python}", sys.executable)),
                           ("python3", PYTHON)):
            self.shim(name, text)
        (self.root / "license.txt").write_text("x")
        self.env = {**os.environ, "PROJECT": str(self.root), "SOFTWARE": str(self.root / "software"),
                    "FS_LICENSE": str(self.root / "license.txt"), "FAKES": str(self.fakes),
                    "FAKE_PYTHON": sys.executable, "PATH": f"{shims}:{os.environ['PATH']}",
                    "PYTHONDONTWRITEBYTECODE": "1"}

    def shim(self, name, text):
        (self.root / "bin" / name).write_text(text)
        (self.root / "bin" / name).chmod(0o755)

    def without_apptainer(self):
        """As inside the fMRIPrep container: its tools are called directly, and there is no MRIQC."""
        (self.root / "bin" / "apptainer").unlink()
        self.shim("fmriprep", '#!/usr/bin/env bash\nexec "$FAKE_PYTHON" "$FAKES/fmriprep.py" "$@"\n')
        self.shim("python", '#!/usr/bin/env bash\nexec "$FAKE_PYTHON" "$FAKES/step.py" "$@"\n')

    def split_disks(self):
        """From now on, renaming between work/ and derivatives/ fails in Python."""
        (self.fakes / "site").mkdir()
        (self.fakes / "site/sitecustomize.py").write_text(OTHER_DISK)
        self.env["PYTHONPATH"] = str(self.fakes / "site")

    # ---- raw data
    def image(self, rel, meta=None, tag="", volumes=100):
        path = self.raw / f"sub-{self.sub}" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)  # a re-upload replaces the file, it does not edit the inode
        path.write_bytes(nifti(volumes, tag or path.name[:100]))
        if meta is not None:
            path.with_suffix("").with_suffix(".json").write_text(json.dumps(meta))
        return path

    def t1w(self, ses="01", tag=""):
        return self.image(f"ses-{ses}/anat/sub-{self.sub}_ses-{ses}_T1w.nii.gz", {}, tag)

    def bold(self, task="production", ses="01", run="01", tag="", meta=None):
        path = self.image(
            f"ses-{ses}/func/sub-{self.sub}_ses-{ses}_task-{task}_run-{run}_bold.nii.gz",
            {"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05, "RepetitionTime": 2.0,
             "SliceTiming": [0, 1], "EchoTime": 0.03, **(meta or {})}, tag)
        if task != "hcprest":
            path.with_name(path.name.replace("_bold.nii.gz", "_events.tsv")).write_text(
                "onset\tduration\ttrial_type\n1\t2\tsprod\n")
        return path

    def fieldmap(self, run, targets, ses="01"):
        """An AP/PA pair meant for the BOLD paths in `targets`."""
        intended = [str(p.relative_to(self.raw / f"sub-{self.sub}")) for p in targets]
        return [self.image(
            f"ses-{ses}/fmap/sub-{self.sub}_ses-{ses}_dir-{d}_run-{run}_epi.nii.gz",
            {"PhaseEncodingDirection": axis, "TotalReadoutTime": 0.05, "RepetitionTime": 7,
             "IntendedFor": intended}) for d, axis in (("AP", "j-"), ("PA", "j"))]

    # ---- running things
    def command(self, action, *flags):
        command = ["--license", "x", "--", sys.executable, str(self.fakes / "fmriprep.py")] if action == "run" else []
        return [sys.executable, str(CODE / "preprocess.py"), action, self.sub, *flags, *command]

    def preprocess(self, action, *flags, stamp="", **env):
        return subprocess.run(self.command(action, *flags), env={**self.env, "STAMP": stamp, **env},
                              capture_output=True, text=True)

    def asleep(self, proc):
        """Wait until a stand-in told to sleep does so. Returns the process IDs that must not survive."""
        deadline = time.time() + 30
        while not (self.root / "sleeping").exists() or not (self.root / "sleeping").read_text():
            if time.time() > deadline or proc.poll() is not None:
                raise AssertionError("never got there")
            time.sleep(0.05)
        return [int(pid) for pid in (self.root / "sleeping").read_text().split()]

    def process(self, *flags, stamp="", code=CODE, **env):
        return subprocess.run(["bash", str(code / "process_subject.sh"), "--foreground", *flags, self.sub],
                              env={**self.env, "STAMP": stamp, **env}, capture_output=True, text=True)

    def start(self, *flags, **env):
        """process_subject.sh in the foreground of a new session, for signals."""
        return subprocess.Popen(["bash", str(CODE / "process_subject.sh"), "--foreground", *flags, self.sub],
                                env={**self.env, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True,
                                # Tests run with `&` ignore INT, and bash cannot trap what it inherits as ignored.
                                preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))

    @staticmethod
    def power_cut(proc):
        """End `proc` and everything it started, without any chance to clean up."""
        if not shutil.which("ps"):
            raise unittest.SkipTest("needs ps")
        listed = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, check=True).stdout
        parents = [tuple(map(int, line.split())) for line in listed.splitlines()]
        tree = [proc.pid]
        for pid in tree:
            tree += [child for child, parent in parents if parent == pid]
        for pid in tree:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        proc.communicate()

    @staticmethod
    def alive(pids):
        found = []
        for pid in pids:
            try:
                os.kill(pid, 0)
                found.append(pid)
            except ProcessLookupError:
                pass
        return found

    def steps(self):
        log = self.root / "steps.log"
        return [line.split()[0] for line in log.read_text().splitlines()] if log.exists() else []

    def status(self):
        return (self.root / "logs" / f"sub-{self.sub}_status").read_text().strip()

    def output(self, bold, name="space-T1w_desc-preproc_bold.nii.gz", group="fmriprep"):
        """What the stand-in recorded in one output of a raw BOLD: {"stamp", "fmaps"}."""
        rel = Path(bold).relative_to(self.raw)
        return json.loads((self.deriv / group / rel.parent / f"{rel.name.split('_bold.')[0]}_{name}").read_text())
