#!/usr/bin/env python3
"""Pack minimal per-participant neuroimaging data for offline Brainsight TMS Studio use."""

from __future__ import annotations

import argparse
import json
import tempfile
import shutil
import sys
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from brainsight_plan import Study, require, sha
import brainsight_sources as sources


# Copy one file with private permissions, verify its SHA-256, and record it for the manifest.
def _copy_entry(src: Path, dst: Path, out_root: Path, records: list[dict], seen: set[Path]) -> None:
    if dst in seen:
        return
    require(src.is_file(), f"Missing source file {src.name}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst, follow_symlinks=True)
    dst.chmod(0o600)
    require(sha(src) == sha(dst), f"Copy failed verification for {src.name}")
    seen.add(dst)
    rel = dst.relative_to(out_root).as_posix()
    records.append({"path": rel, "bytes": dst.stat().st_size, "sha256": sha(dst)})


# Stage a self-contained .tmsdata bundle on the same filesystem and rename it into place atomically.
def pack_subject(subject: str, derivatives: Path, out_dir: Path, anat_session: str | None = None) -> dict:
    deriv = sources.resolve_derivatives(derivatives)
    out = Path(out_dir).expanduser().absolute()
    require(not out.is_symlink(), "Pack destination cannot be a symlink")
    out = out.resolve()
    require(not any((d / ".git").exists() for d in (out, *out.parents)),
            "Choose a private output folder outside a Git work tree")
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())),
            f"Output directory is not empty: {out}")
    study = Study(subject, deriv, anat_session)
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".tmsdata-") as temp:
        staging = Path(temp) / "pack"
        staging.mkdir(mode=0o700)
        report = _pack(study, staging)
        # Same filesystem, no partially copied tree visible at the destination.
        staging.rename(out)
    return {**report, "out": str(out), "manifest": str(out / "MANIFEST.json")}


# Collect anatomy, surfaces, task/rest maps, and FreeSurfer annotations into MANIFEST.json.
def _pack(study, out_root):
    deriv, sub = study.deriv, f"sub-{study.subject}"
    out_deriv = out_root / "derivatives"

    records: list[dict] = []
    seen: set[Path] = set()

    def _pack_from_deriv(src: Path) -> None:
        rel = src.relative_to(deriv)
        _copy_entry(src, out_deriv / rel, out_root, records, seen)

    # 1. Core fMRIPrep anatomy inputs (T1w, JSON, aparcaseg, brain_mask)
    for p in study.inputs:
        _pack_from_deriv(p)

    # 2. Cortical surfaces, sulcal shading, and cortex masks (pial, midthickness, white, sulc, cortex)
    for hemi in ("L", "R"):
        for kind in ("pial", "midthickness", "white", "sulc", "cortex"):
            sp = sources.find_surface_file(deriv, study.subject, hemi, kind, study.anat_session)
            if sp is not None:
                _pack_from_deriv(sp)

    # 2b. Surface metrics (myelin, boldSignal, restSignal) and per-task coverage masks
    for hemi in ("L", "R"):
        for kind in ("myelin", "boldSignal", "restSignal"):
            mp = sources.metric_path(study, hemi, kind)
            if mp.is_file():
                _pack_from_deriv(mp)

    surface_dir = deriv / "surface" / sub
    if surface_dir.is_dir():
        for cov in sorted(surface_dir.glob(f"{sub}_task-*_desc-coverage.npz")):
            if cov.is_file():
                _pack_from_deriv(cov)

    # 3. Firstlevel pooled volume z-maps + per-run z-maps + all task_versions maps & GLS runs.npz
    for key, p in sorted(study.maps.items()):
        _pack_from_deriv(p)
        for run in sources.run_files(p):
            _pack_from_deriv(run)

    for key, versions in sorted(study.task_versions.items()):
        for version, source in versions.items():
            if isinstance(source, tuple):
                for p in source:
                    _pack_from_deriv(p)
            else:
                _pack_from_deriv(source)
                for run in sources.run_files(source):
                    _pack_from_deriv(run)
                if version == "blockVolume":
                    runs_npz = source.parent / "runs.npz"
                    if runs_npz.is_file():
                        _pack_from_deriv(runs_npz)

    vol_root = deriv / "firstlevel" / sub / "temporal" / "volume"
    if vol_root.is_dir():
        for task_dir in sorted(vol_root.iterdir()):
            if task_dir.is_dir():
                runs_npz = task_dir / "runs.npz"
                if runs_npz.is_file():
                    _pack_from_deriv(runs_npz)

    # 4. Firstlevel surface z-maps (if present)
    for p_l, p_r in study.surface_maps.values():
        _pack_from_deriv(p_l)
        _pack_from_deriv(p_r)

    # 5. Resting-state FC surface maps (if present)
    for p_l, p_r in study.rest_seeds.values():
        _pack_from_deriv(p_l)
        _pack_from_deriv(p_r)

    masks = deriv / "rest" / sub / f"{sub}_seed_masks.npz"
    if masks.is_file():
        _pack_from_deriv(masks)

    # 6. FreeSurfer annotation and shading inputs, retaining the chosen session.
    for rel_sub in ("surf/lh.sulc", "surf/rh.sulc", "label/lh.aparc.annot", "label/rh.aparc.annot"):
        fs_file = sources.find_freesurfer_file(deriv, study.subject, rel_sub, study.anat_session)
        if fs_file is not None:
            dst = out_deriv / "fmriprep/sourcedata/freesurfer" / fs_file.parents[1].name / rel_sub
            _copy_entry(fs_file, dst, out_root, records, seen)

    records.sort(key=lambda r: r["path"])
    total_bytes = sum(r["bytes"] for r in records)
    manifest = {
        "subject": study.subject,
        "t1_sha256": study.refhash,
        "anat_session": study.anat_session,
        "models": study.models,
        "derivatives_root": "derivatives",
        "file_count": len(records),
        "total_bytes": total_bytes,
        "files": records,
    }
    require(all(sha(p) == study.inputs_hash[study.source_key(p)] for p in study.inputs),
            "Anatomy changed while packing. Reload.")
    manifest_path = out_root / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest_path.chmod(0o600)

    return {
        "subject": study.subject,
        "file_count": len(records),
        "total_bytes": total_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject", help="Participant ID (e.g. SUB01 or sub-SUB01)")
    parser.add_argument("--derivatives", type=Path, required=True, help="Source derivatives or project root")
    parser.add_argument("--out", type=Path, required=True, help="Destination .tmsdata directory")
    parser.add_argument("--anat-session", default=None, help="Optional anatomical session (e.g. ses-01)")
    try:
        args = parser.parse_args(argv)
        res = pack_subject(args.subject, args.derivatives, args.out, args.anat_session)
        print(json.dumps(res, allow_nan=False))
        return 0
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
