"""Discovery of native fMRIPrep, FreeSurfer and functional derivatives.

Keep the BIDS path of each input, even if its contents live behind a symlink.
Discovery, planning and packing must make the same model and session choices.
"""

from pathlib import Path
import os
import re
import stat as stat_mod

import nibabel as nib


# Accept either the derivatives folder itself or a study root containing derivatives/.
def resolve_derivatives(root):
    root = Path(root).expanduser().resolve()
    if (root / "fmriprep").is_dir() or (root / "firstlevel").is_dir():
        return root
    return root / "derivatives" if (root / "derivatives").is_dir() else root


# Extract ses-<id> from filename or parent folder and error if they disagree.
def extract_session(path):
    match = re.search(r"_(ses-[A-Za-z0-9]+)_", path.name)
    parent = path.parent.parent.name
    folder = parent if re.fullmatch(r"ses-[A-Za-z0-9]+", parent) else None
    if match and folder and match[1] != folder:
        raise ValueError(f"Anatomical session conflict in {path.name}")
    return match[1] if match else folder


# Find native-space (no _space- tag) fMRIPrep anatomical files across anat/ and ses-*/anat/.
def _anatomy_files(deriv, subject, suffix, session=None):
    sub = f"sub-{subject}"
    root = deriv / "fmriprep" / sub
    dirs = [root / "anat"]
    dirs.extend(d / "anat" for d in sorted(root.glob("ses-*")) if re.fullmatch(r"ses-[A-Za-z0-9]+", d.name))
    prefix = re.compile(re.escape(sub) + r"(?:_ses-[A-Za-z0-9]+)?_")
    return [
        p for d in dirs for p in sorted(d.glob(f"{sub}_*{suffix}"))
        if prefix.match(p.name) and "_space-" not in p.name and p.is_file()
        and (session is None or extract_session(p) == session)
    ]


# Locate native preprocessed T1w volumes for a subject.
def find_t1_files(deriv, subject, session=None):
    pattern = re.compile(rf"sub-{re.escape(subject)}(?:_ses-[A-Za-z0-9]+)?_desc-preproc_T1w\.nii\.gz")
    return [p for p in _anatomy_files(deriv, subject, "desc-preproc_T1w.nii.gz", session)
            if pattern.fullmatch(p.name)]


# Find one native GIFTI surface or shape file for a hemisphere, rejecting ambiguous sessions.
def find_surface_file(deriv, subject, hemi, kind, anat_session=None):
    suffix = {"sulc": "sulc.shape.gii", "cortex": "desc-cortex_mask.label.gii"}.get(kind, f"{kind}.surf.gii")
    matches = [p for p in _anatomy_files(deriv, subject, suffix, anat_session)
               if f"_hemi-{hemi}_" in p.name and p.name.endswith("_" + suffix)]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous {hemi} {kind} surface for sub-{subject}. Select --anat-session.")
    return matches[0] if matches else None


# Discover resting-state seed FC maps that have both L and R fsnative GIFTIs.
def find_rest_seeds(deriv, subject):
    sub = f"sub-{subject}"
    root = deriv / "rest" / sub
    suffix = "_hemi-L_space-fsnative_desc-fc_stat-r.shape.gii"
    seeds = {}
    for left in sorted(root.glob(f"{sub}_seed-*{suffix}")):
        seed = left.name.removeprefix(f"{sub}_seed-").removesuffix(suffix)
        right = left.with_name(left.name.removesuffix(suffix) + suffix.replace("-L_", "-R_"))
        if re.fullmatch(r"[A-Za-z0-9_-]+", seed) and left.is_file() and right.is_file():
            seeds[seed] = left, right
    return seeds


# Exclude per-run and run-t maps so only pooled contrast maps are selected.
def _pooled(contrast):
    return (re.fullmatch(r"[A-Za-z0-9_-]+", contrast)
            and not re.search(r"_run-(?:t|\d+)$", contrast))


# Find per-run z-stat volumes matching a pooled contrast file.
def run_files(path):
    prefix = path.name.removesuffix("_stat-z.nii.gz")
    pattern = re.compile(re.escape(prefix) + r"(?:_ses-[A-Za-z0-9]+)?_run-\d+_stat-z\.nii\.gz")
    return [p for p in sorted(path.parent.glob(prefix + "*_stat-z.nii.gz"))
            if pattern.fullmatch(p.name) and p.is_file()]


def _task_dirs(root):
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and re.fullmatch(r"[A-Za-z0-9_-]+", d.name) and d.name != "rest":
                yield d


VERSIONS = {
    "block": "Block GLS · surface",
    "blockVolume": "Block GLS · volume",
    "runT": "Run t · surface",
    "smoothed": "AR(1) · volume",
    "surface": "AR(1) · surface",
    "unsmoothed": "AR(1) · unsmoothed",
}


def find_task_versions(deriv, subject):
    """Index native pooled maps only. A surface version requires both hemispheres."""
    sub = f"sub-{subject}"
    root = deriv / "firstlevel" / sub
    found = {}

    def add(key, version, source):
        if isinstance(source, tuple):
            if not all(p.is_file() for p in source):
                return
        elif not source.is_file():
            return
        found.setdefault(key, {}).setdefault(version, source)

    stem = re.escape(sub) + r"_task-([A-Za-z0-9]+)_contrast-([A-Za-z0-9_]+)"
    volume = re.compile(stem + r"(_desc-unsmoothed)?_stat-z\.nii\.gz")
    for p in sorted(root.glob("*_stat-z.nii.gz")):
        match = volume.fullmatch(p.name)
        if match and match[1] != "rest":
            add(f"{match[1]}/{match[2]}", "unsmoothed" if match[3] else "smoothed", p)
    for task in _task_dirs(root / "temporal/volume"):
        for p in sorted(task.glob("*_stat-z.nii.gz")):
            contrast = p.name.removesuffix("_stat-z.nii.gz")
            if _pooled(contrast):
                add(f"{task.name}/{contrast}", "blockVolume", p)

    # surface_glm.SUFFIX includes desc-surfsmooth. Also accept older fsnative exports.
    shape = re.compile(stem + r"_hemi-L(_space-fsnative(?:_desc-surfsmooth)?)?_stat-z\.shape\.gii")
    for directory, version in ((root, "surface"), (root / "surface", "surface"),
                               (root / "temporal/surface", "block")):
        if directory != root:
            for task in _task_dirs(directory):
                for left in sorted(task.glob("*_stat-z_hemi-L.shape.gii")):
                    name = left.name.removesuffix("_stat-z_hemi-L.shape.gii")
                    contrast = name.removesuffix("_run-t") if version == "block" else name
                    if _pooled(contrast):
                        right = task / f"{name}_stat-z_hemi-R.shape.gii"
                        add(f"{task.name}/{contrast}", "runT" if name != contrast else version, (left, right))
        for left in sorted(directory.glob(f"{sub}_task-*_contrast-*_hemi-L*stat-z.shape.gii")):
            match = shape.fullmatch(left.name)
            if match and match[1] != "rest" and (directory != root or match[3]):
                right = left.with_name(left.name.replace("_hemi-L_", "_hemi-R_"))
                add(f"{match[1]}/{match[2]}", version, (left, right))
    return {key: {v: maps[v] for v in VERSIONS if v in maps} for key, maps in found.items()}


def select_task_maps(versions):
    """Keep a coherent planning model. A GLS surface alone must stay view-only."""
    volumes, surfaces, models = {}, {}, {}
    for key, maps in versions.items():
        if "block" in maps or "blockVolume" in maps:
            model, surface, volume = "temporal_gls", "block", "blockVolume"
        elif "surface" in maps or "smoothed" in maps:
            model, surface, volume = "legacy_ar1", "surface", "smoothed"
        else:
            continue  # run t and unsmoothed are viewer-only versions.
        models[key] = model
        if volume in maps:
            volumes[key] = maps[volume]
        if surface in maps:
            surfaces[key] = maps[surface]
    return volumes, surfaces, models


def find_task_maps(deriv, subject):
    return select_task_maps(find_task_versions(deriv, subject))


def metric_path(study, h, kind):
    sub = "sub-" + study.subject
    folder = "rest" if kind == "restSignal" else "surface"
    return study.deriv / folder / sub / f"{sub}_hemi-{h}_desc-{kind}.shape.gii"


def coverage_path(study, task):
    sub = "sub-" + study.subject
    return study.deriv / "surface" / sub / f"{sub}_task-{task}_desc-coverage.npz"


def find_surface_task_maps(deriv, subject):
    return find_task_maps(deriv, subject)[1]


def freesurfer_roots(deriv):
    return (deriv / "fmriprep/sourcedata/freesurfer", deriv / "sourcedata/freesurfer",
            deriv.parent / "sourcedata/freesurfer", deriv / "freesurfer", deriv.parent / "freesurfer")


def _freesurfer_matches_verts(fs_dir, exact, side, expected):
    """Verify an unsuffixed FreeSurfer fallback agrees in vertex count with the chosen session."""
    if expected is None:
        return True
    try:
        white = fs_dir / "surf" / f"{side}.white"
        if white.is_file() and len(nib.freesurfer.read_geometry(white)[0]) != expected:
            return False
        name = exact.name
        if name.endswith(".annot"):
            return len(nib.freesurfer.read_annot(str(exact))[0]) == expected
        if name.endswith((".sulc", ".curv", ".thickness")):
            return len(nib.freesurfer.read_morph_data(str(exact))) == expected
        if name.endswith((".white", ".pial", ".inflated", ".sphere")):
            return len(nib.freesurfer.read_geometry(str(exact))[0]) == expected
        return white.is_file()
    except (ValueError, OSError):
        return False


# Search candidate FreeSurfer roots for a subject file, disambiguating sessions by vertex count.
def find_freesurfer_file(deriv, subject, rel_subpath, anat_session=None, n_verts=None):
    sub = "sub-" + subject
    for root in freesurfer_roots(deriv):
        if not root.is_dir():
            continue
        if anat_session:
            names = [f"{sub}_{anat_session}", sub]
        else:
            names = [sub]
        for name in names:
            exact = root / name / rel_subpath
            if not exact.is_file():
                continue
            if anat_session and name == sub:
                side = Path(rel_subpath).name[:2]
                expected = n_verts
                if expected is None and side in ("lh", "rh"):
                    pial = find_surface_file(deriv, subject, side[0].upper(), "pial", anat_session)
                    if pial:
                        expected = len(nib.load(pial).agg_data("pointset"))
                if not _freesurfer_matches_verts(root / name, exact, side, expected):
                    continue
            return exact
        if anat_session:
            continue  # Do not silently use a different session.
        candidates = [d for d in sorted(root.glob(f"{sub}_ses-*"))
                      if re.fullmatch(re.escape(sub) + r"_ses-[A-Za-z0-9]+", d.name)
                      and (d / rel_subpath).is_file()]
        if len(candidates) > 1:
            side = Path(rel_subpath).name[:2]
            if n_verts is None:
                pial = find_surface_file(deriv, subject, side[0].upper(), "pial")
                if pial:
                    n_verts = len(nib.load(pial).agg_data("pointset"))
            matches = []
            for d in candidates:
                white = d / "surf" / f"{side}.white"
                if white.is_file() and n_verts == len(nib.freesurfer.read_geometry(white)[0]):
                    matches.append(d)
            if len(matches) != 1:
                raise ValueError(f"Ambiguous FreeSurfer anatomy for {sub}. Select --anat-session.")
            candidates = matches
        if candidates:
            return candidates[0] / rel_subpath
    return None


def fingerprint(paths):
    """Follow symlinks. Missing files and newly created directories invalidate too, ignoring dotfiles."""
    result = {}
    for path in paths:
        try:
            st = os.stat(path)
            if stat_mod.S_ISDIR(st.st_mode):
                names = tuple(sorted(entry.name for entry in os.scandir(path) if not entry.name.startswith(".")))
                result[path] = (st.st_dev, st.st_ino, names)
            else:
                result[path] = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        except (FileNotFoundError, NotADirectoryError):
            result[path] = None
    return result


def watched_paths(study):
    """Watch known inputs plus their discovery directories, avoiding recursive scans of fMRI runs."""
    deriv, sub = study.deriv, "sub-" + study.subject
    anat = deriv / "fmriprep" / sub
    task = deriv / "firstlevel" / sub
    rest = deriv / "rest" / sub
    lesion = deriv / "lesion" / sub
    paths = {anat, anat / "anat", *study.inputs, lesion / "anat", lesion / "surf"}
    for d in anat.glob("ses-*"):
        paths.update((d, d / "anat"))
    if study.anatomy_only:
        return paths
    surface = deriv / "surface" / sub
    paths.update((task, task / "temporal", rest, surface))
    paths.update(surface.glob(f"{sub}_task-*_desc-coverage.npz"))
    paths.update(metric_path(study, h, kind) for h in "LR" for kind in ("myelin", "boldSignal", "restSignal"))
    for d in [anat / "anat", *(p / "anat" for p in anat.glob("ses-*"))]:
        paths.update(p for p in d.glob(f"{sub}_*.gii") if "_space-" not in p.name
                     and p.name.endswith((".surf.gii", "_sulc.shape.gii", "_desc-cortex_mask.label.gii")))
    for d in (task / "surface", task / "temporal/surface", task / "temporal/volume"):
        paths.add(d)
        paths.update(_task_dirs(d))
    for p in study.maps.values():
        paths.add(p)
        paths.update(run_files(p))
    for maps in study.task_versions.values():
        for version, source in maps.items():
            paths.update(source if isinstance(source, tuple) else (source,))
            if version == "blockVolume":
                paths.add(source.parent / "runs.npz")
    for left, right in study.rest_seeds.values():
        paths.update((left, right))
    paths.add(rest / f"{sub}_seed_masks.npz")
    for root in freesurfer_roots(deriv):
        paths.add(root)
        for d in root.glob(f"{sub}*"):
            if re.fullmatch(re.escape(sub) + r"(?:_ses-[A-Za-z0-9]+)?", d.name):
                paths.update((d, d / "label", d / "surf"))
                for h in ("lh", "rh"):
                    paths.update((d / f"surf/{h}.white", d / f"surf/{h}.sulc", d / f"label/{h}.aparc.annot"))
    return paths


def inspection_stamp(study, stamp, key):
    """Only an active pair's map contents can affect consecutive vertex reads.

    Keep discovery directories for new models, both hemispheres, anatomy, masks
    and signal files. A different map or any other command checks the full stamp.
    """
    active = set()
    if key and key.startswith("rest/"):
        active.update(study.rest_seeds[key[5:]])
    for version, source in study.task_versions.get(key, {}).items():
        active.update(source if isinstance(source, tuple) else (source,))
        if version == "blockVolume":
            active.add(source.parent / "runs.npz")
    return {path: value for path, value in stamp.items()
            if path in active or not path.name.endswith(("_stat-z.nii.gz", "_stat-z.shape.gii",
                                                         "_stat-z_hemi-L.shape.gii", "_stat-z_hemi-R.shape.gii",
                                                         "_stat-r.shape.gii", "runs.npz"))}


def find_lesion(deriv, subject):
    """Return the active mask and its companions, never mixing the two metrics files."""
    sub = f"sub-{subject}"
    root = deriv / "lesion" / sub
    prefix = f"{sub}_space-T1w_desc-"
    for source in ("reviewed", "nnunet"):
        mask = root / "anat" / f"{prefix}{source}_mask.nii.gz"
        if mask.is_file():
            optional = {
                "metrics": root / "anat" / f"{prefix}{source}_metrics.json",
                "probseg": root / "anat" / f"{prefix}nnunet_probseg.nii.gz",
                **{h: root / "surf" / f"{sub}_hemi-{h}_space-fsnative_desc-lesion_mask.func.gii"
                   for h in "LR"},
            }
            return {"mask": mask, **{k: p for k, p in optional.items() if p.is_file()}}
        if mask.is_symlink() or mask.exists():
            raise ValueError(f"Unreadable lesion mask: {mask.name}")
    return {}
