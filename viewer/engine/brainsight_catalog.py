"""Offline menu definitions shared with the web report via pipeline parity tests.

The packaged engine has no pipeline, pandas, nilearn or HCP atlas dependency.
"""
from itertools import combinations

# Default display thresholds (z-score for task, r for rest) and weak-signal hatch spacing.
THRESHOLD, VMAX = 3.1, 10.
REST_THRESHOLD, REST_VMAX = .25, .8
HATCH_MM = 4.

# firstlevel.TASKS order, including the implicit baseline last. The first pair
# is the named main contrast for every current task.
_ALM = {"language": "language blocks", "control": "control blocks"}
TASKS = {
    "readinglocalizer": ("Reading localizer", {
        "sentence": "sentences", "nonword": "nonwords", "fix": "fixation"}),
    "auditorylocalizer": ("Auditory localizer", {
        "intact": "intact speech", "degraded": "degraded speech", "fix": "fixation"}),
    "almsemanticvisual": ("ALM semantic", _ALM),
    "almrhymevisual": ("ALM rhyme", _ALM),
    "almsentencecompletion": ("ALM sentence completion", {
        "task": "sentence completion blocks", "control": "control blocks"}),
    "almwordgeneration": ("ALM word generation", {
        "task": "word generation blocks", "control": "control blocks"}),
    "production": ("ProdLoc (production localizer)", {
        "sprod": "sentence production", "wprod": "word production", "artic": "nonword articulation",
        "scomp": "sentence reading", "wcomp": "word-list reading",
        "evsem": "event judgment (indoor/outdoor)", "fix": "fixation"}),
    "syllableseq": ("Syllable sequencing", {
        "repeat_sequence": "whole sequence", "repeat_unit": "one syllable at a time", "rest": "rest"}),
}

# resting_state.seeds_for includes projected seeds only on machines with both
# annotations. Their maps and titles must also work on an offline review Mac.
SEEDS = {
    "lang_ifg": "Language network (L IFG seed)",
    "lang_ptemp": "Language network (L posterior temporal seed)",
    "motor_ventral_L": "Speech / face motor (L ventral precentral seed)",
    "motor_ventral_R": "Speech / face motor (R ventral precentral seed)",
    "motor_hand_R": "Hand motor (R dorsal precentral seed)",
    "auditory_L": "Auditory network (L Heschl's gyrus seed)",
    "visual_L": "Visual network (L calcarine seed)",
    "lang_ifg_R": "Language network (R IFG seed)",
    "lang_ptemp_R": "Language network (R posterior temporal seed)",
    "motor_hand_L": "Hand motor (L dorsal precentral seed)",
    "auditory_R": "Auditory network (R Heschl's gyrus seed)",
    "visual_R": "Visual network (R calcarine seed)",
    **{f"{key}_{h}": f"{title} ({h})" for key, title in (
        ("pMTG", "Posterior middle temporal"), ("pSTG", "Posterior superior temporal"),
        ("supramarginal", "Supramarginal gyrus"), ("55b", "Projected HCP 55b"),
        ("6v", "Projected HCP 6v"), ("55b_in_precentral", "Projected HCP 55b within precentral"),
    ) for h in "LR"},
}


# Build ordered task contrast pairs and condition level labels from discovered map versions.
def task_menu(versions):
    grouped = {}
    for key in versions:
        task, contrast = key.split("/", 1)
        grouped.setdefault(task, {})[contrast] = key
    result = []
    for task in [*TASKS, *sorted(grouped.keys() - TASKS.keys())]:
        if task not in grouped:
            continue
        maps = grouped[task]
        if task in TASKS:
            title, canonical_names = TASKS[task]
            names = dict(canonical_names)
            # Syllable filenames use "sequence" and "unit" for repeat_*.
            candidates = [(a, b, f"{a.removeprefix('repeat_')}_gt_{b.removeprefix('repeat_')}")
                          for a, b in combinations(names, 2)]
            short_to_key = {k.removeprefix("repeat_"): k for k in names}
        else:
            title, names, candidates, short_to_key = task.replace("_", " ").title(), {}, [], {}
            for contrast in sorted(maps):
                a, sep, b = contrast.partition("_gt_")
                if sep and a and b:
                    names.update({k: k.replace("_", " ") for k in (a, b)})
                    candidates.append((a, b, contrast))
        pairs = []
        used = set()
        matched = set()
        for a, b, contrast in candidates:
            if contrast in maps:
                key = maps[contrast]
                pairs.append(dict(a=a, b=b, contrast=contrast, map_key=key, versions=list(versions[key])))
                used.update((a, b))
                matched.add(contrast)
        # Preserve any non-canonical or reversed contrasts discovered on known tasks.
        if task in TASKS:
            for contrast in sorted(maps.keys() - matched):
                a, sep, b = contrast.partition("_gt_")
                if sep and a and b:
                    a = short_to_key.get(a, a)
                    b = short_to_key.get(b, b)
                    for cond in (a, b):
                        names.setdefault(cond, cond.replace("_", " "))
                    key = maps[contrast]
                    pairs.append(dict(a=a, b=b, contrast=contrast, map_key=key, versions=list(versions[key])))
                    used.update((a, b))
        if pairs:
            result.append(dict(id=task, title=title, levels=[[k, v] for k, v in names.items() if k in used],
                               first=[pairs[0]["a"], pairs[0]["b"]], pairs=pairs))
    return result


def lesion_metadata(study):
    lesion = study.lesion
    if not lesion:
        return dict(has_lesion=False, lesion=None)
    return dict(has_lesion=True, lesion=dict(lesion.info, mask_path=str(lesion.paths["mask"]),
                probseg_path=str(lesion.paths["probseg"]) if "probseg" in lesion.paths else None))


# Assemble viewer display defaults, task menu, rest seed list, and myelin range.
def metadata(study, myelin_range):
    seeds = [dict(key=k, name=SEEDS.get(k, k.replace("_", " ")), map_key="rest/" + k)
             for k in [*SEEDS, *sorted(study.rest_seeds.keys() - SEEDS.keys())] if k in study.rest_seeds]
    return dict(threshold=THRESHOLD, vmax=VMAX, rest_threshold=REST_THRESHOLD, rest_vmax=REST_VMAX,
                hatch_mm=HATCH_MM, tasks=task_menu(study.task_versions),
                rest=dict(threshold=REST_THRESHOLD, vmax=REST_VMAX, seeds=seeds) if seeds else None,
                myelin=dict(available=True, range=myelin_range, map_key="myelin") if myelin_range else None)
