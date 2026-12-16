"""End-to-end worker benchmark, isolated synthetic files and no template dependency.

PYTHONPATH=engine .venv/bin/python tests/benchmark_worker.py [--dense] [--samples 30]
"""
import argparse
import json
from pathlib import Path
import statistics
import tempfile
import time

from brainsight_demo import cmd_demo
from brainsight_plan import DEFAULT_MAP
from test_worker import Pipe


def benchmark(root, dense=False, samples=30):
    demo = cmd_demo(argparse.Namespace(out=root), subdivisions=7 if dense else 4)
    worker = Pipe()
    results = {}

    def measure(label, cmd, args, count):
        durations = []
        for _ in range(count):
            start = time.perf_counter()
            data = worker.run(cmd, args)
            durations.append((time.perf_counter() - start) * 1000)
        durations.sort()
        results[label] = {k: round(x, 3) for k, x in {
            "median_ms": statistics.median(durations), "p95_ms": durations[int(.95 * (count - 1))],
            "max_ms": max(durations)}.items()}
        return data

    try:
        common = {"root": demo["derivatives_root"], "subject": "DEMO", "anat_session": "ses-01"}
        cache = dict(common, cache=str(root / "cache"))
        measure("startup", "ping", {}, 1)
        marks = measure("cold_skin_and_landmarks", "head", cache, 1)
        assert all(row["status"] == "proposed" for row in marks["landmarks"])
        results["skin_vertices"] = marks["skin"]["n_verts"]
        load = measure("load_cortex", "load", cache, 1)
        results["vertices_per_hemisphere"] = load["meshes"]["L"]["n_verts"]
        measure("warm_load", "load", cache, samples)
        measure("warm_skin_and_landmarks", "head", cache, samples)
        measure("warm_check_landmarks", "check_landmarks", dict(common, landmarks=marks["landmarks"]), samples)
        for label, key in (("task", DEFAULT_MAP), ("rest", "rest/55b_L")):
            measure(label + "_overlay", "overlay", dict(cache, map=key), 1)
            args = dict(common, map=key, size=5, spacing=6., angle=37.)
            peak = measure(label + "_first_peak", "pick", dict(args, peak_in_region="L-precentral"), 1)
            site = dict(args, vertex=peak["surface_vertex"], hemisphere="L")
            click = worker.run("pick", site)
            site["ras"] = click["ras"]
            measure(label + "_warm_pick", "pick", site, samples)
            slices = dict(common, map=key, ras=click["ras"], out=str(root / "slices"))
            worker.run("slices", slices)
            measure(label + "_warm_slices", "slices", slices, samples)
        worker.run("shutdown")
        return results
    finally:
        worker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("Use at least one sample")
    with tempfile.TemporaryDirectory() as temporary:
        print(json.dumps(benchmark(Path(temporary), args.dense, args.samples), indent=2))
