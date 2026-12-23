"""What code/sync_from_pc.sh may change on this machine: a stub ssh, the real rsync, synthetic files."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SYNC = Path(__file__).resolve().parents[1] / "sync_from_pc.sh"
OLD, NEW = 1_700_000_000, 1_700_009_000

SSH = """#!/bin/bash
while (($# > 0)); do
  case "$1" in -F|-o) shift 2 ;; -O) exit 0 ;; -*) shift ;; *) shift; break ;; esac
done
(($# == 0)) || exec /bin/sh -c "$*"
"""
RSYNC = """#!/bin/bash
args=()
while (($# > 0)); do
  if [[ "$1" == "-e" ]]; then shift 2; continue; fi
  args+=("${1#mockpc:}"); shift
done
exec REAL "${args[@]}"
"""


@unittest.skipUnless(shutil.which("rsync"), "rsync not available")
class SyncFromPcTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.pc, self.project = root / "pc", root / "my project"
        self.local = self.project / "derivatives"
        self.pc.mkdir()
        self.local.mkdir(parents=True)
        bin_dir = root / "bin"
        bin_dir.mkdir()
        for name, text in (("ssh", SSH), ("mock_rsync", RSYNC.replace("REAL", shutil.which("rsync")))):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        self.env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "PC_HOST": "mockpc",
                    "PC_DERIV": str(self.pc), "LOCAL_PROJECT": str(self.project),
                    "RSYNC_BIN": str(bin_dir / "mock_rsync")}

    @staticmethod
    def put(root, rel, text, when=OLD):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        os.utime(path, (when, when))
        return path

    # Output is always piped here, so every run is the non-interactive case.
    def sync(self, *args, rc=0):
        res = subprocess.run(["/bin/bash", str(SYNC), *args], env=self.env, capture_output=True, text=True,
                             stdin=subprocess.DEVNULL)
        self.assertEqual(res.returncode, rc, msg=res.stdout + res.stderr)
        return res.stdout + res.stderr

    # Everything saved by the sync, keyed by its path below the timestamped folder.
    def backups(self):
        root = self.project / "sync_backups"
        return {"/".join(p.relative_to(root).parts[1:]): p.read_text()
                for p in root.rglob("*") if p.is_file()} if root.is_dir() else {}

    def test_newer_local_file_is_kept_and_named(self):
        table = "rest/sub-X1/sub-X1_desc-fc_summary.tsv"
        self.put(self.pc, table, "14 seeds")
        mine = self.put(self.local, table, "24 seeds, expanded here", NEW)
        report = self.put(self.local, "reports/sub-X1.html", "corrected here", NEW)
        self.put(self.pc, "reports/sub-X1.html", "older report")
        out = self.sync("X1")
        self.assertEqual(mine.read_text(), "24 seeds, expanded here")
        self.assertEqual(report.read_text(), "corrected here")
        self.assertRegex(out, r"kept.*sub-X1_desc-fc_summary\.tsv")
        self.assertRegex(out, r"kept.*sub-X1\.html")
        self.assertEqual(self.backups(), {})

    def test_replaced_file_is_backed_up_outside_derivatives(self):
        rel = "rest/sub-X1/sub-X1_desc-fc_summary.tsv"
        self.put(self.pc, rel, "rerun on the PC", NEW)
        mine = self.put(self.local, rel, "earlier")
        out = self.sync("X1")
        self.assertEqual(mine.read_text(), "rerun on the PC")
        self.assertEqual(self.backups(), {rel: "earlier"})
        self.assertRegex(out, r"replaced.*sub-X1_desc-fc_summary\.tsv")
        self.assertIn(str(self.project / "sync_backups"), out)

    def test_same_content_with_another_date_is_not_a_replacement(self):
        rel = "rest/sub-X1/sub-X1_desc-fc_summary.tsv"
        self.put(self.pc, rel, "same", NEW)
        self.put(self.local, rel, "same")
        self.assertNotIn("replaced:", self.sync("X1"))
        self.assertFalse((self.project / "sync_backups").exists())

    def test_piped_run_never_deletes(self):
        self.put(self.pc, "firstlevel/sub-X1/sub-X1_a_stat-z.nii.gz", "a")
        extra = self.put(self.local, "firstlevel/sub-X1/sub-X1_mine_stat-z.nii.gz", "mine")
        out = self.sync("X1")
        self.assertEqual(extra.read_text(), "mine")
        self.assertRegex(out, r"only here.*sub-X1_mine_stat-z\.nii\.gz")

    def test_delete_moves_stale_files_to_the_backup(self):
        self.put(self.pc, "firstlevel/sub-X1/sub-X1_a_stat-z.nii.gz", "a")
        for i in range(8):
            self.put(self.local, f"firstlevel/sub-X1/temporal/volume/old run/stale {i}_stat-z.nii.gz", f"stale {i}")
        fit = self.put(self.local, "firstlevel/sub-X1/estimates/fit.npz", "local fit")
        out = self.sync("--delete", "X1")
        self.assertFalse((self.local / "firstlevel/sub-X1/temporal").exists())
        self.assertEqual(fit.read_text(), "local fit")
        self.assertEqual(self.backups(), {
            f"firstlevel/sub-X1/temporal/volume/old run/stale {i}_stat-z.nii.gz": f"stale {i}" for i in range(8)})
        self.assertRegex(out, r"removed.*stale 7_stat-z\.nii\.gz")

    def test_unknown_label_fails_before_anything_is_copied(self):
        self.put(self.pc, "firstlevel/sub-X1/sub-X1_a_stat-z.nii.gz", "a")
        self.put(self.pc, "reports/guide.html", "g")
        out = self.sync("X1", "X11", rc=2)
        self.assertRegex(out, r"X11")
        self.assertRegex(out, r"X1\b")
        self.assertEqual([p for p in self.local.rglob("*") if p.is_file()], [])

    def test_tree_missing_on_the_pc_is_reported_and_removed_only_with_delete(self):
        self.put(self.pc, "firstlevel/sub-X1/sub-X1_a_stat-z.nii.gz", "a")
        seed = self.put(self.local, "rest/sub-X1/sub-X1_seed-A_space-fsnative_desc-fc_stat-r.shape.gii", "map")
        self.put(self.local, "lesion/sub-X1/anat/sub-X1_space-T1w_desc-nnunet_mask.nii.gz", "mask")
        out = self.sync("X1")
        self.assertRegex(out, r"WARNING: .*rest/sub-X1.*not on the PC")
        self.assertRegex(out, r"WARNING: .*lesion/sub-X1.*not on the PC")
        self.assertEqual(seed.read_text(), "map")
        self.sync("--delete", "X1")
        self.assertFalse(seed.exists())
        self.assertEqual(self.backups(), {
            "rest/sub-X1/sub-X1_seed-A_space-fsnative_desc-fc_stat-r.shape.gii": "map"})
        # Lesion work is never deleted.
        self.assertTrue((self.local / "lesion/sub-X1/anat/sub-X1_space-T1w_desc-nnunet_mask.nii.gz").is_file())

    def test_full_sync_reports_a_subject_the_pc_no_longer_has(self):
        self.put(self.pc, "firstlevel/sub-X1/sub-X1_a_stat-z.nii.gz", "a")
        gone = self.put(self.local, "firstlevel/sub-X2/sub-X2_a_stat-z.nii.gz", "x2")
        self.assertRegex(self.sync(), r"WARNING: .*firstlevel/sub-X2.*not on the PC")
        self.assertEqual(gone.read_text(), "x2")

    def test_warns_when_a_table_and_its_maps_come_from_different_versions(self):
        table, seed = "rest/sub-X1/sub-X1_desc-fc_summary.tsv", "rest/sub-X1/sub-X1_seed-{}_space-fsnative_desc-fc_stat-r.shape.gii"
        # The newer local table stays while a map changes under it.
        self.put(self.local, table, "24 seeds", NEW)
        self.put(self.pc, table, "14 seeds")
        self.put(self.local, seed.format("A"), "old")
        self.put(self.pc, seed.format("A"), "rerun", NEW)
        self.assertRegex(self.sync("X1"), r"WARNING: rest/sub-X1 .*different versions")
        # The table is replaced while a map that only exists here stays.
        self.put(self.pc, table, "14 seeds, rerun", NEW + 60)
        self.put(self.local, seed.format("EXTRA"), "mine")
        self.assertRegex(self.sync("X1"), r"WARNING: rest/sub-X1 .*different versions")
        # Nothing changed since, so there is nothing to warn about.
        self.assertNotIn("different versions", self.sync("X1"))

    # The per-run archives are large, so they are not brought here, but one that is here belongs to the maps beside it.
    def test_run_archive_here_is_updated_with_its_maps(self):
        folder = "firstlevel/sub-X1/temporal/volume/{}/"
        for task in ("production", "reading"):
            self.put(self.pc, folder.format(task) + "a_stat-z.nii.gz", "rerun", NEW)
            self.put(self.pc, folder.format(task) + "runs.npz", "runs of the rerun", NEW)
        self.put(self.local, folder.format("production") + "a_stat-z.nii.gz", "earlier")
        mine = self.put(self.local, folder.format("production") + "runs.npz", "earlier runs")
        self.assertIn("would transfer 3 file(s)", self.sync("--dry-run", "X1").split("firstlevel/sub-X1:")[1])
        self.assertEqual(mine.read_text(), "earlier runs")
        out = self.sync("X1")
        self.assertEqual(mine.read_text(), "runs of the rerun")
        self.assertRegex(out, r"replaced: temporal/volume/production/runs\.npz")
        self.assertEqual(self.backups(), {folder.format("production") + "a_stat-z.nii.gz": "earlier",
                                          folder.format("production") + "runs.npz": "earlier runs"})
        self.assertTrue((self.local / folder.format("reading") / "a_stat-z.nii.gz").is_file())
        self.assertFalse((self.local / folder.format("reading") / "runs.npz").exists())
        self.assertNotIn("WARNING", out)

    def test_run_archive_that_stays_beside_new_maps_is_reported(self):
        folder = "firstlevel/sub-X1/temporal/surface/production/"
        self.put(self.pc, folder + "a_hemi-L.shape.gii", "rerun", NEW)
        self.put(self.local, folder + "a_hemi-L.shape.gii", "earlier")
        mine = self.put(self.local, folder + "runs.npz", "earlier runs")
        out = self.sync("X1")
        self.assertRegex(out, r"only here.*production/runs\.npz")
        self.assertRegex(out, r"WARNING: firstlevel/sub-X1 .*different versions")
        self.assertEqual(mine.read_text(), "earlier runs")
        self.sync("--delete", "X1")
        self.assertFalse(mine.exists())
        self.assertEqual(self.backups()[folder + "runs.npz"], "earlier runs")

    def test_warns_when_the_reviewed_masks_differ(self):
        rel = "lesion/sub-X1/anat/sub-X1_space-T1w_desc-reviewed_mask.nii.gz"
        self.put(self.pc, "lesion/sub-X1/anat/sub-X1_space-T1w_desc-nnunet_mask.nii.gz", "automatic")
        mine = self.put(self.local, rel, "my review")
        self.assertRegex(self.sync("X1"), r"WARNING: no reviewed lesion mask of sub-X1 .* on the PC")
        self.put(self.pc, rel, "another review", NEW)
        self.assertRegex(self.sync("X1"), r"WARNING: the reviewed lesion mask of sub-X1 here is not the one on the PC")
        self.assertEqual(mine.read_text(), "my review")
        self.put(self.pc, rel, "my review", NEW)
        self.assertNotIn("WARNING", self.sync("X1"))

    def test_dry_run_reports_and_writes_nothing(self):
        self.put(self.pc, "rest/sub-X1/a.tsv", "pc", NEW)
        self.put(self.pc, "rest/sub-X1/b.tsv", "pc")
        self.put(self.local, "rest/sub-X1/a.tsv", "mine")
        self.put(self.local, "rest/sub-X1/b.tsv", "mine, newer", NEW)
        self.put(self.local, "rest/sub-X1/c.tsv", "only mine")
        before = {p: (p.read_text(), p.stat().st_mtime) for p in self.project.rglob("*") if p.is_file()}
        out = self.sync("--dry-run", "--delete", "X1")
        self.assertIn("would transfer 1 file(s), would delete 1 file(s)", out)
        self.assertRegex(out, r"kept.*b\.tsv")
        after = {p: (p.read_text(), p.stat().st_mtime) for p in self.project.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertFalse((self.project / "sync_backups").exists())


if __name__ == "__main__":
    unittest.main()
