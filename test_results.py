"""Check the analysis against the original measurements and malformed exports."""

import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts.analyze_results import RESULTS, analyze, counts, ties
from scripts import run_experiments


class ResultTests(unittest.TestCase):
    def test_counts_and_zero_signal_updates(self):
        rows = analyze()
        self.assertEqual([r["hits"] for r in rows.values()], [6, 55, 55, 65, 40])
        self.assertEqual([r["adjusted"] for r in rows.values()], [5, 46, 54, 59, 40])
        self.assertEqual([r["held_hits"] for r in rows.values()], [2, 8, 11, 20, 10])
        self.assertEqual(
            [len(r["zero_steps"]) for arm, r in rows.items() if arm != "baseline"],
            [3, 4, 0, 0],
        )

    def test_mixed_seeds_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = shutil.copytree(RESULTS / "seed17", Path(temp) / "copy")
            cfg = root / "dense_clip/config.json"
            cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "seed": 42}))
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                analyze(root)

    def test_inconsistent_categories_rejected(self):
        row = json.loads((RESULTS / "seed17/sparse_clip/evaluation.json").read_text())
        row["aboutness_counts"]["keyword_heavy"] += 1
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            counts(row)

    def test_ties_include_all_hits_and_all_misses(self):
        records = [
            dict(draw_seed=i, sparse=[i] * 16, dense=list(range(16))) for i in (0, 1)
        ]
        stats = ties({"groups": records})
        self.assertEqual(stats[16], dict(groups=2, sparse=2, dense=0))
        self.assertEqual(stats[2], dict(groups=16, sparse=16, dense=0))
        records[0]["sparse"] = [0] * 8 + [1] * 8
        self.assertEqual(ties({"groups": records})[16]["sparse"], 1)
        self.assertEqual(ties({"groups": records})[8]["sparse"], 4)

    def test_paired_scores_cover_the_five_openers_per_seed(self):
        from train import TRAIN_PREFIXES

        probe = json.loads((RESULTS / "signal.json").read_text())
        expected = {
            (seed, text): seed * len(TRAIN_PREFIXES) + i
            for seed in range(17, 22)
            for i, text in enumerate(TRAIN_PREFIXES)
        }
        draws = {(r["seed"], r["prompt"]): r["draw_seed"] for r in probe["groups"]}
        self.assertEqual(draws, expected)
        self.assertEqual(ties(probe)[16], dict(groups=25, sparse=12, dense=0))

    def test_duplicate_seeds_fail_before_download(self):
        with (
            patch.object(run_experiments, "ensure_tinystories_checkpoint") as prepare,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                run_experiments.main(["--seeds", "3", "3"])
            prepare.assert_not_called()

    def test_sweep_isolated_manifests(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(run_experiments, "version", return_value="test"),
            patch.object(run_experiments, "ensure_tinystories_checkpoint"),
            patch.object(
                run_experiments,
                "run_grid",
                return_value={
                    arm: RESULTS / "seed17" / arm
                    for arm in run_experiments.DEFAULT_ARMS
                },
            ) as run,
        ):
            run_experiments.main(
                ["--seeds", "17", "117", "--device", "cpu", "--output-dir", temp]
            )
            self.assertEqual([c.kwargs["seed"] for c in run.call_args_list], [17, 117])
            for seed in (17, 117):
                self.assertTrue(
                    (Path(temp) / f"seed_{seed}" / "run_manifest.json").is_file()
                )
            summary = json.loads((Path(temp) / "summary.json").read_text())
            self.assertEqual(len(summary["runs"]), 8)
            self.assertEqual(len(summary["by_arm"]), 4)
            self.assertTrue(all(r["seeds"] == 2 for r in summary["by_arm"]))
