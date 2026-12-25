"""Export a completed four-arm experiment as lightweight, reviewable artifacts."""

import argparse
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from train import EVAL_PREFIXES
from utils import DEFAULT_ARMS, plot_training_curves, table1_bear_rates


def read_json(path):
    return json.loads(path.read_text())


def export(source, destination):
    # Use the exact manifest, not a potentially mixed set of latest checkpoints.
    manifest = read_json(source / "run_manifest.json")
    if set(manifest) != set(DEFAULT_ARMS):
        raise ValueError("Expected all four experiment arms")
    runs = {arm: Path(path) for arm, path in manifest.items()}
    for arm, run in runs.items():
        if read_json(run / "status.json")["status"] != "completed":
            raise ValueError(f"Incomplete run: {arm}")
        config = read_json(run / "config.json")
        metrics = (run / "metrics.jsonl").read_text().splitlines()
        if len(metrics) != config["updates"]:
            raise ValueError(f"Missing updates: {arm}")

    destination.mkdir(parents=True, exist_ok=True)
    for name in ("environment.json", "run_manifest.json"):
        shutil.copy2(source / name, destination / name)
    for arm, run in runs.items():
        target = destination / arm
        target.mkdir(exist_ok=True)
        for name in ("config.json", "metrics.jsonl", "baseline.json", "evaluation.json",
                     "timing.json", "status.json"):
            if name == "config.json":
                config = read_json(run / name)
                # Keep exported configs portable without disclosing local home paths.
                model_path = Path(config["model_name"])
                if model_path.is_absolute():
                    config["model_name"] = model_path.relative_to(
                        Path(__file__).resolve().parents[1]
                    ).as_posix()
                (target / name).write_text(json.dumps(config, indent=2) + "\n")
            else:
                shutil.copy2(run / name, target / name)

    rows = table1_bear_rates(runs)
    (destination / "bear_rates.json").write_text(json.dumps(rows, indent=2) + "\n")
    headers = ["Checkpoint", *EVAL_PREFIXES, "Mean"]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * 5) + " |"]
    for row in rows:
        lines.append("| " + " | ".join([row["label"], *[
            f"{row[key]:.1%}" for key in (*EVAL_PREFIXES, "mean")
        ]]) + " |")
    (destination / "table.md").write_text("\n".join(lines) + "\n")

    for metric in ("reward_mean", "bear_story_rate", "clip_fraction"):
        with patch.object(plt, "show"):
            fig = plot_training_curves(runs, metric=metric)
        fig.savefig(destination / f"{metric}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # Keep the first example in each heuristic category, not a hand-picked best story.
    examples = {}
    for arm, run in runs.items():
        categories = {}
        for line in (run / "evaluation_samples.jsonl").read_text().splitlines():
            sample = json.loads(line)
            categories.setdefault(sample["aboutness"], sample)
        examples[arm] = categories
    (destination / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    print("\n".join(lines))
    print(f"Artifacts exported to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Experiment root containing run_manifest.json")
    parser.add_argument("destination", type=Path, help="Tracked output folder (no model weights)")
    args = parser.parse_args()
    export(args.source, args.destination)
