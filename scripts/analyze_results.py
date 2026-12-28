"""Audit a portable 2x2 export and count reward ties without loading models."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "docs/results"
ARMS = ("sparse_clip", "sparse_noclip", "dense_clip", "dense_noclip")
HELD_OUT = "Late one night"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def counts(data):
    n, hits = data["n_stories"], data["bear_story_count"]
    buckets = data["aboutness_counts"]
    if (
        n <= 0
        or sum(buckets.values()) != n
        or min(buckets.values()) < 0
        or n - buckets["no_bear"] != hits
        or not isclose(hits / n, data["bear_story_rate"])
    ):
        raise ValueError("Inconsistent story counts")
    return n, hits, buckets["keyword_heavy"]


def checkpoint(data):
    by_prompt = data["by_prefix"]
    parts = {prompt: counts(row) for prompt, row in by_prompt.items()}
    n, hits, heavy = counts(data)
    if tuple(map(sum, zip(*parts.values()))) != (n, hits, heavy):
        raise ValueError("Per-prompt counts disagree with totals")
    held_n, held_hits, _ = parts[HELD_OUT]
    return dict(
        total=n,
        hits=hits,
        heavy=heavy,
        adjusted=hits - heavy,
        held_hits=held_hits,
        held_total=held_n,
        ppl=data["reference_perplexity"],
    )


def analyze(root=RESULTS / "seed17"):
    rows = {}
    shared = None
    for arm in ARMS:
        folder = Path(root) / arm
        config = read(folder / "config.json")
        reward, clip = arm.split("_")
        if (
            config["reward"] != reward
            or config["clip_epsilon"] != (0.2 if clip == "clip" else None)
            or HELD_OUT in config["train_prompts"]
            or config["kl_beta"] != 0
        ):
            raise ValueError(f"Unexpected experiment settings for {arm}")
        settings = {
            k: v
            for k, v in config.items()
            if k not in {"reward", "clip_epsilon", "output_dir", "run_name"}
        }
        metrics = [
            json.loads(line)
            for line in (folder / "metrics.jsonl").read_text().splitlines()
        ]
        if read(folder / "status.json")["status"] != "completed" or [
            m["step"] for m in metrics
        ] != list(range(config["updates"])):
            raise ValueError(f"Incomplete run for {arm}")
        baseline = read(folder / "baseline.json")
        post = read(folder / "evaluation.json")
        base_row = checkpoint(baseline)
        signature = (settings, {k: counts(v) for k, v in baseline["by_prefix"].items()})
        if shared is None:
            shared = signature
            rows["baseline"] = base_row
        if signature != shared or {
            k: v["n_stories"] for k, v in post["by_prefix"].items()
        } != {k: v["n_stories"] for k, v in baseline["by_prefix"].items()}:
            raise ValueError(f"Unmatched protocol or baseline for {arm}")
        rows[arm] = checkpoint(post)
        rows[arm]["zero_steps"] = [
            m["step"] for m in metrics if m["group_signal_rate"] == 0
        ]
        rows[arm]["updates"] = len(metrics)
    return rows


def ties(probe):
    """Partition each draw into consecutive, disjoint groups within a prompt."""
    records = probe["groups"]
    if not records or len({r["draw_seed"] for r in records}) != len(records):
        raise ValueError("Expected distinct draws")
    for r in records:
        if (
            any(len(r[k]) != 16 for k in ("sparse", "dense"))
            or not set(r["sparse"]) <= {0, 1}
            or not all(map(isfinite, r["dense"]))
        ):
            raise ValueError("Invalid paired scores")
    rows = {}
    for size in (2, 4, 8, 16):
        row = {"groups": len(records) * 16 // size}
        for reward in ("sparse", "dense"):
            row[reward] = sum(
                len(set(record[reward][i : i + size])) == 1
                for record in records
                for i in range(0, 16, size)
            )
        rows[size] = row
    return rows


def report(rows):
    print(
        "Checkpoint       Mentions    Held out    Heavy    Excl. heavy   Zero-signal   Ref. PPL"
    )
    for arm, row in rows.items():
        n = row["total"]
        signals = (
            f"{len(row['zero_steps'])}/{row['updates']}" if "updates" in row else "—"
        )
        print(
            f"{arm:16} {row['hits']:2}/{n:<6}  {row['held_hits']:2}/{row['held_total']:<7}  {row['heavy']:3}      "
            f"{row['adjusted']:2}/{n:<8}   {signals:9}   {row['ppl']:7.2f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=RESULTS / "seed17")
    parser.add_argument("--probe", type=Path, help="Optional paired score file")
    args = parser.parse_args()
    report(analyze(args.bundle))
    if args.probe is None:
        parser.exit()
    print("\nPretrained model | Groups with identical rewards")
    for size, row in ties(read(args.probe)).items():
        print(
            f"G={size:2}   sparse {row['sparse']:3}/{row['groups']}   dense {row['dense']:3}/{row['groups']}"
        )
