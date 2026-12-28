"""Run the reference 2x2 experiment and record an exact artifact manifest."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train import resolve_device
from utils import (
    DEFAULT_ARMS,
    ensure_tinystories_checkpoint,
    run_grid,
    summarize_seed_grid,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--seed", type=int, default=17)
    choice.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Write one grid per seed and a combined summary",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Check all four paths with two short rollouts per arm",
    )
    args = parser.parse_args(argv)
    seeds = args.seeds or [args.seed]
    if len(set(seeds)) != len(seeds) or min(seeds) < 0:
        parser.error("Use distinct, nonnegative seeds")
    root = args.output_dir or Path(
        "runs/sweep" if args.seeds else f"runs/2x2_seed{args.seed}"
    )
    if args.smoke and args.output_dir is None:
        root = Path("runs/smoke_grid")
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        parser.error(
            "Output directory must be empty; choose a new directory for each experiment."
        )
    root.mkdir(parents=True, exist_ok=True)
    hardware = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        hardware = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    device = str(resolve_device(args.device))
    info = {
        "platform": platform.platform(),
        "hardware": hardware,
        "python": platform.python_version(),
        "device": device,
        "packages": {
            p: version(p)
            for p in (
                "torch",
                "transformers",
                "sentence-transformers",
                "numpy",
                "matplotlib",
                "accelerate",
                "huggingface-hub",
                "safetensors",
            )
        },
    }
    ensure_tinystories_checkpoint()
    grids = {}
    for seed in seeds:
        folder = root / f"seed_{seed}" if args.seeds else root
        folder.mkdir(exist_ok=True)
        (folder / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
        runs = run_grid(
            arms=list(DEFAULT_ARMS),
            demo=args.smoke,
            seed=seed,
            eval_count=25,
            device=device,
            output_dir=str(folder),
        )
        grids[seed] = runs
        manifest = {arm: str(path) for arm, path in runs.items()}
        (folder / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.seeds:
        per_run, aggregate = summarize_seed_grid(grids)
        summary = {"runs": per_run, "by_arm": aggregate}
        (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
