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
from utils import ensure_tinystories_checkpoint, run_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/2x2_seed17"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = args.output_dir
    if root.exists() and any(root.iterdir()):
        parser.error("Output directory must be empty; choose a new directory for each experiment.")
    root.mkdir(parents=True, exist_ok=True)
    hardware = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        hardware = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    device = str(resolve_device(args.device))
    info = {
        "platform": platform.platform(), "hardware": hardware,
        "python": platform.python_version(), "device": device,
        "packages": {p: version(p) for p in (
            "torch", "transformers", "sentence-transformers", "numpy",
            "matplotlib", "accelerate", "huggingface-hub", "safetensors",
        )},
    }
    (root / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    ensure_tinystories_checkpoint()
    runs = run_grid(seed=args.seed, eval_count=25, device=device, output_dir=str(root))
    (root / "run_manifest.json").write_text(
        json.dumps({arm: str(path) for arm, path in runs.items()}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
