"""Measure reward ties on matched groups from the unmodified language model."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rewards import DenseStoryReward, SparseBearReward
from train import TRAIN_PREFIXES, generate_groups, load_policy
from utils import ensure_tinystories_checkpoint


def probe(device, seeds):
    policy, tokenizer = load_policy(ensure_tinystories_checkpoint(), device=device)
    policy.eval()
    device = str(next(policy.parameters()).device)
    dense = DenseStoryReward(device=device)
    sparse = SparseBearReward()
    groups = []
    for seed in seeds:
        for index, prompt in enumerate(TRAIN_PREFIXES):
            draw_seed = seed * len(TRAIN_PREFIXES) + index
            rollout = generate_groups(
                policy,
                tokenizer,
                [prompt],
                group_size=16,
                max_new_tokens=256,
                seed=draw_seed,
            )
            completions = rollout.completions
            groups.append(
                {
                    "seed": seed,
                    "draw_seed": draw_seed,
                    "prompt": prompt,
                    "sparse": sparse(completions).int().tolist(),
                    "dense": dense(completions).tolist(),
                }
            )
            print(f"{seed} | {prompt} | {sum(groups[-1]['sparse'])}/16", flush=True)
    return {
        "policy": "roneneldan/TinyStories-33M",
        "encoder": dense.model_name,
        "device": device,
        "max_new_tokens": 256,
        "group_size": 16,
        "packages": {
            p: version(p) for p in ("torch", "transformers", "sentence-transformers")
        },
        "groups": groups,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 18, 19, 20, 21])
    parser.add_argument("--output", type=Path, default=Path("runs/signal.json"))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("Use distinct, nonnegative seeds")
    if args.output.exists():
        parser.error("Choose an unused output path")
    results = probe(args.device, args.seeds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(results, handle, indent=2)
        handle.write("\n")
