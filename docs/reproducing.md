# Reproducing the study

Run the commands from the repository root. The [archived measurements](results/seed17/) include the configurations, timings and evaluation counts. The [paired scores](results/signal.json) come from a separate experiment on the pretrained model.

## Inspect the results offline

Python 3.10 or newer is enough for the following commands. They read local files and do not import PyTorch.

```bash
python scripts/analyze_results.py --probe docs/results/signal.json
python scripts/figures.py
```

The first command checks the four runs for consistent settings, completion status, update numbers, baseline counts and per-opener totals. It prints the target counts with and without high keyword density, then counts ties in the separate scoring experiment. The second command regenerates the SVGs under `docs/assets/`. [The notebook](../analysis.ipynb) walks through the same data with examples.

## Run the models locally

The reference run used [Python 3.12 on Apple silicon](results/seed17/environment.json). Use an isolated environment with a PyTorch build appropriate for the machine.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[semantic]'
python -m unittest discover -v
python scripts/run_experiments.py --smoke --device auto
```

On Windows PowerShell, activate with `.venv\\Scripts\\Activate.ps1`. The test suite runs offline and uses a tiny in-memory policy. The smoke run downloads [TinyStories-33M](https://huggingface.co/roneneldan/TinyStories-33M) and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) on first use. It trains all four configurations for two short rollouts each, with four stories per group, a 32-token cap, one optimizer step per rollout and two evaluation stories per opener. Use it to verify setup only.

The policy device can be `cpu`, `cuda` or `mps`. The `auto` setting checks CUDA, MPS and then CPU. The training grid lets Sentence Transformers select its own device for the dense reward. Model files, local checkpoints and raw samples stay in ignored directories.

## Repeat the original training grid

```bash
python scripts/run_experiments.py --seed 17 --device auto --output-dir runs/repeat
python scripts/export_results.py runs/repeat runs/export17
python scripts/analyze_results.py --bundle runs/export17
```

Use a fresh output directory for each run. Export from the same working directory so the paths in the run manifest resolve correctly. The original manifest records local training paths for provenance. The offline analysis reads the portable subdirectories directly.

The [grid](../configs/grid_2x2.json) specifies the reward and clipping variants. [TrainConfig](../train.py) supplies the remaining defaults. Each arm starts from the pretrained weights. Generation uses a temperature of 1 with top-k and nucleus filtering disabled. Each arm uses 20 rollouts, 16 stories per rollout and four AdamW steps per rollout. The learning rate is 0.00001, the microbatch size is two, and the gradient norm limit is 1.0. The maximum completion length is 256 tokens. The reference KL coefficient is zero.

To measure variation across training seeds, use a separate sweep.

```bash
python scripts/run_experiments.py --seeds 17 117 217 --output-dir runs/sweep
python scripts/export_results.py runs/sweep/seed_117 runs/export117
```

The runner records one manifest and environment per seed, plus `runs/sweep/summary.json` with per-run results and per-arm medians. The suggested seeds keep the 20 rollout seeds disjoint, since each rollout uses the training seed plus its zero-based step. Baseline and final evaluation reset the sampler to the training seed plus 100,000. Results can vary with hardware, model revisions and package versions.

## Repeat the reward comparison

```bash
python scripts/probe_signal.py --device cpu --seeds 17 18 19 20 21 --output runs/probe.json
python scripts/analyze_results.py --probe runs/probe.json
```

The first command samples 400 completions from the pretrained policy and scores each with both rewards. There are five openers per seed and 16 completions per opener. The draw seed is five times the seed plus the zero-based opener index. No optimizer runs. The second command prints the archived training comparison followed by tie counts from the new scores.

The CPU experiment used the [TinyStories checkpoint](https://huggingface.co/roneneldan/TinyStories-33M/tree/2ad0a164221b7c4d21cac7c46aec74f6f98dbfc8) and [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) cached for this run. The download helpers follow the upstream defaults. The older training export did not record model revisions. It also predates the [numerical fix](../grpo.py) that keeps advantages exactly zero for identical fractional scores. The archived measurements are unchanged.
