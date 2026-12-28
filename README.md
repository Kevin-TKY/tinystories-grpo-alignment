# TinyStories GRPO Alignment

A small language-model post-training project: teach **TinyStories-33M** to generate stories mentioning bears, and study how **reward density** and **policy-ratio clipping** affect learning.

This project implements GRPO math, sparse and semantic rewards, and training-loop integration on top of a course-provided starter framework. It demonstrates reinforcement-learning implementation, controlled experiments, and evaluation beyond the training reward—not pretraining a language model from scratch.

**Measured result:** in the completed seed-17 experiment, dense reward with clipping increased the mean bear-story rate from **8.0% to 86.7%** and the held-out opener rate from **8.0% to 80.0%**. This is one controlled run, not a multi-seed robustness claim. All 14 provided tests and a real-model smoke test passed. See [measured results](#2-measured-results-seed-17) for curves, failure cases, and provenance.

## 1. Run the experiments

### Install and test

Use Python 3.10+ and run commands from the repository root. A GPU runtime is recommended for training; `device="auto"` selects CUDA, then Apple MPS, then CPU. The initial model downloads require internet access.

Repository: [Kevin-TKY/tinystories-grpo-alignment](https://github.com/Kevin-TKY/tinystories-grpo-alignment).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[semantic,notebook]'
python tests.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead. Dependencies are declared in [setup.py](./setup.py); the semantic extra supplies Sentence Transformers for the dense reward. These are minimum version constraints, not a locked environment: record actual package versions and hardware with any reported results.

The checks in [tests.py](./tests.py) use tiny/fake models and do not download TinyStories or MiniLM. They cover token alignment and EOS masking, reward normalization, advantages, clipping, detached targets, KL updates, microbatch weighting, evaluation, and saved training artifacts. Passing them is not a guarantee of training quality.

### Prepare the pretrained checkpoint

```bash
python -c "from utils import ensure_tinystories_checkpoint; print(ensure_tinystories_checkpoint())"
```

This helper downloads `roneneldan/TinyStories-33M` and converts its weights to safetensors under `pretrained/tinystories-33m`, the local model path used by [the experiment config](./configs/grid_2x2.json). The dense reward separately loads `all-MiniLM-L6-v2` on first use.

### Start with a smoke test

```bash
python -c "from utils import run_grid; run_grid(demo=True, seed=17, output_dir='runs/smoke')"
```

The demo runs only `sparse_clip`: 2 updates, 4 completions per prompt, 1 optimizer epoch per rollout, at most 32 new tokens, and 2 evaluation stories per opener. Unlike the unit tests, this uses the real pretrained model. It checks the complete pipeline, not convergence.

### Run the controlled 2 × 2 comparison

```bash
python scripts/run_experiments.py --seed 17 --output-dir runs/2x2_seed17
```

The runner records the device/package environment and an exact run manifest. It refuses a nonempty output directory; choose a fresh directory when repeating an experiment. The published experiment was launched through the same `run_grid(seed=17, eval_count=25, device="mps", ...)` API; this CLI packages that workflow for reuse.

Each arm starts from the same pretrained checkpoint; training is not chained between arms.

| Arm | Reward | Ratio clipping |
| --- | --- | --- |
| `sparse_clip` | Whole-word bear/bears indicator | ε = 0.2 |
| `sparse_noclip` | Whole-word bear/bears indicator | Disabled |
| `dense_clip` | Story–target cosine similarity | ε = 0.2 |
| `dense_noclip` | Story–target cosine similarity | Disabled |

Shared settings in [configs/grid_2x2.json](./configs/grid_2x2.json) and [train.py](./train.py):

| Setting | Value |
| --- | --- |
| Seed | 17 |
| Completions per prompt, G | 16 |
| GRPO updates | 20 total per arm |
| Prompts per update | 1, cycling through 5 openers |
| Optimizer epochs per rollout | 4 |
| Optimizer / learning rate | AdamW / 1e-5 |
| Maximum completion length | 256 tokens |
| KL coefficient, β | 0 |
| Microbatch size / gradient norm limit | 2 / 1.0 |
| Sampling | Temperature 1.0, top-k 0, top-p 1.0 |
| Evaluation | 25 stories per opener, before and after training |

The 20 updates are shared across the five training openers, not 20 updates per opener. Use the following prompt sets from the handout's experiment section and the code (the earlier overview in the handout lists different examples).

| Training openers | Evaluation openers |
| --- | --- |
| Once upon a time | Once upon a time — seen |
| Deep in the forest | Deep in the forest — seen |
| One sunny morning | Late one night — held out |
| In a small village | |
| Late one afternoon | |

Baseline and post-training evaluation use matching sampling seeds within a run. Fixed seeds aid comparisons but do not guarantee identical results across devices or library versions.

### Notebook / Colab alternative

Open [assignment.ipynb](./assignment.ipynb) with `jupyter notebook assignment.ipynb`, select the installed environment, and run the setup, tests, and checkpoint preparation cells first. On Colab, upload the project folder, select a GPU runtime, and adjust the working-directory/Drive cell to your own location.

Use `RUN_SMOKE=True` for the small run. For the full grid, set `RUN_2X2=True` and `LOAD_EXISTING_2X2=False`. To inspect saved results later, reverse those two flags. Inspect these switches before **Run All**: the supplied notebook may already have training enabled.

### Plot, compare, and inspect generations

Run this in a notebook cell or Python session from the repository root after the four arms finish:

```python
from pathlib import Path
from utils import (
    discover_latest_runs, plot_training_curves,
    print_table1_bear_rates, show_saved_examples,
)

runs = discover_latest_runs("runs/2x2_seed17")
assert len(runs) == 4, "Complete all four arms before comparing results."
figures = Path("runs/2x2_seed17/figures")
figures.mkdir(parents=True, exist_ok=True)
for metric in ("reward_mean", "bear_story_rate", "clip_fraction"):
    fig = plot_training_curves(runs, metric=metric)
    fig.savefig(figures / f"{metric}.png", dpi=180, bbox_inches="tight")

table = print_table1_bear_rates(runs)
show_saved_examples(runs["dense_clip"])
```

The three figures each overlay all four arms. The table compares the pretrained baseline and four trained checkpoints on the three evaluation openers plus their unweighted mean. `discover_latest_runs` picks the newest checkpoint per arm, so use a dedicated output directory for each experiment and verify that all selected runs completed and share the intended settings.

Interpret the evidence carefully:

- **Mean reward:** shows progress against each arm's own objective; sparse and dense reward scales are not directly comparable.
- **Bear-story rate:** fraction of completions containing at least one whole-word `bear` or `bears`. This is the common cross-reward metric, not a measure of coherence.
- **Clipping fraction:** proportion of valid-token ratios outside the clipping interval, averaged per story; logged as zero when clipping is disabled. It is not exactly the fraction of zero-gradient surrogate terms.
- **Seen vs. held-out prompts:** checks transfer beyond training openers, with limited evidence from one held-out opener.
- **Qualitative examples:** inspect natural bear characters, incidental mentions, repetition, and keyword-heavy failures. Aboutness labels are heuristics, not human judgments.

Each timestamped run saves `config.json`, `metrics.jsonl`, baseline/post-evaluation JSON and sample JSONL files, periodic `samples_step_*.jsonl`, `checkpoint/`, `timing.json`, and `status.json`. The configuration and artifacts support auditing a run; model downloads and run outputs remain Git-ignored.

Export lightweight results from the exact manifest, without adding model weights or full run folders to Git:

```bash
python scripts/export_results.py runs/2x2_seed17 docs/results/seed17
```

The exporter verifies completion markers and update counts. The retained configs use a repository-relative model path instead of the machine's absolute home path.

## 2. Measured results (seed 17)

Completed **2026-12-25** on **Apple M5 Max / MPS**, Python 3.12.14 and PyTorch 2.16.0. See [exact environment](./docs/results/seed17/environment.json), [run manifest](./docs/results/seed17/run_manifest.json), and [raw result bundle](./docs/results/seed17/). All four runs completed 20 updates with the settings above. Evaluation uses **25 stories per opener / 75 per checkpoint**; the baseline is identical across arms for bear counts and reference likelihood. Reward means differ by reward definition.

### Final bear-story rate

| Checkpoint | Once upon a time | Deep in the forest | Late one night (held out) | Mean |
| --- | --- | --- | --- | --- |
| Baseline (pretrained) | 4.0% | 12.0% | 8.0% | 8.0% |
| Sparse, ε = 0.2 | 92.0% | 96.0% | 32.0% | 73.3% |
| Sparse, no clip | 84.0% | 92.0% | 44.0% | 73.3% |
| Dense, ε = 0.2 | 80.0% | 100.0% | 80.0% | **86.7%** |
| Dense, no clip | 28.0% | 92.0% | 40.0% | 53.3% |

Source: [machine-readable rates](./docs/results/seed17/bear_rates.json). The best arm produced 65/75 bear-containing stories versus 6/75 for baseline: **+78.7 percentage points**. One story changes a per-opener rate by 4 percentage points; do not interpret small differences as statistically established rankings.

### Training curves

![Mean training reward across four arms](./docs/results/seed17/reward_mean.png)

![Training bear-story rate across four arms](./docs/results/seed17/bear_story_rate.png)

![Clipping fraction across four arms](./docs/results/seed17/clip_fraction.png)

Updates are zero-indexed (0–19). Reward and bear rate describe sampled rollouts **before** their optimizer updates; the final evaluation is a separate sample. Each update uses a different opener in a five-prompt cycle, so dips are not necessarily regressions on a fixed prompt. The first two curves have different meanings: raw sparse/dense rewards are not on a common scale.

### Findings and failure analysis

- **Dense reward maintained a learning signal:** both dense arms had 0/20 zero-advantage updates, versus 3/20 for sparse+clip and 4/20 for sparse without clipping. That does not prove faster literal bear learning: the first-five-update bear-rate averages were 8.75%, 7.5%, 8.75%, and 7.5%, respectively, in the table's arm order.
- **Clipping helped the dense arm in this run:** final mean bear rate was 86.7% with clipping versus 53.3% without it. The two sparse arms tied at 73.3%, so clipping did not universally improve this metric.
- **Transfer remained uneven:** sparse+clip averaged 94.0% on the two seen openers but only 32.0% on the held-out opener; dense+clip scored 90.0% versus 80.0%. This is evidence about one held-out opener, not broad generalization.
- **Keyword success concealed language degradation:** the unclipped outputs include malformed words and incoherent passages. The frozen-reference perplexity below supports a distribution-shift warning, but it is a likelihood proxy, not a human coherence score.

| Arm | Reference perplexity ↓* | Keyword-heavy stories | Zero-signal updates | Training seconds |
| --- | --- | --- | --- | --- |
| Sparse, ε = 0.2 | 3.11 | 9/75 | 3/20 | 53.75 |
| Sparse, no clip | 19.07 | 1/75 | 4/20 | 49.99 |
| Dense, ε = 0.2 | 3.81 | 6/75 | 0/20 | 50.87 |
| Dense, no clip | 223.84 | 0/75 | 0/20 | 52.77 |

*Lower means more likely under the frozen reference, not necessarily better stories. Keyword-heavy is the provided word-density heuristic. The absence of this flag in dense/no-clip does not imply good prose. Summed training time was **207.39 s**; summed internal baseline+training+post-evaluation run times were **264.97 s**, excluding initial setup/downloads and some loading overhead. These timings describe this machine, not a general benchmark.

### Generated examples: target success is not story quality

Examples below are exact excerpts from [saved generations](./docs/results/seed17/examples.json). The export keeps the first sample in each heuristic category per arm, rather than selecting only the best outputs.

- **Sparse+clip, “Once upon a time”, member 0:** “She loved to play with her dolls and teddy bears.” A readable opening meets the literal objective, though the full story is largely about Lily at a park.
- **Dense+clip, “Once upon a time”, member 0:** “The bunny gave the candle back to the bear and said, \"Of course, I won't chew it anymore.\"” The candle-chewing bunny is an amusing causal oddity despite a clear bear character.
- **Sparse/no-clip, “Once upon a time”, member 0:** “That night, Tim crawled under a coversRocket” illustrates malformed text despite a positive sparse reward.

The four-arm experiment is complete; **multi-seed validation, human quality ratings, and the optional positive-KL study remain future work**. Raw weights and full generated corpora stay local; the tracked result bundle contains compact metrics, configs, figures, timing, and representative examples.

## 3. Theory behind the experiment

### Language generation as a policy

At step $t$, the state $h_t$ contains the prompt $x$ and the first $t-1$ generated tokens. The action is the next token. The log probability of the full completion $a$ is

```math
\log \pi_\theta(a \mid x) = \sum_{t=1}^{T} \log \pi_\theta(a_t \mid h_t)
```

Only completion tokens contribute to training. A generated EOS is an action and is included; prompt tokens and padding after termination are excluded. Logits at position k predict token k+1, so completion scoring starts at the last prompt position. [grpo.py](./grpo.py) returns selected **per-token** log probabilities, not their sequence sum.

### Sparse versus dense rewards

Let $c(a)$ count whole-word occurrences of “bear” or “bears” in the completion, ignoring case. The sparse reward is

```math
R_{\mathrm{sparse}}(a) = \mathbf{1}\left[c(a) \geq 1\right]
```

It matches the literal target metric but cannot distinguish unsuccessful stories. The dense reward uses frozen sentence embeddings and the target word $z$ = “bear”. Its score is

```math
R_{\mathrm{dense}}(a) = \frac{e(a)^\top e(z)}{\|e(a)\|_2\,\|e(z)\|_2}
```

The target embedding is cached, and empty completions receive zero. Cosine similarity is not rescaled to [0, 1]; it can be negative. It may provide a more varied learning signal without a literal bear mention, but semantic similarity is only a proxy for a good bear story. Reward tensors are detached from policy optimization.

### Group-relative advantages: no learned critic

For G completions sampled from the same prompt, compute the mean and population standard deviation within that group:

```math
\bar{r}_i = \frac{1}{G}\sum_{j=1}^{G} r_{i,j}
```

```math
\sigma_i = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_{i,j}-\bar{r}_i)^2}
```

```math
A_{i,j} = \frac{r_{i,j}-\bar{r}_i}{\sigma_i+10^{-4}}
```

Above-average completions receive positive advantages; below-average ones receive negative advantages. Unlike a learned value baseline, this baseline comes directly from the sampled group. Equal rewards—including all successes—give zero advantages and no reward-driven policy gradient. KL regularization or optimizer effects can still change parameters; zero advantage does not guarantee a completely unchanged model.

### Importance weighting and clipping

Rollouts are reused for multiple optimizer epochs, so the current policy diverges from the policy that sampled them. For a given completion, the per-token probability ratio is

```math
w_t = \frac{\pi_\theta(a_t \mid h_t)}{\pi_{\mathrm{old}}(a_t \mid h_t)}
```

The code computes the ratio by exponentiating the log probability difference. Each token shares the advantage $A$ of its completion. We average the clipped token objective over the $T_b$ valid tokens of each completion $b$, then over the $B$ completions in the batch.

```math
s_t = \min\left(w_t A,\, \mathrm{clip}(w_t, 1-\epsilon, 1+\epsilon) A\right)
```

```math
L_{\mathrm{clip}} = \frac{1}{B}\sum_{b=1}^{B}\frac{1}{T_b}\sum_{t=1}^{T_b}s_{b,t}
```

For positive advantages, the surrogate plateaus above 1+ε; for negative advantages, it plateaus below 1−ε. In the other direction, the unclipped term still penalizes harmful changes. Clipping is not a hard constraint on the policy ratio. With clipping disabled, use wA directly.

Losses average over valid tokens **within each story**, then over stories, so longer stories do not automatically receive more weight. Old log probabilities and advantages remain detached and fixed while updating a rollout.

### Reference KL and the final loss

When enabled, the KL penalty discourages drift from a frozen pretrained reference.

```math
d_t = \log \pi_{\mathrm{ref}}(a_t \mid h_t) - \log \pi_\theta(a_t \mid h_t)
```

```math
k_t = \exp(d_t) - d_t - 1
```

```math
\mathcal{L}(\theta) = -L_{\mathrm{clip}} + \beta\,\widehat{D}_{\mathrm{KL}}
```

The sampled penalty values are averaged over tokens and then stories, with no gradients into the reference. This estimates KL(current ∥ reference) for samples drawn from the current policy; reusing old rollouts makes it a surrogate after updates. The implementation uses `expm1(d) - d` for numerical precision and masks padding before exponentiation.

The required 2 × 2 uses **β = 0**, isolating reward density and clipping. An optional extension compares β ∈ {0, 0.02, 0.1} with one fixed reward/clipping arm, for example via `run_arm("dense_clip", kl_beta=0.02, ...)`.

## 4. Implementation map and project scope

| File | Responsibility |
| --- | --- |
| [grpo.py](./grpo.py) | Completion log probabilities, group advantages, clipped loss, sampled KL |
| [rewards.py](./rewards.py) | Whole-word sparse reward and normalized embedding reward |
| [train.py](./train.py) | Grouped sampling, fixed-rollout optimization, microbatch accumulation, logging |
| [eval.py](./eval.py) | Bear rates, heuristic categories, reference perplexity |
| [utils.py](./utils.py) | Model preparation, experiment orchestration, summaries, plots |
| [configs/grid_2x2.json](./configs/grid_2x2.json) | Shared settings and four experimental arms |
| [assignment.ipynb](./assignment.ipynb) | Interactive workflow and analysis |
| [tests.py](./tests.py) | Unit and toy integration checks |
| [scripts/run_experiments.py](./scripts/run_experiments.py) | Reproducible experiment entry point, environment and manifest capture |
| [scripts/export_results.py](./scripts/export_results.py) | Completion-checked export of portable metrics, examples, and figures |

The completed numbered TODO regions retain their BEGIN/END markers. The project contribution is the marked GRPO/reward/training implementation, the experiment/export scripts, and the measured analysis on top of the CS 4/5789 PA2 course framework; model loading, evaluation, and the original experiment helpers are supplied infrastructure. The handout, local Chinese README, environments, credentials, downloaded weights, and full generated runs are excluded through [.gitignore](./.gitignore). Only the lightweight result bundle is deliberately tracked.

**Limitations:** a small prompt bank, one required seed, proxy rewards, and heuristic quality labels do not establish general instruction-following ability or robust alignment. Multi-seed experiments and human assessment would strengthen conclusions. This is a compact study of post-training mechanics and experimental discipline.
