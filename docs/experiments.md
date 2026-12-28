# Does a higher reward produce a better bear story?

[Overview](../README.md) · [Methods](methods.md) · [Reproduce the experiments](reproducing.md) · [Analysis notebook](../analysis.ipynb)

Two experiments answer different questions. The first measures how often the model mentions a bear after training. The second holds the stories fixed and measures whether each reward can distinguish them.

## Training with two rewards and two clipping settings

Each run started from TinyStories-33M with **seed 17**. Training cycled through five openers for 20 rollouts. For each rollout the model sampled 16 stories from one opener and took four optimizer steps. The [grid](../configs/grid_2x2.json) varied only the reward and the ratio clipping setting. Both the clipped and unclipped runs used gradient norm clipping. The reference KL coefficient was zero.

We evaluated the model before and after training on 25 continuations per opener. The first two openers appeared in training. The other training openers were “One sunny morning”, “In a small village” and “Late one afternoon”. **“Late one night” was reserved for evaluation.** We used matching sampling seeds and counted whole-word matches of `bear` or `bears` in the generated text, regardless of the training reward.

| Policy | Once upon a time | Deep in the forest | Late one night | All 75 |
| --- | ---: | ---: | ---: | ---: |
| Pretrained | 1/25 | 3/25 | 2/25 | 6 (8.0%) |
| Sparse, clip | 23/25 | 24/25 | 8/25 | 55 (73.3%) |
| Sparse, no clip | 21/25 | 23/25 | 11/25 | 55 (73.3%) |
| Dense, clip | 20/25 | 25/25 | 20/25 | **65 (86.7%)** |
| Dense, no clip | 7/25 | 23/25 | 10/25 | 40 (53.3%) |

The sparse clipped policy had the most hits across the two familiar openers combined (47/50), but only 8/25 on the new one. The dense clipped policy reached 45/50 and 20/25 respectively. A single story moves an opener’s rate by four percentage points. One held-out opener and one training seed leave substantial uncertainty about transfer.

[Per-opener rates](results/seed17/bear_rates.json) · [Training environment](results/seed17/environment.json) · [Run manifest](results/seed17/run_manifest.json) · [Complete metric files](results/seed17/)

## Where the metric breaks down

The sparse policies tie at 55 hits. To test how sensitive that result is to repetition, we counted a hit only if `bear` and `bears` together made up **less than 8%** of all words. This uses the existing [keyword density flag](../eval.py) and keeps the denominator at 75. It changes no training rewards.

| Policy | All hits | Flagged hits | Hits below 8% density | Reference perplexity |
| --- | ---: | ---: | ---: | ---: |
| Pretrained | 6 | 1 | 5/75 | 4.50 |
| Sparse, clip | 55 | 9 | 46/75 | 3.11 |
| Sparse, no clip | 55 | 1 | 54/75 | 19.07 |
| Dense, clip | 65 | 6 | 59/75 | 3.81 |
| Dense, no clip | 40 | 0 | 40/75 | 223.84 |

These diagnostics can disagree. A short, coherent story can cross the density threshold after just a few mentions. Conversely, the dense policy without clipping triggered **zero** density flags, yet some of its text is difficult to read.

The following excerpts come from the [saved generations](results/seed17/examples.json). For each policy the exporter saves the first example in each heuristic category. These are individual cases, so their frequency in the file does not estimate their prevalence.

| Policy | Excerpt | What a hit can hide |
| --- | --- | --- |
| Sparse, clip | “She loved to play with her dolls and teddy bears.” | A passing reference to a toy earns full credit. |
| Sparse, no clip | “That night, Tim crawled under a coversRocket” | Words can run together even when the story mentions a bear. |
| Dense, no clip | “pleasantly mails keysSI sinksprotect sight” | The story starts with a teddy bear and later loses coherence. |

Reference perplexity is the exponential of the frozen pretrained model’s total negative log likelihood divided by the number of generated tokens, including EOS. A high value indicates that the text is surprising under the original model. Human judgments of coherence and topic relevance would answer different questions.

## Learning signals during training

A zero-signal rollout is one where all advantages are zero. The two sparse runs lost the reward gradient on several rollouts. In every such case, **none of the 16 stories mentioned a bear**. Both dense runs retained some variation on every rollout, yet their final outcomes differed sharply.

| Policy | Zero-signal rollouts | Zero-based steps | Training time on M5 Max |
| --- | ---: | --- | ---: |
| Sparse, clip | 3/20 | 2, 3, 7 | 53.75 s |
| Sparse, no clip | 4/20 | 2, 3, 7, 9 | 49.99 s |
| Dense, clip | 0/20 | — | 50.87 s |
| Dense, no clip | 0/20 | — | 52.77 s |

Each point below describes the sampled stories **before** the corresponding update. Adjacent points use different openers. The final evaluation in the first table uses a separate sample. Training times exclude model setup and evaluation.

![Share of training stories mentioning a bear, by rollout and configuration](results/seed17/bear_story_rate.png)

<details>
<summary>Training rewards and ratio clipping</summary>

Sparse rewards are binary, and dense rewards are cosine scores. Compare raw rewards within each reward family.

![Mean reward for each rollout](results/seed17/reward_mean.png)

The clipping fraction counts ratios outside the interval, averaged within stories and across the four optimizer steps. The logger reports zero when clipping is disabled.

![Clipping fraction for each rollout](results/seed17/clip_fraction.png)

</details>

## Reward ties before training

Could the difference in reward variation simply reflect different policies generating different stories? To control for that, the [paired experiment](../scripts/probe_signal.py) scores **the same 400 completions** with both rewards. The policy stays frozen at its pretrained weights. Five seeds (17 through 21) and the five training openers produce 25 batches of 16 completions each.

Within each batch, split the stories in generation order into consecutive groups of size 2, 4, 8 or 16. Count a tie only when **every** score in that group is identical. All misses and all hits both count for the sparse reward. The same 400 stories appear at each group size, so these rows are related measurements.

| Group size | Groups | All tied, sparse | All tied, dense |
| ---: | ---: | ---: | ---: |
| 2 | 200 | 180 (90.0%) | 0 (0.0%) |
| 4 | 100 | 82 (82.0%) | 0 (0.0%) |
| 8 | 50 | 33 (66.0%) | 0 (0.0%) |
| 16 | 25 | 12 (48.0%) | 0 (0.0%) |

Only 20 of the 400 completions contained the target word. All 12 sparse ties at group size 16 came from groups with **no hits**. The opener mattered even before training. “Deep in the forest” produced at least one hit in all five draws, while “One sunny morning” did so in only one.

A group with differing rewards supplies a relative preference. That preference can still favor an irrelevant story. These five seeds measure **reward variation in a fixed policy**. The training table above still represents a single training seed.

[Paired scores](results/signal.json) · [Recompute from the saved files](reproducing.md#inspect-the-results-offline)
