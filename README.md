# TinyStories GRPO Alignment

**English** · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

Can a language model learn to write about bears when the prompt never mentions one? This project uses **Group Relative Policy Optimization (GRPO)** to fine-tune [TinyStories-33M](https://huggingface.co/roneneldan/TinyStories-33M). It compares a binary keyword reward with a graded semantic reward, each with and without policy ratio clipping.

Before and after fine-tuning, the model generated 25 stories for each of the same three opening phrases. **With a semantic reward and clipping, the number of stories mentioning a bear rose from 6 to 65 out of 75** (8.0% to 86.7%). For “Late one night”, an opener excluded from training, the count rose from 2 to 20 out of 25. These results come from one training seed.

![Seed 17. Sparse reward with and without clipping both reached 55 out of 75. Dense reward reached 65 with clipping and 40 without.](docs/assets/mentions.svg)

[Experiment results](docs/experiments.md) · [GRPO derivation](docs/methods.md) · [Offline notebook](analysis.ipynb) · [Reproduction guide](docs/reproducing.md)

## What can the model learn when every story misses?

For each opener, the policy generates 16 stories. GRPO compares each story’s reward with the group average and scales the difference by the group’s standard deviation. This **advantage** tells the optimizer which stories to make more or less likely.

- **Sparse reward** gives one point if the completion contains the whole word `bear` or `bears`, ignoring case. If all 16 stories miss, every advantage is zero.
- **Dense reward** uses [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) to measure cosine similarity between each completion and the word “bear”. It can distinguish stories even when none contains the target word.

![Four sampled stories get zero sparse advantages. Normalizing their cosine scores gives advantages of −1.67, +0.31, +0.43 and +0.94.](docs/assets/advantages.svg)

To isolate the effect of scoring, I sampled **400 stories from the pretrained model** across five seeds and applied both rewards to the same texts. In **12 of 25 groups** of 16 stories, all the sparse scores were zero. The dense scores varied within **every group**. This [paired comparison](docs/experiments.md#reward-ties-before-training) measures how often GRPO can distinguish stories before any training.

## What did clipping change?

The optimizer reuses each batch four times. As the policy changes, a token can become much more likely than when the model sampled it. Clipping limits how much the training objective rewards that change. The [implementation](grpo.py) uses a ratio interval of 0.8–1.2.

With dense rewards, enabling clipping raised the final mention count from **40 to 65**. With sparse rewards both runs reached **55**. That tie hides a difference in how the model used the word.

> She loved to play with her dolls and teddy bears.

This [generated sentence](docs/results/seed17/examples.json) earns full sparse credit. The story follows a girl named Lily. The metric also credits stories that repeat “bear” throughout. If we stop counting stories where the target accounts for at least 8% of the words, the sparse results separate into **46/75 with clipping** and **54/75 without**. This sensitivity check cannot tell us which model writes better stories.

## Try it locally

Review the archived measurements with Python 3.10+ and the standard library.

```bash
python scripts/analyze_results.py --probe docs/results/signal.json
```

To run the tests and a short training pass through all four configurations, start in a virtual environment. The training command downloads both models on first use.

```bash
python -m pip install -e '.[semantic]'
python -m unittest discover -v
python scripts/run_experiments.py --smoke
```

See the [reproduction guide](docs/reproducing.md) for full training, seed sweeps and figure generation.

## Project background

This project grew out of Cornell CS 4789/5789. The course supplied the initial model loading, evaluation and experiment helpers. I implemented [token scoring and GRPO](grpo.py), [both rewards](rewards.py) and [the policy updates](train.py), then ran the four-way comparison. The [experiment scripts](scripts/) also support paired scoring, portable result exports and offline verification.
