# From a story reward to a token update

[Project overview](../README.md) · [Experiment design and results](experiments.md)

## One score per completion

Given an opener, [the rollout sampler](../train.py) draws 16 independent continuations from the current language model. It keeps the generated token IDs, their log probabilities under this policy, and a mask for each continuation. Let $h_t$ denote the opener $x$ followed by the first $t-1$ generated tokens. The log probability of the full continuation $a$ is

```math
\log \pi_\theta(a \mid x) = \sum_{t=1}^{T} \log \pi_\theta(a_t \mid h_t)
```

[Token scoring](../grpo.py) keeps each term separately. The last prompt position predicts the first generated token. A generated end-of-sequence token counts as an action. The prompt and any padding after termination carry no loss.

[Both reward functions](../rewards.py) score the decoded continuation without the opener. A **sparse reward** gives one point for at least one whole-word match of `bear` or `bears`. It normalizes Unicode and ignores case. A story containing “teddy bears” earns the same point as one about a bear in a forest. “Bearing” earns none.

The **dense reward** measures cosine similarity between a continuation and the target word “bear” using a fixed [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Here $z$ is the target word and $e$ is the embedding function. The encoder applies its own input length limit. Empty continuations receive zero.

```math
R_{\mathrm{dense}}(a) = \frac{e(a)^\top e(z)}{\|e(a)\|_2\,\|e(z)\|_2}
```

The cosine can be negative. Here “dense” means that stories can receive graded scores even when they contain no literal match. Both methods return a single detached scalar per story.

## Group relative policy optimization

For each opener $i$, the sample mean across $G$ stories serves as the baseline. This removes the need to train a separate value network. The implementation uses the population standard deviation.

```math
\bar{r}_i = \frac{1}{G}\sum_{j=1}^{G} r_{i,j}
```

```math
\sigma_i = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_{i,j}-\bar{r}_i)^2}
```

```math
A_{i,j} = \frac{r_{i,j}-\bar{r}_i}{\sigma_i+10^{-4}}
```

Every generated token in a story shares its advantage. Above-average stories get a positive weight and below-average stories get a negative one. If every reward is identical, all advantages are mathematically zero. This can happen when **all** stories mention a bear as well as when **none** do. AdamW momentum and weight decay can still move parameters on such a step.

## Reusing a rollout

The policy takes four optimizer steps on each batch. The advantages and old log probabilities stay fixed. For each generated token, compare its current probability to its probability when sampled.

```math
w_t = \frac{\pi_\theta(a_t \mid h_t)}{\pi_{\mathrm{old}}(a_t \mid h_t)}
```

The implementation computes this ratio by exponentiating the difference of the two log probabilities. For a story with advantage $A$, the clipped objective at token $t$ is

```math
s_t = \min\left(w_t A,\, \mathrm{clip}(w_t, 1-\epsilon, 1+\epsilon) A\right)
```

At ε = 0.2, a token with advantage +1 and ratio 1.5 contributes 1.2. For an advantage of −1 and ratio 0.5, it contributes −0.8. Clipping limits the incentive to keep moving in the favorable direction. The actual ratio can still leave the interval. The unclipped runs use the product of ratio and advantage directly.

[The optimizer](../train.py) averages the objective over valid tokens within a story, then equally over stories. It weights each microbatch by its share of the stories, including a short final batch. Gradient norm clipping at 1.0 applies in every run, independently of ratio clipping.

## Two different reference points

The **rollout policy** supplies the denominator for the ratio and changes with each new batch. The **pretrained reference** stays frozen throughout training. It supplies a drift diagnostic and the likelihoods used for [evaluation](../eval.py).

```math
d_t = \log \pi_{\mathrm{ref}}(a_t \mid h_t) - \log \pi_\theta(a_t \mid h_t)
```

```math
k_t = \exp(d_t) - d_t - 1
```

The loss averages the negative objective plus β times this penalty, using the same token and story weights. The implementation masks padding before exponentiation and computes `expm1(d) - d`. For samples from the current policy the expected penalty estimates the forward KL to the reference. Reusing old samples makes it a surrogate after the first step. **β is zero in all four runs**, so the logged KL contributes no gradient.
