"""Token log probabilities, group normalization and the GRPO objective."""

from __future__ import annotations

import inspect

import torch


def sequence_log_probs(model, prompt_ids, prompt_mask, completion_ids, action_mask):
    """Return completion token log probabilities [B, T], including EOS.

    Prompt tensors have shape [B, P]; completion IDs and action_mask are [B, T].
    Masked positions return zero. Gradients flow only through the model.
    """
    all_logits, target_ids, valid_tokens = _forward_full_sequence(
        model, prompt_ids, prompt_mask, completion_ids, action_mask
    )
    prompt_length = prompt_ids.shape[1]
    completion_length = target_ids.shape[1]

    # all_logits[:, k] predicts the token at position k + 1.
    # target_ids has shape [batch, completion_length].
    completion_logits = all_logits[
        :, prompt_length - 1 : prompt_length - 1 + completion_length, :
    ]
    selected_log_probs = completion_logits.log_softmax(dim=-1).gather(
        -1, target_ids.unsqueeze(-1)
    ).squeeze(-1)
    selected_log_probs = selected_log_probs.masked_fill(~valid_tokens, 0.0)

    return selected_log_probs


def _forward_full_sequence(model, prompt_ids, prompt_mask, completion_ids, action_mask):
    """Prepare a masked forward pass for :func:`sequence_log_probs`.

    Returns the model logits for ``prompt + completion``, the completion token
    IDs, and a Boolean mask selecting valid completion tokens. All returned
    tensors are on the model's device.
    """
    device = next(model.parameters()).device
    prompt_ids = prompt_ids.to(device)
    prompt_mask = prompt_mask.to(device)
    completion_ids = completion_ids.to(device)
    valid_tokens = action_mask.to(device, dtype=torch.bool)

    full_ids = torch.cat((prompt_ids, completion_ids), dim=1)
    full_attention_mask = torch.cat(
        (prompt_mask, valid_tokens.to(prompt_mask.dtype)), dim=1
    )
    position_ids = full_attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(full_attention_mask == 0, 1)

    model_inputs = {}
    if "position_ids" in inspect.signature(model.forward).parameters:
        model_inputs["position_ids"] = position_ids
    logits = model(
        input_ids=full_ids,
        attention_mask=full_attention_mask,
        use_cache=False,
        **model_inputs,
    ).logits
    return logits, completion_ids, valid_tokens


def group_advantages(rewards: torch.Tensor, group_ids: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Normalize rewards [B] within each prompt group using population std."""
    rewards = rewards.detach()
    group_ids = group_ids.to(rewards.device)
    advantages = torch.zeros_like(rewards)
    for group_id in group_ids.unique():
        members = group_ids == group_id
        group_rewards = rewards[members]
        normalized = (group_rewards - group_rewards.mean()) / (
            group_rewards.std(unbiased=False) + eps
        )
        # The float32 mean of identical fractional rewards can differ by one ULP.
        # Keep exact ties at zero without synchronizing the device with Python.
        tied = (group_rewards == group_rewards[0]).all()
        advantages[members] = torch.where(tied, 0.0, normalized)
    return advantages.detach()


def grpo_loss(
    current_log_probs,
    old_log_probs,
    action_mask,
    advantages,
    *,
    clip_epsilon: float | None,
):
    """Clipped or unclipped GRPO policy loss (no KL term)."""
    mask = action_mask.to(dtype=torch.bool)
    old = old_log_probs.detach()
    zeros = torch.zeros_like(current_log_probs)
    cur = torch.where(mask, current_log_probs, zeros)
    old = torch.where(mask, old, zeros)

    ratio = (cur - old).exp()
    advantage = advantages.detach().unsqueeze(-1)
    surrogate = ratio * advantage
    if clip_epsilon is not None:
        clipped_ratio = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
        surrogate = torch.minimum(surrogate, clipped_ratio * advantage)

    if clip_epsilon is None:
        clip_frac = torch.zeros((), device=ratio.device)
    else:
        outside = ratio.ne(ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)).to(ratio.dtype)
        counts = mask.sum(1).clamp_min(1).to(ratio.dtype)
        clip_frac = ((outside * mask.to(ratio.dtype)).sum(1) / counts).mean()
    counts = mask.sum(1).clamp_min(1).to(surrogate.dtype)
    per = (surrogate * mask.to(surrogate.dtype)).sum(1) / counts
    return -per.mean(), clip_frac


def kl_penalty(current_log_probs, reference_log_probs, action_mask):
    """Sampled k3 KL penalty, averaged over tokens then stories.

    Inputs are [B, T]. For d = log pi_ref - log pi, use exp(d) - d - 1.
    This estimates KL(pi || pi_ref) for samples from pi; reused rollouts
    make it a surrogate after the first optimizer update. Reference is detached.
    """
    mask = action_mask.to(dtype=torch.bool)
    # Mask before exponentiating so padding cannot overflow or affect gradients.
    zeros = torch.zeros_like(current_log_probs)
    current = torch.where(mask, current_log_probs, zeros)
    reference = torch.where(mask, reference_log_probs.detach(), zeros)
    difference = reference - current
    k3 = torch.expm1(difference) - difference
    counts = mask.sum(dim=1).clamp_min(1).to(k3.dtype)
    return (k3.sum(dim=1) / counts).mean()
