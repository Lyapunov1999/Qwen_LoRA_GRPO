"""Measure rollout-group outcomes and adapter updates without changing training."""

from math import isfinite, sqrt

from rewards import correct_answer_rate


def rollout_group_rewards(num_generations, optimization_reward):
    """Return zero-weight metrics for the pinned TRL single-device group ordering.

    TRL repeats each prompt consecutively and calls rewards before shuffling the
    rollout. Replicating each group indicator across its G completions makes
    TRL's native per-reward mean equal to the fraction of matching groups.
    """
    if num_generations < 2:
        raise ValueError("Group telemetry requires at least two generations per prompt")

    def metric(name, scorer, condition):
        def measure(prompts, completions, answer, **kwargs):
            scores = scorer(prompts=prompts, completions=completions, answer=answer, **kwargs)
            if len(prompts) != len(scores) or len(scores) % num_generations:
                raise ValueError("Rollout telemetry requires consecutive, complete prompt groups")
            values = []
            for start in range(0, len(scores), num_generations):
                stop = start + num_generations
                if any(prompt != prompts[start] for prompt in prompts[start + 1 : stop]):
                    raise ValueError("Rollout telemetry received a group containing different prompts")
                values.extend([float(condition(scores[start:stop]))] * num_generations)
            return values

        measure.__name__ = name
        return measure

    def mixed(scores):
        return min(scores) != max(scores)

    return [
        metric("all_correct_group_rate", correct_answer_rate, all),
        metric("all_incorrect_group_rate", correct_answer_rate, lambda scores: not any(scores)),
        metric("mixed_correctness_group_rate", correct_answer_rate, mixed),
        metric("informative_group_rate", optimization_reward, mixed),
        metric("zero_advantage_group_rate", optimization_reward, lambda scores: not mixed(scores)),
    ]


def snapshot_lora_parameters(model):
    """Copy only trainable adapter tensors off-device; keep no optimizer state."""
    from model import is_lora_parameter

    return {
        name: parameter.detach().to(device="cpu", copy=True)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and is_lora_parameter(name)
    }


def lora_update_norms(model, before):
    """Report the L2 distance from the same adapter's pre-stage weights."""
    import torch

    if not before:
        raise ValueError("Cannot measure an update without any LoRA weights")
    after = snapshot_lora_parameters(model)
    if after.keys() != before.keys():
        raise ValueError("The trainable LoRA weights changed during the stage")

    before_squared = after_squared = update_squared = 0.0
    changed_tensors = 0
    for name, old_weights in before.items():
        previous = old_weights.to(torch.float64)
        current = after[name].to(torch.float64)
        delta_squared = (current - previous).square().sum().item()
        before_squared += previous.square().sum().item()
        after_squared += current.square().sum().item()
        update_squared += delta_squared
        changed_tensors += int(delta_squared > 0)

    if not all(isfinite(value) for value in (before_squared, after_squared, update_squared)):
        raise RuntimeError("Cannot measure a non-finite LoRA parameter update")
    previous_norm = sqrt(before_squared)
    update_norm = sqrt(update_squared)
    return {
        "lora_parameter_l2_before": previous_norm,
        "lora_parameter_l2_after": sqrt(after_squared),
        "lora_update_l2": update_norm,
        "lora_update_relative_l2": update_norm / previous_norm if previous_norm else None,
        "lora_changed_tensors": changed_tensors,
        "lora_tensors": len(before),
    }
