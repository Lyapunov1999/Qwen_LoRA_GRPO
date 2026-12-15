"""Reward functions and zero-weight metric channels for the native GRPO trainer."""

from data import parse_final_answer


def _parse_completion(completion):
    if isinstance(completion, str):
        return parse_final_answer(completion)
    # TRL wraps each conversational completion in a single assistant message.
    return parse_final_answer(completion[0]["content"])


def _tiered_reward(completions, answer, wrong_format_reward):
    rewards = []
    for completion, expected in zip(completions, answer, strict=True):
        predicted = _parse_completion(completion)
        if predicted is None:
            rewards.append(0.0)
        else:
            rewards.append(1.0 if predicted == expected else wrong_format_reward)
    return rewards


def baseline_reward(completions, answer, **kwargs):
    return _tiered_reward(completions, answer, 0.1)


def low_format_reward(completions, answer, **kwargs):
    return _tiered_reward(completions, answer, 0.02)


def correct_answer_rate(completions, answer, **kwargs):
    return [
        float(_parse_completion(completion) == expected)
        for completion, expected in zip(completions, answer, strict=True)
    ]


def format_compliance_rate(completions, **kwargs):
    return [float(_parse_completion(completion) is not None) for completion in completions]


def reward_functions(name: str):
    if name == "baseline":
        return [baseline_reward, correct_answer_rate, format_compliance_rate]
    if name == "low_format":
        return [low_format_reward, correct_answer_rate, format_compliance_rate]
    if name == "binary":
        return [correct_answer_rate, format_compliance_rate]
    raise ValueError(f"Unknown GRPO reward: {name!r}")


def reward_weights(name: str) -> list[float]:
    return [1.0] + [0.0] * (len(reward_functions(name)) - 1)
