"""Research-only arithmetic process verification; never used for test inference."""

import re
from dataclasses import dataclass, replace
from functools import lru_cache
from math import isfinite

from data import parse_final_answer


PROCESS_STYLES = ("steps", "simplify", "decompose", "mixed")
DEFAULT_PROCESS_WEIGHT = 0.25
DEFAULT_FORMAT_WEIGHT = 0.0
MATH_TOKEN = re.compile(r"[0-9]+|[^\s]")
OPERATOR_TRANSLATION = str.maketrans({"×": "*", "÷": "/", "−": "-"})


@dataclass(frozen=True)
class RewardComponents:
    outcome: float
    process: float
    format: float
    verified_steps: int
    expected_steps: int

    def combined(self, process_weight=DEFAULT_PROCESS_WEIGHT, format_weight=DEFAULT_FORMAT_WEIGHT):
        return self.outcome + process_weight * self.process + format_weight * self.format


def validate_reward_weights(process_weight, format_weight):
    if not all(isfinite(weight) and weight >= 0 for weight in (process_weight, format_weight)):
        raise ValueError("Process and format weights must be finite and nonnegative.")
    if process_weight + format_weight >= 1:
        raise ValueError("Keep the total auxiliary weight below one so a wrong answer never outranks a right answer.")


def _tokens(line):
    # Tokenize rather than dropping whitespace: "3 12" must not become "312".
    return tuple(MATH_TOKEN.findall(line.translate(OPERATOR_TRANSLATION)))


@lru_cache(maxsize=4096)
def _canonical_traces(expression, answer, style, difficulty):
    from arithmetic_traces import build_trace, reasoning_lines

    if style not in PROCESS_STYLES:
        raise ValueError(f"Unsupported process reward style: {style!r}")
    trace = build_trace(expression, answer)
    canonical = tuple((_tokens(line),) for line in reasoning_lines(trace, style, difficulty))
    if style == "decompose" or (style == "mixed" and difficulty == "hard"):
        direct = []
        for step in trace.steps:
            exact = (_tokens(step.equation),)
            if step.operator in {"+", "*"} and step.left != step.right:
                swapped = replace(step, left=step.right, right=step.left)
                exact += (_tokens(swapped.equation),)
            direct.append(exact)
        direct = tuple(direct)
        if direct != canonical:
            return canonical, direct
    return (canonical,)


def _completion_text(completion):
    if isinstance(completion, str):
        return completion
    # Native conversational TRL results contain one assistant message.
    if (
        isinstance(completion, (list, tuple)) and len(completion) == 1
        and isinstance(completion[0], dict) and completion[0].get("role", "assistant") == "assistant"
        and isinstance(completion[0].get("content"), str)
    ):
        return completion[0]["content"]
    return ""


def _prefix_credit(body, expected, header):
    operations = len(expected) - header
    consecutive = 0
    for claimed, accepted in zip(body, expected):
        if claimed not in accepted:
            break
        consecutive += 1
    verified = max(0, consecutive - header)
    if len(body) > len(expected) and verified == operations:
        # Appending a duplicate, irrelevant line, or loop cannot get full process credit.
        verified -= 1
    return verified / operations, verified, operations


def score_components(completion, expression, answer, style, *, difficulty=None, truncated=False):
    """Verify only contiguous progress on the question's canonical trace.

    Place-value formats also accept direct atomic operations in the same root
    order; neither path accepts arbitrary equivalent rewrites. Process credit needs
    a valid terminal line, but not the correct terminal number: calculating correctly
    and copying the answer incorrectly are distinct from not calculating correctly.
    A truncated trajectory earns no process credit; the binary outcome parser is
    unchanged so that the combined-vs-outcome comparison isolates the auxiliary.
    """
    paths = _canonical_traces(expression, answer, style, difficulty)
    # A simplification trace first echoes the source, which is grounding, not progress.
    header = int(style == "simplify" and bool(paths[0]))
    operations = len(paths[0]) - header
    text = _completion_text(completion)
    parsed = parse_final_answer(text)
    result = RewardComponents(float(parsed is not None and parsed == answer), 0.0, float(parsed is not None), 0, operations)
    if truncated or parsed is None or not operations:
        return result

    body = tuple(_tokens(line) for line in text.splitlines() if line.strip())[:-1]
    credit, verified, expected_steps = max(
        (_prefix_credit(body, expected, header) for expected in paths), key=lambda scores: scores[0],
    )
    return RewardComponents(result.outcome, credit, result.format, verified, expected_steps)


def make_process_rewards(
    style, *, eos_token_id=None, max_completion_length=None,
    process_weight=DEFAULT_PROCESS_WEIGHT, format_weight=DEFAULT_FORMAT_WEIGHT,
):
    """Return native TRL process-only and combined reward callables."""
    if style not in PROCESS_STYLES:
        raise ValueError(f"Unsupported process reward style: {style!r}")
    validate_reward_weights(process_weight, format_weight)
    eos_ids = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or ())
    if max_completion_length is not None and (max_completion_length < 1 or not eos_ids):
        raise ValueError("Truncation detection requires a positive completion limit and an EOS token ID.")

    def score(completions, answer, expression, difficulty, completion_ids):
        if max_completion_length is not None and completion_ids is None:
            raise ValueError("Completion token IDs are required when the truncation check is configured.")
        difficulties = difficulty if difficulty is not None else [None] * len(completions)
        token_lists = completion_ids if completion_ids is not None else [()] * len(completions)
        for text, source, target, level, ids in zip(
            completions, expression, answer, difficulties, token_lists, strict=True,
        ):
            truncated = (
                max_completion_length is not None and len(ids) >= max_completion_length
                and eos_ids.isdisjoint(ids)
            )
            yield score_components(text, source, target, style, difficulty=level, truncated=truncated)

    def process_reward(completions, answer, expression, difficulty=None, completion_ids=None, **kwargs):
        return [value.process for value in score(completions, answer, expression, difficulty, completion_ids)]

    def combined_reward(completions, answer, expression, difficulty=None, completion_ids=None, **kwargs):
        return [
            value.combined(process_weight, format_weight)
            for value in score(completions, answer, expression, difficulty, completion_ids)
        ]

    return process_reward, combined_reward
