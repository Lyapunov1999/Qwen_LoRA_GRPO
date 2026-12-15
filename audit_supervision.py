"""Verify every research supervision target and measure its Qwen token cost."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
from statistics import fmean, median

from arithmetic_traces import (
    SUPERVISIONS,
    TraceError,
    build_trace,
    derived_subproblems,
    render_completion,
    research_prompt_template,
)
from data import DATA_DIR, DIFFICULTIES, load_split, make_prompt, parse_final_answer, split_development
from evaluate import MAX_NEW_TOKENS


def actual_token_lengths(tokenizer, prompt, completion: str) -> dict[str, int]:
    """Measure the real chat-template suffix, including its generated stop token."""
    bare = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=False)
    prefix = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        [*prompt, {"role": "assistant", "content": completion}],
        tokenize=True,
        add_generation_prompt=False,
    )
    if prefix[:len(bare)] != bare or full[:len(prefix)] != prefix:
        raise TraceError("Qwen chat tokenization changed at a prompt/completion boundary")
    suffix = full[len(prefix):]
    try:
        content_tokens = suffix.index(tokenizer.eos_token_id)
    except ValueError as error:
        raise TraceError("The rendered assistant completion has no EOS") from error
    return {
        "visible_tokens": content_tokens,
        "generated_tokens_including_eos": content_tokens + 1,
        "chat_sequence_tokens": len(full),
        "sft_loss_suffix_tokens": len(full) - len(bare),
    }


def summary(records: list[dict], sequence_limit: int) -> dict:
    lengths = sorted(record["generated_tokens_including_eos"] for record in records)
    if not lengths:
        return {"targets": 0}
    return {
        "targets": len(lengths),
        "mean": fmean(lengths),
        "median": median(lengths),
        "p90": lengths[ceil(0.90 * len(lengths)) - 1],
        "p95": lengths[ceil(0.95 * len(lengths)) - 1],
        "p99": lengths[ceil(0.99 * len(lengths)) - 1],
        "max": lengths[-1],
        "gt_generation_budget": sum(length > MAX_NEW_TOKENS for length in lengths),
        "max_chat_sequence_tokens": max(record["chat_sequence_tokens"] for record in records),
        "gt_sft_sequence_limit": sum(record["chat_sequence_tokens"] > sequence_limit for record in records),
    }


def audit(args):
    from transformers import AutoTokenizer

    from model import MODEL_ID, MODEL_REVISION

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or MODEL_ID, revision=MODEL_REVISION)
    rows = load_split(args.data_dir, "train")
    _, development = split_development(rows)
    training_expressions = {"".join(row.split()) for row in rows["expression"]}
    holdout_expressions = {"".join(row.split()) for row in development["expression"]}
    development_ids = set(development["id"])

    failures = []
    records = {mode: [] for mode in SUPERVISIONS}
    derived = []
    derived_counts = Counter()
    used = set(training_expressions)
    verified_steps = Counter()
    for row in rows.itertuples(index=False):
        try:
            trace = build_trace(row.expression, row.answer)
        except TraceError as error:
            failures.append({"id": row.id, "mode": None, "reason": str(error)})
            continue
        verified_steps[len(trace.steps)] += 1
        for mode in SUPERVISIONS:
            try:
                completion = render_completion(trace, mode, row.difficulty)
                if parse_final_answer(completion) != row.answer:
                    raise TraceError("Rendered completion does not match its original label")
                lengths = actual_token_lengths(
                    tokenizer, make_prompt(row.expression, research_prompt_template(mode)), completion
                )
                records[mode].append({
                    "id": row.id, "expression": row.expression, "difficulty": row.difficulty,
                    "answer": row.answer, "steps": len(trace.steps), "completion": completion, **lengths,
                })
            except TraceError as error:
                failures.append({"id": row.id, "mode": mode, "reason": str(error)})
        for expression, answer in derived_subproblems(trace):
            derived_counts["candidates"] += 1
            key = "".join(expression.split())
            if row.id not in development_ids and key in holdout_expressions:
                derived_counts["fit_sources_matching_dev_original"] += 1
            if key in used:
                kind = "matches_supplied_original" if key in training_expressions else "repeated_derived_candidate"
                derived_counts[kind] += 1
                continue
            try:
                child = build_trace(expression, answer)
                completion = render_completion(child, "steps", row.difficulty)
                lengths = actual_token_lengths(
                    tokenizer, make_prompt(expression, research_prompt_template("steps")), completion
                )
                derived.append({
                    "source_id": row.id, "expression": expression, "answer": answer,
                    "difficulty": row.difficulty, "completion": completion, **lengths,
                })
                used.add(key)
            except TraceError as error:
                failures.append({"id": row.id, "mode": "derived_steps", "reason": str(error)})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "verified_targets.jsonl").open("w", encoding="utf-8") as handle:
        for mode, targets in {**records, "derived_steps": derived}.items():
            for target in targets:
                handle.write(json.dumps({"mode": mode, **target}, ensure_ascii=False) + "\n")
    totals = {
        mode: {
            "overall": summary(targets, args.sft_sequence_limit),
            **{
                difficulty: summary(
                    [row for row in targets if row["difficulty"] == difficulty], args.sft_sequence_limit
                )
                for difficulty in DIFFICULTIES
            },
        }
        for mode, targets in {**records, "derived_steps": derived}.items()
    }
    result = {
        "research_only": True, "source": str(args.data_dir / "train.csv"),
        "model_revision": MODEL_REVISION, "original_examples": len(rows),
        "verified_original_expressions": sum(verified_steps.values()),
        "computation_steps_per_original": dict(sorted(verified_steps.items())),
        "token_budget_including_eos": MAX_NEW_TOKENS,
        "sft_sequence_limit": args.sft_sequence_limit, "token_length_statistics": totals,
        "derived": {**derived_counts, "retained_unique_candidates": len(derived)},
        "failures": failures,
    }
    audit_path = args.out_dir / "supervision_audit.json"
    audit_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(audit_path)
    if failures:
        raise SystemExit(f"{len(failures)} targets failed verification; see {audit_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--tokenizer", type=Path, help="Optional local copy of the pinned tokenizer snapshot.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sft-sequence-limit", default=256, type=int)
    args = parser.parse_args()
    if args.sft_sequence_limit < 1:
        parser.error("--sft-sequence-limit must be positive")
    audit(args)


if __name__ == "__main__":
    main()
