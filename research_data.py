"""Build and audit research-only supervision from the supplied training CSV."""

import json
import random

from data import load_split, make_prompt, split_development
from arithmetic_traces import SUPERVISIONS


def research_dataset(data_dir, stage, prompt_template, *, development, limit, supervision,
                     derived, tokenizer, max_length, token_budget, audit_path, step_order_seed=None):
    from datasets import Dataset

    from arithmetic_traces import build_trace, derived_subproblems, render_completion

    rows = load_split(data_dir, "train")
    # Exclude any exact copied problem, including questions in the internal holdout,
    # without reading held-out answers or generating any supervisory traces from it.
    existing = {"".join(expression.split()) for expression in rows["expression"]}
    if development:
        rows, _ = split_development(rows)
    if limit is not None:
        rows = rows.iloc[:limit]

    examples = []
    failures = []
    traces = []
    derived_count = 0
    derived_skipped = 0

    def add(question_id, expression, answer, difficulty, trace, is_derived=False):
        prompt = make_prompt(expression, prompt_template)
        example = {"prompt": prompt}
        record = {
            "id": question_id, "expression": expression, "answer": answer, "difficulty": difficulty,
            "steps": [step.equation for step in trace.steps], "states": list(trace.states),
            "derived": is_derived,
        }
        if stage == "sft":
            completion = render_completion(trace, supervision, difficulty=difficulty)
            messages = [{"role": "assistant", "content": completion}]
            full_ids = tokenizer.apply_chat_template(prompt + messages)
            prefix = tokenizer.apply_chat_template(prompt, add_generation_prompt=True)
            if full_ids[:len(prefix)] != prefix:
                raise ValueError("tokenized completion does not start at the generation boundary")
            try:
                generated_length = full_ids.index(tokenizer.eos_token_id, len(prefix)) - len(prefix) + 1
            except ValueError as error:
                raise ValueError("tokenized completion has no EOS") from error
            full_length = len(full_ids)
            if generated_length > token_budget or full_length > max_length:
                raise ValueError(f"target requires {generated_length} generated / {full_length} total tokens")
            example["completion"] = messages
            record.update(completion=completion, target_tokens=generated_length, sequence_tokens=full_length)
        else:
            example.update(answer=answer, expression=expression, difficulty=difficulty, question_id=question_id)
        examples.append(example)
        traces.append(record)

    for row in rows.itertuples(index=False):
        try:
            trace = build_trace(row.expression, row.answer)
            add(row.id, row.expression, row.answer, row.difficulty, trace)
            if derived and stage == "sft":
                for index, (expression, answer) in enumerate(derived_subproblems(trace)):
                    key = "".join(expression.split())
                    if key in existing:
                        derived_skipped += 1
                        continue
                    child = build_trace(expression, answer)
                    add(f"{row.id}/sub{index}", expression, answer, row.difficulty, child, is_derived=True)
                    existing.add(key)
                    derived_count += 1
        except ValueError as error:
            failures.append({"id": row.id, "expression": row.expression, "reason": str(error)})

    if step_order_seed is not None:
        order = list(range(len(examples)))
        random.Random(step_order_seed).shuffle(order)
        order.sort(key=lambda index: len(traces[index]["steps"]))
        examples = [examples[index] for index in order]
        traces = [traces[index] for index in order]

    audit_path.write_text(json.dumps({
        "research_only": True, "source": "train.csv", "stage": stage,
        "development_holdout_excluded": development, "supervision": supervision,
        "curriculum": "steps_ascending" if step_order_seed is not None else "uniform",
        "original_rows": len(rows), "successful_originals": sum(not row["derived"] for row in traces),
        "derived_rows": derived_count, "derived_exact_duplicates_skipped": derived_skipped,
        "failures": failures, "generation_token_budget": token_budget, "traces": traces,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise ValueError(f"{len(failures)} research training rows could not be verified; see {audit_path}.")
    return Dataset.from_list(examples)
