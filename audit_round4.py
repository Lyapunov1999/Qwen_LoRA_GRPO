"""Profile archived arithmetic predictions and run non-training component probes."""

import argparse
from collections import Counter, defaultdict
import json
from math import comb
from pathlib import Path
import random
import re

from data import DATA_DIR, DEFAULT_PROMPT_TEMPLATE, load_split, split_development
from diagnose import assignments, error_evidence, expression_features, read_predictions, write_csv, write_json
from evaluate import MAX_NEW_TOKENS, generate_predictions, read_adapter_run_config


BASELINES = {
    "base_train": "outputs/round3/diagnostics/train_base/predictions.csv",
    "base_validation": "outputs/base/validation/predictions.csv",
    "sft_train": "outputs/round3/formal_sft_s777/training_full/predictions.csv",
    "sft_validation": "outputs/round3/formal_sft_s777/validation/predictions.csv",
    "grpo_train": "outputs/round3/formal_grpo_s42/grpo/checkpoint_evaluations/step_120/train/predictions.csv",
    "grpo_validation": "outputs/round3/formal_grpo_s42/grpo/checkpoint_evaluations/step_120/predictions.csv",
}
MULTI_STEP = {"n + n * n", "n * n - n", "(n - n) * n"}


def label_records(frame):
    return {row["id"]: {**row, "answer": str(row["answer"])} for row in frame.to_dict("records")}


def digits(value):
    return len(str(abs(value)))


def positional_carry(left, right):
    while left or right:
        if left % 10 + right % 10 >= 10:
            return True
        left //= 10
        right //= 10
    return False


def positional_borrow(left, right):
    left, right = sorted((left, right), reverse=True)
    while left or right:
        if left % 10 < right % 10:
            return True
        left //= 10
        right //= 10
    return False


def regrouping(step):
    """Schoolbook carry/borrow indicators for exact integer intermediate operands."""
    left, right = step.left, step.right
    if left.denominator != 1 or right.denominator != 1 or step.operator == "/":
        return False, False
    left, right = int(left), int(right)
    if step.operator in {"+", "-"}:
        if step.operator == "-":
            right = -right
        if left * right >= 0:
            return positional_carry(abs(left), abs(right)), False
        return False, positional_borrow(abs(left), abs(right))
    left, right = abs(left), abs(right)
    partials = []
    for position, char in enumerate(reversed(str(right))):
        digit = int(char)
        if any(int(place) * digit >= 10 for place in str(left)):
            return True, False
        partials.append(left * digit * 10**position)
    subtotal = 0
    for partial in partials:
        if positional_carry(subtotal, partial):
            return True, False
        subtotal += partial
    return False, False


def structure(expression, trace):
    features = expression_features(expression)
    shape = features["shape"]
    carries, borrows = zip(*(regrouping(step) for step in trace.steps), strict=True)
    return {
        **features,
        "operations": len(trace.steps),
        "computation_steps": len(trace.steps),
        "operator_order": " ".join(step.operator for step in trace.steps),
        "precedence_case": {
            "n + n * n": "multiply_before_add",
            "n * n - n": "multiply_before_subtract_already_left",
            "(n - n) * n": "parentheses_override_multiplication",
        }.get(shape, "single_operation"),
        "nesting_depth": trace.parenthesis_depth,
        "max_intermediate_digits": max((digits(int(step.result)) for step in trace.steps[:-1]), default=0),
        "answer_digits": digits(int(trace.result)),
        "negative_literal": any(value < 0 for value in trace.operand_values),
        "negative_intermediate": any(step.result < 0 for step in trace.steps[:-1]),
        "negative_answer": trace.result < 0,
        "has_carry": any(carries),
        "has_borrow": any(borrows),
        "has_two_digit_times_two_digit": any(
            step.operator == "*" and 10 <= abs(step.left) < 100 and 10 <= abs(step.right) < 100
            for step in trace.steps
        ),
    }


def grouped_scores(rows, keys):
    dimensions = defaultdict(list)
    for row in rows:
        dimensions["overall", "all"].append(row)
        for key in keys:
            dimensions[key, str(row[key])].append(row)
    return [
        {"feature": feature, "value": value, "examples": len(group),
         "correct": sum(row["correct"] for row in group), "accuracy": sum(row["correct"] for row in group) / len(group)}
        for (feature, value), group in sorted(dimensions.items())
    ]


def profiles(args):
    from arithmetic_traces import build_trace

    structure_rows = {}
    raw_rows = {}
    distribution = Counter()
    for split in ("train", "validation"):
        raw = label_records(load_split(args.data_dir, split))
        raw_rows.update(raw)
        for question_id, row in raw.items():
            trace = build_trace(row["expression"], int(row["answer"]))
            features = structure(row["expression"], trace)
            structure_rows[question_id] = {"split": split, **row, **features}
            distribution.update((split, field, str(value)) for field, value in features.items())
    write_csv(args.out_dir / "dataset_structure.csv", list(structure_rows.values()))
    write_csv(args.out_dir / "feature_distribution.csv", [
        {"split": split, "feature": field, "value": value, "examples": count}
        for (split, field, value), count in sorted(distribution.items())
    ])

    paths = assignments(args.prediction) if args.prediction else BASELINES
    scores, within_shape, errors = [], [], []
    for label, path in paths.items():
        rows = read_predictions(Path(path), raw_rows)
        for row in rows:
            row.update({key: value for key, value in structure_rows[row["id"]].items() if key not in row})
            if not row["correct"] and row["difficulty"] in {"medium", "hard"}:
                category, evidence = error_evidence(row, row["parsed_answer"])
                errors.append({"model_split": label, **row, "error_class": category, "reason": evidence})
        strata = [key for key in structure_rows[rows[0]["id"]] if key not in {"id", "expression", "answer", "split"}]
        scores.extend({"model_split": label, **row} for row in grouped_scores(rows, strata))
        shape_groups = defaultdict(list)
        for row in rows:
            shape_groups[row["shape"]].append(row)
        for shape, subset in sorted(shape_groups.items()):
            within_shape.extend({"model_split": label, "shape": shape, **row}
                                for row in grouped_scores(subset, ("has_carry", "has_borrow", "answer_digits",
                                                                   "max_intermediate_digits")))
    write_csv(args.out_dir / "archived_accuracy_by_feature.csv", scores)
    write_csv(args.out_dir / "archived_accuracy_within_shape.csv", within_shape)
    write_csv(args.out_dir / "archived_medium_hard_errors.csv", errors)
    write_csv(args.out_dir / "archived_error_counts.csv", [
        {"model_split": model, "shape": shape, "error_class": label, "errors": count}
        for (model, shape, label), count in sorted(Counter(
            (row["model_split"], row["shape"], row["error_class"]) for row in errors
        ).items())
    ])


def expressions_for_shape(shape, operands):
    if shape in MULTI_STEP:
        a, b, c = operands
        if shape == "n + n * n":
            return f"{a} + ({b} * {c})", f"{a} + {c} * {b}"
        if shape == "n * n - n":
            return f"({a} * {b}) - {c}", f"{b} * {a} - {c}"
        return f"(({a} - {b}) * {c})", f"{c} * ({a} - {b})"
    a, b = operands
    operator = shape.split()[1]
    commuting = f"{b} {operator} {a}" if operator in {"+", "*"} and a != b else None
    return f"({a} {operator} {b})", commuting


def fresh_expression(expression, expected, occupied, rng):
    from arithmetic_traces import build_trace

    for _ in range(128):
        candidate = re.sub(r"\d+", lambda match: str(rng.randrange(
            10**(len(match[0]) - 1) if len(match[0]) > 1 else 1, 10**len(match[0])
        )), expression)
        if candidate not in occupied:
            trace = build_trace(candidate)
            if trace.result.denominator == 1 and (trace.result < 0) == (expected < 0):
                occupied.add(candidate)
                return candidate, int(trace.result)
    raise ValueError(f"Could not construct an unseen number combination for {expression!r}")


def probe_row(source, kind, expression, answer):
    return {"id": f"{source['id']}:{kind}", "parent_id": source["id"], "difficulty": source["difficulty"],
            "source_shape": source["shape"], "source_expression": source["expression"],
            "probe": kind, "expression": expression, "answer": int(answer)}


def build_probe_frame(data_dir, per_shape, seed):
    import pandas as pd

    from arithmetic_traces import build_trace

    train = load_split(data_dir, "train")
    _, development = split_development(train)
    shape_labels = development["expression"].map(lambda expression: expression_features(expression)["shape"])
    if per_shape > shape_labels.value_counts().min() or per_shape < 1:
        raise ValueError("Probe size is outside the available development count per expression shape")
    occupied = set(train["expression"])
    rng = random.Random(seed)
    chosen = development.groupby(shape_labels, sort=True).sample(n=per_shape, random_state=seed)
    probes, sources = [], {}
    for source in chosen.to_dict("records"):
        expression = source["expression"]
        answer = source["answer"]
        trace = build_trace(expression, answer)
        source["shape"] = expression_features(expression)["shape"]
        sources[source["id"]] = source, trace
        probes.append(probe_row(source, "original", expression, answer))
        explicit, commuted = expressions_for_shape(source["shape"], trace.operand_values)
        for kind, variant in (("explicit_grouping", explicit), ("commuted", commuted)):
            if variant is not None and variant != expression:
                build_trace(variant, answer)
                probes.append(probe_row(source, kind, variant, answer))
        candidate, value = fresh_expression(expression, answer, occupied, rng)
        probes.append(probe_row(source, "fresh_combination", candidate, value))
        first = trace.steps[0]
        if len(trace.steps) == 2:
            probes.append(probe_row(source, "isolated_first", f"{first.left} {first.operator} {first.right}", first.result))
            second = trace.steps[1]
            probes.append(probe_row(source, "oracle_second", f"{second.left} {second.operator} {second.right}", second.result))
        elif first.operator == "*" and first.right:
            inverse = f"{first.result} / {first.right}"
            build_trace(inverse, int(first.left))
            probes.append(probe_row(source, "inverse_exact_division", inverse, first.left))
        if first.operator == "*" and first.left >= 10 and first.right >= 10:
            right = int(first.right)
            tens, ones = divmod(right, 10)
            partial_a = int(first.left) * tens * 10
            partial_b = int(first.left) * ones
            probes.extend((
                probe_row(source, "product_tens", f"{first.left} * {tens * 10}", partial_a),
                probe_row(source, "product_ones", f"{first.left} * {ones}", partial_b),
                probe_row(source, "oracle_partial_sum", f"{partial_a} + {partial_b}", first.result),
            ))
    return pd.DataFrame(probes), sources


def chain_probes(predictions, sources, *, parenthesized=False):
    import pandas as pd

    from arithmetic_traces import build_trace

    chain = []
    for row in predictions.loc[predictions["probe"].eq("isolated_first")].itertuples(index=False):
        source, trace = sources[row.parent_id]
        predicted = row.parsed_answer
        if predicted is None or abs(predicted) > 1_000_000:
            continue
        latter = trace.steps[1]
        operand = f"({predicted})" if parenthesized or predicted < 0 else str(predicted)
        if source["shape"] == "n + n * n":
            expression = f"{latter.left} {latter.operator} {operand}"
        else:
            expression = f"{operand} {latter.operator} {latter.right}"
        target = build_trace(expression)
        kind = "chain_parenthesized" if parenthesized else "chain_model_first"
        chain.append(probe_row(source, kind, expression, target.result))
    return pd.DataFrame(chain)


def summarize_probe(predictions, label, out):
    combinations = []
    pairs = []
    for source, examples in predictions.groupby("parent_id", sort=False):
        rows = {row.probe: row for row in examples.itertuples(index=False)}
        original = rows["original"]
        for tag in ("explicit_grouping", "commuted", "fresh_combination", "operator_shift"):
            if tag in rows:
                alternative = rows[tag]
                pairs.append({"model": label, "parent_id": source, "shape": original.source_shape,
                              "contrast": tag, "original_correct": original.correct,
                              "alternative_correct": alternative.correct})
        if "isolated_first" not in rows:
            continue
        first, oracle = rows["isolated_first"], rows["oracle_second"]
        chain = rows.get("chain_model_first")
        combinations.append({
            "model": label, "parent_id": source, "shape": original.source_shape, "original_correct": original.correct,
            "first_correct": first.correct, "oracle_second_correct": oracle.correct,
            "chain_correct_on_own_input": chain.correct if chain else None,
            "chain_matches_original": chain.parsed_answer == original.answer if chain else None,
            "both_components_correct_full_wrong": first.correct and oracle.correct and not original.correct,
        })
    grouped = predictions.groupby(["probe", "source_shape"], sort=True)["correct"].agg(["size", "sum", "mean"])
    grouped = grouped.reset_index().rename(columns={"size": "examples", "sum": "correct", "mean": "accuracy"})
    totals = predictions.groupby("probe", sort=True)["correct"].agg(["size", "sum", "mean"]).reset_index()
    totals = totals.rename(columns={"size": "examples", "sum": "correct", "mean": "accuracy"})
    totals.insert(1, "source_shape", "all")
    import pandas as pd

    pd.concat([totals, grouped], ignore_index=True).to_csv(out / "scores.csv", index=False)
    write_csv(out / "two_step_attribution.csv", combinations)
    write_csv(out / "paired_invariance.csv", pairs)


def probe(args):
    import pandas as pd
    import torch

    from model import load_model

    frame, sources = build_probe_frame(args.data_dir, args.per_shape, args.seed)
    if args.operator_shifts_only:
        from arithmetic_traces import build_trace

        original = frame.loc[frame["probe"].eq("original") & frame["source_shape"].isin(MULTI_STEP)]
        shifts = []
        for source, trace in sources.values():
            if source["shape"] not in MULTI_STEP:
                continue
            a, b, c = trace.operand_values
            expression = f"({a} + {b}) * {c}" if source["shape"] == "(n - n) * n" else f"{a} * {b} + {c}"
            altered = build_trace(expression)
            shifts.append(probe_row(source, "operator_shift", expression, altered.result))
        frame = pd.concat([original, pd.DataFrame(shifts)], ignore_index=True)
    elif args.variants_only:
        frame = frame.loc[frame["probe"].isin(("original", "explicit_grouping", "commuted", "fresh_combination"))]
    models = assignments(args.adapter)
    if args.include_base:
        if "base" in models:
            raise ValueError("The label base is reserved for the frozen model")
        models = {"base": None, **models}
    if not models:
        raise ValueError("Select at least one model for diagnostics")
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", label) for label in models):
        raise ValueError("Model labels must be simple names")
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            raise ValueError("CPU threads must be positive")
        torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    for label, adapter in models.items():
        out = args.out_dir / label
        out.mkdir(exist_ok=False)
        config = read_adapter_run_config(adapter) if adapter else {}
        model, tokenizer = load_model(
            config.get("precision", "auto") if device.type == "cuda" else "fp32",
            adapter, revision=config.get("model_revision"),
        )
        model.to(device)
        prompt = config.get("prompt_template", DEFAULT_PROMPT_TEMPLATE)
        if args.chain_from:
            archived = args.chain_from / label
            recorded = json.loads((archived / "metadata.json").read_text(encoding="utf-8"))
            prior_adapter = Path(recorded["adapter"]).resolve() if recorded["adapter"] else None
            current_adapter = Path(adapter).resolve() if adapter else None
            if prior_adapter != current_adapter or recorded["prompt_template"] != prompt:
                raise ValueError(f"Cannot reuse first-stage predictions from a different model or prompt: {archived}")
            prior = pd.read_csv(archived / "predictions.csv", dtype={"parsed_answer": str}, keep_default_na=False)
            prior = prior.loc[prior["id"].isin(frame["id"])].copy()
            expected = frame.set_index("id")["expression"].sort_index()
            if not prior.set_index("id")["expression"].sort_index().equals(expected):
                raise ValueError(f"Reused first-stage diagnostics do not match the source probes: {archived}")
            prior["parsed_answer"] = pd.Series(
                [int(value) if value else None for value in prior["parsed_answer"]], index=prior.index, dtype=object,
            )
            predictions, seconds = prior, 0.0
        else:
            predictions, seconds = generate_predictions(model, tokenizer, frame, prompt_template=prompt, batch_size=args.batch_size)
        chains = chain_probes(predictions, sources)
        chain_count = len(chains)
        if args.paired_operand_format:
            chains = pd.concat([chains, chain_probes(predictions, sources, parenthesized=True)], ignore_index=True)
        if not chains.empty:
            chained, additional = generate_predictions(model, tokenizer, chains, prompt_template=prompt, batch_size=args.batch_size)
            predictions = pd.concat([predictions, chained], ignore_index=True)
            seconds += additional
        predictions.to_csv(out / "predictions.csv", index=False)
        summarize_probe(predictions, label, out)
        write_json(out / "metadata.json", {
            "diagnostic_only": True, "source_pool": "shape-stratified supplied train development subset",
            "seed": args.seed, "per_shape": args.per_shape, "adapter": adapter, "device": str(device),
            "max_new_tokens": MAX_NEW_TOKENS, "prompt_template": prompt, "examples": len(predictions),
            "seconds": seconds, "chain_from": str(args.chain_from) if args.chain_from else None,
            "skipped_invalid_or_out_of_range_chains": int(frame["probe"].eq("isolated_first").sum()) - chain_count,
        })
        del model, tokenizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{label}: {len(predictions)} diagnostic probes in {seconds:.1f} seconds", flush=True)


def summarize_contrasts(args):
    """Use a common exposure filter and matched question IDs for altered prompts."""
    import pandas as pd

    derived = set()
    if args.exclude_derived:
        audit = json.loads(args.exclude_derived.read_text(encoding="utf-8"))
        derived = {"".join(item["expression"].split()) for item in audit["traces"] if item["derived"]}
    files = sorted(args.probe_dir.glob("*/predictions.csv"))
    if not files:
        raise ValueError("No scored probe runs found")
    summary = []
    excluded = []
    reference = None
    for path in files:
        rows = pd.read_csv(path)
        identifiers = rows[["id", "expression", "answer"]].sort_values("id").reset_index(drop=True)
        if reference is not None and not identifiers.equals(reference):
            raise ValueError(f"Probe inputs, targets, or IDs differ in {path}")
        reference = identifiers
        original = rows.loc[rows["probe"].eq("original")].set_index("parent_id")
        for contrast in ("fresh_combination", "commuted", "explicit_grouping", "operator_shift"):
            variants = rows.loc[rows["probe"].eq(contrast)].set_index("parent_id")
            if variants.empty:
                continue
            exposed = variants["expression"].map(lambda text: "".join(text.split()) in derived)
            if path == files[0]:
                excluded.extend({"parent_id": key, "contrast": contrast, "expression": value}
                                for key, value in variants.loc[exposed, "expression"].items())
            for shape, subset in [("all", variants.loc[~exposed]), *variants.loc[~exposed].groupby("source_shape")]:
                before, after = original.loc[subset.index, "correct"], subset["correct"]
                wins, losses = int((~before & after).sum()), int((before & ~after).sum())
                discordant = wins + losses
                summary.append({
                    "model": path.parent.name, "contrast": contrast, "shape": shape, "examples": len(subset),
                    "original_correct": int(before.sum()), "altered_correct": int(after.sum()),
                    "wins": wins, "losses": losses, "delta_accuracy": (wins - losses) / len(subset) if len(subset) else None,
                    "paired_exact_p": min(1, 2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1))
                                          / 2**discordant) if discordant else None,
                })
    write_csv(args.out_dir / "perturbation_contrasts.csv", summary)
    write_csv(args.out_dir / "excluded_derived_matches.csv", excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    profile = commands.add_parser("profiles", help="Attribute archived train/validation results by arithmetic structure.")
    profile.add_argument("--prediction", action="append", default=[], metavar="LABEL=CSV")
    profile.set_defaults(run=profiles)
    run_probe = commands.add_parser("probe", help="Generate on separate training-derived arithmetic diagnostics.")
    run_probe.add_argument("--adapter", action="append", default=[], metavar="LABEL=DIR")
    run_probe.add_argument("--include-base", action="store_true")
    run_probe.add_argument("--per-shape", type=int, default=10)
    run_probe.add_argument("--seed", type=int, default=7)
    run_probe.add_argument("--batch-size", type=int, default=32)
    run_probe.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    run_probe.add_argument("--cpu-threads", type=int)
    run_probe.add_argument("--chain-from", type=Path,
                           help="Reuse previously saved first-stage predictions; decode only the chained prompts.")
    run_probe.add_argument("--paired-operand-format", action="store_true",
                           help="Also compare chaining with the supplied model result wrapped in parentheses.")
    families = run_probe.add_mutually_exclusive_group()
    families.add_argument("--variants-only", action="store_true",
                          help="Run only matched original and altered expression prompts; skip component probes.")
    families.add_argument("--operator-shifts-only", action="store_true",
                          help="Use original two-step expressions and novel operator combinations on the same numbers.")
    run_probe.set_defaults(run=probe)
    contrasts = commands.add_parser("contrasts", help="Summarize common matched altered-expression diagnostics.")
    contrasts.add_argument("--probe-dir", type=Path, required=True)
    contrasts.add_argument("--exclude-derived", type=Path, help="Use the actual SFT trace audit to filter reused inputs.")
    contrasts.add_argument("--out-dir", type=Path, required=True)
    contrasts.set_defaults(run=summarize_contrasts)
    for command in (profile, run_probe):
        command.add_argument("--data-dir", type=Path, default=DATA_DIR)
        command.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.run(args)


if __name__ == "__main__":
    main()
