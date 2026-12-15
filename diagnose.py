"""Audit saved arithmetic predictions, SFT supervision, and LoRA updates on CPU."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
import re
from statistics import fmean, median, quantiles

from data import DATA_DIR, DEFAULT_PROMPT_TEMPLATE, DIFFICULTIES, load_split, make_prompt
from data import parse_final_answer, split_development, training_dataset
from evaluate import MAX_NEW_TOKENS


FEATURES = (
    "shape", "operations", "nesting_depth", "min_operand_digits", "max_operand_digits",
    "operand_digit_profile", "expression_chars",
    "answer_digits", "prompt_tokens", "completion_tokens",
)
OPERATOR_FIELDS = {"+": "additions", "-": "subtractions", "*": "multiplications", "/": "divisions"}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def assignments(values):
    pairs = dict(label_pairs(values))
    if len(pairs) != len(values):
        raise ValueError("Labels must be unique")
    return pairs


def label_pairs(values):
    pairs = []
    for value in values:
        left, separator, right = value.partition("=")
        if not separator or not left or not right or (left, right) in pairs:
            raise ValueError(f"Expected a distinct LABEL=VALUE pair, got {value!r}")
        pairs.append((left, right))
    return pairs


def load_tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def expression_features(expression):
    tokens = re.findall(r"\d+|[^\s]", expression)
    operators = Counter(token for token in tokens if token in OPERATOR_FIELDS)
    digits = [len(token) for token in tokens if token.isdigit()]
    depth = deepest = 0
    for token in tokens:
        depth += (token == "(") - (token == ")")
        deepest = max(depth, deepest)
    return {
        "shape": re.sub(r"\d+", "n", expression),
        "operations": sum(operators.values()),  # All supplied expressions have only binary operators.
        "nesting_depth": deepest,
        "min_operand_digits": min(digits),
        "max_operand_digits": max(digits),
        "operand_digit_profile": "/".join(map(str, digits)),
        "expression_chars": len(expression),
        **{field: operators[symbol] for symbol, field in OPERATOR_FIELDS.items()},
    }


def error_evidence(row, answer):
    """Recognize observable signatures, not the model's unobserved computation."""
    completion = row["completion"]
    if row["completion_tokens"] >= MAX_NEW_TOKENS:
        return "hit_generation_cap", "At least 128 decoded tokens without stopping earlier."
    if answer is None:
        lines = [line.strip() for line in completion.splitlines() if line.strip()]
        if any(first == second for first, second in zip(lines, lines[1:])):
            return "repeated_lines_invalid_format", "Adjacent nonempty lines repeat; parser rejects output."
        return "invalid_format", "No unique, valid terminal FINAL line."
    # These are counterfactual signatures for two-operator expressions in the labeled data;
    # none of these calculations is used for training, validation scoring, or inference.
    variants = {}
    operands = [int(number) for number in re.findall(r"\d+", row["expression"])]
    if len(operands) == 3:
        a, b, c = operands
        variants = {
            "n + n * n": {"partial product b*c": b * c, "partial sum a+b": a + b,
                          "left-to-right alternative (a+b)*c": (a + b) * c},
            "n * n - n": {"partial product a*b": a * b, "grouped alternative a*(b-c)": a * (b - c)},
            "(n - n) * n": {"partial subtraction a-b": a - b, "ungrouped alternative a-b*c": a - b * c},
        }.get(row["shape"], {})
    matches = [label for label, value in variants.items() if answer == value]
    if len(matches) > 1:
        return "ambiguous_numeric_signature", "; ".join(matches)
    if matches:
        kind = "partial_operation_signature" if matches[0].startswith("partial") else "grouping_signature"
        return kind, f"Numerically matches {matches[0]}; not causal proof."
    if row["operations"] == 1:
        kind = "single_multiplication_wrong" if row["multiplications"] else "single_add_subtract_wrong"
        return kind, "Wrong result for a single operation; no intermediate computation attributed."
    return "unattributable_composition_error", "No diagnostic signature; intermediate steps and final slips are not inferred."


def prompt_lengths(tokenizer, expressions, template):
    prompts = [make_prompt(expression, template) for expression in expressions]
    return [len(tokens) for tokens in tokenizer.apply_chat_template(prompts, add_generation_prompt=True)]


def read_predictions(path, references):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Empty or duplicate prediction IDs: {path}")
    for row in rows:
        question = references.get(row["id"])
        if question is None or any(row[key] != question[key] for key in ("expression", "difficulty", "answer")):
            raise ValueError(f"Not a matching labeled train or validation row in {path}: {row['id']}")
        answer = parse_final_answer(row["completion"])
        if row["correct"] != str(answer == int(row["answer"])) or row["parsed_answer"] != (
            "" if answer is None else str(answer)
        ):
            raise ValueError(f"Prediction scoring mismatch in {path}: {row['id']}")
        row["correct"] = answer == int(row["answer"])
        row["completion_tokens"] = int(row["completion_tokens"])
        row["parsed_answer"] = answer
    return rows


def aggregate_predictions(rows):
    bins = defaultdict(list)
    for row in rows:
        for difficulty in ("overall", row["difficulty"]):
            bins["all", "all", difficulty].append(row)
            for feature in FEATURES:
                if row[feature] is not None:
                    bins[feature, row[feature], difficulty].append(row)
    return [
        {"feature": feature, "value": value, "difficulty": difficulty, "examples": len(group),
         "correct": sum(row["correct"] for row in group),
         "accuracy": sum(row["correct"] for row in group) / len(group)}
        for (feature, value, difficulty), group in sorted(bins.items())
    ]


def matched_deltas(before, after):
    first = {row["id"]: row for row in before}
    second = {row["id"]: row for row in after}
    if first.keys() != second.keys():
        raise ValueError("Paired comparisons require identical question IDs")
    for difficulty in ("overall", *DIFFICULTIES):
        ids = [key for key in first if difficulty == "overall" or first[key]["difficulty"] == difficulty]
        if not ids:
            continue
        wins = sum(not first[key]["correct"] and second[key]["correct"] for key in ids)
        losses = sum(first[key]["correct"] and not second[key]["correct"] for key in ids)
        n = wins + losses
        yield {
            "difficulty": difficulty, "examples": len(ids), "wrong_to_right": wins, "right_to_wrong": losses,
            "changed_completion": sum(first[key]["completion"] != second[key]["completion"] for key in ids),
            "delta_accuracy": (wins - losses) / len(ids),
            "paired_exact_p": min(1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
            if n else None,
        }


def plot_gaps(path, overall, pairs):
    if not pairs:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    scores = {(row["label"], row["difficulty"]): row["accuracy"] for row in overall}
    figure, axes = plt.subplots(1, 4, sharey=True, figsize=(12, max(3, 0.45 * len(pairs) + 1.3)),
                               layout="constrained")
    for axis, difficulty in zip(axes, ("overall", *DIFFICULTIES), strict=True):
        train = [scores.get((training, difficulty)) for training in pairs]
        validation = [scores.get((validation, difficulty)) for validation in pairs.values()]
        for i, (left, right) in enumerate(zip(train, validation, strict=True)):
            axis.plot([left, right], [i, i], color="#cbd5e1", zorder=1)
        axis.scatter(train, range(len(train)), color="#0369a1", label="Training", zorder=2)
        axis.scatter(validation, range(len(validation)), color="#c2410c", marker="D", label="Validation", zorder=2)
        axis.set(title=difficulty.title(), xlim=(-0.03, 1.03), xticks=[0, .25, .5, .75, 1])
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="x", color="#e2e8f0")
    axes[0].set_yticks(range(len(pairs)), list(pairs))
    axes[0].invert_yaxis()
    axes[-1].legend(loc="lower right", frameon=False)
    figure.suptitle("Greedy exact match on training vs. validation (128-token cap)")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def audit_predictions(args):
    import yaml

    train = load_split(args.data_dir, "train")
    validation = load_split(args.data_dir, "validation")
    _, development = split_development(train)
    references = {row["id"]: {**row, "answer": str(row["answer"])}
                  for frame in (train, validation) for row in frame.to_dict("records")}
    tokenizer = load_tokenizer(args.tokenizer) if args.tokenizer else None
    prediction_paths = {label: Path(path) for label, path in assignments(args.prediction).items()}
    shape_rows, summaries, lengths, mistakes, counts, examples, prediction_sets = [], [], [], [], [], [], {}
    for split, frame in (("train", train), ("validation", validation), ("development", development)):
        raw = frame.to_dict("records")
        tokens = prompt_lengths(tokenizer, frame["expression"].tolist(), DEFAULT_PROMPT_TEMPLATE) if tokenizer else [None] * len(raw)
        for row, token_count in zip(raw, tokens, strict=True):
            shape_rows.append({"split": split, **row, **expression_features(row["expression"]),
                               "answer_digits": len(str(abs(row["answer"]))), "default_prompt_tokens": token_count})
    for label, path in prediction_paths.items():
        rows = read_predictions(path, references)
        config_path = next((directory / "resolved_config.yaml" for directory in path.parents
                            if (directory / "resolved_config.yaml").is_file()), None)
        template = (yaml.safe_load(config_path.read_text(encoding="utf-8"))["prompt_template"]
                    if config_path else DEFAULT_PROMPT_TEMPLATE)
        tokens = (prompt_lengths(tokenizer, [row["expression"] for row in rows], template)
                  if tokenizer else [None] * len(rows))
        wrong_by_kind = Counter()
        for row, token_count in zip(rows, tokens, strict=True):
            row.update(expression_features(row["expression"]))
            row["answer_digits"] = len(str(abs(int(row["answer"]))))
            row["prompt_tokens"] = token_count
            row["label"] = label
            if not row["correct"] and row["difficulty"] in {"medium", "hard"}:
                category, evidence = error_evidence(row, row["parsed_answer"])
                wrong_by_kind[row["difficulty"], category] += 1
                error = {**row, "category": category, "evidence": evidence}
                mistakes.append(error)
                if wrong_by_kind[row["difficulty"], category] <= 2:
                    examples.append(error)
        for (difficulty, kind), count in sorted(wrong_by_kind.items()):
            total = sum(value for (stratum, _), value in wrong_by_kind.items() if stratum == difficulty)
            counts.append({"label": label, "difficulty": difficulty, "category": kind,
                           "count": count, "errors": total, "share_of_errors": count / total})
        prediction_sets[label] = rows
        summaries.extend({"label": label, **group} for group in aggregate_predictions(rows))
        for difficulty in ("overall", *DIFFICULTIES):
            group = [row for row in rows if difficulty == "overall" or row["difficulty"] == difficulty]
            if not group:
                continue
            lengths.append({"label": label, "difficulty": difficulty, "examples": len(group),
                            "completion_tokens_mean": sum(row["completion_tokens"] for row in group) / len(group),
                            "completion_tokens_max": max(row["completion_tokens"] for row in group),
                            "capped": sum(row["completion_tokens"] >= MAX_NEW_TOKENS for row in group),
                            "valid_format": sum(row["parsed_answer"] is not None for row in group)})

    overall = [row for row in summaries if row["feature"] == "all"]
    gap_rows = []
    gaps = assignments(args.gap)
    expected_ids = [set(frame["id"]) for frame in (train, validation)]
    for left, right in gaps.items():
        for name, expected in zip((left, right), expected_ids, strict=True):
            if {row["id"] for row in prediction_sets[name]} != expected:
                raise ValueError(f"Gap {left}={right} needs full training and full validation for the same checkpoint")
        scores = {(row["label"], row["difficulty"]): row["accuracy"] for row in overall}
        for difficulty in ("overall", *DIFFICULTIES):
            a, b = scores[left, difficulty], scores[right, difficulty]
            gap_rows.append({"training_label": left, "validation_label": right, "difficulty": difficulty,
                             "training_accuracy": a, "validation_accuracy": b, "gap": a - b})
    pair_rows = [{"before": left, "after": right, **row}
                 for left, right in label_pairs(args.pair)
                 for row in matched_deltas(prediction_sets[left], prediction_sets[right])]
    for name, rows in (("dataset_structure", shape_rows), ("accuracy_by_feature", summaries),
                       ("accuracy_by_difficulty", overall), ("generation_lengths", lengths),
                       ("medium_hard_errors", mistakes), ("medium_hard_error_counts", counts),
                       ("representative_errors", examples), ("train_validation_gap", gap_rows),
                       ("paired_comparisons", pair_rows)):
        write_csv(args.out_dir / f"{name}.csv", rows)
    plot_gaps(args.out_dir / "train_validation_gap.png", overall, gaps)
    write_json(args.out_dir / "prediction_sources.json", {label: str(path) for label, path in prediction_paths.items()})


def audit_supervision(args):
    import trl
    import yaml
    from accelerate import PartialState
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(args.tokenizer)
    settings = config["sft"]
    sft_args = SFTConfig(output_dir=str(args.out_dir), use_cpu=True, report_to=[], completion_only_loss=True,
                         max_length=settings["max_length"], packing=settings.get("packing", False),
                         padding_free=settings.get("padding_free", False), eos_token=settings.get("eos_token"),
                         pad_token=settings.get("pad_token"), pad_to_multiple_of=settings.get("pad_to_multiple_of"))
    if sft_args.packing or sft_args.padding_free:
        raise ValueError("This audit expects the competition pipeline's unpacked, padded SFT recipe")
    if sft_args.eos_token:
        tokenizer.eos_token = sft_args.eos_token
    data = training_dataset(args.data_dir, "sft", config["prompt_template"])
    grpo_data = training_dataset(args.data_dir, "grpo", config["prompt_template"])
    # In pinned TRL this method doesn't use Trainer/model state. Audit the installed
    # tokenization and collator directly; no model, model download, or GPU needed.
    PartialState(cpu=True)
    prepared = SFTTrainer._prepare_dataset(None, data, tokenizer, sft_args, False, None, "diagnostic")
    pad_token = sft_args.pad_token or tokenizer.pad_token or tokenizer.eos_token
    collator = DataCollatorForLanguageModeling(tokenizer.convert_tokens_to_ids(pad_token),
                                               pad_to_multiple_of=sft_args.pad_to_multiple_of)
    rows = load_split(args.data_dir, "train").to_dict("records")
    counts = Counter()
    strata_seen = set()
    examples = []
    for start in range(0, len(data), 64):
        stop = min(start + 64, len(data))
        originals = [data[index] for index in range(start, stop)]
        rollout_prompts = [grpo_data[index]["prompt"] for index in range(start, stop)]
        batch = [prepared[index] for index in range(start, stop)]
        collated = collator(batch)
        labels = collated["labels"].tolist()
        attention = collated["attention_mask"].tolist()
        for index, (raw, model_input, target, mask, rollout_prompt) in enumerate(
            zip(originals, batch, labels, attention, rollout_prompts, strict=True), start=start
        ):
            ids = model_input["input_ids"]
            completion_mask = model_input["completion_mask"]
            bare = tokenizer.apply_chat_template(raw["prompt"])
            generation = tokenizer.apply_chat_template(rollout_prompt, add_generation_prompt=True)
            expected = tokenizer.apply_chat_template(raw["prompt"] + raw["completion"])
            active = [label for label in target if label != -100]
            prefilled = sum(label != -100 for label in target[:len(generation)])
            counts["examples"] += 1
            counts["truncated_sequences"] += len(ids) < len(expected)
            counts["max_full_sequence_tokens"] = max(counts["max_full_sequence_tokens"], len(expected))
            counts["max_generation_prompt_tokens"] = max(counts["max_generation_prompt_tokens"], len(generation))
            counts["prompt_prefix_mismatches"] += bare != ids[:len(bare)]
            counts["generation_prefix_mismatches"] += generation != ids[:len(generation)]
            counts["user_prompt_unmasked_examples"] += any(label != -100 for label in target[:len(bare)])
            counts["sft_grpo_prompt_mismatches"] += raw["prompt"] != rollout_prompt
            counts["masked_pad_tokens"] += sum(label == -100 and attended == 0
                                                for label, attended in zip(target[len(ids):], mask[len(ids):], strict=True))
            counts["total_pad_tokens"] += len(target) - len(ids)
            counts["completion_mask_mismatches"] += any((token if keep else -100) != label
                                                        for token, keep, label in zip(ids, completion_mask, target, strict=False))
            counts["eos_supervised_examples"] += tokenizer.eos_token_id in active
            counts["generation_prefill_supervised_tokens"] += prefilled
            counts["answer_only_examples"] += re.fullmatch(r"FINAL: [+-]?\d+", raw["completion"][0]["content"]) is not None
            difficulty = rows[index]["difficulty"]
            stratum = expression_features(rows[index]["expression"])["shape"] if args.examples_by_shape else difficulty
            if stratum not in strata_seen:
                strata_seen.add(stratum)
                messages = raw["prompt"] + raw["completion"]
                rendered = tokenizer.apply_chat_template(messages, tokenize=False)
                # Use the rendered generation prompt's boundaries so an implicit template system message is visible.
                rendered_prompt = tokenizer.apply_chat_template(raw["prompt"], tokenize=False, add_generation_prompt=True)
                examples.append({**rows[index], "prompt_messages": raw["prompt"], "completion_messages": raw["completion"],
                                 "rendered_chat": rendered, "rendered_generation_prompt": rendered_prompt,
                                 "supervised_token_ids": active, "supervised_token_pieces": tokenizer.convert_ids_to_tokens(active),
                                 "bare_prompt_tokens": len(bare), "generation_prompt_tokens": len(generation),
                                 "supervised_tokens": len(active), "supervised_text": tokenizer.decode(active),
                                 "prefilled_supervised_tokens": prefilled, "completion_mask": completion_mask,
                                 "input_ids": ids, "collated_label_ids": target})
    write_json(args.out_dir / "sft_supervision.json", {
        "trl_version": trl.__version__, "source_configuration": str(args.config), "max_length": sft_args.max_length,
        "supervision": dict(counts), "tokenizer_eos": tokenizer.eos_token, "tokenizer_pad": pad_token,
        "examples": examples,
    })


def read_adapter(path):
    import numpy as np
    from peft.utils.other import get_pattern_key
    from safetensors.numpy import load_file

    config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    if config["peft_type"] != "LORA" or config.get("use_dora") or config.get("fan_in_fan_out"):
        raise ValueError("Expected ordinary linear-layer LoRA weights")
    tensors = load_file(path / "adapter_model.safetensors")
    modules = {}
    prefix = "base_model.model."
    for key in tensors:
        if not key.endswith(".lora_A.weight"):
            continue
        module = key.removesuffix(".lora_A.weight")
        model_key = module.removeprefix(prefix)
        a = tensors[key].astype(np.float64)
        b = tensors[f"{module}.lora_B.weight"].astype(np.float64)
        rank_pattern, alpha_pattern = config.get("rank_pattern", {}), config.get("alpha_pattern", {})
        rank = rank_pattern.get(get_pattern_key(rank_pattern.keys(), model_key), config["r"])
        alpha = alpha_pattern.get(get_pattern_key(alpha_pattern.keys(), model_key), config["lora_alpha"])
        if rank != a.shape[0] or rank != b.shape[1]:
            raise ValueError(f"Resolved rank disagrees with actual tensor shapes for {module}")
        scale = alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)
        modules[model_key] = (a, b, scale, rank, alpha)
    if not modules or len(modules) * 2 != len(tensors):
        raise ValueError("Unexpected non-A/B weights in LoRA adapter")
    return modules


def audit_adapter(args):
    import numpy as np

    before = read_adapter(args.before) if args.before else {}
    after = read_adapter(args.after)
    rows = []
    for key in sorted(before.keys() | after.keys()):
        previous, current = before.get(key), after.get(key)
        a, b, _, _, _ = current if current else previous
        old_w = (previous[1] @ previous[0]) * previous[2] if previous else np.zeros((b.shape[0], a.shape[1]))
        new_w = (current[1] @ current[0]) * current[2] if current else np.zeros_like(old_w)
        layer = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
        comparable = previous and current and all(x.shape == y.shape for x, y in zip(previous[:2], current[:2]))
        old_norm = float(np.linalg.norm(old_w))
        delta = float(np.linalg.norm(new_w - old_w))
        rows.append({
            "module": key, "layer": int(layer[1]) if layer else None, "projection": key.rsplit(".", 1)[-1],
            "rank_before": previous[3] if previous else None, "rank_after": current[3] if current else None,
            "alpha_before": previous[4] if previous else None, "alpha_after": current[4] if current else None,
            "parameter_count_before": previous[0].size + previous[1].size if previous else 0,
            "parameter_count_after": current[0].size + current[1].size if current else 0,
            "parameter_A_delta_l2": float(np.linalg.norm(current[0] - previous[0])) if comparable else None,
            "parameter_B_delta_l2": float(np.linalg.norm(current[1] - previous[1])) if comparable else None,
            "effective_before_frobenius": old_norm, "effective_after_frobenius": float(np.linalg.norm(new_w)),
            "effective_delta_frobenius": delta, "relative_effective_delta": delta / old_norm if old_norm else None,
        })
    write_csv(args.out_dir / "adapter_by_module.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups["overall", "all"].append(row)
        groups["layer", row["layer"]].append(row)
        groups["projection", row["projection"]].append(row)
    rollup = []
    for (kind, name), group in groups.items():
        magnitudes = {field: math.sqrt(sum(row[field]**2 for row in group)) for field in (
            "effective_before_frobenius", "effective_after_frobenius", "effective_delta_frobenius"
        )}
        old_norm = magnitudes["effective_before_frobenius"]
        rollup.append({"kind": kind, "name": name, "modules": len(group), **magnitudes,
                       "relative_effective_delta": magnitudes["effective_delta_frobenius"] / old_norm if old_norm else None})
    write_csv(args.out_dir / "adapter_summary.csv", rollup)
    write_json(args.out_dir / "adapter_sources.json", {
        "before": str(args.before) if args.before else None, "after": str(args.after),
        "cold_baseline_note": None if args.before else "Assumes PEFT zero-initialized B; random A was not archived.",
    })


def audit_gradients(args):
    cutoffs = {label: int(step) for label, step in assignments(args.through_step).items()}
    histories = assignments(args.history)
    if not cutoffs.keys() <= histories.keys():
        raise ValueError("Every --through-step label needs a matching --history")
    rows = []
    for label, path in histories.items():
        logs = json.loads(Path(path).read_text(encoding="utf-8"))
        selected = [row for row in logs if "grad_norm" in row and row["step"] <= cutoffs.get(label, math.inf)]
        gradients = [row["grad_norm"] for row in selected]
        if not gradients or not all(math.isfinite(value) for value in gradients):
            raise ValueError(f"No usable logged gradient norms in {path} for {label}")
        rows.append({
            "label": label, "history": path, "logs": len(gradients), "first_step": selected[0]["step"],
            "last_step": selected[-1]["step"], "zero_logs": gradients.count(0), "min": min(gradients),
            "median": median(gradients), "p90": quantiles(gradients, n=10, method="inclusive")[-1]
            if len(gradients) > 1 else gradients[0], "max": max(gradients),
        })
    write_csv(args.out_dir / "logged_gradient_norms.csv", rows)


def target_log_probs(model, tokenizer, example, template):
    import torch

    prompt = make_prompt(example["expression"], template)
    prefix = tokenizer.apply_chat_template(prompt, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(prompt + [{"role": "assistant", "content": f"FINAL: {example['answer']}"}])
    if full[:len(prefix)] != prefix:
        raise ValueError(f"Generation prefix differs from target sequence on {example['id']}")
    targets = full[len(prefix):]
    targets = targets[:targets.index(tokenizer.eos_token_id) + 1]  # Include EOS, not post-EOS chat whitespace.
    visible = tokenizer.convert_ids_to_tokens(targets)
    digit_positions = [index for index, token in enumerate(visible) if re.fullmatch(r"[0-9]+", token)]
    if not digit_positions:
        raise ValueError(f"No digit tokens recognized for {example['id']}")
    inputs = torch.tensor([prefix + targets[:-1]])
    scores = model(input_ids=inputs, use_cache=False, logits_to_keep=len(targets)).logits[0].log_softmax(dim=-1)
    target_scores = scores.gather(1, torch.tensor(targets)[:, None]).squeeze(1)
    entropy = -(scores.exp() * scores).sum(dim=-1)
    return {
        "target_tokens": len(targets), "digit_tokens": len(digit_positions),
        "target_logprob_sum": target_scores.sum().item(), "target_logprob_mean": target_scores.mean().item(),
        "target_digit_logprob_mean": target_scores[digit_positions].mean().item(),
        "entropy_mean": entropy.mean().item(), "digit_position_entropy_mean": entropy[digit_positions].mean().item(),
    }


def audit_likelihood(args):
    import torch

    from evaluate import read_adapter_run_config
    from model import load_model

    if args.per_shape < 1 or args.threads < 1:
        raise ValueError("--per-shape and --threads must be positive")
    torch.set_num_threads(args.threads)
    config = read_adapter_run_config(args.after)
    if args.before:
        before_config = read_adapter_run_config(args.before)
        if any(before_config[key] != config[key] for key in ("model_revision", "prompt_template")):
            raise ValueError("Matched likelihoods require identical prompts and base revision")
    model, tokenizer = load_model("fp32", args.after, revision=config["model_revision"])
    if args.before:
        model.load_adapter(args.before, adapter_name="before_policy", is_trainable=False)
    model.eval()
    train = load_split(args.data_dir, "train")
    train["shape"] = train["expression"].map(lambda value: expression_features(value)["shape"])
    examples = train.groupby("shape", sort=True).sample(n=args.per_shape, random_state=args.seed).to_dict("records")
    rows = []
    policies = [("frozen_base", None)]
    if args.before:
        policies.append(("before", "before_policy"))
    policies.append(("after", "default"))
    with torch.inference_mode():
        for name, adapter in policies:
            if adapter is not None:
                model.set_adapter(adapter)
            model.requires_grad_(False)
            with model.disable_adapter() if adapter is None else nullcontext():
                for example in examples:
                    metrics = target_log_probs(model, tokenizer, example, config["prompt_template"])
                    rows.append({"policy": name, **example, **metrics})
    write_csv(args.out_dir / "fixed_target_likelihood_by_example.csv", rows)
    summarize = ("target_logprob_sum", "target_logprob_mean", "target_digit_logprob_mean",
                 "entropy_mean", "digit_position_entropy_mean")
    summary = []
    for name, _ in policies:
        for difficulty in ("overall", *DIFFICULTIES):
            selected = [row for row in rows if row["policy"] == name
                        and (difficulty == "overall" or row["difficulty"] == difficulty)]
            summary.append({"policy": name, "difficulty": difficulty, "examples": len(selected),
                            **{field: fmean(row[field] for row in selected) for field in summarize}})
    write_csv(args.out_dir / "fixed_target_likelihood_summary.csv", summary)
    write_json(args.out_dir / "fixed_target_likelihood_protocol.json", {
        "data": "Stratified supplied training examples; not a held-out evaluation.", "per_shape": args.per_shape,
        "seed": args.seed, "before": str(args.before) if args.before is not None else None, "after": str(args.after),
        "base_revision": config["model_revision"], "precision": "CPU FP32", "log_units": "nats",
        "scored_target": "Teacher-forced FINAL line and EOS, no generation-time logit transformations.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    predictions = commands.add_parser("predictions", help="Analyze already scored train/validation predictions.")
    predictions.add_argument("--prediction", metavar="LABEL=CSV", action="append", required=True)
    predictions.add_argument("--pair", metavar="BEFORE=AFTER", action="append", default=[])
    predictions.add_argument("--gap", metavar="TRAIN_LABEL=VALIDATION_LABEL", action="append", default=[])
    predictions.add_argument("--data-dir", type=Path, default=DATA_DIR)
    predictions.add_argument("--tokenizer", type=Path, help="Path to the local model/tokenizer snapshot.")
    predictions.set_defaults(audit=audit_predictions)

    supervision = commands.add_parser("supervision", help="Verify native TRL masking on supplied training rows.")
    supervision.add_argument("--config", type=Path, required=True, help="Resolved SFT run configuration.")
    supervision.add_argument("--tokenizer", type=Path, required=True)
    supervision.add_argument("--data-dir", type=Path, default=DATA_DIR)
    supervision.add_argument("--examples-by-shape", action="store_true",
                             help="Save one real collator example per exact expression shape rather than difficulty.")
    supervision.set_defaults(audit=audit_supervision)

    adapter = commands.add_parser("adapter", help="Measure effective LoRA weight deltas without loading base weights.")
    adapter.add_argument("--before", type=Path, help="Omit for a cold zero-effective start.")
    adapter.add_argument("--after", type=Path, required=True)
    adapter.set_defaults(audit=audit_adapter)

    gradients = commands.add_parser("gradients", help="Summarize archived Trainer gradient norm snapshots.")
    gradients.add_argument("--history", metavar="LABEL=JSON", action="append", required=True)
    gradients.add_argument("--through-step", metavar="LABEL=STEP", action="append", default=[])
    gradients.set_defaults(audit=audit_gradients)

    likelihood = commands.add_parser("likelihood", help="Measure exact-answer token log probabilities and entropy on CPU.")
    likelihood.add_argument("--before", type=Path, help="Optional SFT starting checkpoint.")
    likelihood.add_argument("--after", type=Path, required=True)
    likelihood.add_argument("--data-dir", type=Path, default=DATA_DIR)
    likelihood.add_argument("--per-shape", type=int, default=4)
    likelihood.add_argument("--seed", type=int, default=103)
    likelihood.add_argument("--threads", type=int, default=2)
    likelihood.set_defaults(audit=audit_likelihood)
    for command in (predictions, supervision, adapter, gradients, likelihood):
        command.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        args.audit(args)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {args.command} diagnostics to {args.out_dir}")


if __name__ == "__main__":
    main()
