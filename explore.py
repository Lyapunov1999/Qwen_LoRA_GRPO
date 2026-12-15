"""Measure sampled rollout quality and reward dispersion on the training split only."""

import argparse
import csv
import json
from math import ceil, isfinite, sqrt
from pathlib import Path
from statistics import fmean, median, variance
from time import perf_counter

from data import (
    DATA_DIR, DEFAULT_PROMPT_TEMPLATE, DIFFICULTIES, load_split, make_prompt, parse_final_answer,
    split_development,
)
from evaluate import MAX_NEW_TOKENS, generate_predictions, read_adapter_run_config
from process_reward import (
    DEFAULT_FORMAT_WEIGHT, DEFAULT_PROCESS_WEIGHT, PROCESS_STYLES, score_components, validate_reward_weights,
)
from rewards import baseline_reward, correct_answer_rate


def sample_rollouts(model, tokenizer, questions, prompts, generation, batch_size):
    """Produce independent native samples and profile the real decode, not scored prefixes."""
    import torch

    cuda = model.device.type == "cuda"
    group_size = generation.num_return_sequences
    rollouts = []
    profiles = []
    eos_ids = generation.eos_token_id
    eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or ())
    if cuda:
        torch.cuda.synchronize(model.device)
        initial_memory = torch.cuda.memory_allocated(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
    # Keep batches within strata so throughput is measured rather than inferred per difficulty.
    with torch.inference_mode():
        for difficulty in DIFFICULTIES:
            indices = [i for i, question in enumerate(questions) if question.difficulty == difficulty]
            prompt_tokens = 0
            decode_slots = 0
            difficulty_rollouts = []
            started = perf_counter()
            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start : start + batch_size]
                prompt_batch = [prompts[i] for i in batch_indices]
                inputs = tokenizer(prompt_batch, padding=True, add_special_tokens=False, return_tensors="pt")
                prompt_tokens += int(inputs["attention_mask"].sum())
                inputs = inputs.to(model.device)
                generated = model.generate(**inputs, generation_config=generation, use_model_defaults=False)
                width = inputs["input_ids"].shape[1]
                token_lists = generated[:, width:].tolist()
                if len(token_lists) != len(prompt_batch) * group_size:
                    raise RuntimeError("The model did not return the expected number of samples per prompt.")
                decode_slots += generated.shape[0] * (generated.shape[1] - width)
                completion_ids, generation_lengths, truncated = [], [], []
                for token_ids in token_lists:
                    end = next((i for i, token in enumerate(token_ids) if token in eos_ids), len(token_ids))
                    has_eos = end < len(token_ids)
                    completion_ids.append(token_ids[:end])
                    generation_lengths.append(end + int(has_eos))
                    truncated.append(not has_eos and end == generation.max_new_tokens)
                texts = tokenizer.batch_decode(
                    completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                samples = list(zip(texts, map(len, completion_ids), generation_lengths, truncated, strict=True))
                for row_index, offset in zip(batch_indices, range(0, len(samples), group_size), strict=True):
                    picked = samples[offset : offset + group_size]
                    difficulty_rollouts.append((row_index, picked))
                del inputs, generated
            if cuda:
                torch.cuda.synchronize(model.device)
            seconds = perf_counter() - started
            profiles.append({
                "difficulty": difficulty, "prompts": len(indices), "completions": len(indices) * group_size,
                "generation_seconds": seconds, "prompt_tokens": prompt_tokens, "decode_slots": decode_slots,
                "content_tokens": sum(sample[1] for _, group in difficulty_rollouts for sample in group),
                "generated_tokens": sum(sample[2] for _, group in difficulty_rollouts for sample in group),
            })
            rollouts.extend(difficulty_rollouts)
    totals = {key: sum(profile[key] for profile in profiles) for key in profiles[0] if key != "difficulty"}
    profiles.insert(0, {"difficulty": "overall", **totals})
    peak = torch.cuda.max_memory_allocated(model.device) if cuda else None
    for profile in profiles:
        is_overall = profile["difficulty"] == "overall"
        seconds = profile["generation_seconds"]
        profile.update(
            sampled_group_size=group_size, temperature=generation.temperature, top_p=generation.top_p,
            completions_per_second=profile["completions"] / seconds,
            generated_tokens_per_second=profile["generated_tokens"] / seconds,
            content_tokens_per_second=profile["content_tokens"] / seconds,
            peak_cuda_allocated_bytes=peak if is_overall else None,
            extra_cuda_allocated_bytes=peak - initial_memory if cuda and is_overall else None,
        )
    return [group for _, group in sorted(rollouts)], profiles


def informative_probability(p, size):
    """Probability of both binary outcomes in a conditionally iid group."""
    return 1 - p**size - (1 - p)**size


def score_rollouts(
    questions, rollouts, temperature, top_p, group_sizes, *,
    process_style=None, process_weight=DEFAULT_PROCESS_WEIGHT, format_weight=DEFAULT_FORMAT_WEIGHT,
):
    """Score paired prefixes under the exact project baseline and binary reward functions."""
    samples, groups = [], []
    sampled_size = len(rollouts[0])
    for question, rollout in zip(questions, rollouts, strict=True):
        completions, lengths, generation_lengths, truncated = zip(*rollout, strict=True)
        reference = [question.answer] * sampled_size
        baseline = baseline_reward(completions, reference)
        binary = correct_answer_rate(completions, reference)
        process = combined = None
        if process_style:
            components = [
                score_components(
                    text, question.expression, question.answer, process_style,
                    difficulty=question.difficulty, truncated=cut_off,
                )
                for text, cut_off in zip(completions, truncated, strict=True)
            ]
            process = [value.process for value in components]
            combined = [value.combined(process_weight, format_weight) for value in components]
        sampled_p = fmean(binary)
        answers = [parse_final_answer(text) for text in completions]
        question_fields = {
            "id": question.id, "expression": question.expression, "difficulty": question.difficulty,
            "answer": question.answer, "temperature": temperature, "top_p": top_p,
            "sampled_group_size": sampled_size,
        }
        for index, (text, answer, length, generation_length, cut_off) in enumerate(
            zip(completions, answers, lengths, generation_lengths, truncated, strict=True)
        ):
            samples.append({
                **question_fields, "sample_index": index + 1, "completion": text, "parsed_answer": answer,
                "completion_tokens": length, "generated_tokens": generation_length, "truncated": cut_off,
                "formatted": answer is not None, "correct": bool(binary[index]),
                "baseline_reward": baseline[index], "binary_reward": binary[index],
            })
            if process is not None:
                samples[-1].update({
                    "process_reward": process[index], "combined_reward": combined[index],
                    "verified_process_steps": components[index].verified_steps,
                    "expected_process_steps": components[index].expected_steps,
                })
        for size in group_sizes:
            baseline_group = baseline[:size]
            binary_group = binary[:size]
            correct = int(sum(binary_group))
            formatted = sum(answer is not None for answer in answers[:size])
            baseline_variance = variance(baseline_group)
            binary_variance = variance(binary_group)
            groups.append({
                **question_fields, "group_size": size, "correct": correct, "formatted": formatted,
                "invalid": size - formatted, "pass_at_1": correct / size, "pass_at_k": bool(correct),
                "all_correct": correct == size, "all_incorrect": correct == 0,
                "format_compliance_rate": formatted / size, "mean_completion_tokens": fmean(lengths[:size]),
                "truncation_rate": fmean(truncated[:size]),
                "distinct_completion_fraction": len(set(completions[:size])) / size,
                "distinct_valid_answers": len(set(answers[:size]) - {None}),
                "baseline_mean_reward": fmean(baseline_group), "baseline_reward_variance": baseline_variance,
                "baseline_reward_std": baseline_variance ** 0.5,
                "baseline_informative": len(set(baseline_group)) > 1,
                "binary_mean_reward": fmean(binary_group), "binary_reward_variance": binary_variance,
                "binary_reward_std": binary_variance ** 0.5,
                "binary_informative": len(set(binary_group)) > 1,
                "sampled_prompt_p": sampled_p,
                "iid_prompt_informative_estimate": informative_probability(sampled_p, size),
                "iid_disjoint_informative_estimate": (
                    informative_probability(fmean(binary[size:]), size) if sampled_size > size else None
                ),
            })
            if process is not None:
                process_group = process[:size]
                combined_group = combined[:size]
                process_informative = min(process_group) != max(process_group)
                groups[-1].update({
                    "process_mean_reward": fmean(process_group),
                    "process_reward_variance": variance(process_group),
                    "process_informative": process_informative,
                    "combined_mean_reward": fmean(combined_group),
                    "combined_reward_variance": variance(combined_group),
                    "combined_informative": min(combined_group) != max(combined_group),
                    "all_incorrect_with_process_signal": correct == 0 and process_informative,
                    "mean_squared_process_reward": fmean(value**2 for value in process_group),
                    "mean_process_outcome_product": fmean(
                        value * outcome for value, outcome in zip(process_group, binary_group, strict=True)
                    ),
                })
    return samples, groups


def summarize(groups, profile, samples=None):
    results = []
    for size in sorted({row["group_size"] for row in groups}):
        for difficulty in ("overall", *DIFFICULTIES):
            subset = [
                row for row in groups
                if row["group_size"] == size and (difficulty == "overall" or row["difficulty"] == difficulty)
            ]
            if not subset:
                continue
            baseline_signal = fmean(row["baseline_informative"] for row in subset)
            binary_signal = fmean(row["binary_informative"] for row in subset)
            pooled_p = fmean(row["sampled_prompt_p"] for row in subset)
            disjoint_estimates = [row["iid_disjoint_informative_estimate"] for row in subset
                                  if row["iid_disjoint_informative_estimate"] is not None]
            results.append({
                "temperature": profile["temperature"], "top_p": profile["top_p"],
                "group_size": size, "difficulty": difficulty,
                "groups": len(subset), "pass_at_1": fmean(row["pass_at_1"] for row in subset),
                "pass_at_k": fmean(row["pass_at_k"] for row in subset),
                "all_correct_group_rate": fmean(row["all_correct"] for row in subset),
                "all_incorrect_group_rate": fmean(row["all_incorrect"] for row in subset),
                "format_compliance_rate": fmean(row["format_compliance_rate"] for row in subset),
                "mean_completion_tokens": fmean(row["mean_completion_tokens"] for row in subset),
                "truncation_rate": fmean(row["truncation_rate"] for row in subset),
                "distinct_completion_fraction": fmean(row["distinct_completion_fraction"] for row in subset),
                "mean_distinct_valid_answers": fmean(row["distinct_valid_answers"] for row in subset),
                "baseline_mean_reward": fmean(row["baseline_mean_reward"] for row in subset),
                "baseline_mean_within_group_reward_std": fmean(row["baseline_reward_std"] for row in subset),
                "baseline_mean_within_group_reward_variance": fmean(row["baseline_reward_variance"] for row in subset),
                "baseline_informative_group_rate": baseline_signal, "baseline_zero_advantage_group_rate": 1 - baseline_signal,
                "binary_mean_reward": fmean(row["binary_mean_reward"] for row in subset),
                "binary_mean_within_group_reward_std": fmean(row["binary_reward_std"] for row in subset),
                "binary_mean_within_group_reward_variance": fmean(row["binary_reward_variance"] for row in subset),
                "binary_informative_group_rate": binary_signal, "binary_zero_advantage_group_rate": 1 - binary_signal,
                "binary_informative_groups": sum(row["binary_informative"] for row in subset),
                "iid_pooled_informative_estimate": informative_probability(pooled_p, size),
                "iid_prompt_informative_estimate": fmean(row["iid_prompt_informative_estimate"] for row in subset),
                "iid_disjoint_informative_estimate": fmean(disjoint_estimates) if disjoint_estimates else None,
                "profile_sampled_group_size": profile["sampled_group_size"],
            })
            if samples is not None:
                sample_subset = [
                    row for row in samples
                    if row["sample_index"] <= size and (difficulty == "overall" or row["difficulty"] == difficulty)
                ]
                lengths = sorted(row["completion_tokens"] for row in sample_subset)
                successful = [row for row in sample_subset if row["correct"]]
                results[-1].update({
                    "median_completion_tokens": median(lengths),
                    **{f"p{quantile}_completion_tokens": lengths[ceil(quantile / 100 * len(lengths)) - 1]
                       for quantile in (90, 95, 99)},
                    "mean_tokens_of_correct_completions": (
                        fmean(row["generated_tokens"] for row in successful) if successful else None
                    ),
                    "generated_tokens_per_correct_completion": (
                        sum(row["generated_tokens"] for row in sample_subset) / len(successful)
                        if successful else None
                    ),
                })
            if "process_informative" in subset[0]:
                process_mean = fmean(row["process_mean_reward"] for row in subset)
                outcome_mean = fmean(row["pass_at_1"] for row in subset)
                process_variance = fmean(row["mean_squared_process_reward"] for row in subset) - process_mean**2
                outcome_variance = outcome_mean * (1 - outcome_mean)
                correlation = None
                if process_variance > 1e-15 and outcome_variance > 0:
                    covariance = fmean(row["mean_process_outcome_product"] for row in subset) - process_mean * outcome_mean
                    correlation = covariance / sqrt(process_variance * outcome_variance)
                all_incorrect = sum(row["all_incorrect"] for row in subset)
                all_incorrect_signal = sum(row["all_incorrect_with_process_signal"] for row in subset)
                results[-1].update({
                    "process_outcome_pearson": correlation,
                    "all_incorrect_with_process_signal_groups": all_incorrect_signal,
                    "all_incorrect_with_process_signal_rate": (
                        all_incorrect_signal / all_incorrect if all_incorrect else None
                    ),
                })
                for reward in ("process", "combined"):
                    informative = sum(row[f"{reward}_informative"] for row in subset)
                    results[-1].update({
                        f"{reward}_mean_reward": fmean(row[f"{reward}_mean_reward"] for row in subset),
                        f"{reward}_mean_within_group_reward_variance": fmean(
                            row[f"{reward}_reward_variance"] for row in subset
                        ),
                        f"{reward}_informative_groups": informative,
                        f"{reward}_informative_group_rate": informative / len(subset),
                        f"{reward}_zero_advantage_group_rate": 1 - informative / len(subset),
                    })
    return results


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_sampling(value):
    try:
        return tuple(float(field) for field in value.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use TEMPERATURE:TOP_P, e.g. 1.0:0.95.") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base-model", action="store_true")
    source.add_argument("--adapter", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--per-difficulty", type=int, default=12)
    parser.add_argument("--group-sizes", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.7, 0.9, 1.0, 1.2])
    parser.add_argument("--batch-size", type=int, default=4, help="Number of prompts per generation batch.")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--sampling", type=parse_sampling, nargs="+", metavar="TEMPERATURE:TOP_P",
        help="Explicit pairs instead of --temperatures with a common --top-p.",
    )
    parser.add_argument("--seed", type=int, default=42)
    split_options = parser.add_mutually_exclusive_group()
    split_options.add_argument("--exclude-dev", action="store_true", help="Alias for --split optimization.")
    split_options.add_argument(
        "--split", choices=("train", "optimization", "development"), default="train",
        help="Whole train CSV, fixed optimization subset, or fixed 120-example development split.",
    )
    parser.add_argument("--independent-groups", action="store_true",
                        help="Sample and profile each group size separately instead of scoring paired prefixes.")
    parser.add_argument("--process-style", choices=PROCESS_STYLES,
                        help="Research only: score verified process prefixes and combined rewards on train-CSV prompts.")
    parser.add_argument("--process-weight", type=float, default=DEFAULT_PROCESS_WEIGHT)
    parser.add_argument("--format-weight", type=float, default=DEFAULT_FORMAT_WEIGHT)
    args = parser.parse_args()

    group_sizes = sorted(set(args.group_sizes))
    sampling = sorted(set(args.sampling or [(temperature, args.top_p) for temperature in args.temperatures]))
    if min(group_sizes) < 2 or args.batch_size < 1 or not 1 <= args.max_new_tokens <= MAX_NEW_TOKENS:
        parser.error(f"Group sizes must be at least two, batch size positive, and token limit in [1, {MAX_NEW_TOKENS}].")
    if any(len(pair) != 2 for pair in sampling):
        parser.error("Use TEMPERATURE:TOP_P, e.g. 1.0:0.95.")
    if not all(isfinite(temperature) and temperature > 0 and 0 < top_p <= 1 for temperature, top_p in sampling):
        parser.error("Temperature must be finite and positive, and top-p must be in (0, 1].")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be in [0, 2**32).")
    if args.out_dir.exists():
        parser.error("Choose a new output directory.")
    try:
        validate_reward_weights(args.process_weight, args.format_weight)
    except ValueError as error:
        parser.error(str(error))

    frame = load_split(args.data_dir, "train")
    split = "optimization" if args.exclude_dev else args.split
    if split != "train":
        optimization, development = split_development(frame)
        frame = development if split == "development" else optimization
    by_difficulty = frame.groupby("difficulty", sort=False)
    if not 1 <= args.per_difficulty <= by_difficulty.size().min():
        parser.error("Per-difficulty sample size must be positive and available for every difficulty.")
    selected = by_difficulty.sample(n=args.per_difficulty, random_state=args.seed)
    questions = list(selected.itertuples(index=False))

    import torch
    from transformers import GenerationConfig, set_seed

    from model import MODEL_ID, load_model

    config = read_adapter_run_config(args.adapter) if args.adapter else {}
    model, tokenizer = load_model(config.get("precision", "auto"), args.adapter, revision=config.get("model_revision"))
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    template = config.get("prompt_template", DEFAULT_PROMPT_TEMPLATE)
    greedy, greedy_duration = generate_predictions(
        model, tokenizer, selected, prompt_template=template, batch_size=args.batch_size,
    )
    greedy_by_difficulty = greedy.groupby("difficulty")["correct"].mean().to_dict()
    greedy_by_difficulty["overall"] = float(greedy["correct"].mean())
    prompts = [tokenizer.apply_chat_template(make_prompt(question.expression, template), tokenize=False,
                                             add_generation_prompt=True) for question in questions]
    all_samples, all_groups, profiles, summaries = [], [], [], []
    sampled_sizes = group_sizes if args.independent_groups else [max(group_sizes)]
    for temperature, top_p in sampling:
        for size in sampled_sizes:
            sampling_seed = (args.seed + size) % 2**32 if args.independent_groups else args.seed
            set_seed(sampling_seed)
            # Match native TRL sampling defaults except the explicitly varied settings.
            generation = GenerationConfig(
                do_sample=True, num_beams=1, num_return_sequences=size, max_new_tokens=args.max_new_tokens,
                temperature=temperature, top_p=top_p, top_k=None, use_cache=True,
                pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            rollouts, strata_profiles = sample_rollouts(
                model, tokenizer, questions, prompts, generation, args.batch_size
            )
            profile = strata_profiles[0]
            for stratum in strata_profiles:
                stratum["sampling_seed"] = sampling_seed
            samples, groups = score_rollouts(
                questions, rollouts, temperature, top_p, [size] if args.independent_groups else group_sizes,
                process_style=args.process_style, process_weight=args.process_weight, format_weight=args.format_weight,
            )
            all_samples.extend(samples)
            all_groups.extend(groups)
            profiles.extend(strata_profiles)
            summaries.extend(summarize(groups, profile, samples))
            print(f"T={temperature:g}, p={top_p:g}, sampled G={size}: {profile['completions']} completions in "
                  f"{profile['generation_seconds']:.1f}s", flush=True)

    for summary in summaries:
        summary["greedy_accuracy"] = greedy_by_difficulty[summary["difficulty"]]
    metadata = {
        "model": MODEL_ID, "model_revision": model.config._commit_hash,
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "resolved_grpo_reward": config.get("grpo", {}).get("reward"),
        "device": torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else "CPU",
        "precision": str(model.dtype), "prompt_template": template, "seed": args.seed,
        "dataset": str((args.data_dir / "train.csv").resolve()), "split": split,
        "excluded_development": split == "optimization",
        "per_difficulty": args.per_difficulty, "batch_size_prompts": args.batch_size,
        "group_sizes": group_sizes, "temperatures": sorted({temperature for temperature, _ in sampling}),
        "sampling": [{"temperature": temperature, "top_p": top_p} for temperature, top_p in sampling],
        "top_k": None,
        "max_new_tokens": args.max_new_tokens, "paired_prefixes": not args.independent_groups,
        "greedy_accuracy_by_difficulty": greedy_by_difficulty, "greedy_seconds": greedy_duration,
        "greedy_max_new_tokens": MAX_NEW_TOKENS,
        "pass_at_1": "Mean individual sampled correctness in each analyzed group; not greedy accuracy.",
        "pass_at_k": "Observed fraction of prompt groups with at least one correct sample among k.",
        "truncation": "Reached max_new_tokens without a generated EOS.",
        "informative_group": "At least two distinct reward values in the group for that reward function.",
        "iid_pooled": "1 - p**G - (1-p)**G evaluated at the mean of sampled prompt success estimates.",
        "iid_prompt": "Averages 1 - p**G - (1-p)**G evaluated at each prompt's sampled success estimate.",
        "iid_disjoint": "Same prompt-level estimate, but p comes from suffix samples unused by the scored prefix, where available.",
        "iid_caveat": "These are finite-sample plug-in estimates; prompt-level estimates are downward biased by "
                      "concavity. A gap from pooled estimates can arise from varying difficulty across prompts "
                      "without violating conditional independence. The estimates are not an independence test.",
        "performance": "Measured for real sampled groups, not their prefixes; includes tokenization and decoding. "
                       "Generated tokens include EOS; decode slots additionally include padding after EOS.",
        "token_quantiles": "Nearest-rank percentiles of visible completion tokens; per-correct cost includes EOS.",
    }
    if args.process_style:
        metadata["process_probe"] = {
            "research_only": True, "style": args.process_style,
            "process_weight": args.process_weight, "format_weight": args.format_weight,
            "all_incorrect_signal_denominator": "Groups with no correct final answer.",
            "process_outcome_pearson": "Sample-level Pearson correlation within a displayed stratum and group size.",
        }
    if len({top_p for _, top_p in sampling}) == 1:
        metadata["top_p"] = sampling[0][1]
    args.out_dir.mkdir(parents=True)
    greedy.to_csv(args.out_dir / "greedy_predictions.csv", index=False)
    write_csv(args.out_dir / "samples.csv", all_samples)
    write_csv(args.out_dir / "groups.csv", all_groups)
    write_csv(args.out_dir / "summary.csv", summaries)
    write_csv(args.out_dir / "performance.csv", profiles)
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote diagnostics to {args.out_dir}")


if __name__ == "__main__":
    main()
