"""Measure sampled rollout quality and reward dispersion on the training split only."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

from data import DATA_DIR, DEFAULT_PROMPT_TEMPLATE, DIFFICULTIES, load_split, make_prompt, parse_final_answer
from evaluate import MAX_NEW_TOKENS, read_adapter_run_config
from rewards import baseline_reward, correct_answer_rate


def sample_rollouts(model, tokenizer, questions, prompts, generation, batch_size):
    """Produce independent native model samples for each prompt and profile the actual batch."""
    import torch

    cuda = model.device.type == "cuda"
    group_size = generation.num_return_sequences
    rollouts = []
    if cuda:
        torch.cuda.synchronize(model.device)
        initial_memory = torch.cuda.memory_allocated(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
    started = perf_counter()
    with torch.inference_mode():
        for start in range(0, len(questions), batch_size):
            prompt_batch = prompts[start : start + batch_size]
            inputs = tokenizer(prompt_batch, padding=True, add_special_tokens=False, return_tensors="pt")
            inputs = inputs.to(model.device)
            generated = model.generate(**inputs, generation_config=generation)
            width = inputs["input_ids"].shape[1]
            token_lists = generated[:, width:].tolist()
            if len(token_lists) != len(prompt_batch) * group_size:
                raise RuntimeError("The model did not return the expected number of samples per prompt.")
            completions = []
            for token_ids in token_lists:
                end = next((i for i, token in enumerate(token_ids) if token == tokenizer.eos_token_id), len(token_ids))
                completions.append([token for token in token_ids[:end] if token != tokenizer.pad_token_id])
            texts = tokenizer.batch_decode(completions, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for offset in range(0, len(texts), group_size):
                rollouts.append((texts[offset : offset + group_size], completions[offset : offset + group_size]))
            del inputs, generated
    if cuda:
        torch.cuda.synchronize(model.device)
    seconds = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(model.device) if cuda else None
    generated_tokens = sum(len(tokens) for _, completions in rollouts for tokens in completions)
    return rollouts, {
        "sampled_group_size": group_size,
        "temperature": generation.temperature,
        "prompts": len(questions),
        "completions": len(questions) * group_size,
        "generation_seconds": seconds,
        "completions_per_second": len(questions) * group_size / seconds,
        "content_tokens_per_second": generated_tokens / seconds,
        "peak_cuda_allocated_bytes": peak,
        "extra_cuda_allocated_bytes": peak - initial_memory if cuda else None,
    }


def score_rollouts(questions, rollouts, temperature, group_sizes):
    """Score paired prefixes under the exact project baseline and binary reward functions."""
    samples, groups = [], []
    sampled_size = len(rollouts[0][0])
    for question, (completions, token_ids) in zip(questions, rollouts, strict=True):
        reference = [question.answer] * sampled_size
        baseline = baseline_reward(completions, reference)
        binary = correct_answer_rate(completions, reference)
        answers = [parse_final_answer(text) for text in completions]
        lengths = [len(tokens) for tokens in token_ids]
        question_fields = {
            "id": question.id, "expression": question.expression, "difficulty": question.difficulty,
            "answer": question.answer, "temperature": temperature, "sampled_group_size": sampled_size,
        }
        for index, (text, answer, length) in enumerate(zip(completions, answers, lengths, strict=True), start=1):
            samples.append({
                **question_fields, "sample_index": index, "completion": text, "parsed_answer": answer,
                "completion_tokens": length, "formatted": answer is not None, "correct": bool(binary[index - 1]),
                "baseline_reward": baseline[index - 1], "binary_reward": binary[index - 1],
            })
        for size in group_sizes:
            baseline_group = baseline[:size]
            binary_group = binary[:size]
            correct = int(sum(binary_group))
            formatted = sum(answer is not None for answer in answers[:size])
            groups.append({
                **question_fields, "group_size": size, "correct": correct, "formatted": formatted,
                "invalid": size - formatted, "pass_at_1": correct / size, "pass_at_k": bool(correct),
                "all_correct": correct == size, "all_incorrect": correct == 0,
                "format_compliance_rate": formatted / size, "mean_completion_tokens": fmean(lengths[:size]),
                "baseline_mean_reward": fmean(baseline_group), "baseline_reward_std": stdev(baseline_group),
                "baseline_informative": len(set(baseline_group)) > 1,
                "binary_mean_reward": fmean(binary_group), "binary_reward_std": stdev(binary_group),
                "binary_informative": len(set(binary_group)) > 1,
            })
    return samples, groups


def summarize(groups, profile):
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
            results.append({
                "temperature": profile["temperature"], "group_size": size, "difficulty": difficulty,
                "groups": len(subset), "pass_at_1": fmean(row["pass_at_1"] for row in subset),
                "pass_at_k": fmean(row["pass_at_k"] for row in subset),
                "all_correct_group_rate": fmean(row["all_correct"] for row in subset),
                "all_incorrect_group_rate": fmean(row["all_incorrect"] for row in subset),
                "format_compliance_rate": fmean(row["format_compliance_rate"] for row in subset),
                "mean_completion_tokens": fmean(row["mean_completion_tokens"] for row in subset),
                "baseline_mean_reward": fmean(row["baseline_mean_reward"] for row in subset),
                "baseline_mean_within_group_reward_std": fmean(row["baseline_reward_std"] for row in subset),
                "baseline_informative_group_rate": baseline_signal, "baseline_zero_advantage_group_rate": 1 - baseline_signal,
                "binary_mean_reward": fmean(row["binary_mean_reward"] for row in subset),
                "binary_mean_within_group_reward_std": fmean(row["binary_reward_std"] for row in subset),
                "binary_informative_group_rate": binary_signal, "binary_zero_advantage_group_rate": 1 - binary_signal,
                "profile_sampled_group_size": profile["sampled_group_size"],
            })
    return results


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-dev", action="store_true", help="Use the optimization portion of the training split only.")
    parser.add_argument("--independent-groups", action="store_true",
                        help="Sample and profile each group size separately instead of scoring paired prefixes.")
    args = parser.parse_args()

    group_sizes = sorted(set(args.group_sizes))
    temperatures = sorted(set(args.temperatures))
    if min(group_sizes) < 2 or args.batch_size < 1 or not 1 <= args.max_new_tokens <= MAX_NEW_TOKENS:
        parser.error(f"Group sizes must be at least two, batch size positive, and token limit in [1, {MAX_NEW_TOKENS}].")
    if not all(isfinite(temperature) and temperature > 0 for temperature in temperatures):
        parser.error("Temperatures must be finite and positive.")
    if not 0 < args.top_p <= 1 or not 0 <= args.seed < 2**32:
        parser.error("Top-p must be in (0, 1] and the seed in [0, 2**32).")
    if args.out_dir.exists():
        parser.error("Choose a new output directory.")

    frame = load_split(args.data_dir, "train")
    if args.exclude_dev:
        from data import split_development

        frame, _ = split_development(frame)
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
    prompts = [tokenizer.apply_chat_template(make_prompt(question.expression, template), tokenize=False,
                                             add_generation_prompt=True) for question in questions]
    all_samples, all_groups, profiles, summaries = [], [], [], []
    sampled_sizes = group_sizes if args.independent_groups else [max(group_sizes)]
    for temperature in temperatures:
        for size in sampled_sizes:
            sampling_seed = (args.seed + size) % 2**32 if args.independent_groups else args.seed
            set_seed(sampling_seed)
            # Match native TRL sampling defaults except the explicitly varied settings.
            generation = GenerationConfig(
                do_sample=True, num_beams=1, num_return_sequences=size, max_new_tokens=args.max_new_tokens,
                temperature=temperature, top_p=args.top_p, top_k=None, use_cache=True,
                pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            rollouts, profile = sample_rollouts(model, tokenizer, questions, prompts, generation, args.batch_size)
            profile["sampling_seed"] = sampling_seed
            samples, groups = score_rollouts(questions, rollouts, temperature, [size] if args.independent_groups else group_sizes)
            all_samples.extend(samples)
            all_groups.extend(groups)
            profiles.append(profile)
            summaries.extend(summarize(groups, profile))
            print(f"T={temperature:g}, sampled G={size}: {profile['completions']} completions in "
                  f"{profile['generation_seconds']:.1f}s", flush=True)

    metadata = {
        "model": MODEL_ID, "model_revision": model.config._commit_hash,
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "resolved_grpo_reward": config.get("grpo", {}).get("reward"),
        "device": torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else "CPU",
        "precision": str(model.dtype), "prompt_template": template, "seed": args.seed,
        "dataset": str((args.data_dir / "train.csv").resolve()), "excluded_development": args.exclude_dev,
        "per_difficulty": args.per_difficulty, "batch_size_prompts": args.batch_size,
        "group_sizes": group_sizes, "temperatures": temperatures, "top_p": args.top_p, "top_k": None,
        "max_new_tokens": args.max_new_tokens, "paired_prefixes": not args.independent_groups,
        "pass_at_1": "Mean individual correctness in each analyzed group.",
        "pass_at_k": "Observed fraction of prompt groups with at least one correct sample among k.",
        "informative_group": "At least two distinct reward values in the group for that reward function.",
        "performance": "Measured for the actual sampled group size, not its prefixes; includes tokenization and decoding.",
    }
    args.out_dir.mkdir(parents=True)
    write_csv(args.out_dir / "samples.csv", all_samples)
    write_csv(args.out_dir / "groups.csv", all_groups)
    write_csv(args.out_dir / "summary.csv", summaries)
    write_csv(args.out_dir / "performance.csv", profiles)
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote diagnostics to {args.out_dir}")


if __name__ == "__main__":
    main()
