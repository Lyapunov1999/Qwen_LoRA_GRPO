"""Evaluate the frozen model or a saved adapter by greedy generation."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

from data import (
    DATA_DIR,
    DEFAULT_PROMPT_TEMPLATE,
    DIFFICULTIES,
    load_split,
    make_prompt,
    parse_final_answer,
    split_development,
)


MAX_NEW_TOKENS = 128


def generate_predictions(model, tokenizer, frame, *, prompt_template=None, batch_size=8):
    """Generate one greedy completion per row, excluding prompt/padding from decoding."""
    import pandas as pd
    import torch

    if batch_size < 1 or frame.empty:
        raise ValueError("Batch size and number of examples must both be positive.")

    template = DEFAULT_PROMPT_TEMPLATE if prompt_template is None else prompt_template
    generation = deepcopy(model.generation_config)
    generation.do_sample = False
    generation.num_beams = 1
    generation.num_return_sequences = 1
    generation.max_new_tokens = MAX_NEW_TOKENS
    generation.temperature = 1.0
    generation.top_p = 1.0
    generation.top_k = 50
    generation.return_dict_in_generate = False
    generation.use_cache = True

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise ValueError("The tokenizer must define a padding token for batched evaluation.")
    generation.pad_token_id = pad_token_id
    eos_token_ids = generation.eos_token_id
    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    stop_ids = set(eos_token_ids or ()) | {pad_token_id}

    predictions = []
    expressions = frame["expression"].tolist()
    was_training = model.training
    previous_padding_side = tokenizer.padding_side
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    started = perf_counter()
    try:
        model.eval()
        tokenizer.padding_side = "left"
        with torch.inference_mode():
            for start in range(0, len(expressions), batch_size):
                prompts = [
                    tokenizer.apply_chat_template(
                        make_prompt(expression, template), tokenize=False, add_generation_prompt=True
                    )
                    for expression in expressions[start : start + batch_size]
                ]
                inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
                inputs = inputs.to(model.device)
                sequences = model.generate(**inputs, generation_config=generation)
                prompt_width = inputs["input_ids"].shape[1]
                completion_ids = []
                truncated = []
                for token_ids in sequences[:, prompt_width:].tolist():
                    length = next((i for i, token in enumerate(token_ids) if token in stop_ids), len(token_ids))
                    completion_ids.append(token_ids[:length])
                    truncated.append(length == MAX_NEW_TOKENS)
                completions = tokenizer.batch_decode(
                    completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                for token_ids, completion, cut_off in zip(completion_ids, completions, truncated, strict=True):
                    predictions.append((completion, parse_final_answer(completion), len(token_ids), cut_off))
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        duration = perf_counter() - started
    finally:
        model.train(was_training)
        tokenizer.padding_side = previous_padding_side

    results = frame.reset_index(drop=True).copy()
    completions, answers, lengths, truncated = zip(*predictions, strict=True)
    results["completion"] = completions
    # An outlandishly large integer is still a syntactically valid answer; don't round it to a float.
    results["parsed_answer"] = pd.Series(answers, dtype=object)
    results["completion_tokens"] = lengths
    results["truncated"] = truncated
    if "answer" in results:
        results["correct"] = [actual == expected for actual, expected in zip(answers, results["answer"], strict=True)]
    return results, duration


def evaluate_model(model, tokenizer, frame, *, output_dir, prompt_template=None, batch_size=8):
    """Score labeled rows and save metrics, all predictions, and examples of both outcomes."""
    if "answer" not in frame:
        raise ValueError("Evaluation requires labeled examples.")
    results, duration = generate_predictions(
        model, tokenizer, frame, prompt_template=prompt_template, batch_size=batch_size
    )
    accuracy_by_difficulty = results.groupby("difficulty")["correct"].mean()
    invalid = int(results["parsed_answer"].isna().sum())
    tokens = results["completion_tokens"]
    correct = int(results["correct"].sum())
    metrics = {
        "examples": len(results),
        "accuracy": float(results["correct"].mean()),
        "accuracy_by_difficulty": {
            name: float(accuracy_by_difficulty[name]) if name in accuracy_by_difficulty else None
            for name in DIFFICULTIES
        },
        "format_compliance_rate": 1 - invalid / len(results),
        "average_completion_tokens": float(tokens.mean()),
        "completion_token_quantiles": {f"p{p}": float(tokens.quantile(p / 100)) for p in (50, 90, 95, 99)},
        "truncation_rate": float(results["truncated"].mean()),
        "completion_tokens_per_correct": float(tokens.sum()) / correct if correct else None,
        "invalid_predictions": invalid,
        "inference_seconds": duration,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "predictions.csv", index=False)
    results.groupby(["difficulty", "correct"], sort=False).head(2).to_csv(
        output_dir / "representative_predictions.csv", index=False
    )
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def read_adapter_run_config(adapter):
    """Recover the fixed prompt and model settings saved with an experiment."""
    import yaml

    adapter = Path(adapter)
    if not (adapter / "adapter_config.json").is_file():
        raise ValueError(f"No saved PEFT adapter in {adapter}.")
    for directory in adapter.parents:
        config_path = directory / "resolved_config.yaml"
        if config_path.is_file():
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if not isinstance(config, dict) or "prompt_template" not in config:
                raise ValueError(f"Missing recorded prompt configuration in {config_path}.")
            return config
    raise ValueError(f"No resolved_config.yaml found for {adapter}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base-model", action="store_true")
    source.add_argument("--adapter", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--split", choices=("train", "train_fit", "development", "validation"), default="validation",
        help="train_fit excludes the fixed development holdout; test is not scored.",
    )
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--batch-size", type=int, help="Defaults to the recorded evaluation batch size, or 8.")
    args = parser.parse_args()

    import torch

    from model import load_model

    csv_split = "validation" if args.split == "validation" else "train"
    frame = load_split(args.data_dir, csv_split)
    if args.split in {"train_fit", "development"}:
        fit, development = split_development(frame)
        frame = fit if args.split == "train_fit" else development
    config = read_adapter_run_config(args.adapter) if args.adapter else {}
    batch_size = args.batch_size if args.batch_size is not None else config.get("eval_batch_size", 8)
    model, tokenizer = load_model(
        config.get("precision", "auto"), args.adapter, revision=config.get("model_revision")
    )
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    default_out = args.adapter.parent / f"{args.adapter.name}_evaluation" if args.adapter else Path("outputs/base_eval")
    if args.split != "validation":
        default_out = default_out.with_name(f"{default_out.name}_{args.split}")
    metrics = evaluate_model(
        model,
        tokenizer,
        frame,
        output_dir=args.out_dir or default_out,
        prompt_template=config.get("prompt_template"),
        batch_size=batch_size,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
