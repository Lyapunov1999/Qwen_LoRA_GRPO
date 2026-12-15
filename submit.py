"""Generate a 600-row Kaggle CSV from a completed, non-smoke GRPO experiment."""

import argparse
import json
from pathlib import Path

from data import DATA_DIR, SPLIT_SIZES, load_split, load_submission_template
from evaluate import generate_predictions, read_adapter_run_config


def make_submission(template, predictions):
    """Join predictions in template order, retaining the template answer for invalid output."""
    import pandas as pd

    if list(template.columns) != ["id", "answer"] or len(template) != SPLIT_SIZES["test"]:
        raise ValueError("Submission template must have 600 rows and exactly the id,answer columns.")
    if template["id"].isna().any() or not template["id"].is_unique:
        raise ValueError("Submission template has duplicate or missing IDs.")
    if predictions["id"].isna().any() or not predictions["id"].is_unique:
        raise ValueError("Predictions have duplicate or missing IDs.")
    if set(predictions["id"]) != set(template["id"]):
        raise ValueError("Prediction IDs do not match the submission template.")

    by_id = predictions.set_index("id")["parsed_answer"]
    submission = template.copy()
    answers = []
    for question_id, fallback in template.itertuples(index=False, name=None):
        parsed = by_id[question_id]
        answer = int(fallback) if pd.isna(parsed) else parsed
        if not isinstance(answer, int) or isinstance(answer, bool):
            raise ValueError(f"Submission answer for {question_id} is not an integer.")
        answers.append(answer)
    submission["answer"] = pd.Series(answers, index=submission.index, dtype=object)
    return submission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, help="Defaults to submission.csv in the adapter's run directory.")
    parser.add_argument("--batch-size", type=int, help="Defaults to the recorded evaluation batch size, or 8.")
    args = parser.parse_args()

    adapter = args.adapter.resolve()
    metadata_path = adapter.parent / "metadata.json"
    config_path = adapter.parent / "resolved_config.yaml"
    if adapter.name != "final_adapter" or not metadata_path.is_file() or not config_path.is_file():
        parser.error("Use a final_adapter from a completed experiment with metadata and its resolved configuration.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config = read_adapter_run_config(adapter)
    batch_size = args.batch_size if args.batch_size is not None else config.get("eval_batch_size", 8)
    if (
        not isinstance(metadata, dict)
        or metadata.get("status") != "completed"
        or metadata.get("mode") not in {"grpo", "sft_grpo"}
        or metadata.get("mode") != config.get("mode")
        or metadata.get("grpo_completed") is not True
        or metadata.get("smoke") is not False
        or metadata.get("development", False)
    ):
        parser.error("The submission adapter must have completed GRPO outside smoke and development modes.")

    import torch

    from model import load_model

    frame = load_split(args.data_dir, "test")
    template = load_submission_template(args.data_dir, frame)
    model, tokenizer = load_model(
        config.get("precision", "auto"), adapter, revision=config.get("model_revision")
    )
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    predictions, inference_seconds = generate_predictions(
        model, tokenizer, frame, prompt_template=config["prompt_template"], batch_size=batch_size
    )
    submission = make_submission(template, predictions)
    output = args.output or adapter.parent / "submission.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False)
    predictions.to_csv(output.with_name(f"{output.stem}_predictions.csv"), index=False)
    invalid = int(predictions["parsed_answer"].isna().sum())
    print(f"Wrote {len(submission)} predictions to {output} in {inference_seconds:.1f}s ({invalid} invalid).")


if __name__ == "__main__":
    main()
