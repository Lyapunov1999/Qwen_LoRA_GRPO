"""Launch a controlled, submission-ineligible round-four arithmetic study."""

import argparse
from pathlib import Path
import subprocess
import sys

import yaml

from arithmetic_traces import SUPERVISIONS, research_prompt_template
from data import DEFAULT_PROMPT_TEMPLATE
from evaluate import read_adapter_run_config


ROOT = Path(__file__).resolve().parent
ROUND = ROOT / "outputs" / "round4"


def round4_config(args):
    config = {
        "mode": "sft" if args.stage == "sft" else "sft_grpo",
        "seed": args.seed,
        "research_only": True,
        "prompt_template": (
            DEFAULT_PROMPT_TEMPLATE if args.original_prompt else research_prompt_template("steps")
        ),
        "eval_batch_size": 32,
        "train_eval_per_difficulty": 24 if not args.full else 0,
        "lora": {"r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"]},
        "sft": {
            "num_train_epochs": args.epochs,
            "max_steps": args.max_steps if args.stage == "sft" and args.max_steps else -1,
            "learning_rate": 0.0001,
            "per_device_train_batch_size": 16,
            "gradient_accumulation_steps": 1,
            "lr_scheduler_type": "constant_with_warmup",
            "warmup_ratio": 0.02,
            "checkpoint_steps": 105 if args.derived and args.max_steps else None,
            "evaluate_checkpoints": not args.full,
            "supervision": args.supervision,
            "derived_subproblems": args.derived,
            "curriculum": "steps_ascending" if args.steps_ascending else None,
        },
        "grpo": {
            "max_steps": args.max_steps or 120,
            "checkpoint_steps": 40,
            "per_device_train_batch_size": 16,
            "gradient_accumulation_steps": 2,
            "num_generations": 8,
            "max_completion_length": 64,
            "temperature": 1.0,
            "top_p": 0.95,
            "learning_rate": 0.00001,
            "beta": 0.0,
            "scale_rewards": "group",
            "loss_type": "dapo",
            "lr_scheduler_type": "constant_with_warmup",
            "warmup_ratio": 2.75 / (args.max_steps or 120),
            "reward": args.reward,
            "evaluate_checkpoints": not args.full,
        },
    }
    if args.warm:
        config["prompt_template"] = read_adapter_run_config(args.warm)["prompt_template"]
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="New experiment name under outputs/round4.")
    parser.add_argument("--stage", choices=("sft", "grpo"), required=True)
    parser.add_argument("--supervision", choices=SUPERVISIONS, default="final")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--derived", action="store_true", help="Mix proper atomic training-only subproblems into SFT.")
    parser.add_argument("--steps-ascending", action="store_true",
                        help="Visit single-operation rows before two-operation rows in each SFT epoch.")
    parser.add_argument("--original-prompt", action="store_true", help="Use the original prompt in a final-only control.")
    parser.add_argument("--warm", type=Path, help="Completed SFT adapter for GRPO initialization.")
    parser.add_argument("--reward", choices=("binary", "process", "combined"), default="binary")
    parser.add_argument("--full", action="store_true",
                        help="Train on all supplied training rows and score formal validation for research only.")
    args = parser.parse_args()
    if not args.name.replace("-", "").replace("_", "").isalnum() or args.epochs < 1 or (
        args.max_steps is not None and args.max_steps < 1
    ):
        parser.error("Provide a safe experiment name and positive training length.")
    if (args.stage == "grpo") != bool(args.warm) or ((args.derived or args.steps_ascending) and args.stage != "sft"):
        parser.error("Pass --warm for GRPO only, and --derived or --steps-ascending for SFT only.")
    target = ROUND / args.name
    if target.exists():
        parser.error(f"Experiment already exists: {target}")
    settings = ROUND / "launch_configs" / f"{args.name}.yaml"
    settings.parent.mkdir(parents=True, exist_ok=True)
    with settings.open("x", encoding="utf-8") as handle:
        yaml.safe_dump(round4_config(args), handle, sort_keys=False)
    command = [
        sys.executable, "-u", str(ROOT / "train.py"), "--config", str(settings), "--output-dir", str(target),
    ]
    if not args.full:
        command.append("--dev")
    if args.warm:
        command.extend(("--warm-start-adapter", str(args.warm.resolve())))
    print(subprocess.list2cmdline(command), flush=True)
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
