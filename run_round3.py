"""Materialize a one-factor round-3 experiment and run the existing trainer."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Unique experiment name inside outputs/round3.")
    parser.add_argument("--stage", choices=("sft", "grpo"), required=True)
    parser.add_argument("--formal", action="store_true", help="Use all 1,800 rows and evaluate on validation at the end.")
    parser.add_argument("--warm-start-adapter", type=Path)
    parser.add_argument("--rank", type=int, choices=(8, 10, 12, 13, 14))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a stage setting; use a dotted section path for top-level or LoRA changes.")
    args = parser.parse_args()
    if not args.name or not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Use letters, digits, hyphens or underscores for the name.")
    if (args.stage == "grpo") != bool(args.warm_start_adapter):
        parser.error("Pass an SFT warm start for GRPO only.")
    if args.rank is not None and args.stage != "sft":
        parser.error("GRPO inherits its rank from the SFT adapter.")

    config = yaml.safe_load((ROOT / "configs" / "round3" / f"{args.stage}.yaml").read_text(encoding="utf-8"))
    config["seed"] = args.seed
    if args.rank is not None:
        config["lora"].update(r=args.rank, lora_alpha=2 * args.rank)
    for override in args.set:
        key, separator, value = override.partition("=")
        if not separator or not key:
            parser.error(f"Expected KEY=VALUE, got {override!r}")
        section, dot, setting = key.partition(".")
        if not dot:
            section, setting = args.stage, section
        target = config if section == "run" else config.get(section)
        if not isinstance(target, dict) or not setting:
            parser.error(f"Unknown configuration section in {key!r}")
        target[setting] = yaml.safe_load(value)
    if args.formal:
        config[args.stage]["evaluate_checkpoints"] = False

    root = ROOT / "outputs" / "round3"
    run = root / args.name
    if run.exists():
        parser.error(f"Experiment already exists: {run}")
    configs = root / "launch_configs"
    configs.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    config_path = configs / f"{args.name}-{timestamp}.yaml"
    with config_path.open("x", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    command = [sys.executable, "-u", str(ROOT / "train.py"), "--config", str(config_path), "--output-dir", str(run)]
    if not args.formal:
        command.append("--dev")
    if args.warm_start_adapter:
        command += ["--warm-start-adapter", str(args.warm_start_adapter.resolve())]
    print(subprocess.list2cmdline(command), flush=True)
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
