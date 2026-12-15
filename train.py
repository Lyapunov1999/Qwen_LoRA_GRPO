"""Run a frozen-base, SFT, GRPO, or sequential experiment on one device."""

import argparse
import gc
import json
import os
import platform
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import distributions, version
from pathlib import Path
from time import perf_counter

from data import DATA_DIR, DEFAULT_PROMPT_TEMPLATE, load_split, split_development, training_dataset, validate_prompt_template
from rewards import reward_functions, reward_weights


DEFAULTS = {
    "seed": 42,
    "precision": "auto",
    "model_revision": None,
    "prompt_template": DEFAULT_PROMPT_TEMPLATE,
    "eval_batch_size": 8,
    "lora": {
        "r": 8, "lora_alpha": 16, "lora_dropout": 0.0,
        "target_modules": ["q_proj", "v_proj"], "bias": "none", "rank_pattern": {}, "alpha_pattern": {},
    },
    "sft": {
        "learning_rate": 1e-4, "num_train_epochs": 1, "max_steps": -1,
        "per_device_train_batch_size": 4, "gradient_accumulation_steps": 4,
        "max_length": 256, "weight_decay": 0.0, "warmup_ratio": 0.03,
        "lr_scheduler_type": "cosine", "logging_steps": 10,
        "gradient_checkpointing": False, "seed": None, "evaluate_epochs": [],
    },
    "grpo": {
        "learning_rate": 5e-6, "num_train_epochs": 1, "max_steps": -1,
        "per_device_train_batch_size": 2, "gradient_accumulation_steps": 8,
        "num_generations": 4, "max_completion_length": 64, "max_prompt_length": 256,
        "temperature": 0.9, "top_p": 1.0, "beta": 0.04, "epsilon": 0.2,
        "num_iterations": 1, "scale_rewards": "group", "loss_type": "grpo",
        "warmup_ratio": 0.03, "lr_scheduler_type": "cosine", "weight_decay": 0.0,
        "logging_steps": 10, "gradient_checkpointing": False, "seed": None,
        "steps_per_generation": None, "generation_batch_size": None,
        "reward": "baseline", "curriculum": None, "top_k": None, "epsilon_high": None,
    },
}
MODES = {"base": (), "sft": ("sft",), "grpo": ("grpo",), "sft_grpo": ("sft", "grpo")}


def read_config(path, smoke):
    import yaml

    file_config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(file_config, dict) or file_config.get("mode") not in MODES:
        raise ValueError(f"Config must set mode to one of: {', '.join(MODES)}")
    if unknown := file_config.keys() - DEFAULTS.keys() - {"mode"}:
        raise ValueError(f"Unknown config settings: {sorted(unknown)}")
    config = DEFAULTS | file_config
    for section in ("lora", "sft", "grpo"):
        custom = file_config.get(section, {})
        if not isinstance(custom, dict) or custom.keys() - DEFAULTS[section].keys():
            raise ValueError(f"{section} must contain only supported settings: {sorted(DEFAULTS[section])}")
        config[section] = DEFAULTS[section] | custom
    if not isinstance(config["prompt_template"], str):
        raise ValueError("prompt_template must be a string")
    validate_prompt_template(config["prompt_template"])
    for stage in ("sft", "grpo"):
        if config[stage]["seed"] is None:
            config[stage]["seed"] = config["seed"]
    if smoke:
        config["sft"].update(max_steps=1, logging_steps=1, per_device_train_batch_size=1,
                             gradient_accumulation_steps=1, warmup_ratio=0)
        config["grpo"].update(max_steps=1, logging_steps=1, per_device_train_batch_size=1,
                              gradient_accumulation_steps=config["grpo"]["num_generations"],
                              generation_batch_size=None, steps_per_generation=None,
                              max_completion_length=min(16, config["grpo"]["max_completion_length"]),
                              num_iterations=1, warmup_ratio=0)
    return config


def run_stage(stage, model, tokenizer, config, data_dir, run_dir, smoke, development, evaluate_epoch):
    import torch
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    from model import check_trainable_parameters, is_lora_parameter
    from telemetry import lora_update_norms, rollout_group_rewards, snapshot_lora_parameters

    class CheckGradients(TrainerCallback):
        checked = False

        def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
            if self.checked:
                return
            gradients = [name for name, parameter in model.named_parameters() if parameter.grad is not None]
            if not gradients or any(not is_lora_parameter(name) for name in gradients):
                raise RuntimeError(f"{stage}: expected gradients on LoRA weights and no other weights")
            self.checked = True

    class EvaluateEpoch(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            epoch = round(state.epoch)
            if epoch in evaluation_epochs and abs(state.epoch - epoch) < 1e-6:
                evaluate_epoch(epoch)

    stage_dir = run_dir / stage
    settings = config[stage].copy()
    curriculum = settings.pop("curriculum", None)
    reward = settings.pop("reward", None)
    evaluation_epochs = settings.pop("evaluate_epochs", [])
    dataset = training_dataset(data_dir, stage, config["prompt_template"],
                               limit=12 if smoke else None, curriculum=curriculum, development=development)
    gradient_check = CheckGradients()
    precision = config["precision"]
    common = {
        "output_dir": str(stage_dir), "eval_strategy": "no", "save_strategy": "no",
        "report_to": "none", "optim": "adamw_torch", "logging_first_step": True,
        "bf16": precision == "bf16", "fp16": precision == "fp16",
        "use_cpu": not torch.cuda.is_available(),
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
    }
    trainer_inputs = {
        "model": model, "processing_class": tokenizer, "train_dataset": dataset,
        "callbacks": [gradient_check, EvaluateEpoch()] if evaluation_epochs and not smoke else [gradient_check],
    }
    # Reset RNG for each stage without reinitializing or reloading the policy.
    set_seed(settings["seed"])
    if stage == "sft":
        args = SFTConfig(**common, **settings, completion_only_loss=True)
        trainer = SFTTrainer(**trainer_inputs, args=args)
    else:
        functions = reward_functions(reward)
        diagnostics = rollout_group_rewards(settings["num_generations"], functions[0])
        args = GRPOConfig(**common, **settings,
                          reward_weights=reward_weights(reward) + [0.0] * len(diagnostics),
                          shuffle_dataset=curriculum in (None, "medium_focus", "hard_focus"), use_vllm=False,
                          remove_unused_columns=False)
        if len(dataset) < args.generation_batch_size // args.num_generations:
            raise ValueError("GRPO needs at least one full generation batch of training prompts")
        trainer = GRPOTrainer(**trainer_inputs, args=args, reward_funcs=functions + diagnostics)
    if trainer.model is not model:
        raise RuntimeError("Trainer unexpectedly replaced the existing adapter")
    count = check_trainable_parameters(model, expect_adapter=True)
    stage_dir.mkdir(exist_ok=True)
    # Keep JSON rather than Trainer state so analysis never needs optimizer state.
    with (stage_dir / "trainer_config.json").open("w", encoding="utf-8") as handle:
        json.dump(args.to_dict(), handle, indent=2)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    before = snapshot_lora_parameters(model)
    started = perf_counter()
    result = trainer.train()
    if not gradient_check.checked or result.global_step == 0:
        raise RuntimeError(f"{stage} did not complete an optimizer step with LoRA gradients")
    elapsed = perf_counter() - started
    with (stage_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(trainer.state.log_history, handle, indent=2)
    summary = {
        **result.metrics, "training_seconds": elapsed, "steps": result.global_step,
        "trainable_parameters": count, "gradient_check_passed": gradient_check.checked,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
    }
    summary.update(lora_update_norms(model, before))
    trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
    trainer.accelerator.free_memory()
    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, help="New directory for this experiment.")
    parser.add_argument("--smoke", action="store_true", help="One step per stage and two validation rows per difficulty.")
    parser.add_argument("--dev", action="store_true", help="Screen on 120 held-out training rows instead of validation.")
    parser.add_argument("--warm-start-adapter", type=Path, help="Start sft_grpo at GRPO from a completed SFT-only checkpoint.")
    cli = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Run directly on one process and one device.")

    import torch
    import yaml
    from transformers import set_seed

    from evaluate import evaluate_model, read_adapter_run_config
    from model import MODEL_ID, attach_adapter, check_trainable_parameters, load_model, resolve_precision

    config = read_config(cli.config, cli.smoke)
    config["precision"] = resolve_precision(config["precision"])
    stages = MODES[config["mode"]]
    source = None
    if cli.warm_start_adapter:
        if config["mode"] != "sft_grpo":
            parser.error("--warm-start-adapter requires mode: sft_grpo")
        source = cli.warm_start_adapter.resolve()
        source_config = read_adapter_run_config(source)
        source_metadata = next(
            (parent / "metadata.json" for parent in source.parents if (parent / "metadata.json").is_file()),
            None,
        )
        if source_metadata is None:
            parser.error("Warm start requires a checkpoint with experiment metadata")
        prior = json.loads(source_metadata.read_text(encoding="utf-8"))
        if (
            prior.get("mode") != "sft" or prior.get("status") != "completed"
            or prior.get("smoke") or bool(prior.get("development")) != cli.dev
            or source_config["prompt_template"] != config["prompt_template"]
        ):
            parser.error("Warm start requires completed SFT with the same prompt and development setting")
        if config["model_revision"] not in (None, source_config["model_revision"]):
            parser.error("Warm start must use the same pretrained model revision")
        with (cli.data_dir / "train.csv").open("rb") as handle:
            if prior.get("data_sha256", {}).get("train") != file_digest(handle, "sha256").hexdigest():
                parser.error("Warm start must use the same supplied training CSV")
        config["model_revision"] = source_config["model_revision"]
        config["lora"] = source_config["lora"]
        config["sft"] = source_config["sft"]
        stages = ("grpo",)
    evaluation_name = "development" if cli.dev else "validation"
    if cli.dev:
        _, validation = split_development(load_split(cli.data_dir, "train"))
    else:
        validation = load_split(cli.data_dir, "validation")
    if cli.smoke:
        validation = validation.groupby("difficulty", sort=False).head(2)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = cli.output_dir or Path("outputs") / f"{cli.config.stem}-{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata_path = run_dir / "metadata.json"
    metadata = {
        "status": "running", "model": MODEL_ID, "mode": config["mode"], "smoke": cli.smoke,
        "development": cli.dev, "evaluation_split": evaluation_name,
        "warm_start_adapter": str(source) if source else None,
        "grpo_completed": False, "stages": {}, "python": platform.python_version(),
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
        "cuda": torch.version.cuda, "data_dir": str(cli.data_dir.resolve()),
        "reference_policy": (
            "frozen base with LoRA disabled" if "grpo" in stages and config["grpo"]["beta"]
            else "no KL reference evaluated"
        ),
    }
    metadata["data_sha256"] = {}
    for split in (("train",) if cli.dev else ("train", "validation") if stages else ("validation",)):
        with (cli.data_dir / f"{split}.csv").open("rb") as handle:
            metadata["data_sha256"][split] = file_digest(handle, "sha256").hexdigest()
    packages = sorted({package.metadata["Name"].lower() for package in distributions() if package.metadata["Name"]})
    metadata["packages"] = {name: version(name) for name in packages}
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    try:
        set_seed(config["seed"])
        model, tokenizer = load_model(config["precision"], source, trainable=source is not None,
                                      revision=config["model_revision"])
        config["model_revision"] = model.config._commit_hash or config["model_revision"]
        (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        if stages and source is None:
            model = attach_adapter(model, config["lora"])
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        metadata["trainable_parameters"] = check_trainable_parameters(model, expect_adapter=bool(stages))
        print(f"Trainable parameters: {metadata['trainable_parameters']:,}", flush=True)

        def evaluate_checkpoint(name):
            return evaluate_model(model, tokenizer, validation, output_dir=run_dir / name,
                                  prompt_template=config["prompt_template"], batch_size=config["eval_batch_size"])

        def evaluate_epoch(epoch):
            model.save_pretrained(run_dir / "sft" / f"epoch_{epoch}", save_embedding_layers=False)
            evaluate_checkpoint(f"{evaluation_name}_epoch_{epoch}")

        if source is not None:
            evaluate_checkpoint(f"{evaluation_name}_sft")
        for stage in stages:
            metadata["stages"][stage] = run_stage(stage, model, tokenizer, config, cli.data_dir, run_dir,
                                                   cli.smoke, cli.dev, evaluate_epoch)
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            if stage == "sft" and "grpo" in stages:
                model.save_pretrained(run_dir / "sft_adapter", save_embedding_layers=False)
                evaluate_checkpoint(f"{evaluation_name}_sft")
        if stages:
            model.save_pretrained(run_dir / "final_adapter", save_embedding_layers=False)
        evaluate_checkpoint(evaluation_name)
        metadata["status"] = "completed"
        metadata["grpo_completed"] = "grpo" in stages
    except (Exception, KeyboardInterrupt) as error:
        metadata["status"] = "failed"
        metadata["error"] = str(error)
        raise
    finally:
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Experiment results: {run_dir}")


if __name__ == "__main__":
    main()
