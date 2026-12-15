"""Run a frozen-base, SFT, GRPO, or sequential experiment on one device."""

import argparse
import gc
import json
import os
import platform
import shutil
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import distributions, version
from math import ceil
from pathlib import Path
from time import perf_counter

from data import DATA_DIR, DEFAULT_PROMPT_TEMPLATE, load_split, split_development, training_dataset, validate_prompt_template
from research_data import SUPERVISIONS, research_dataset
from rewards import reward_functions


DEFAULTS = {
    "seed": 42,
    "precision": "auto",
    "model_revision": None,
    "prompt_template": DEFAULT_PROMPT_TEMPLATE,
    "eval_batch_size": 8,
    "train_eval_per_difficulty": 0,
    "research_only": False,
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
        "checkpoint_steps": None, "evaluate_checkpoints": True, "max_grad_norm": 1.0, "curriculum": None,
        "supervision": "final", "derived_subproblems": False,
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
        "checkpoint_steps": 40, "evaluate_checkpoints": True, "max_grad_norm": 1.0,
        "process_weight": 0.25,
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
    supervision = config["sft"]["supervision"]
    derived = config["sft"]["derived_subproblems"]
    if supervision not in SUPERVISIONS or type(derived) is not bool or type(config["research_only"]) is not bool:
        raise ValueError("Invalid supervision, derived_subproblems, or research_only setting")
    process = config["grpo"]["reward"] in {"process", "combined"}
    if (supervision != "final" or derived or process) and not config["research_only"]:
        raise ValueError("Structured supervision, subproblems, and process reward require research_only: true")
    stages = MODES[config["mode"]]
    if config["research_only"] and (
        ("sft" in stages and config["sft"]["curriculum"] not in (None, "steps_ascending"))
        or ("grpo" in stages and config["grpo"]["curriculum"] is not None)
    ):
        raise ValueError("Research data supports only the SFT steps_ascending curriculum")
    size = config["train_eval_per_difficulty"]
    if type(size) is not int or size < -1:
        raise ValueError("train_eval_per_difficulty must be -1 (all), 0 (off), or a positive integer")
    for stage in ("sft", "grpo"):
        if config[stage]["seed"] is None:
            config[stage]["seed"] = config["seed"]
        interval = config[stage]["checkpoint_steps"]
        if interval is not None and (type(interval) is not int or interval < 1):
            raise ValueError(f"{stage}.checkpoint_steps must be null or a positive integer")
        if type(config[stage]["evaluate_checkpoints"]) is not bool:
            raise ValueError(f"{stage}.evaluate_checkpoints must be a boolean")
    if smoke:
        config["sft"].update(max_steps=1, logging_steps=1, per_device_train_batch_size=1,
                             gradient_accumulation_steps=1, warmup_ratio=0)
        config["grpo"].update(max_steps=1, logging_steps=1, per_device_train_batch_size=1,
                              gradient_accumulation_steps=config["grpo"]["num_generations"],
                              generation_batch_size=None, steps_per_generation=None,
                              max_completion_length=min(16, config["grpo"]["max_completion_length"]),
                              num_iterations=1, warmup_ratio=0)
    return config


def write_json(path, values):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def copy_adapter(checkpoint, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        temporary = destination / f"{name}.tmp"
        shutil.copyfile(checkpoint / name, temporary)
        temporary.replace(destination / name)


def describe_lora(model, settings):
    from peft.utils.other import get_pattern_key

    adapter = model.active_adapter
    modules, matched_ranks, matched_alphas = {}, set(), set()
    for path, module in model.named_modules():
        if not hasattr(module, "lora_A") or adapter not in module.lora_A:
            continue
        peft_path = path.removeprefix("base_model.model.")
        rank_key = get_pattern_key(settings["rank_pattern"].keys(), peft_path)
        alpha_key = get_pattern_key(settings["alpha_pattern"].keys(), peft_path)
        rank, alpha = module.r[adapter], module.lora_alpha[adapter]
        if (rank != settings["rank_pattern"].get(rank_key, settings["r"])
                or alpha != settings["alpha_pattern"].get(alpha_key, settings["lora_alpha"])):
            raise ValueError(f"Saved adapter does not match LoRA configuration at {path}")
        matched_ranks.add(rank_key)
        matched_alphas.add(alpha_key)
        modules[path] = {
            "rank": rank, "alpha": alpha, "scale": module.scaling[adapter],
            "parameters": module.lora_A[adapter].weight.numel() + module.lora_B[adapter].weight.numel(),
        }
    unmatched = (settings["rank_pattern"].keys() - matched_ranks) | (settings["alpha_pattern"].keys() - matched_alphas)
    if unmatched:
        raise ValueError(f"LoRA rank or alpha patterns matched no adapted module: {sorted(unmatched)}")
    return modules


def grpo_reward_functions(config, reward, tokenizer, max_completion_length, process_weight):
    if not config["research_only"]:
        return reward_functions(reward)

    from process_reward import PROCESS_STYLES, make_process_rewards
    from rewards import correct_answer_rate, format_compliance_rate

    style = config["sft"]["supervision"]
    if style not in PROCESS_STYLES:
        return reward_functions(reward)
    process, combined = make_process_rewards(
        style, eos_token_id=tokenizer.eos_token_id, max_completion_length=max_completion_length,
        process_weight=process_weight,
    )
    objectives = {"binary": correct_answer_rate, "process": process, "combined": combined}
    if reward not in objectives:
        return reward_functions(reward)
    primary = objectives[reward]
    channels = (correct_answer_rate, format_compliance_rate, process, combined)
    return [primary, *(channel for channel in channels if channel is not primary)]


def run_stage(stage, model, tokenizer, config, data_dir, run_dir, smoke, development,
              evaluate_checkpoint, evaluation_name, train_frame, resume=None):
    import torch
    from transformers import TrainerCallback, TrainerState, set_seed
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    from model import check_trainable_parameters, is_lora_parameter
    from telemetry import (
        lora_gradient_norms, lora_update_norms, rollout_group_rewards, snapshot_lora_parameters, tracked_trainers,
    )

    class CheckGradients(TrainerCallback):
        checked = False

        def on_pre_optimizer_step(self, args, state, control, model, train_dataloader, **kwargs):
            if not self.checked:
                gradients = [name for name, parameter in model.named_parameters() if parameter.grad is not None]
                if not gradients or any(not is_lora_parameter(name) for name in gradients):
                    raise RuntimeError(f"{stage}: expected gradients on LoRA weights and no other weights")
                self.checked = True
            step = state.global_step + 1
            updates_per_epoch = ceil(len(train_dataloader) / args.gradient_accumulation_steps)
            if checkpoint_due(step, state.max_steps, step % updates_per_epoch == 0):
                trainer.latest_gradient_norms = lora_gradient_norms(model)

    stage_dir = run_dir / stage
    settings = config[stage].copy()
    curriculum = settings.pop("curriculum", None)
    reward = settings.pop("reward", None)
    evaluation_epochs = settings.pop("evaluate_epochs", [])
    checkpoint_steps = settings.pop("checkpoint_steps")
    evaluate_checkpoints = settings.pop("evaluate_checkpoints")
    process_weight = settings.pop("process_weight", None)
    settings.pop("supervision", None)
    settings.pop("derived_subproblems", None)
    stage_dir.mkdir(exist_ok=True)
    if config["research_only"]:
        from evaluate import MAX_NEW_TOKENS

        if stage == "grpo" and settings["max_completion_length"] > MAX_NEW_TOKENS:
            raise ValueError("Research rollout cap cannot exceed the 128-token generation budget")
        dataset = research_dataset(
            data_dir, stage, config["prompt_template"], development=development, limit=12 if smoke else None,
            supervision=config["sft"]["supervision"], derived=config["sft"]["derived_subproblems"],
            tokenizer=tokenizer, max_length=config["sft"]["max_length"], token_budget=MAX_NEW_TOKENS,
            audit_path=stage_dir / "training_traces.json",
            step_order_seed=settings["seed"] if curriculum == "steps_ascending" else None,
        )
    else:
        dataset = training_dataset(data_dir, stage, config["prompt_template"],
                                   limit=12 if smoke else None, curriculum=curriculum, development=development)
    history_path = stage_dir / "checkpoint_history.json"
    checkpoint_history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    if resume:
        checkpoint_history = [entry for entry in checkpoint_history if entry["step"] <= int(resume.name.split("-")[-1])]

    def checkpoint_due(step, total_steps, epoch_end):
        return (
            step == total_steps or (stage == "sft" and epoch_end)
            or bool(checkpoint_steps and step % checkpoint_steps == 0)
        )

    def record_checkpoint(path, state):
        logs = [log for log in state.log_history if "loss" in log]
        entry = {
            "step": state.global_step, "epoch": state.epoch,
            "adapter": path.relative_to(run_dir).as_posix(),
            "loss": logs[-1]["loss"] if logs else None,
            "learning_rate": logs[-1]["learning_rate"] if logs else None,
            "grad_norm": logs[-1].get("grad_norm") if logs else None,
            "clipped_gradient_norms": trainer.latest_gradient_norms,
            **trainer.experiment_counters,
        }
        epoch = round(state.epoch)
        legacy_eval = stage == "sft" and epoch in evaluation_epochs and abs(state.epoch - epoch) < 1e-6
        if evaluate_checkpoints or legacy_eval:
            evaluation = stage_dir / "checkpoint_evaluations" / f"step_{state.global_step}"
            devices = [model.device] if model.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                entry[evaluation_name] = evaluate_checkpoint(evaluation)
                if train_frame is not None:
                    entry["train"] = evaluate_checkpoint(evaluation / "train", train_frame)
                    entry["train_heldout_gap"] = {
                        "overall": entry["train"]["accuracy"] - entry[evaluation_name]["accuracy"],
                        **{
                            key: value - entry[evaluation_name]["accuracy_by_difficulty"][key]
                            for key, value in entry["train"]["accuracy_by_difficulty"].items()
                            if value is not None and entry[evaluation_name]["accuracy_by_difficulty"][key] is not None
                        },
                    }
            if legacy_eval:
                copy_adapter(path, stage_dir / f"epoch_{epoch}")
                shutil.copytree(evaluation, run_dir / f"{evaluation_name}_epoch_{epoch}", dirs_exist_ok=True)
        entry["lora_update"] = lora_update_norms(model, trainer.initial_lora, details=False)
        checkpoint_history.append(entry)
        write_json(history_path, checkpoint_history)

    class CheckpointCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            epoch_end = abs(state.epoch - round(state.epoch)) < 1e-6
            if checkpoint_due(state.global_step, state.max_steps, epoch_end):
                control.should_save = True
                control.should_log = True
            return control

        def on_save(self, args, state, control, **kwargs):
            path = stage_dir / f"checkpoint-{state.global_step}"
            trainer.save_experiment_state(path)
            record_checkpoint(path, state)

        def on_train_begin(self, args, state, control, **kwargs):
            if resume and not any(entry["step"] == state.global_step for entry in checkpoint_history):
                record_checkpoint(resume, state)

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
        "callbacks": [gradient_check, CheckpointCallback()],
    }
    # Reset RNG for each stage without reinitializing or reloading the policy.
    set_seed(settings["seed"])
    SFTTrainer, GRPOTrainer = tracked_trainers(SFTTrainer, GRPOTrainer)
    if stage == "sft":
        args = SFTConfig(**common, **settings, completion_only_loss=True)
        trainer = SFTTrainer(**trainer_inputs, args=args)
        trainer.steps_ascending = curriculum == "steps_ascending"
    else:
        functions = grpo_reward_functions(config, reward, tokenizer, settings["max_completion_length"], process_weight)
        diagnostics = rollout_group_rewards(settings["num_generations"], functions[0])
        args = GRPOConfig(**common, **settings,
                          reward_weights=[1.0] + [0.0] * (len(functions) + len(diagnostics) - 1),
                          shuffle_dataset=curriculum in (None, "medium_focus", "hard_focus", "medium_hard_focus"),
                          use_vllm=False,
                          remove_unused_columns=False)
        if len(dataset) < args.generation_batch_size // args.num_generations:
            raise ValueError("GRPO needs at least one full generation batch of training prompts")
        trainer = GRPOTrainer(**trainer_inputs, args=args, reward_funcs=functions + diagnostics)
        if config["research_only"]:
            trainer.rollout_audit_path = stage_dir / "rollouts.jsonl"
    if trainer.model is not model:
        raise RuntimeError("Trainer unexpectedly replaced the existing adapter")
    count = check_trainable_parameters(model, expect_adapter=True)
    write_json(stage_dir / "trainer_config.json", args.to_dict())
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer.initial_lora = snapshot_lora_parameters(model)
    trainer.latest_gradient_norms = {}
    if resume:
        trainer.load_experiment_state(resume)
        if stage == "grpo" and config["research_only"]:
            trainer.trim_rollout_audit()
    started = trainer.stage_started = perf_counter()
    prior_state = TrainerState.load_from_json(str(resume / "trainer_state.json")) if resume else None
    if prior_state and prior_state.global_step >= prior_state.max_steps:
        # Trainer does not short-circuit an already finished partial epoch. A
        # crash after saving the last step needs finalization, not more updates.
        trainer._load_from_checkpoint(str(resume))
        trainer.state = prior_state
        if not any(entry["step"] == prior_state.global_step for entry in checkpoint_history):
            record_checkpoint(resume, prior_state)
        trainer_metrics = {}
    else:
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        trainer_metrics = result.metrics
        if prior_state:
            # HF's train_loss divides this invocation's losses by the cumulative
            # step count. Keep per-step logs and report the resumed segment alone.
            trainer_metrics.pop("train_loss", None)
            trainer_metrics["resumed_segment_train_loss"] = (
                trainer._total_loss_scalar / (trainer.state.global_step - prior_state.global_step)
            )
    if (not gradient_check.checked and resume is None) or trainer.state.global_step == 0:
        raise RuntimeError(f"{stage} did not complete an optimizer step with LoRA gradients")
    elapsed = perf_counter() - started
    write_json(stage_dir / "history.json", trainer.state.log_history)
    scored = [entry for entry in checkpoint_history if evaluation_name in entry]
    best = max(scored, key=lambda entry: entry[evaluation_name]["accuracy"]) if scored else checkpoint_history[-1]
    copy_adapter(run_dir / best["adapter"], stage_dir / "best_adapter")
    copy_adapter(run_dir / checkpoint_history[-1]["adapter"], stage_dir / "final_adapter")
    summary = {
        **trainer_metrics, **trainer.experiment_counters,
        "training_seconds": trainer.prior_training_seconds + elapsed, "steps": trainer.state.global_step,
        "trainable_parameters": count, "gradient_check_passed": gradient_check.checked or resume is not None,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "best_checkpoint": best["adapter"], "best_checkpoint_step": best["step"],
        "best_checkpoint_metrics": best.get(evaluation_name),
        "final_checkpoint": checkpoint_history[-1]["adapter"],
    }
    summary.update(lora_update_norms(model, trainer.initial_lora))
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
    parser.add_argument("--resume-from-checkpoint", type=Path,
                        help="Restore the latest complete checkpoint in the original --output-dir.")
    cli = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Run directly on one process and one device.")

    import torch
    import yaml
    from transformers import set_seed

    from evaluate import evaluate_model, read_adapter_run_config
    from model import MODEL_ID, MODEL_REVISION, attach_adapter, check_trainable_parameters, load_model, resolve_precision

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
        if (prior.get("research_only") or source_config.get("research_only")) and not config["research_only"]:
            parser.error("A research-only checkpoint cannot initialize a competition run")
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
        config["lora"] = DEFAULTS["lora"] | source_config["lora"]
        config["sft"] = DEFAULTS["sft"] | source_config["sft"]
        stages = ("grpo",)
    config["model_revision"] = config["model_revision"] or MODEL_REVISION
    evaluation_name = "development" if cli.dev else "validation"
    train_frame = None
    if cli.dev:
        training_rows, validation = split_development(load_split(cli.data_dir, "train"))
    else:
        validation = load_split(cli.data_dir, "validation")
    if cli.smoke:
        validation = validation.groupby("difficulty", sort=False).head(2)
    sample_size = config["train_eval_per_difficulty"]
    if sample_size and stages:
        train_frame = training_rows if cli.dev else load_split(cli.data_dir, "train")
        if cli.smoke:
            train_frame = train_frame.iloc[:12]
        if sample_size > 0:
            indices = [
                index
                for _, rows in train_frame.groupby("difficulty")
                for index in rows.sample(n=min(sample_size, len(rows)), random_state=103).index
            ]
            train_frame = train_frame.loc[sorted(indices)]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = (cli.output_dir or Path("outputs") / f"{cli.config.stem}-{timestamp}").resolve()
    resume = cli.resume_from_checkpoint.resolve() if cli.resume_from_checkpoint else None
    metadata_path = run_dir / "metadata.json"
    metadata = {
        "experiment_id": run_dir.name,
        "status": "running", "model": MODEL_ID, "mode": config["mode"], "smoke": cli.smoke,
        "development": cli.dev, "evaluation_split": evaluation_name,
        "research_only": config["research_only"],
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
    if resume:
        stage = resume.parent.name
        if (not cli.output_dir or resume.parent.parent != run_dir or stage not in stages
                or not resume.name.removeprefix("checkpoint-").isdigit()
                or not resume.name.startswith("checkpoint-")):
            parser.error("Resume requires a checkpoint in a configured stage in the original --output-dir")
        latest = max(
            (path for path in resume.parent.glob("checkpoint-*")
             if (path / "experiment_state.pt").is_file()),
            key=lambda path: int(path.name.split("-")[-1]), default=None,
        )
        required = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json",
                    "optimizer.pt", "scheduler.pt", "rng_state.pth", "experiment_state.pt")
        if resume != latest or not all((resume / name).is_file() for name in required):
            parser.error("Resume requires the latest checkpoint with complete model, optimizer, scheduler and RNG state")
        prior = json.loads(metadata_path.read_text(encoding="utf-8"))
        if prior["status"] == "completed" or any(
            prior[key] != metadata[key] for key in (
                "mode", "smoke", "development", "warm_start_adapter", "data_sha256", "device", "packages"
            )
        ):
            parser.error("Resume requires the original incomplete run, source, environment, and data")
        if read_config(run_dir / "resolved_config.yaml", smoke=False) != config:
            parser.error("Resume requires the original resolved configuration and scheduler horizon")
        stage_index = stages.index(stage)
        if any(earlier not in prior["stages"] for earlier in stages[:stage_index]):
            parser.error("Cannot resume a later stage without all earlier stages completed")
        if any(
            path.is_file()
            for later in stages[stage_index + 1:]
            for path in (run_dir / later).glob("checkpoint-*/experiment_state.pt")
        ):
            parser.error("A later stage already exists; resume its latest complete checkpoint instead")
        stages = stages[stage_index:]
        metadata = prior
        metadata["status"] = "running"
        metadata.pop("error", None)
        metadata.setdefault("resumes", []).append(resume.relative_to(run_dir).as_posix())
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(cli.config, run_dir / "original_config.yaml")
    write_json(metadata_path, metadata)
    try:
        set_seed(config["seed"])
        start_adapter = resume or source
        model, tokenizer = load_model(config["precision"], start_adapter, trainable=start_adapter is not None,
                                      revision=config["model_revision"])
        config["model_revision"] = model.config._commit_hash or config["model_revision"]
        (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        if stages and start_adapter is None:
            model = attach_adapter(model, config["lora"])
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        metadata["trainable_parameters"] = check_trainable_parameters(model, expect_adapter=bool(stages))
        if stages:
            modules = describe_lora(model, config["lora"])
            if sum(item["parameters"] for item in modules.values()) != metadata["trainable_parameters"]:
                raise RuntimeError("LoRA module allocation does not match the actual trainable count")
            write_json(run_dir / "lora_modules.json", modules)
            metadata["lora_modules"] = "lora_modules.json"
        print(f"Trainable parameters: {metadata['trainable_parameters']:,}", flush=True)

        def evaluate_checkpoint(name, frame=validation):
            return evaluate_model(model, tokenizer, frame, output_dir=run_dir / name,
                                  prompt_template=config["prompt_template"], batch_size=config["eval_batch_size"])

        if source is not None and not resume:
            evaluate_checkpoint(f"{evaluation_name}_sft")
        for stage in stages:
            metadata["stages"][stage] = run_stage(stage, model, tokenizer, config, cli.data_dir, run_dir,
                                                   cli.smoke, cli.dev, evaluate_checkpoint, evaluation_name,
                                                   train_frame, resume)
            resume = None
            write_json(metadata_path, metadata)
            if stage == "sft" and "grpo" in stages:
                model.save_pretrained(run_dir / "sft_adapter", save_embedding_layers=False)
                evaluate_checkpoint(f"{evaluation_name}_sft")
        if stages:
            model.save_pretrained(run_dir / "final_adapter", save_embedding_layers=False)
            copy_adapter(run_dir / stages[-1] / "best_adapter", run_dir / "best_adapter")
        evaluate_checkpoint(evaluation_name)
        metadata["status"] = "completed"
        metadata["grpo_completed"] = "grpo" in metadata["stages"]
    except (Exception, KeyboardInterrupt) as error:
        metadata["status"] = "failed"
        metadata["error"] = str(error)
        raise
    finally:
        write_json(metadata_path, metadata)
    print(f"Experiment results: {run_dir}")


if __name__ == "__main__":
    main()
