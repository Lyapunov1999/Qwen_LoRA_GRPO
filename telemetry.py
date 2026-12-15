"""Measure rollout-group outcomes and adapter updates without changing training."""

from collections import defaultdict
import json
from math import isfinite, sqrt
from time import perf_counter

from rewards import correct_answer_rate


def rollout_group_rewards(num_generations, optimization_reward):
    """Return zero-weight metrics for the pinned TRL single-device group ordering.

    TRL repeats each prompt consecutively and calls rewards before shuffling the
    rollout. Replicating each group indicator across its G completions makes
    TRL's native per-reward mean equal to the fraction of matching groups.
    """
    if num_generations < 2:
        raise ValueError("Group telemetry requires at least two generations per prompt")

    def metric(name, scorer, condition):
        def measure(prompts, completions, answer, **kwargs):
            scores = scorer(prompts=prompts, completions=completions, answer=answer, **kwargs)
            if len(prompts) != len(scores) or len(scores) % num_generations:
                raise ValueError("Rollout telemetry requires consecutive, complete prompt groups")
            values = []
            for start in range(0, len(scores), num_generations):
                stop = start + num_generations
                if any(prompt != prompts[start] for prompt in prompts[start + 1 : stop]):
                    raise ValueError("Rollout telemetry received a group containing different prompts")
                values.extend([float(condition(scores[start:stop]))] * num_generations)
            return values

        measure.__name__ = name
        return measure

    def mixed(scores):
        return min(scores) != max(scores)

    return [
        metric("all_correct_group_rate", correct_answer_rate, all),
        metric("all_incorrect_group_rate", correct_answer_rate, lambda scores: not any(scores)),
        metric("mixed_correctness_group_rate", correct_answer_rate, mixed),
        metric("informative_group_rate", optimization_reward, mixed),
        metric("zero_advantage_group_rate", optimization_reward, lambda scores: not mixed(scores)),
    ]


def snapshot_lora_parameters(model):
    """Copy only trainable adapter tensors off-device; keep no optimizer state."""
    from model import is_lora_parameter

    return {
        name: parameter.detach().to(device="cpu", copy=True)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and is_lora_parameter(name)
    }


def lora_gradient_norms(model):
    """Summarize gradients sent to the optimizer, after Trainer clipping."""
    import torch

    gradients = [
        (name, parameter.grad.detach().float().square().sum())
        for name, parameter in model.named_parameters() if parameter.grad is not None
    ]
    if not gradients:
        return {}
    squared_norms = torch.stack([value for _, value in gradients]).tolist()
    by_group = defaultdict(float)
    for (name, _), value in zip(gradients, squared_norms, strict=True):
        module = name.split(".lora_")[0]
        projection = module.rsplit(".", 1)[-1]
        layer = module.split(".layers.")[1].split(".")[0]
        for key in (f"layer:{layer}", f"projection:{projection}", module):
            by_group[key] += value
    return {key: sqrt(value) for key, value in by_group.items()}


def _norm_summary(before_squared, after_squared, update_squared):
    if not all(isfinite(value) for value in (before_squared, after_squared, update_squared)):
        raise RuntimeError("Cannot measure a non-finite LoRA parameter update")
    previous_norm = sqrt(max(before_squared, 0.0))
    update_norm = sqrt(max(update_squared, 0.0))
    return {
        "lora_parameter_l2_before": previous_norm,
        "lora_parameter_l2_after": sqrt(max(after_squared, 0.0)),
        "lora_update_l2": update_norm,
        "lora_update_relative_l2": update_norm / previous_norm if previous_norm else None,
    }


def _effective_inner(a_left, b_left, a_right, b_right):
    # <B_l A_l, B_r A_r> without materializing the full projection matrices.
    return ((b_left.T @ b_right) * (a_left @ a_right.T)).sum().item()


def lora_update_norms(model, before, *, details=True):
    """Report the L2 distance from the same adapter's pre-stage weights."""
    import torch

    if not before:
        raise ValueError("Cannot measure an update without any LoRA weights")
    after = snapshot_lora_parameters(model)
    if after.keys() != before.keys():
        raise ValueError("The trainable LoRA weights changed during the stage")

    before_squared = after_squared = update_squared = 0.0
    changed_tensors = 0
    breakdown = defaultdict(lambda: [0.0, 0.0, 0.0])
    effective = defaultdict(lambda: [0.0, 0.0, 0.0])
    for name, old_weights in before.items():
        previous = old_weights.to(torch.float64)
        current = after[name].to(torch.float64)
        delta_squared = (current - previous).square().sum().item()
        old_squared = previous.square().sum().item()
        new_squared = current.square().sum().item()
        before_squared += old_squared
        after_squared += new_squared
        update_squared += delta_squared
        changed_tensors += int(delta_squared > 0)
        if not details:
            continue
        module_name = name.split(".lora_")[0]
        projection = module_name.split(".")[-1]
        layer = module_name.split(".layers.")[1].split(".")[0]
        keys = (f"layer:{layer}", f"projection:{projection}", module_name)
        for key in keys:
            for i, value in enumerate((old_squared, new_squared, delta_squared)):
                breakdown[key][i] += value
        if ".lora_A." not in name:
            continue
        partner = name.replace(".lora_A.", ".lora_B.")
        adapter = name.split(".lora_A.")[1].split(".")[0]
        scale_squared = model.get_submodule(module_name).scaling[adapter] ** 2
        old_b, new_b = before[partner].double(), after[partner].double()
        old_weight_squared = _effective_inner(previous, old_b, previous, old_b) * scale_squared
        new_weight_squared = _effective_inner(current, new_b, current, new_b) * scale_squared
        cross = _effective_inner(previous, old_b, current, new_b) * scale_squared
        for key in (*keys, "overall"):
            for i, value in enumerate((old_weight_squared, new_weight_squared,
                                        old_weight_squared + new_weight_squared - 2 * cross)):
                effective[key][i] += value
    norms = {
        **_norm_summary(before_squared, after_squared, update_squared),
        "lora_changed_tensors": changed_tensors,
        "lora_tensors": len(before),
    }
    if details:
        norms["lora_parameter_updates_by_module"] = {key: _norm_summary(*values) for key, values in breakdown.items()}
        norms["effective_lora_weight_updates"] = {key: _norm_summary(*values) for key, values in effective.items()}
    return norms


def tracked_trainers(sft_trainer, grpo_trainer):
    """Add counters and checkpoint state missing from the pinned single-device trainers."""
    import torch

    class ExperimentState:
        def __init__(self, *args, **kwargs):
            self.counters = defaultdict(int)
            self.prior_training_seconds = 0.0
            super().__init__(*args, **kwargs)

        @property
        def experiment_counters(self):
            return {
                **self.counters,
                "elapsed_stage_seconds": self.prior_training_seconds + perf_counter() - self.stage_started,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            }

        def save_experiment_state(self, path):
            state = {
                "initial_lora": self.initial_lora,
                "counters": dict(self.counters),
                "training_seconds": self.experiment_counters["elapsed_stage_seconds"],
                "gradient_norms": self.latest_gradient_norms,
            }
            self.add_trainer_state(state)
            temporary = path / "experiment_state.pt.tmp"
            torch.save(state, temporary)
            temporary.replace(path / "experiment_state.pt")

        def load_experiment_state(self, path):
            state = torch.load(path / "experiment_state.pt", map_location="cpu", weights_only=True)
            self.initial_lora = state["initial_lora"]
            self.counters = defaultdict(int, state["counters"])
            self.prior_training_seconds = state["training_seconds"]
            self.latest_gradient_norms = state.get("gradient_norms", {})
            self.restore_trainer_state(state)

    class TrackedSFT(ExperimentState, sft_trainer):
        steps_ascending = False

        def _get_train_sampler(self, train_dataset=None):
            if self.steps_ascending:
                from torch.utils.data import SequentialSampler

                return SequentialSampler(self.train_dataset if train_dataset is None else train_dataset)
            return super()._get_train_sampler(train_dataset)

        def get_train_dataloader(self):
            from accelerate.data_loader import SeedableRandomSampler, get_sampler

            loader = super().get_train_dataloader()
            sampler = get_sampler(loader)
            if isinstance(sampler, SeedableRandomSampler):
                set_epoch = sampler.set_epoch
                # skip_first_batches wraps the same sampler in a new loader
                # whose first iteration defaults to epoch 0.
                sampler.set_epoch = lambda epoch: set_epoch(max(sampler.epoch, epoch))
            return loader

        def training_step(self, model, inputs, *args, **kwargs):
            self.counters["training_examples_seen"] += inputs["input_ids"].size(0)
            return super().training_step(model, inputs, *args, **kwargs)

        def add_trainer_state(self, state):
            state["train_tokens"] = self._total_train_tokens

        def restore_trainer_state(self, state):
            self._total_train_tokens = state["train_tokens"]

        @property
        def experiment_counters(self):
            return {**super().experiment_counters, "training_tokens_seen": self._total_train_tokens}

    class TrackedGRPO(ExperimentState, grpo_trainer):
        rollout_audit_path = None

        def trim_rollout_audit(self):
            path = self.rollout_audit_path
            if path is None or not path.is_file():
                return
            # An interrupted process may have logged later unfrozen rollouts.
            # Retain only complete lines at or before the restored training state.
            saved_batches = self.counters["rollout_batches"]
            with path.open(encoding="utf-8") as handle:
                kept = [
                    line for line in handle if line.endswith("\n") and json.loads(line)["batch"] <= saved_batches
                ]
            temporary = path.with_suffix(".tmp")
            temporary.write_text("".join(kept), encoding="utf-8")
            temporary.replace(path)

        def write_rollout_audit(self, inputs, batch):
            scores = {
                name: list(self._logs["rewards"][name])
                for name in ("correct_answer_rate", "process_reward", "combined_reward", "format_compliance_rate")
                if name in self.reward_func_names
            }
            completions = list(self._logs["completion"])
            advantages = list(self._logs["advantages"])
            lengths = batch["completion_mask"].sum(dim=1).tolist()
            no_eos = (batch["completion_ids"] != self.eos_token_id).all(dim=1).tolist()
            samples = []
            for index, (source, text, advantage, length, truncated) in enumerate(
                zip(inputs, completions, advantages, lengths, no_eos, strict=True)
            ):
                examples = {key: source[key] for key in ("question_id", "expression", "difficulty", "answer")}
                samples.append({
                    **examples, "completion": text, "advantage": advantage, "completion_tokens": length,
                    "truncated": truncated,
                    **{name: values[index] for name, values in scores.items()},
                })
            with self.rollout_audit_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "batch": self.counters["rollout_batches"], "optimizer_step": self.state.global_step + 1,
                    "group_size": self.num_generations, "generated_tokens": int(batch["num_items_in_batch"].item()),
                    "samples": samples,
                }, ensure_ascii=False) + "\n")

        def _get_train_sampler(self, dataset=None):
            sampler = super()._get_train_sampler(dataset)
            if sampler.shuffle:
                # Accelerate sets the epoch on both a normal and resumed dataloader.
                # Replay its independent CPU generator up to that epoch, preserving
                # TRL's sampler order without depending on prior iterator creation.
                current_epoch = 0

                def set_epoch(epoch):
                    nonlocal current_epoch
                    current_epoch = max(epoch, current_epoch)
                    sampler.generator.manual_seed(sampler.seed)
                    for _ in range(current_epoch):
                        torch.randperm(sampler.num_samples, generator=sampler.generator)

                sampler.set_epoch = set_epoch
            return sampler

        def _generate_and_score_completions(self, inputs):
            batch = super()._generate_and_score_completions(inputs)
            if self.model.training:
                groups = len(inputs) // self.num_generations
                metrics = self._metrics["train"]
                self.counters["rollout_batches"] += 1
                self.counters["generated_completions"] += len(inputs)
                self.counters["generated_completion_tokens"] += int(batch["num_items_in_batch"].item())
                self.counters["prompt_groups"] += groups
                for key, counter in (
                    ("informative_group_rate", "informative_groups"),
                    ("all_correct_group_rate", "all_correct_groups"),
                    ("all_incorrect_group_rate", "all_incorrect_groups"),
                    ("mixed_correctness_group_rate", "mixed_correctness_groups"),
                ):
                    self.counters[counter] += round(groups * metrics[f"rewards/{key}/mean"][-1])
                if self.rollout_audit_path is not None:
                    self.write_rollout_audit(inputs, batch)
            return batch

        def _prepare_inputs(self, *args, **kwargs):
            inputs = super()._prepare_inputs(*args, **kwargs)
            if self.model.training:
                self.counters["optimization_completions"] += inputs["completion_ids"].size(0)
                self.counters["optimization_tokens"] += int(
                    (inputs["prompt_mask"].sum() + inputs["completion_mask"].sum()).item()
                )
            return inputs

        def add_trainer_state(self, state):
            state["rollout_microstep"] = self._step
            if self._step % (self.args.steps_per_generation * self.num_iterations):
                state["buffered_inputs"] = self._buffered_inputs

        def restore_trainer_state(self, state):
            self._step = state["rollout_microstep"]
            if "buffered_inputs" in state:
                self._buffered_inputs = [
                    {key: value.to(self.args.device) if isinstance(value, torch.Tensor) else value
                     for key, value in group.items()}
                    for group in state["buffered_inputs"]
                ]

    return TrackedSFT, TrackedGRPO
