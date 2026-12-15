"""Load the competition model and enforce the LoRA-only parameter budget."""

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PARAMETER_BUDGET = 1_000_000
TARGET_MODULES = {
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
}


def resolve_precision(precision):
    if precision == "auto":
        precision = "bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "fp32"
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be auto, fp32, fp16, or bf16")
    if precision == "fp16" and not torch.cuda.is_available():
        raise ValueError("fp16 requires a CUDA GPU")
    if precision == "bf16" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise ValueError("bf16 requires a CUDA GPU with bfloat16 support")
    return precision


def is_lora_parameter(name):
    return bool({"lora_A", "lora_B"}.intersection(name.split(".")))


def check_trainable_parameters(model, *, expect_adapter):
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if any(not is_lora_parameter(name) for name, _ in trainable):
        raise ValueError("Only LoRA A and B weights may be trainable")
    count = sum(parameter.numel() for _, parameter in trainable)
    if count > PARAMETER_BUDGET:
        raise ValueError(f"Trainable parameter count {count:,} exceeds {PARAMETER_BUDGET:,}")
    if bool(count) != expect_adapter:
        raise ValueError("The model's trainable parameters do not match the requested mode")
    return count


def attach_adapter(model, settings):
    if settings.get("bias", "none") != "none":
        raise ValueError("LoRA bias must be 'none'")
    targets = settings["target_modules"]
    if not isinstance(targets, list) or not targets or not set(targets) <= TARGET_MODULES:
        raise ValueError(f"LoRA target_modules must be a nonempty list drawn from {sorted(TARGET_MODULES)}")
    config = LoraConfig(task_type="CAUSAL_LM", **settings)
    adapted = get_peft_model(model, config)
    check_trainable_parameters(adapted, expect_adapter=True)
    return adapted


def load_model(precision="auto", adapter=None, *, trainable=False, revision=None):
    precision = resolve_precision(precision)
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    revision = revision or MODEL_REVISION
    if revision != MODEL_REVISION:
        raise ValueError(f"Competition runs require the pinned base revision {MODEL_REVISION}")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=revision, dtype=dtype)
    model.requires_grad_(False)
    # Use the commit resolved for the weights for the corresponding tokenizer, too.
    revision = model.config._commit_hash or revision
    model.config._commit_hash = revision
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision, padding_side="left")
    if tokenizer.chat_template is None:
        raise ValueError("The checkpoint tokenizer has no chat template; check that tokenizer_config.json is available")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if adapter is not None:
        config = LoraConfig.from_pretrained(adapter)
        if config.base_model_name_or_path != MODEL_ID or config.peft_type != "LORA" or config.bias != "none":
            raise ValueError("Checkpoint must be an unbiased LoRA adapter for the competition model")
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
        adapter_count = sum(parameter.numel() for name, parameter in model.named_parameters() if is_lora_parameter(name))
        if not 0 < adapter_count <= PARAMETER_BUDGET:
            raise ValueError(f"Invalid checkpoint LoRA parameter count: {adapter_count:,}")
    check_trainable_parameters(model, expect_adapter=trainable)
    return model, tokenizer
