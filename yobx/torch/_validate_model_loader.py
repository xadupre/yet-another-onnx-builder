"""Loads the configuration, tokenizer, and model used for ONNX validation."""

import os
from typing import TYPE_CHECKING, Any, Dict, Optional

from ..transformers_model import load_transformers_model, TransformersTask

if TYPE_CHECKING:
    from .validate import ValidateData, ValidateSummary


def apply_config_override(config: Any, key: str, value: Any) -> None:
    """Applies a config override to the named attribute or dotted path.

    Plain attributes not defined at the top level are forwarded to the first
    ``text_config`` or ``language_config`` that defines them. Vision and audio
    sub-configs are only updated when explicitly targeted by a dotted path.
    """
    if "." in key:
        parts = key.split(".")
        obj = config
        for part in parts[:-1]:
            if not hasattr(obj, part):
                raise AttributeError(
                    f"Config override {key!r} (value={value!r}) failed: "
                    f"{type(obj).__name__!r} has no attribute {part!r}. "
                    f"The config type is {type(config).__name__!r}. "
                    f"Check that the dotted path matches the structure of this config."
                )
            obj = getattr(obj, part)
        setattr(obj, parts[-1], value)
        return

    if key in vars(config):
        setattr(config, key, value)
        return

    for sub_name in ("text_config", "language_config"):
        sub = getattr(config, sub_name, None)
        if sub is not None and hasattr(sub, key):
            setattr(sub, key, value)
            return

    setattr(config, key, value)


def detect_task(config: Any) -> TransformersTask:
    """Detects the validation task from a Transformers config.

    Prefers the declared architectures, then falls back to the model type
    for image classifiers and to causal language modeling otherwise.
    """
    from transformers.models.auto.modeling_auto import (
        MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING_NAMES,
        MODEL_MAPPING_NAMES,
    )

    archs = getattr(config, "architectures", None) or []
    for arch in archs:
        if isinstance(arch, str) and "ForImageClassification" in arch:
            return "image-classification"

    # Bare encoder architectures (no task head) can be loaded via AutoModel.
    base_arch_names: set = set()
    for value in MODEL_MAPPING_NAMES.values():
        if isinstance(value, str):
            base_arch_names.add(value)
        else:
            base_arch_names.update(v for v in value if isinstance(v, str))
    for arch in archs:
        if isinstance(arch, str) and arch in base_arch_names:
            return "feature-extraction"

    model_type = getattr(config, "model_type", None)
    if model_type and model_type in MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING_NAMES:
        return "image-classification"

    return "causal-lm"


def load_config(
    model_id: str,
    config_overrides: Optional[Dict[str, Any]],
    verbose: int,
    quiet: bool,
    summary: "ValidateSummary",
    collected_data: "ValidateData",
):
    """Loads the model config from bundled files, the Hub cache, or the network."""
    from transformers import AutoConfig

    if verbose:
        print(f"[validate_model] loading config for {model_id!r}")

    try:
        from .in_transformers.models import get_cached_configuration

        cached = get_cached_configuration(model_id)
        if cached is not None:
            config = cached
            summary.config_from_cache = "bundled"
        else:
            try:
                config = AutoConfig.from_pretrained(model_id, local_files_only=True)
                summary.config_from_cache = "local"
            except OSError:
                config = AutoConfig.from_pretrained(model_id)
                summary.config_from_cache = False
    except Exception as exc:
        summary.error_config = str(exc)
        if not quiet:
            raise
        return None

    if config_overrides:
        for k, v in config_overrides.items():
            apply_config_override(config, k, v)
        summary.config_overrides = str(config_overrides)

    collected_data.config = config
    return config


def load_tokenizer(
    model_id: str,
    verbose: int,
    quiet: bool,
    summary: "ValidateSummary",
    config: Optional[Any] = None,
):
    """Loads the tokenizer, preferring local files to the network."""
    import torch
    from transformers import AutoTokenizer

    unittest_going = os.environ.get("UNITTEST_GOING", "0") in ("1", "True", "true")

    if verbose:
        print(f"[validate_model] loading tokenizer for {model_id!r}")

    use_bundled_cache_fallback = unittest_going or summary.config_from_cache == "bundled"

    if use_bundled_cache_fallback:
        from .in_transformers.models import get_cached_tokenizer

        cached_tokenizer = get_cached_tokenizer(model_id)
        if cached_tokenizer is not None:
            return cached_tokenizer

    if use_bundled_cache_fallback and config is None:
        from .in_transformers.models import get_cached_configuration

        config = get_cached_configuration(model_id)

    tokenizer_kwargs: Dict[str, Any] = {}
    if use_bundled_cache_fallback and config is not None:
        tokenizer_kwargs["config"] = config

    try:
        if use_bundled_cache_fallback:
            tokenizer = AutoTokenizer.from_pretrained(
                model_id, local_files_only=True, **tokenizer_kwargs
            )
        else:
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    model_id, local_files_only=True, **tokenizer_kwargs
                )
            except OSError:
                tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)
    except Exception as exc:
        if use_bundled_cache_fallback and config is not None:
            vocab_size = getattr(config, "vocab_size", 32000)
            seq_len = 8
            input_ids = torch.arange(seq_len, dtype=torch.int64).unsqueeze(0) % max(1, vocab_size)
            attention_mask = torch.ones_like(input_ids)

            def offline_tokenizer(_prompt: str, return_tensors: str = "pt"):
                assert return_tensors == "pt", f"Unexpected value {return_tensors!r}"
                return {"input_ids": input_ids.clone(), "attention_mask": attention_mask.clone()}

            return offline_tokenizer
        summary.error_tokenizer = str(exc)
        if not quiet:
            raise
        return None

    return tokenizer


def load_model(
    model_id: str,
    config,
    random_weights: bool,
    dtype,
    torch_device,
    verbose: int,
    quiet: bool,
    summary: "ValidateSummary",
    collected_data: "ValidateData",
    *,
    task: TransformersTask,
):
    """Loads a model for the validation task, preferring cached weights."""
    if task == "causal-lm":
        # Validates only the language tower of composite models such as Gemma3.
        for sub_name in ("text_config", "language_config"):
            sub = getattr(config, sub_name, None)
            if sub is not None and hasattr(sub, "num_hidden_layers"):
                if verbose:
                    print(
                        f"[validate_model] using {sub_name} from {type(config).__name__} "
                        f"for text-only causal LM instantiation"
                    )
                config = sub
                break

    if verbose:
        label = {
            "causal-lm": "model",
            "feature-extraction": "encoder model",
            "image-classification": "image model",
        }[task]
        if random_weights:
            print(
                f"[validate_model] creating {label} from config (random weights) "
                f"for {model_id!r}"
            )
        else:
            print(f"[validate_model] loading {label} for {model_id!r}")

    try:
        if random_weights:
            model = load_transformers_model(
                model_id, config=config, task=task, random_weights=True, dtype=dtype
            )
        else:
            try:
                model = load_transformers_model(
                    model_id, config=config, task=task, dtype=dtype, local_files_only=True
                )
                summary.model_from_cache = True
            except OSError:
                model = load_transformers_model(model_id, config=config, task=task, dtype=dtype)
                summary.model_from_cache = False
        model = model.to(torch_device)
    except Exception as exc:
        summary.error_model = str(exc)
        if not quiet:
            raise
        return None

    collected_data.model = model
    return model
