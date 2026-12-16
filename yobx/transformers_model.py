"""Loads Transformers models and downloads Hub checkpoints independently of ONNX export."""

from os import PathLike, fspath
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedConfig, PreTrainedModel


TransformersTask = Literal["causal-lm", "feature-extraction", "image-classification"]

_AUTO_MODEL_CLASSES: dict[TransformersTask, str] = {
    "causal-lm": "AutoModelForCausalLM",
    "feature-extraction": "AutoModel",
    "image-classification": "AutoModelForImageClassification",
}


def _set_num_hidden_layers(config: "PreTrainedConfig", depth: int) -> None:
    """Updates the depth and the attention and MLP schedules, if present."""
    original_depth = config.num_hidden_layers
    if depth == original_depth:
        return

    schedules = {}
    for name in ("layer_types", "mlp_layer_types"):
        # Derived properties already reflect the depth and cannot be assigned.
        field = config.attribute_map.get(name, name)
        layers = vars(config).get(field)
        if layers is None:
            continue
        if len(layers) != original_depth:
            raise ValueError(
                f"{type(config).__name__}.{name} has {len(layers)} entries for "
                f"{original_depth} layers"
            )
        if depth <= original_depth:
            schedules[name] = layers[:depth]
        elif layers and all(layer == layers[0] for layer in layers):
            schedules[name] = [layers[0]] * depth
        else:
            raise ValueError(
                f"Cannot increase num_hidden_layers from {original_depth} to {depth} "
                f"for {type(config).__name__} with a mixed {name} schedule; "
                "provide a config with the desired depth and complete layer schedule"
            )

    for name, layers in schedules.items():
        setattr(config, name, layers)
    config.num_hidden_layers = depth


def load_transformers_model(
    model_id: str | PathLike[str],
    *,
    random_weights: bool = False,
    num_hidden_layers: int | None = None,
    revision: str = "main",
    local_files_only: bool = False,
    config: "PreTrainedConfig | None" = None,
    task: TransformersTask | None = None,
    dtype: "torch.dtype | None" = None,
) -> "PreTrainedModel":
    """Loads a Transformers model in evaluation mode, without exporting it.

    Args:
        model_id: Hugging Face Hub model ID or local Transformers directory.
        random_weights: Instantiates the model from its config without reading
            the checkpoint weights.
        num_hidden_layers: Overrides the configured depth before construction.
            Applies to the text config of a composite model. With pretrained
            weights, matching layers are loaded and any added layers are newly
            initialized, provided the checkpoint is compatible. Explicit
            attention and MLP schedules are truncated when reducing depth and
            can only be extended if uniform. For mixed schedules, provide a
            complete config at the desired depth instead.
        revision: Hub branch, tag, or commit to load.
        local_files_only: Uses only local files or the existing Hub cache.
        config: Uses an already loaded configuration instead of reading it
            from ``model_id``. The depth override, if provided, updates this config.
        task: Selects a task-specific AutoModel factory instead of inferring the
            model class from the config.
        dtype: Optional dtype for floating-point model weights.

    Returns:
        The configured model. If no task is specified, uses the architecture
        named in the config or the base ``AutoModel`` when none is specified.
    """
    import transformers

    if num_hidden_layers is not None and (
        not isinstance(num_hidden_layers, int)
        or isinstance(num_hidden_layers, bool)
        or num_hidden_layers < 1
    ):
        raise ValueError(
            f"num_hidden_layers must be a positive integer, got {num_hidden_layers!r}"
        )
    if task is not None and task not in _AUTO_MODEL_CLASSES:
        raise ValueError(
            f"Unsupported task {task!r}; expected one of {tuple(_AUTO_MODEL_CLASSES)}"
        )

    source = fspath(model_id)
    if config is None:
        config = transformers.AutoConfig.from_pretrained(
            source, revision=revision, local_files_only=local_files_only
        )
    if num_hidden_layers is not None:
        layer_config = config.get_text_config()
        if not hasattr(layer_config, "num_hidden_layers"):
            raise ValueError(f"{type(layer_config).__name__} does not expose num_hidden_layers")
        _set_num_hidden_layers(layer_config, num_hidden_layers)

    dtype_kwargs = {"dtype": dtype} if dtype is not None else {}
    if task is None and config.architectures:
        for architecture in config.architectures:
            model_class = getattr(transformers, architecture, None)
            if isinstance(model_class, type) and issubclass(
                model_class, transformers.PreTrainedModel
            ):
                if random_weights:
                    return model_class._from_config(config, **dtype_kwargs).eval()
                break
        else:
            raise ValueError(
                f"No supported Transformers model class found in {config.architectures!r}"
            )
    else:
        model_class = getattr(transformers, _AUTO_MODEL_CLASSES[task or "feature-extraction"])
        if random_weights:
            return model_class.from_config(config, **dtype_kwargs).eval()

    return model_class.from_pretrained(
        source, config=config, revision=revision, local_files_only=local_files_only, dtype=dtype
    ).eval()


def download_transformers_model(
    model_id: str, output_dir: str | PathLike[str], *, revision: str | None = None
) -> str:
    """Downloads an unchanged Hub model repository without loading its weights into memory.

    Args:
        model_id: Hugging Face Hub model ID.
        output_dir: Destination for the model files, including its config, weights
            (all shards, if applicable), and any tokenizer files.
        revision: Hub branch, tag, or commit to download.

    Returns:
        The local directory containing the downloaded files.
    """
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=model_id, local_dir=fspath(output_dir), revision=revision)
