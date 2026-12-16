"""Loads Transformers models and downloads Hub checkpoints independently of ONNX export."""

from os import PathLike, fspath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedModel


def load_transformers_model(
    model_id: str | PathLike[str],
    *,
    random_weights: bool = False,
    num_hidden_layers: int | None = None,
    revision: str = "main",
    local_files_only: bool = False,
) -> "PreTrainedModel":
    """Loads a Transformers model in evaluation mode, without exporting it.

    Args:
        model_id: Hugging Face Hub model ID or local Transformers directory.
        random_weights: Instantiates the model from its config without reading
            the checkpoint weights.
        num_hidden_layers: Overrides the configured depth before construction.
            Applies to the text config of a composite model. With pretrained
            weights, matching layers are loaded and any added layers are
            newly initialized. The checkpoint must still be compatible with
            the modified architecture.
        revision: Hub branch, tag, or commit to load.
        local_files_only: Uses only local files or the existing Hub cache.

    Returns:
        The configured model, using the architecture named in the config or
        the base ``AutoModel`` when no architecture is specified.
    """
    import transformers

    if num_hidden_layers is not None and num_hidden_layers < 1:
        raise ValueError(f"num_hidden_layers must be positive, got {num_hidden_layers}")

    source = fspath(model_id)
    config = transformers.AutoConfig.from_pretrained(
        source, revision=revision, local_files_only=local_files_only
    )
    if num_hidden_layers is not None:
        layer_config = config.get_text_config()
        if not hasattr(layer_config, "num_hidden_layers"):
            raise ValueError(f"{type(layer_config).__name__} does not expose num_hidden_layers")
        layer_config.num_hidden_layers = num_hidden_layers

    architectures = config.architectures or ()
    for architecture in architectures:
        model_class = getattr(transformers, architecture, None)
        if isinstance(model_class, type) and issubclass(
            model_class, transformers.PreTrainedModel
        ):
            if random_weights:
                return model_class(config).eval()
            return model_class.from_pretrained(
                source, config=config, revision=revision, local_files_only=local_files_only
            ).eval()
    if architectures:
        raise ValueError(f"No supported Transformers model class found in {architectures!r}")

    if random_weights:
        return transformers.AutoModel.from_config(config).eval()
    return transformers.AutoModel.from_pretrained(
        source, config=config, revision=revision, local_files_only=local_files_only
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
