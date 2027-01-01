"""Reads checkpoint tensors on demand for file-based block export."""

import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Optional, Tuple, Union

import torch
from huggingface_hub import constants
from onnx_light import onnx
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    GenerationConfig,
    LlamaConfig,
    Qwen2Config,
    Qwen3_5Config,
    Qwen3_5TextConfig,
    Qwen3Config,
)
from transformers.utils import (
    CONFIG_NAME,
    GENERATION_CONFIG_NAME,
    SAFE_WEIGHTS_INDEX_NAME,
    SAFE_WEIGHTS_NAME,
    WEIGHTS_INDEX_NAME,
    WEIGHTS_NAME,
)
from transformers.utils.hub import cached_file, extract_commit_hash, get_checkpoint_shard_files

from ....builder.onnxlight import OnnxLightGraphBuilder
from ....container import ExtendedModelContainer
from ....container.model_container import make_large_tensor_proto
from ....container.pipeline import check_pipeline_filename
from ....transformers_model import load_transformers_model

_ONNX_WEIGHT_TYPES = {
    "F16": onnx.TensorProto.FLOAT16,
    "BF16": onnx.TensorProto.BFLOAT16,
    "F32": onnx.TensorProto.FLOAT,
    "F64": onnx.TensorProto.DOUBLE,
}


def _find_checkpoint_weights(
    source: str, revision: str, *filenames: str, cache_dir: Optional[Path] = None
) -> Optional[Tuple[str, Optional[Dict[str, str]]]]:
    """Finds the weight file or the index with its resolved tensor-to-shard mapping."""
    root = Path(os.path.abspath(source))
    is_local = root.is_dir()
    for filename in filenames:
        if is_local and not Path(os.path.abspath(root / filename)).is_relative_to(root):
            raise ValueError(f"Checkpoint file {filename!r} must be inside {str(root)!r}.")
        path = cached_file(
            source,
            filename,
            revision=revision,
            cache_dir=cache_dir,
            _raise_exceptions_for_missing_entries=False,
        )
        if path is None:
            continue
        if not filename.endswith(".index.json"):
            return path, None
        shard_files, metadata = get_checkpoint_shard_files(
            source, path, revision=revision, cache_dir=cache_dir
        )
        if not shard_files:
            raise FileNotFoundError(f"No shards found for checkpoint index {path!r}.")
        weight_map = metadata["weight_map"]
        shards = dict(zip(sorted(set(weight_map.values())), shard_files, strict=True))
        return path, {name: shards[shard] for name, shard in weight_map.items()}
    return None


class _CheckpointWeights:
    def __init__(self, model: torch.nn.Module, files: Dict[str, str]):
        self.files = files
        self.headers: Dict[Path, Tuple[int, Dict[str, Any]]] = {}
        self.names: Dict[int, str] = {}
        for name, parameter in model.named_parameters(remove_duplicate=False):
            # Multimodal checkpoints store the text decoder under model.language_model.
            keys = [name]
            if name.startswith("model."):
                keys.append(f"model.language_model.{name[6:]}")
            for key in keys:
                if key in files:
                    self.names.setdefault(id(parameter), key)
                    break
        missing = [
            name for name, param in model.named_parameters() if id(param) not in self.names
        ]
        if missing:
            raise ValueError(f"Missing checkpoint weights: {', '.join(missing)}.")

    @staticmethod
    def _check_shape(name: str, actual, expected) -> None:
        if tuple(actual) != tuple(expected):
            raise ValueError(
                f"Checkpoint weight {name!r} has shape {tuple(actual)}, "
                f"expected {tuple(expected)}."
            )

    def initializer(self, name: str, parameter: torch.Tensor, base: Path) -> onnx.TensorProto:
        key = self.names[id(parameter)]
        path = Path(self.files[key]).resolve(strict=True)
        if not path.is_relative_to(base):
            raise ValueError(
                f"Cannot reference Safetensors shard {str(path)!r} from {str(base)!r}. "
                "Put the ONNX file in the checkpoint directory or a common parent directory."
            )
        if path.stat().st_nlink != 1:
            raise ValueError(
                f"ONNX external data cannot reference hard-linked file {str(path)!r}."
            )
        if path not in self.headers:
            with safe_open(str(path), framework="pt", device="cpu"), path.open("rb") as stream:
                header_length = int.from_bytes(stream.read(8), "little")
                self.headers[path] = (8 + header_length, json.loads(stream.read(header_length)))
        data_start, header = self.headers[path]
        if key not in header:
            raise ValueError(f"Safetensors shard {str(path)!r} does not contain {key!r}.")
        entry = header[key]
        self._check_shape(key, entry["shape"], parameter.shape)
        tensor_type = _ONNX_WEIGHT_TYPES.get(entry["dtype"])
        if tensor_type is None:
            raise ValueError(
                f"Checkpoint weight {key!r} has unsupported dtype {entry['dtype']!r}."
            )
        start, end = entry["data_offsets"]
        return make_large_tensor_proto(
            path.relative_to(base).as_posix(),
            name,
            tensor_type,
            entry["shape"],
            offset=data_start + start,
            length=end - start,
        )

    def __call__(self, parameter: torch.Tensor) -> torch.Tensor:
        name = self.names[id(parameter)]
        with safe_open(self.files[name], framework="pt", device="cpu") as weights:
            value = weights.get_tensor(name)
        if value.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError(f"Checkpoint weight {name!r} has unsupported dtype {value.dtype}.")
        self._check_shape(name, value.shape, parameter.shape)
        return value.to(dtype=parameter.dtype)


def build_block_checkpoint(
    source: Union[str, os.PathLike[str]],
    filename: Union[str, os.PathLike[str]],
    *,
    revision: str = "main",
    dtype: torch.dtype = torch.float32,
    target_opset: Union[int, Dict[str, int]] = 18,
    quantization: Optional[str] = None,
    block_size: int = 32,
    quantization_method: str = "absmax",
    contrib_ops: Union[bool, str] = True,
    external_threshold: int = 1024,
    verbose: int = 0,
) -> onnx.PipelineProto:
    """
    Exports a Llama, Qwen2, Qwen3 or Qwen3.5 checkpoint to an ONNX pipeline referencing
    its Safetensors weights.

    Only the text decoder of a ``Qwen3_5ForConditionalGeneration`` checkpoint is
    exported, the vision tower and the multi-token prediction head are ignored.

    Without quantization, the original shards must be under the ONNX directory.
    Hub IDs download to a cache under that directory if the usual cache is outside it.
    Casts and transposes are represented in the graph rather than replacing
    the checkpoint weights. Explicit quantization writes derived initializers;
    it also supports legacy checkpoints loaded through Transformers.

    :param source: Hugging Face model ID or local checkpoint directory
    :param filename: destination :class:`onnx_light.onnx.PipelineProto` path, it must
        end with ``.pipeline`` or ``.pipe-onnx``; ``config.json`` and
        ``generation_config.json`` are stored in its metadata and copied next to it
        unless they already exist
    :param revision: Hub branch, tag or commit
    :param dtype: dtype of the activations, cache and floating-point weights
    :param target_opset: target ONNX opset
    :param quantization: optional linear weight quantization, see
        :func:`~yobx.torch.in_transformers.builders.build_block_model`
    :param block_size: quantization block size
    :param quantization_method: method computing the quantization scales
    :param contrib_ops: True, False or ``"both"``, see
        :func:`~yobx.torch.in_transformers.builders.build_block_model`
    :param external_threshold: minimum element count for external quantized initializers
    :param verbose: verbosity level

    Returns:
        The saved pipeline, its ``prefill`` model references the external weights.
    """
    from . import _build_block_artifact, get_block_builder_class

    if not isinstance(external_threshold, int) or external_threshold < 0:
        raise ValueError("The external-data threshold must be a nonnegative integer.")
    source = os.fspath(source)
    check_pipeline_filename(os.fspath(filename))
    destination = Path(filename)
    data_destination = destination.with_name(destination.name + ".data")
    if destination.is_dir() or (quantization is not None and data_destination.is_dir()):
        raise IsADirectoryError(f"The output model and sidecar must be files: {destination}.")

    base = destination.parent.resolve()
    cache_dir = None
    if (
        quantization is None
        and not Path(source).is_dir()
        and not Path(constants.HF_HUB_CACHE).resolve().is_relative_to(base)
    ):
        cache_dir = base / ".yobx-checkpoints"
    config_path = cached_file(source, CONFIG_NAME, revision=revision, cache_dir=cache_dir)
    revision = extract_commit_hash(config_path, None) or revision
    config = AutoConfig.from_pretrained(source, revision=revision, cache_dir=cache_dir)
    # Creating the model changes the configuration (dtype), the pipeline stores the original.
    source_config = copy.deepcopy(config)
    generation_config = None
    if cached_file(
        source,
        GENERATION_CONFIG_NAME,
        revision=revision,
        cache_dir=cache_dir,
        _raise_exceptions_for_missing_entries=False,
    ):
        generation_config = GenerationConfig.from_pretrained(
            source, revision=revision, cache_dir=cache_dir
        )
    if isinstance(config, LlamaConfig):
        architecture = "LlamaForCausalLM"
    elif isinstance(config, Qwen2Config):
        architecture = "Qwen2ForCausalLM"
    elif isinstance(config, Qwen3Config):
        architecture = "Qwen3ForCausalLM"
    elif isinstance(config, Qwen3_5Config):
        architecture = "Qwen3_5ForConditionalGeneration"
    elif isinstance(config, Qwen3_5TextConfig):
        architecture = "Qwen3_5ForCausalLM"
    else:
        architecture = None
    if architecture is None or (
        config.architectures and architecture not in config.architectures
    ):
        raise NotImplementedError(
            "Block checkpoint export requires a LlamaForCausalLM, Qwen2ForCausalLM, "
            "Qwen3ForCausalLM, Qwen3_5ForCausalLM or Qwen3_5ForConditionalGeneration "
            "checkpoint."
        )
    if getattr(config, "quantization_config", None) is not None:
        raise NotImplementedError(
            "Block checkpoint export requires floating-point source weights; "
            "use the block quantization option to quantize the ONNX export."
        )
    outputs = {destination.resolve()}
    if quantization is not None:
        outputs.add(data_destination.resolve())
    if config_path is not None and Path(config_path).resolve() in outputs:
        raise ValueError("The output must not overwrite the checkpoint configuration.")
    weights = _find_checkpoint_weights(
        source, revision, SAFE_WEIGHTS_NAME, SAFE_WEIGHTS_INDEX_NAME, cache_dir=cache_dir
    )
    from_safetensors = weights is not None
    if weights is None:
        if quantization is None:
            raise ValueError(
                "Block export without quantization requires a Safetensors checkpoint."
            )
        configured_name = getattr(config, "transformers_weights", None)
        weight_names = (
            (configured_name,) if configured_name else (WEIGHTS_NAME, WEIGHTS_INDEX_NAME)
        )
        weights = _find_checkpoint_weights(source, revision, *weight_names)
        if weights is None:
            raise FileNotFoundError(f"No checkpoint weights found for {source!r}.")

    weights_path, files = weights
    source_files = {Path(weights_path).resolve()}
    if files is not None:
        source_files.update(Path(path).resolve() for path in set(files.values()))
    if collisions := outputs & source_files:
        paths = ", ".join(str(path) for path in sorted(collisions))
        raise ValueError(f"The output must not overwrite checkpoint weights or indexes: {paths}.")

    loader = None
    if from_safetensors:
        if files is None:
            with safe_open(weights_path, framework="pt", device="cpu") as safetensors:
                files = dict.fromkeys(safetensors.keys(), weights_path)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config, dtype=dtype).eval()
        with torch.device("cpu"):
            model.model.rotary_emb = type(model.model.rotary_emb)(model.config)
        loader = _CheckpointWeights(model, files)
    else:
        if verbose:
            print("No Safetensors checkpoint found; loading weights through Transformers.")
        model = load_transformers_model(
            source, config=config, revision=revision, dtype=dtype, task="causal-lm"
        )

    builder_class = get_block_builder_class(model)
    builder = OnnxLightGraphBuilder(target_opset, verbose=verbose)
    with TemporaryDirectory(dir=destination.parent) as folder:
        staged_model = Path(folder) / destination.name
        if quantization is None:
            assert loader is not None
            block = builder_class(
                builder,
                model,
                contrib_ops=contrib_ops,
                weight_initializer=lambda name, tensor: loader.initializer(name, tensor, base),
                # Derived weights such as ``1 + weight`` read the checkpoint values.
                weight_loader=loader,
            )
            artifact = _build_block_artifact(
                block,
                optimize=True,
                inline=True,
                return_optimize_report=False,
                config=source_config,
                generation_config=generation_config,
            )
            pipeline = artifact.pipeline
            assert pipeline is not None
            pipeline.check_configs(str(base))
            proto = pipeline.save(artifact.get_proto(include_weights=False), str(staged_model))
            staged_model.replace(destination)
            pipeline.write_configs(str(base))
            return proto

        # Stage derived weights on the destination filesystem so publishing does not copy them.
        staged_data = Path(folder) / data_destination.name
        with staged_data.open("w+b") as stream:
            container = ExtendedModelContainer(weight_file=stream)
            block = builder_class(
                builder,
                model,
                quantization=quantization,
                block_size=block_size,
                quantization_method=quantization_method,
                contrib_ops=contrib_ops,
                weight_container=container,
                external_threshold=external_threshold,
                weight_loader=loader,
            )
            artifact = _build_block_artifact(
                block,
                optimize=True,
                inline=True,
                return_optimize_report=False,
                config=source_config,
                generation_config=generation_config,
            )
            pipeline = artifact.pipeline
            assert pipeline is not None
            pipeline.check_configs(str(base))
            proto = pipeline.save(container.save_streamed(str(staged_model)), str(staged_model))
        if staged_data.stat().st_size:
            staged_data.replace(data_destination)
        staged_model.replace(destination)
        pipeline.write_configs(str(base))
    return proto
