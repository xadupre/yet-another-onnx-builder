"""Reads Llama checkpoint tensors on demand for file-based block export."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Optional, Tuple, Union

import torch
from onnx_light import onnx
from safetensors import safe_open
from transformers import AutoConfig, LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
from transformers.utils import CONFIG_NAME, SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME
from transformers.utils.hub import cached_file, extract_commit_hash, get_checkpoint_shard_files

from ....builder.onnxlight import OnnxLightGraphBuilder
from ....container import ExtendedModelContainer
from ....container.model_container import make_large_tensor_proto
from ....transformers_model import load_transformers_model

_ONNX_WEIGHT_TYPES = {
    "F16": onnx.TensorProto.FLOAT16,
    "BF16": onnx.TensorProto.BFLOAT16,
    "F32": onnx.TensorProto.FLOAT,
    "F64": onnx.TensorProto.DOUBLE,
}


def _find_safetensors(source: str, revision: str) -> Optional[Dict[str, str]]:
    filename = cached_file(
        source, SAFE_WEIGHTS_NAME, revision=revision, _raise_exceptions_for_missing_entries=False
    )
    if filename is not None:
        with safe_open(filename, framework="pt", device="cpu") as weights:
            return dict.fromkeys(weights.keys(), filename)
    index = cached_file(
        source,
        SAFE_WEIGHTS_INDEX_NAME,
        revision=revision,
        _raise_exceptions_for_missing_entries=False,
    )
    if index is None:
        return None
    filenames, metadata = get_checkpoint_shard_files(source, index, revision=revision)
    if not filenames:
        raise FileNotFoundError(f"No Safetensors shards found for checkpoint index {index!r}.")
    weight_map = metadata["weight_map"]
    shards = dict(zip(sorted(set(weight_map.values())), filenames, strict=True))
    return {name: shards[shard] for name, shard in weight_map.items()}


class _CheckpointWeights:
    def __init__(self, model: torch.nn.Module, files: Dict[str, str]):
        self.files = files
        self.headers: Dict[Path, Tuple[int, Dict[str, Any]]] = {}
        self.names: Dict[int, str] = {}
        for name, parameter in model.named_parameters(remove_duplicate=False):
            if name in files:
                self.names.setdefault(id(parameter), name)
        missing = [
            name for name, param in model.named_parameters() if id(param) not in self.names
        ]
        if missing:
            raise ValueError(f"Missing Llama checkpoint weights: {', '.join(missing)}.")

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
    contrib_ops: bool = True,
    external_threshold: int = 1024,
    verbose: int = 0,
) -> onnx.ModelProto:
    """
    Exports a Llama checkpoint to ONNX, referencing the original Safetensors weights.

    Without quantization, the original shards must be under the ONNX directory.
    Casts and transposes are represented in the graph rather than replacing
    the checkpoint weights. Explicit quantization writes derived initializers;
    it also supports legacy checkpoints loaded through Transformers.

    :param source: Hugging Face model ID or local checkpoint directory
    :param filename: destination ONNX path
    :param revision: Hub branch, tag or commit
    :param dtype: dtype of the activations, cache and floating-point weights
    :param target_opset: target ONNX opset
    :param quantization: optional linear weight quantization
    :param contrib_ops: uses ``com.microsoft.MatMulNBits`` for quantization if True
    :param external_threshold: minimum element count for external quantized initializers
    :param verbose: verbosity level

    Returns:
        The saved ONNX graph with references to its external weights.
    """
    from . import _build_block_artifact, get_block_builder_class

    if not isinstance(external_threshold, int) or external_threshold < 0:
        raise ValueError("The external-data threshold must be a nonnegative integer.")
    source = os.fspath(source)
    destination = Path(filename)
    data_destination = destination.with_name(destination.name + ".data")
    if destination.is_dir() or (quantization is not None and data_destination.is_dir()):
        raise IsADirectoryError(f"The output model and sidecar must be files: {destination}.")

    config_path = cached_file(source, CONFIG_NAME, revision=revision)
    revision = extract_commit_hash(config_path, None) or revision
    base = destination.parent.resolve()
    if (
        quantization is None
        and not Path(source).is_dir()
        and config_path is not None
        and not Path(config_path).resolve().is_relative_to(base)
    ):
        raise ValueError(
            "The Hub cache is outside the ONNX output directory. "
            "Use 'hf download --local-dir' to place the checkpoint under the output directory, "
            "or save the ONNX model in a directory containing the cached files."
        )
    config = AutoConfig.from_pretrained(source, revision=revision)
    if not isinstance(config, LlamaConfig) or (
        config.architectures and "LlamaForCausalLM" not in config.architectures
    ):
        raise NotImplementedError(
            "Block checkpoint export requires a LlamaForCausalLM checkpoint."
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
    files = _find_safetensors(source, revision)
    loader = None
    if files is None:
        if quantization is None:
            raise ValueError(
                "Block export without quantization requires a Safetensors checkpoint."
            )
        if verbose:
            print("No Safetensors checkpoint found; loading weights through Transformers.")
        model = load_transformers_model(
            source, config=config, revision=revision, dtype=dtype, task="causal-lm"
        )
    else:
        if outputs & {Path(path).resolve() for path in set(files.values())}:
            raise ValueError("The output must not overwrite a checkpoint shard.")
        with torch.device("meta"):
            model = LlamaForCausalLM._from_config(config, dtype=dtype).eval()
        with torch.device("cpu"):
            model.model.rotary_emb = LlamaRotaryEmbedding(config)
        loader = _CheckpointWeights(model, files)

    builder_class = get_block_builder_class(model)
    builder = OnnxLightGraphBuilder(target_opset, verbose=verbose)
    with TemporaryDirectory(dir=destination.parent) as folder:
        staged_model = Path(folder) / destination.name
        if quantization is None:
            assert loader is not None
            block = builder_class(
                builder,
                model,
                weight_initializer=lambda name, tensor: loader.initializer(name, tensor, base),
            )
            proto = _build_block_artifact(
                block, optimize=True, inline=True, return_optimize_report=False
            ).get_proto(include_weights=False)
            staged_model.write_bytes(proto.SerializeToString())
            staged_model.replace(destination)
            return proto

        # Stage derived weights on the destination filesystem so publishing does not copy them.
        staged_data = Path(folder) / data_destination.name
        with staged_data.open("w+b") as stream:
            container = ExtendedModelContainer(weight_file=stream)
            block = builder_class(
                builder,
                model,
                quantization=quantization,
                contrib_ops=contrib_ops,
                weight_container=container,
                external_threshold=external_threshold,
                weight_loader=loader,
            )
            _build_block_artifact(block, optimize=True, inline=True, return_optimize_report=False)
            proto = container.save_streamed(str(staged_model))
        if staged_data.stat().st_size:
            staged_data.replace(data_destination)
        staged_model.replace(destination)
    return proto
