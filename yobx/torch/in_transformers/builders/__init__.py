"""
Builds Transformer models block by block, without tracing, like
mbext (``modelbuilder``) does. Each supported architecture is registered with a
builder deriving from :class:`BlockBuilder`; it appends the model to an existing
:class:`~yobx.builder.onnxlight.OnnxLightGraphBuilder`.
Models made of several graphs are exported one component at a time,
``"encoder"`` and ``"decoder"`` for Whisper, ``"vision"`` and ``"decoder"``
for Gemma3.
"""

from typing import Dict, Optional, Type, Union

import torch

from ....builder.onnxlight import OnnxLightGraphBuilder
from ....container import ExportArtifact, ExtendedModelContainer
from ._checkpoint import build_block_checkpoint
from .base import BlockBuilder
from .gemma3 import Gemma3DecoderBlockBuilder, Gemma3VisionBlockBuilder
from .llama import LlamaBlockBuilder
from .whisper import WhisperDecoderBlockBuilder, WhisperEncoderBlockBuilder
from .quantization import (
    dequantize_matmul_nbits,
    make_matmul_nbits_function,
    quantize_matmul_nbits,
)

BLOCK_BUILDERS: Dict[str, Type[BlockBuilder]] = {
    "LlamaForCausalLM": LlamaBlockBuilder,
    "Qwen2ForCausalLM": LlamaBlockBuilder,
    "Qwen3ForCausalLM": LlamaBlockBuilder,
}

BLOCK_COMPONENT_BUILDERS: Dict[str, Dict[str, Type[BlockBuilder]]] = {
    "Gemma3ForConditionalGeneration": {
        "vision": Gemma3VisionBlockBuilder,
        "decoder": Gemma3DecoderBlockBuilder,
    },
    "WhisperForConditionalGeneration": {
        "encoder": WhisperEncoderBlockBuilder,
        "decoder": WhisperDecoderBlockBuilder,
    },
}


def get_block_builder_class(
    model: torch.nn.Module, component: Optional[str] = None
) -> Type[BlockBuilder]:
    """
    Returns the :class:`BlockBuilder` subclass supporting *model*.

    :param model: model to export
    :param component: graph to build for a model exported as several graphs,
        such as ``"encoder"`` or ``"decoder"`` for Whisper, ``"vision"`` or
        ``"decoder"`` for Gemma3, None otherwise
    """
    name = type(model).__name__
    components = BLOCK_COMPONENT_BUILDERS.get(name)
    if components is not None:
        if component not in components:
            raise ValueError(
                f"Block export of {name} requires a component in {sorted(components)}, "
                f"got {component!r}."
            )
        return components[component]
    cls = BLOCK_BUILDERS.get(name)
    if cls is None:
        raise NotImplementedError(
            f"Block export does not support {name}, supported classes are "
            f"{sorted([*BLOCK_BUILDERS, *BLOCK_COMPONENT_BUILDERS])}."
        )
    if component is not None:
        raise ValueError(f"Block export of {name} builds a single graph, got {component!r}.")
    return cls


def build_block_model(
    model: torch.nn.Module,
    builder: Optional[OnnxLightGraphBuilder] = None,
    *,
    target_opset: Union[int, Dict[str, int]] = 18,
    quantization: Optional[str] = None,
    block_size: int = 32,
    contrib_ops: bool = True,
    optimize: bool = True,
    inline: bool = True,
    large_model: bool = False,
    external_threshold: int = 1024,
    return_optimize_report: bool = False,
    filename: Optional[str] = None,
    component: Optional[str] = None,
) -> ExportArtifact:
    """
    Builds the ONNX graph of *model* with the builder registered for its class.

    :param model: model in evaluation mode, for example a
        :class:`transformers.LlamaForCausalLM` or a
        :class:`transformers.WhisperForConditionalGeneration` or a
        :class:`transformers.Gemma3ForConditionalGeneration`
    :param builder: builder receiving the nodes, a new
        :class:`~yobx.builder.onnxlight.OnnxLightGraphBuilder` targeting
        *target_opset* if None
    :param target_opset: opset used when *builder* is None
    :param quantization: None, ``"int2"``, ``"int4"`` or ``"int8"``, see :class:`BlockBuilder`
    :param block_size: quantization block size
    :param contrib_ops: uses ``com.microsoft.MatMulNBits`` (onnx-light-cpu,
        onnxruntime) for quantized layers if True, an equivalent local function
        made of standard operators otherwise
    :param optimize: optimizes the graph
    :param inline: inlines local functions
    :param large_model: writes large weights to temporary storage during graph construction
    :param external_threshold: minimum number of elements for an external tensor
    :param return_optimize_report: collects optimization statistics
    :param filename: saves the model if specified
    :param component: ``"encoder"`` or ``"decoder"`` for Whisper, ``"vision"`` or
        ``"decoder"`` for Gemma3, None for a decoder-only model
    :return: the exported model, past key/value inputs are bound to their present
        outputs with persistent bindings so that onnx-light's native
        ``ReferenceEvaluator.generate`` keeps the cache between steps
    """
    cls = get_block_builder_class(model, component)
    if large_model and (not isinstance(external_threshold, int) or external_threshold < 0):
        raise ValueError("The external-data threshold must be a nonnegative integer.")
    if builder is None:
        builder = OnnxLightGraphBuilder(target_opset)
    container = ExtendedModelContainer() if large_model else None
    block_builder = cls(
        builder,
        model,
        quantization=quantization,
        block_size=block_size,
        contrib_ops=contrib_ops,
        weight_container=container,
        external_threshold=external_threshold,
    )
    artifact = _build_block_artifact(
        block_builder,
        optimize=optimize,
        inline=inline,
        return_optimize_report=return_optimize_report,
    )
    if filename is not None:
        artifact.save(filename)
    return artifact


def _build_block_artifact(
    block_builder: BlockBuilder, *, optimize: bool, inline: bool, return_optimize_report: bool
) -> ExportArtifact:
    block_builder.build()
    artifact = block_builder.builder.to_onnx(
        optimize=optimize, inline=inline, return_optimize_report=return_optimize_report
    )
    proto = artifact.get_proto(include_weights=False)
    container = block_builder.weight_container
    if container is not None:
        container.model_proto = proto
        container.externalize_initializers(block_builder.external_threshold)
        artifact.container = container
    for input_name, output_name in block_builder.cache_bindings:
        binding = proto.graph.persistent_bindings.add()
        binding.input_name = input_name
        binding.output_name = output_name
    return artifact


__all__ = [
    "BLOCK_BUILDERS",
    "BLOCK_COMPONENT_BUILDERS",
    "BlockBuilder",
    "Gemma3DecoderBlockBuilder",
    "Gemma3VisionBlockBuilder",
    "LlamaBlockBuilder",
    "WhisperDecoderBlockBuilder",
    "WhisperEncoderBlockBuilder",
    "build_block_checkpoint",
    "build_block_model",
    "dequantize_matmul_nbits",
    "get_block_builder_class",
    "make_matmul_nbits_function",
    "quantize_matmul_nbits",
]
