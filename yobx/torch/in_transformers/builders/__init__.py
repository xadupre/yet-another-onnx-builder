"""
Builds Transformer models block by block, without tracing, like
mbext (``modelbuilder``) does. Each supported architecture is registered with a
builder deriving from :class:`BlockBuilder`; it appends the model to an existing
:class:`~yobx.builder.onnxlight.OnnxLightGraphBuilder`.
Models made of several graphs are exported as a generation pipeline or one component at a time,
``"encoder"`` and ``"decoder"`` for Whisper, ``"vision"`` and ``"decoder"``
for Gemma3, ``"decode_s1"``, ``"decode_s1_cached"``, ``"decode_s2"`` and
``"decode_s2_padded"`` for Kronos,
``"encode"`` and ``"decode"`` for its tokenizer.
"""

from typing import Any, Dict, Optional, Set, Type, Union

import torch
from onnx_light.onnx import RewritingProto
from onnx_light.onnx.compose import add_prefix
from onnx_light.onnx_core.graph_builder import GraphBuilder
from onnx_light.onnx_core.quantization import BlockQuantizationScaleMethod

from ....builder.onnxlight import OnnxLightGraphBuilder
from ....container import ExportArtifact, ExtendedModelContainer, make_generation_pipeline
from ._checkpoint import build_block_checkpoint
from .base import CONTRIB_VERSION, BlockBuilder, RotaryContext
from .gemma3 import Gemma3DecoderBlockBuilder, Gemma3VisionBlockBuilder
from .kronos import (
    KronosDecodeS1BlockBuilder,
    KronosDecodeS1CachedBlockBuilder,
    KronosDecodeS2BlockBuilder,
    KronosDecodeS2PaddedBlockBuilder,
    KronosTokenizerDecodeBlockBuilder,
    KronosTokenizerEncodeBlockBuilder,
)
from .llama import LlamaBlockBuilder
from .qwen3_5 import Qwen3_5BlockBuilder
from .whisper import WhisperDecoderBlockBuilder, WhisperEncoderBlockBuilder
from .versions import VersionRecorder, VersionedMethod, versioned
from .quantization import (
    dequantize_weight,
    get_quantization_method,
    make_matmul_nbits_function,
    make_quantize_weight_function,
    quantize_weight,
)

#: Name of the rewriting turning the standard model into the ``com.microsoft`` one.
CONTRIB_REWRITING = CONTRIB_VERSION

BLOCK_BUILDERS: Dict[str, Type[BlockBuilder]] = {
    "LlamaForCausalLM": LlamaBlockBuilder,
    "Qwen2ForCausalLM": LlamaBlockBuilder,
    "Qwen3ForCausalLM": LlamaBlockBuilder,
    "Qwen3_5ForCausalLM": Qwen3_5BlockBuilder,
    "Qwen3_5ForConditionalGeneration": Qwen3_5BlockBuilder,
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
    "Kronos": {
        "decode_s1": KronosDecodeS1BlockBuilder,
        "decode_s1_cached": KronosDecodeS1CachedBlockBuilder,
        "decode_s2_padded": KronosDecodeS2PaddedBlockBuilder,
        "decode_s2": KronosDecodeS2BlockBuilder,
    },
    "KronosTokenizer": {
        "encode": KronosTokenizerEncodeBlockBuilder,
        "decode": KronosTokenizerDecodeBlockBuilder,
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
    quantization_method: Union[str, BlockQuantizationScaleMethod] = "absmax",
    quantization_rewriting: bool = False,
    contrib_ops: Union[bool, str] = True,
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
    :param quantization: None, ``"int2"``, ``"int4"``, ``"int8"``, ``"fp8"`` or ``"fp4"``,
        see :class:`BlockBuilder`
    :param block_size: quantization block size
    :param quantization_method: method computing the quantization scales, such as
        ``"absmax"`` (default), ``"least_squares"``, ``"grid"`` or ``"exact"``, see
        :class:`onnx_light.onnx_core.quantization.BlockQuantizationScaleMethod`
    :param quantization_rewriting: keeps the float weights and stores the quantized
        model as the rewriting named after *quantization* (``"int4"`` for example),
        its ``initializer_calls`` compute the quantized weights from the float ones
        and the scales; by default, the model holds the quantized weights
    :param contrib_ops: True builds the ``"com.microsoft"`` version of the methods
        decorated with :func:`~yobx.torch.in_transformers.builders.versions.versioned`
        (onnxruntime operators such as ``MatMulNBits``, ``GroupQueryAttention``,
        ``RotaryEmbedding`` and ``SkipSimplifiedLayerNormalization``), False their
        standard version; ``"both"`` returns the standard model holding the
        ``"com.microsoft"`` version as the rewriting named :data:`CONTRIB_REWRITING`.
        Optimization of the standard model preserves the tensors delimiting each call.
    :param optimize: optimizes the graph
    :param inline: inlines local functions
    :param large_model: writes large weights to temporary storage during graph construction
    :param external_threshold: minimum number of elements for an external tensor
    :param return_optimize_report: collects optimization statistics
    :param filename: saves the model if specified, a generation model (decoder)
        is saved as a :class:`onnx_light.onnx.PipelineProto`, the file name must end
        with ``.pipeline`` or ``.pipe-onnx``, see :meth:`ExportArtifact.save
        <yobx.container.ExportArtifact.save>`
    :param component: ``"encoder"`` or ``"decoder"`` for Whisper, ``"vision"`` or
        ``"decoder"`` for Gemma3, None for the full model, including an encoder
        stage using standard ONNX operators
    :return: the exported model, past key/value inputs are bound to their present
        outputs with persistent bindings so that onnx-light's native
        ``ReferenceEvaluator.generate`` keeps the cache between steps;
        for a decoder, :attr:`ExportArtifact.pipeline
        <yobx.container.ExportArtifact.pipeline>` describes the pipeline it is saved in,
        including the configuration of *model* in its metadata
    """
    encoder_component = None
    components = BLOCK_COMPONENT_BUILDERS.get(type(model).__name__)
    if component is None and components is not None and "decoder" in components:
        component = "decoder"
        encoder_component = next(name for name in components if name != component)
    cls = get_block_builder_class(model, component)
    if large_model and (not isinstance(external_threshold, int) or external_threshold < 0):
        raise ValueError("The external-data threshold must be a nonnegative integer.")
    if builder is None:
        builder = OnnxLightGraphBuilder(target_opset)
    block_builder = cls(
        builder,
        model,
        quantization=quantization,
        block_size=block_size,
        quantization_method=quantization_method,
        quantization_rewriting=quantization_rewriting,
        contrib_ops=contrib_ops,
        weight_container=ExtendedModelContainer() if large_model else None,
        external_threshold=external_threshold,
    )
    artifact = _build_block_artifact(
        block_builder,
        optimize=optimize,
        inline=inline,
        return_optimize_report=return_optimize_report,
    )
    if encoder_component is not None:
        assert artifact.pipeline is not None
        encoder_builder = get_block_builder_class(model, encoder_component)(
            OnnxLightGraphBuilder(
                builder.opsets,
                ir_version=builder.ir_version,
                optimization_options=builder.optimization_options,
                convert_options=builder.convert_options,
                verbose=builder.verbose,
            ),
            model,
            quantization=quantization,
            block_size=block_size,
            quantization_method=quantization_method,
            quantization_rewriting=quantization_rewriting,
            contrib_ops=False,
            weight_container=ExtendedModelContainer() if large_model else None,
            external_threshold=external_threshold,
        )
        # Native generation shares a context across stages. Only the public
        # feeds and encoder outputs may keep names shared with the decoder.
        artifact.pipeline.encoder = _build_block_artifact(
            encoder_builder,
            optimize=optimize,
            inline=inline,
            return_optimize_report=False,
            prefix="encoder/",
        )
    if filename is not None:
        artifact.save(filename)
    return artifact


def _prefix_plan(plan: RewritingProto, prefix: str, keep: Set[str]):
    """
    Renames the tensors and nodes created by the uncaptured rewriting *plan*
    like :func:`onnx_light.onnx.compose.add_prefix` renames the model it applies to.
    """

    def rename(name: str) -> str:
        return name if not name or name in keep else f"{prefix}{name}"

    for edit in plan.rewrites:
        for init in edit.added_initializers:
            init.name = rename(str(init.name))
        for node in [*edit.added_nodes, *edit.initializer_calls]:
            if node.name:
                node.name = rename(str(node.name))
            for field in ("input", "output"):
                names = [rename(str(name)) for name in getattr(node, field)]
                node.ClearField(field)
                getattr(node, field).extend(names)


def _build_block_artifact(
    block_builder: BlockBuilder,
    *,
    optimize: bool,
    inline: bool,
    return_optimize_report: bool,
    config: Optional[Any] = None,
    generation_config: Optional[Any] = None,
    prefix: Optional[str] = None,
) -> ExportArtifact:
    block_builder.build()
    recorder = block_builder.version_recorder
    keep_names = set(recorder.boundary_names()) if recorder is not None else set()
    for linear in block_builder.quantized_linears:
        keep_names |= {linear.x, linear.weight, linear.output}
    artifact = block_builder.builder.to_onnx(
        optimize=optimize,
        inline=inline,
        return_optimize_report=return_optimize_report,
        keep_names=keep_names,
    )
    proto = artifact.get_proto(include_weights=False)
    container = block_builder.weight_container
    models = [proto]
    plan = None
    if block_builder.quantization_rewriting:
        # The initializer calls read the float weights spilled during construction.
        if container is not None:
            container.model_proto = proto
            models.append(
                container.get_model_with_data(
                    {linear.weight for linear in block_builder.quantized_linears}
                )
            )
        plan = block_builder.make_quantization_plan(models[-1])
    if prefix is not None:
        # The rewriting is prefixed like the model, it must not be captured before.
        if recorder is not None:
            raise NotImplementedError("A prefixed model cannot hold a contrib rewriting.")
        keep = {str(v.name) for v in [*proto.graph.input, *proto.graph.output]}
        for model in models:
            add_prefix(
                model,
                prefix,
                rename_inputs=False,
                rename_outputs=False,
                rename_functions=False,
                inplace=True,
            )
        if plan is not None:
            _prefix_plan(plan, prefix, keep)
    quantization_rewriting = (
        None if plan is None else GraphBuilder(models[-1]).capture_rewritings(plan)
    )
    if container is not None:
        container.model_proto = proto
        container.externalize_initializers(block_builder.external_threshold)
        artifact.container = container
    for input_name, output_name in block_builder.cache_bindings:
        binding = proto.graph.persistent_bindings.add()
        binding.input_name = input_name
        binding.output_name = output_name
    if recorder is not None:
        proto.add_rewriting(
            CONTRIB_VERSION, recorder.make_rewriting(block_builder, proto, CONTRIB_VERSION)
        )
    if quantization_rewriting is not None:
        assert block_builder.quantization is not None
        proto.add_rewriting(block_builder.quantization, quantization_rewriting)
    if block_builder.cache_bindings:
        model = block_builder.model
        artifact.pipeline = make_generation_pipeline(
            config if config is not None else model.config,
            (
                generation_config
                if generation_config is not None
                else getattr(model, "generation_config", None)
            ),
        )
    return artifact


__all__ = [
    "BLOCK_BUILDERS",
    "BLOCK_COMPONENT_BUILDERS",
    "CONTRIB_REWRITING",
    "BlockBuilder",
    "Gemma3DecoderBlockBuilder",
    "Gemma3VisionBlockBuilder",
    "KronosDecodeS1BlockBuilder",
    "KronosDecodeS1CachedBlockBuilder",
    "KronosDecodeS2BlockBuilder",
    "KronosDecodeS2PaddedBlockBuilder",
    "KronosTokenizerDecodeBlockBuilder",
    "KronosTokenizerEncodeBlockBuilder",
    "LlamaBlockBuilder",
    "Qwen3_5BlockBuilder",
    "RotaryContext",
    "VersionRecorder",
    "VersionedMethod",
    "WhisperDecoderBlockBuilder",
    "WhisperEncoderBlockBuilder",
    "build_block_checkpoint",
    "build_block_model",
    "dequantize_weight",
    "get_block_builder_class",
    "get_quantization_method",
    "make_matmul_nbits_function",
    "make_quantize_weight_function",
    "quantize_weight",
    "versioned",
]
