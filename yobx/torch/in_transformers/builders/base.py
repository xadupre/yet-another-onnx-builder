"""
Provides :class:`BlockBuilder`, the base class assembling a causal language
model block by block into an existing
:class:`~yobx.builder.onnxlight.OnnxLightGraphBuilder`.

Unlike the other export strategies, nothing is traced: the builder reads the
loaded weights and appends one ONNX subgraph per Transformer block, the same
way mbext (``modelbuilder``) does.
"""

import dataclasses
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, cast

import numpy as np
import torch
from onnx_light.onnx import FunctionProto, TensorProto

from ....builder.onnxlight import OnnxLightGraphBuilder
from ....container import ExtendedModelContainer
from ...torch_helper import to_numpy, torch_dtype_to_onnx_dtype
from ..classes.llama_attention import _apply_rope, _repeat_kv, _standard_attention
from .contrib_functions import CONTRIB_DOMAIN, CONTRIB_FUNCTIONS
from .quantization import (
    MATMUL_NBITS_LOCAL_DOMAIN,
    QUANTIZATION_BITS,
    make_matmul_nbits_function,
    matmul_nbits_function_name,
    quantize_matmul_nbits,
)
from .versions import VersionRecorder, versioned

#: Version using fused operators from domain ``com.microsoft`` (onnxruntime).
CONTRIB_VERSION = "com.microsoft"


@dataclasses.dataclass
class RotaryContext:
    """
    Describes the default rotary position embedding shared by every layer
    for the versions computing it themselves.

    :param position_ids: name of the INT64 ``(batch, sequence)`` positions
    :param attention_mask: name of the INT64 ``(batch, total_sequence)`` mask
    :param inv_freq: inverse frequencies
    :param scaling: factor applied to the cosine and the sine
    :param max_positions: maximum number of positions
    """

    position_ids: str
    attention_mask: str
    inv_freq: torch.Tensor
    scaling: float
    max_positions: int


class BlockBuilder:
    """
    Appends a decoder-only causal language model to an existing builder.

    The produced graph takes INT64 ``input_ids``, ``attention_mask`` and
    ``position_ids`` and one ``past_key_values.<i>.key`` /
    ``past_key_values.<i>.value`` pair per layer; it returns ``logits`` and
    ``present.<i>.key`` / ``present.<i>.value``. :attr:`cache_bindings`
    pairs every past input with its present output.

    Subclasses implement :meth:`build` for one architecture.

    :param builder: builder receiving the nodes, its main opset must be >= 18
    :param model: model in evaluation mode, its dtype gives the activation type
        (float32, float16 or bfloat16)
    :param quantization: None (no quantization), ``"int2"``, ``"int4"`` or ``"int8"``.
        Linear weights are quantized symmetrically by blocks along the input
        dimension; activations and the cache keep the model dtype.
    :param block_size: quantization block size
    :param contrib_ops: methods decorated with
        :func:`~yobx.torch.in_transformers.builders.versions.versioned` build
        their ``"com.microsoft"`` version (fused onnxruntime operators such as
        ``MatMulNBits``, ``GroupQueryAttention``, ``RotaryEmbedding`` or
        ``SkipSimplifiedLayerNormalization``) if True, their standard version
        otherwise; with ``"both"``, the standard version is built and
        :attr:`version_recorder` records the calls needed to build the
        ``"com.microsoft"`` version as a rewriting, see
        :meth:`~yobx.torch.in_transformers.builders.versions.VersionRecorder.make_rewriting`
    :param weight_container: optional container for disk-backed weights
    :param external_threshold: minimum number of elements for a disk-backed weight
    :param weight_loader: optional reader for metadata-only model weights
    :param weight_initializer: optional external tensor factory for metadata-only weights
    """

    #: True if the attention and the normalizations have a ``com.microsoft`` version.
    supports_contrib_fusions = False

    def __init__(
        self,
        builder: OnnxLightGraphBuilder,
        model: torch.nn.Module,
        quantization: Optional[str] = None,
        block_size: int = 32,
        contrib_ops: Union[bool, str] = True,
        *,
        weight_container: Optional[ExtendedModelContainer] = None,
        external_threshold: int = 1024,
        weight_loader: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        weight_initializer: Optional[Callable[[str, torch.Tensor], TensorProto]] = None,
    ):
        if builder.main_opset < 18:
            raise ValueError("Block export requires ONNX opset 18 or newer.")
        if model.training:
            raise ValueError("Block export requires an evaluation-mode model.")
        dtype = next(model.parameters()).dtype
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise NotImplementedError(f"Block export does not support {dtype}.")
        if quantization is not None and quantization not in QUANTIZATION_BITS:
            raise ValueError(
                f"Unexpected quantization={quantization!r}, "
                f"expected None or one of {sorted(QUANTIZATION_BITS)}."
            )
        if not isinstance(contrib_ops, bool) and contrib_ops != "both":
            raise ValueError(f"contrib_ops must be True, False or 'both', not {contrib_ops!r}.")
        if contrib_ops is True and (quantization is not None or self.supports_contrib_fusions):
            if builder.opsets.get("com.microsoft", 1) != 1:
                raise ValueError("Contrib operators require opset 1 of domain 'com.microsoft'.")
            builder.set_opset("com.microsoft", 1)
        if quantization is not None and contrib_ops is not True:
            bits = QUANTIZATION_BITS[quantization]
            key = (MATMUL_NBITS_LOCAL_DOMAIN, matmul_nbits_function_name(bits))
            if key not in builder.functions:
                # Retained: the local function stays a function after inlining.
                builder._import_local_function(
                    make_matmul_nbits_function(bits, builder.main_opset), retain=True
                )
        self.builder = builder
        self.model = model
        self.torch_dtype = dtype
        self.dtype = torch_dtype_to_onnx_dtype(dtype)
        self.quantization = quantization
        self.block_size = block_size
        self.contrib_ops = contrib_ops
        #: version built by the decorated methods, None for the standard one
        self.target_version: Optional[str] = CONTRIB_VERSION if contrib_ops is True else None
        #: records the calls to the decorated methods if ``contrib_ops == "both"``
        self.version_recorder: Optional[VersionRecorder] = (
            VersionRecorder([CONTRIB_VERSION]) if contrib_ops == "both" else None
        )
        #: True while :meth:`VersionRecorder.make_rewriting` builds another version
        self.replaying = False
        #: local functions needed by the rewriting being built, see :meth:`contrib_function`
        self.rewriting_functions: Dict[str, FunctionProto] = {}
        self._initializers: Dict[str, str] = {}
        self._shared: Dict[Tuple[int, str], Any] = {}
        self.weight_container = weight_container
        self.external_threshold = external_threshold
        self.weight_loader = weight_loader
        self.weight_initializer = weight_initializer
        self.cache_bindings: List[Tuple[str, str]] = []

    def weight_value(self, value: torch.Tensor) -> torch.Tensor:
        """Reads a metadata-only parameter on demand."""
        if value.is_meta:
            if self.weight_loader is None:
                raise ValueError("A metadata-only block model requires a weight loader.")
            return self.weight_loader(value)
        return value

    def initializer(self, name: str, value: torch.Tensor) -> str:
        """
        Adds a weight as an initializer and returns its name. While another
        version is built (:attr:`replaying`), it reuses the tensor created for the
        standard version if optimization kept it.
        """
        if self.replaying and (existing := self._initializers.get(name)) is not None:
            if self.builder.has_name(existing):
                return existing
        result = self._make_initializer(name, value)
        if not self.replaying:
            self._initializers[name] = result
        return result

    def constant(self, value: float) -> np.ndarray:
        """
        Returns a scalar in the model dtype, rounded by torch,
        as an array the builder accepts as a constant input.
        """
        return to_numpy(torch.tensor(value, dtype=self.torch_dtype))

    def shared(self, key: str, factory: Callable[[], Any]) -> Any:
        """Returns ``factory()``, computed once per builder and *key*."""
        full_key = (id(self.builder), key)
        if full_key not in self._shared:
            self._shared[full_key] = factory()
        return self._shared[full_key]

    def _make_initializer(self, name: str, value: torch.Tensor) -> str:
        if value.is_meta and self.weight_initializer is not None:
            g = self.builder
            tensor = self.weight_initializer(name, value)
            name = g.make_initializer(name, tensor)
            if tensor.data_type != self.dtype:
                return cast(str, g.op.Cast(name, to=self.dtype))
            return name
        return self.array_initializer(name, to_numpy(self.weight_value(value)))

    def array_initializer(self, name: str, value: np.ndarray) -> str:
        """Adds a weight array, spilling eligible values before native graph construction."""
        g = self.builder
        # The rewriting embeds the initializers created for another version.
        if (
            self.weight_container is None
            or value.size < self.external_threshold
            or self.replaying
        ):
            return g.make_initializer(name, value)
        if g.has_name(name):
            name = g.unique_name(name)
        return g.make_initializer(
            name, self.weight_container.add_file_initializer(name, value), give_unique_name=False
        )

    def linear(self, x: str, layer: torch.nn.Linear, name: str) -> str:
        """Appends a linear projection, quantized if :attr:`quantization` is set."""
        g = self.builder
        if self.quantization is None:
            if self.weight_initializer is not None:
                stored = self.initializer(f"{name}.weight", layer.weight)
                transposed = g.op.Transpose(stored, perm=[1, 0])
            else:
                transposed = self.initializer(f"{name}.weight", self.weight_value(layer.weight).T)
            x = cast(str, g.op.MatMul(x, transposed))
        else:
            weight = self.weight_value(layer.weight)
            bits = QUANTIZATION_BITS[self.quantization]
            n, k = weight.shape
            packed, scales = quantize_matmul_nbits(
                to_numpy(weight.float()), bits, self.block_size
            )
            x = self.matmul_nbits(
                x,
                self.array_initializer(f"{name}.weight_Q{bits}G{self.block_size}", packed),
                self.array_initializer(f"{name}.weight_scale", scales),
                k,
                n,
                bits,
            )
        if layer.bias is not None:
            x = cast(str, g.op.Add(x, self.initializer(f"{name}.bias", layer.bias)))
        return x

    @versioned
    def matmul_nbits(self, x: str, packed: str, scales: str, k: int, n: int, bits: int) -> str:
        """
        Multiplies *x* by a weight quantized by
        :func:`~yobx.torch.in_transformers.builders.quantization.quantize_matmul_nbits`,
        the standard version calls the local function built by
        :func:`~yobx.torch.in_transformers.builders.quantization.make_matmul_nbits_function`.

        :param packed: packed codes
        :param scales: float32 scales
        """
        return self._matmul_nbits(
            x,
            packed,
            scales,
            k,
            n,
            bits,
            matmul_nbits_function_name(bits),
            MATMUL_NBITS_LOCAL_DOMAIN,
        )

    @matmul_nbits.version(CONTRIB_VERSION)
    def _matmul_nbits_contrib(
        self, x: str, packed: str, scales: str, k: int, n: int, bits: int
    ) -> str:
        if self.dtype != TensorProto.FLOAT:
            scales = cast(str, self.builder.op.Cast(scales, to=self.dtype))
        return self._matmul_nbits(x, packed, scales, k, n, bits, "MatMulNBits", "com.microsoft")

    def _matmul_nbits(
        self,
        x: str,
        packed: str,
        scales: str,
        k: int,
        n: int,
        bits: int,
        op_type: str,
        domain: str,
    ) -> str:
        g = self.builder
        shape = (*g.get_shape(x)[:-1], n)
        y = cast(
            str,
            g.make_node(
                op_type,
                [x, packed, scales],
                domain=domain,
                K=k,
                N=n,
                bits=bits,
                block_size=self.block_size,
            ),
        )
        # Neither the contrib operator nor the local function has native shape inference.
        g.set_type(y, self.dtype)
        g.set_shape(y, shape)
        return y

    @versioned
    def rms_norm(self, x: str, weight: torch.Tensor, eps: float, name: str) -> str:
        """Appends an RMS normalization computed in float32."""
        g = self.builder
        x32 = g.op.Cast(x, to=TensorProto.FLOAT) if self.dtype != TensorProto.FLOAT else x
        variance = g.op.ReduceMean(g.op.Mul(x32, x32), np.array([-1], dtype=np.int64))
        denom = g.op.Sqrt(g.op.Add(variance, np.array(eps, dtype=np.float32)))
        norm = g.op.Div(x32, denom)
        if self.dtype != TensorProto.FLOAT:
            norm = g.op.Cast(norm, to=self.dtype)
        return cast(str, g.op.Mul(norm, self.initializer(f"{name}.weight", weight)))

    @rms_norm.version(
        CONTRIB_VERSION,
        available=lambda self, *args, **kwargs: self.supports_contrib_fusions
        and self.builder.main_opset >= 23,
    )
    def _rms_norm_contrib(self, x: str, weight: torch.Tensor, eps: float, name: str) -> str:
        return cast(
            str,
            self.builder.op.RMSNormalization(
                x, self.initializer(f"{name}.weight", weight), epsilon=eps, stash_type=1
            ),
        )

    @versioned
    def residual_rms_norm(
        self, x: str, residual: str, weight: torch.Tensor, eps: float, name: str
    ) -> Tuple[str, str]:
        """Returns ``x + residual`` and its RMS normalization."""
        total = cast(str, self.builder.op.Add(x, residual))
        return total, self.rms_norm(total, weight, eps, name)

    @residual_rms_norm.version(
        CONTRIB_VERSION, available=lambda self, *args, **kwargs: self.supports_contrib_fusions
    )
    def _residual_rms_norm_contrib(
        self, x: str, residual: str, weight: torch.Tensor, eps: float, name: str
    ) -> Tuple[str, str]:
        g = self.builder
        shape = g.get_shape(x)
        outputs = [g.unique_name("skip_norm"), "", "", g.unique_name("skip_sum")]
        self.contrib_function("SkipSimplifiedLayerNormalization")
        g.make_node(
            "SkipSimplifiedLayerNormalization",
            [x, residual, self.initializer(f"{name}.weight", weight)],
            outputs=outputs,
            domain="com.microsoft",
            epsilon=eps,
        )
        for output in (outputs[0], outputs[3]):
            g.set_type(output, self.dtype)
            g.set_shape(output, shape)
        return outputs[3], outputs[0]

    def contrib_function(self, op_type: str):
        """
        Adds the local function computing ``com.microsoft.<op_type>`` with standard
        operators, see :mod:`yobx.torch.in_transformers.builders.contrib_functions`.
        Runtimes implementing the operator, such as onnxruntime, run their kernel,
        the others evaluate the function. While a rewriting is built, the function
        is stored in :attr:`rewriting_functions` and added by the rewriting.
        """
        g = self.builder
        if (CONTRIB_DOMAIN, op_type) in g.functions or (
            self.replaying and op_type in self.rewriting_functions
        ):
            return
        function = CONTRIB_FUNCTIONS[op_type](g.main_opset)
        if self.replaying:
            self.rewriting_functions[op_type] = function
        else:
            # Retained: the local function stays a function after inlining.
            g._import_local_function(function, retain=True)

    def _contrib_node(
        self, op_type: str, inputs: List[str], shape: Tuple, dtype: Optional[int] = None, **kwargs
    ) -> str:
        """Appends a single-output ``com.microsoft`` node and declares its type and shape."""
        g = self.builder
        self.contrib_function(op_type)
        output = cast(str, g.make_node(op_type, inputs, domain="com.microsoft", **kwargs))
        g.set_type(output, self.dtype if dtype is None else dtype)
        g.set_shape(output, shape)
        return output

    def layer_norm(self, x: str, layer: torch.nn.LayerNorm, name: str) -> str:
        """Appends a layer normalization over the last axis computed in float32."""
        g = self.builder
        x32 = g.op.Cast(x, to=TensorProto.FLOAT) if self.dtype != TensorProto.FLOAT else x
        weight = self.initializer(f"{name}.weight", layer.weight)
        bias = self.initializer(f"{name}.bias", layer.bias)
        if self.dtype != TensorProto.FLOAT:
            weight = g.op.Cast(weight, to=TensorProto.FLOAT)
            bias = g.op.Cast(bias, to=TensorProto.FLOAT)
        norm = g.op.LayerNormalization(x32, weight, bias, axis=-1, epsilon=layer.eps)
        return cast(
            str, g.op.Cast(norm, to=self.dtype) if self.dtype != TensorProto.FLOAT else norm
        )

    def gelu(self, x: str, approximate: str = "none") -> str:
        """
        Appends the GELU computed in float32, the ``Gelu`` operator if the
        opset is >= 20, ``0.5 * x * (1 + erf(x / sqrt(2)))`` otherwise.

        :param approximate: ``"none"`` for the exact GELU, ``"tanh"`` for
            ``0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x ** 3)))``
        """
        if approximate not in ("none", "tanh"):
            raise ValueError(f"Unexpected approximate={approximate!r}.")
        g = self.builder
        x32 = g.op.Cast(x, to=TensorProto.FLOAT) if self.dtype != TensorProto.FLOAT else x
        if g.main_opset >= 20:
            y = g.op.Gelu(x32, approximate=approximate)
        else:
            if approximate == "tanh":
                cube = g.op.Mul(g.op.Mul(x32, x32), x32)
                inner = g.op.Add(x32, g.op.Mul(cube, np.array(0.044715, dtype=np.float32)))
                inner = g.op.Mul(inner, np.array((2 / np.pi) ** 0.5, dtype=np.float32))
                activation = g.op.Tanh(inner)
            else:
                activation = g.op.Erf(g.op.Mul(x32, np.array(2**-0.5, dtype=np.float32)))
            y = g.op.Mul(
                g.op.Mul(x32, np.array(0.5, dtype=np.float32)),
                g.op.Add(activation, np.array(1, dtype=np.float32)),
            )
        return cast(str, g.op.Cast(y, to=self.dtype) if self.dtype != TensorProto.FLOAT else y)

    def gelu_mlp(
        self,
        x: str,
        fc1: torch.nn.Linear,
        fc2: torch.nn.Linear,
        name: str,
        approximate: str = "none",
    ) -> str:
        """Appends ``fc2(gelu(fc1(x)))``, see :meth:`gelu` for *approximate*."""
        h = self.gelu(self.linear(x, fc1, f"{name}.fc1"), approximate)
        return self.linear(h, fc2, f"{name}.fc2")

    def rotary_embeddings(
        self, position_ids: str, inv_freq: torch.Tensor, scaling: float = 1.0
    ) -> Tuple[str, str]:
        """Computes the cosine and sine shared by every layer."""
        g = self.builder
        positions = g.op.Cast(
            g.op.Unsqueeze(position_ids, np.array([-1], dtype=np.int64)), to=TensorProto.FLOAT
        )
        freqs = g.op.Mul(positions, self.initializer("rotary.inv_freq", inv_freq.float()))
        embedding = g.op.Concat(freqs, freqs, axis=-1)
        cos, sin = g.op.Cos(embedding), g.op.Sin(embedding)
        if scaling != 1.0:
            factor = np.array(scaling, dtype=np.float32)
            cos, sin = g.op.Mul(cos, factor), g.op.Mul(sin, factor)
        axes = np.array([1], dtype=np.int64)
        return (
            cast(str, g.op.Unsqueeze(g.op.Cast(cos, to=self.dtype), axes)),
            cast(str, g.op.Unsqueeze(g.op.Cast(sin, to=self.dtype), axes)),
        )

    def causal_mask(self, past: str, attention_mask: str) -> str:
        """Combines the causal mask with the padding mask into an additive mask."""
        g = self.builder
        past_len = g.op.Gather(g.op.Shape(past), np.array(2, dtype=np.int64))
        total_len = g.op.Gather(g.op.Shape(attention_mask), np.array(1, dtype=np.int64))
        one = np.array(1, dtype=np.int64)
        query = g.op.Range(past_len, total_len, one)
        key = g.op.Range(np.array(0, dtype=np.int64), total_len, one)
        causal = g.op.LessOrEqual(key, g.op.Unsqueeze(query, np.array([1], dtype=np.int64)))
        visible = g.op.Cast(attention_mask, to=TensorProto.BOOL)
        mask = g.op.And(causal, g.op.Unsqueeze(visible, np.array([1, 2], dtype=np.int64)))
        mask = g.op.Where(
            mask,
            np.array(0, dtype=np.float32),
            np.array(torch.finfo(self.torch_dtype).min, dtype=np.float32),
        )
        return cast(
            str, g.op.Cast(mask, to=self.dtype) if self.dtype != TensorProto.FLOAT else mask
        )

    def split_heads(self, x: str, heads: int, head_dim: int) -> str:
        """Reshapes ``(batch, seq, heads * head_dim)`` into ``(batch, heads, seq, head_dim)``."""
        g = self.builder
        x = cast(str, g.op.Reshape(x, np.array([0, 0, heads, head_dim], dtype=np.int64)))
        return cast(str, g.op.Transpose(x, perm=[0, 2, 1, 3]))

    def scaled_dot_product_attention(
        self, query: str, key: str, value: str, mask: Optional[str], scaling: float, name: str
    ) -> str:
        """
        Appends ``softmax(query @ key^T * scaling + mask) @ value`` on
        ``(batch, heads, seq, head_dim)`` tensors, the softmax is computed in float32.
        It uses the ``Attention`` operator if the opset is >= 23, *key* and *value*
        may then have fewer heads than *query*, basic operators otherwise.
        """
        g = self.builder
        if g.main_opset < 23:
            return cast(
                str, _standard_attention(g, query, key, value, mask, scaling, self.dtype, name)
            )
        inputs = [query, key, value] if mask is None else [query, key, value, mask]
        return cast(
            str,
            g.op.Attention(
                *inputs, scale=scaling, softmax_precision=TensorProto.FLOAT, name=name
            ),
        )

    def grouped_query_attention(
        self,
        x: str,
        projections: Tuple[torch.nn.Linear, torch.nn.Linear, torch.nn.Linear, torch.nn.Linear],
        heads: int,
        kv_heads: int,
        head_dim: int,
        scaling: float,
        cos: str,
        sin: str,
        mask: str,
        past: Tuple[str, str],
        name: str,
        *,
        qk_norm: Optional[Tuple[Tuple[torch.Tensor, float], Tuple[torch.Tensor, float]]] = None,
        rotary: Optional[RotaryContext] = None,
    ) -> Tuple[str, Tuple[str, str]]:
        """
        Appends the projections and the rotary self-attention with a key/value cache,
        see :meth:`attention`.

        :param projections: query, key, value and output projections
        :return: the projected output and the present key and value
        """
        q_proj, k_proj, v_proj, o_proj = projections
        output, present = self.attention(
            self.linear(x, q_proj, f"{name}.q_proj"),
            self.linear(x, k_proj, f"{name}.k_proj"),
            self.linear(x, v_proj, f"{name}.v_proj"),
            heads,
            kv_heads,
            head_dim,
            scaling,
            cos,
            sin,
            mask,
            past,
            name,
            qk_norm=qk_norm,
            rotary=rotary,
        )
        return self.linear(output, o_proj, f"{name}.o_proj"), present

    @versioned
    def attention(
        self,
        query: str,
        key: str,
        value: str,
        heads: int,
        kv_heads: int,
        head_dim: int,
        scaling: float,
        cos: str,
        sin: str,
        mask: str,
        past: Tuple[str, str],
        name: str,
        *,
        qk_norm: Optional[Tuple[Tuple[torch.Tensor, float], Tuple[torch.Tensor, float]]] = None,
        rotary: Optional[RotaryContext] = None,
    ) -> Tuple[str, Tuple[str, str]]:
        """
        Appends the rotary self-attention of projected ``(batch, seq, heads * head_dim)``
        queries, keys and values with a key/value cache. The ``"com.microsoft"``
        version uses ``RotaryEmbedding`` and ``GroupQueryAttention``, it requires
        *rotary* and, like onnxruntime-genai, a key/value cache without left padding.

        :param cos: cosine computed by :meth:`rotary_embeddings`
        :param sin: sine computed by :meth:`rotary_embeddings`
        :param mask: additive mask computed by :meth:`causal_mask`
        :param qk_norm: optional RMS norm weights and epsilons for query and key heads
        :param rotary: positions and frequencies needed by the ``"com.microsoft"`` version
        :return: the attention output and the present key and value
        """
        g = self.builder
        query = self.split_heads(query, heads, head_dim)
        key = self.split_heads(key, kv_heads, head_dim)
        value = self.split_heads(value, kv_heads, head_dim)
        if qk_norm is not None:
            query = self.rms_norm(query, *qk_norm[0], f"{name}.q_norm")
            key = self.rms_norm(key, *qk_norm[1], f"{name}.k_norm")
        query = _apply_rope(g, query, cos, sin, head_dim, name)
        key = _apply_rope(g, key, cos, sin, head_dim, name)
        key = cast(str, g.op.Concat(past[0], key, axis=2))
        value = cast(str, g.op.Concat(past[1], value, axis=2))
        if g.main_opset >= 23:
            # Attention handles grouped key/value heads without repeating them.
            output = self.scaled_dot_product_attention(query, key, value, mask, scaling, name)
        else:
            groups = heads // kv_heads
            output = self.scaled_dot_product_attention(
                query,
                _repeat_kv(g, key, groups, kv_heads, head_dim, name),
                _repeat_kv(g, value, groups, kv_heads, head_dim, name),
                mask,
                scaling,
                name,
            )
        output = cast(
            str,
            g.op.Reshape(
                g.op.Transpose(output, perm=[0, 2, 1, 3]),
                np.array([0, 0, heads * head_dim], dtype=np.int64),
            ),
        )
        return output, (key, value)

    @attention.version(
        CONTRIB_VERSION,
        available=lambda self, *args, rotary=None, **kwargs: rotary is not None
        and self.supports_contrib_fusions,
    )
    def _attention_contrib(
        self,
        query: str,
        key: str,
        value: str,
        heads: int,
        kv_heads: int,
        head_dim: int,
        scaling: float,
        cos: str,
        sin: str,
        mask: str,
        past: Tuple[str, str],
        name: str,
        *,
        qk_norm: Optional[Tuple[Tuple[torch.Tensor, float], Tuple[torch.Tensor, float]]] = None,
        rotary: Optional[RotaryContext] = None,
    ) -> Tuple[str, Tuple[str, str]]:
        assert rotary is not None
        g = self.builder
        batch_seq = g.get_shape(query)[:-1]
        if qk_norm is not None:
            query = self._heads_rms_norm(query, heads, head_dim, *qk_norm[0], f"{name}.q_norm")
            key = self._heads_rms_norm(key, kv_heads, head_dim, *qk_norm[1], f"{name}.k_norm")
        caches = self.shared("rotary_caches", lambda: self._rotary_caches(rotary))
        query, key = (
            self._contrib_node(
                "RotaryEmbedding",
                [states, rotary.position_ids, *caches],
                g.get_shape(states),
                interleaved=0,
                num_heads=n_heads,
            )
            for states, n_heads in ((query, heads), (key, kv_heads))
        )
        lengths = self.shared("sequence_lengths", lambda: self._sequence_lengths(rotary))
        self.contrib_function("GroupQueryAttention")
        outputs = g.make_node(
            "GroupQueryAttention",
            [query, key, value, past[0], past[1], *lengths],
            outputs=3,
            domain="com.microsoft",
            num_heads=heads,
            kv_num_heads=kv_heads,
            scale=scaling,
        )
        output, present_key, present_value = cast(Tuple[str, str, str], outputs)
        g.set_type(output, self.dtype)
        g.set_shape(output, (*batch_seq, heads * head_dim))
        past_shape = g.get_shape(past[0])
        total_shape = (*past_shape[:2], f"{past_shape[2]}+{batch_seq[1]}", past_shape[3])
        for present in (present_key, present_value):
            g.set_type(present, self.dtype)
            g.set_shape(present, total_shape)
        return output, (present_key, present_value)

    def _rotary_caches(self, rotary: RotaryContext) -> Tuple[str, str]:
        """
        Returns the ``(max_positions, head_dim / 2)`` cosine and sine caches
        consumed by ``com.microsoft.RotaryEmbedding``.
        """
        positions = torch.arange(rotary.max_positions, dtype=torch.float32)
        freqs = torch.outer(positions, rotary.inv_freq.detach().float().cpu())
        return (
            self.initializer(
                "rotary.cos_cache", (freqs.cos() * rotary.scaling).to(self.torch_dtype)
            ),
            self.initializer(
                "rotary.sin_cache", (freqs.sin() * rotary.scaling).to(self.torch_dtype)
            ),
        )

    def _sequence_lengths(self, rotary: RotaryContext) -> Tuple[str, str]:
        """
        Returns ``seqlens_k`` (number of attended tokens minus one per batch)
        and ``total_sequence_length`` consumed by ``com.microsoft.GroupQueryAttention``.
        """
        g = self.builder
        mask = rotary.attention_mask
        seqlens = g.op.Sub(
            g.op.ReduceSum(mask, np.array([1], dtype=np.int64), keepdims=0),
            np.array(1, dtype=np.int64),
        )
        total = g.op.Gather(g.op.Shape(mask), np.array(1, dtype=np.int64))
        return (
            cast(str, g.op.Cast(seqlens, to=TensorProto.INT32)),
            cast(str, g.op.Cast(total, to=TensorProto.INT32)),
        )

    def _heads_rms_norm(
        self, x: str, heads: int, head_dim: int, weight: torch.Tensor, eps: float, name: str
    ) -> str:
        """Applies :meth:`rms_norm` to every head of ``(batch, seq, heads * head_dim)``."""
        g = self.builder
        split = cast(str, g.op.Reshape(x, np.array([0, 0, heads, head_dim], dtype=np.int64)))
        normed = self.rms_norm(split, weight, eps, name)
        return cast(str, g.op.Reshape(normed, np.array([0, 0, heads * head_dim], dtype=np.int64)))

    def swiglu_mlp(
        self,
        x: str,
        gate_proj: torch.nn.Linear,
        up_proj: torch.nn.Linear,
        down_proj: torch.nn.Linear,
        name: str,
    ) -> str:
        """
        Appends ``down_proj(silu(gate_proj(x)) * up_proj(x))``.
        SiLU is computed in float32 and rounded once, as torch does for half types.
        """
        g = self.builder
        gate = self.linear(x, gate_proj, f"{name}.gate_proj")
        up = self.linear(x, up_proj, f"{name}.up_proj")
        if self.dtype != TensorProto.FLOAT:
            gate32 = g.op.Cast(gate, to=TensorProto.FLOAT)
            silu = g.op.Cast(g.op.Mul(gate32, g.op.Sigmoid(gate32)), to=self.dtype)
        else:
            silu = g.op.Mul(gate, g.op.Sigmoid(gate))
        gated = cast(str, g.op.Mul(silu, up))
        return self.linear(gated, down_proj, f"{name}.down_proj")

    def make_inputs(self, num_layers: int, kv_heads: int, head_dim: int) -> List[Tuple[str, str]]:
        """Declares the token inputs and the past key/value inputs, returns the latter."""
        g = self.builder
        g.make_tensor_input("input_ids", TensorProto.INT64, ("batch", "sequence"))
        g.make_tensor_input("attention_mask", TensorProto.INT64, ("batch", "total_sequence"))
        g.make_tensor_input("position_ids", TensorProto.INT64, ("batch", "sequence"))
        past = []
        for i in range(num_layers):
            names = (f"past_key_values.{i}.key", f"past_key_values.{i}.value")
            for name in names:
                g.make_tensor_input(
                    name, self.dtype, ("batch", kv_heads, "past_sequence", head_dim)
                )
            past.append(names)
        return past

    def make_outputs(
        self,
        logits: str,
        vocab_size: int,
        past: List[Tuple[str, str]],
        present: List[Tuple[str, str]],
        kv_heads: int,
        head_dim: int,
    ):
        """Declares ``logits`` and the present key/value outputs."""
        g = self.builder
        g.op.Identity(logits, outputs=["logits"])
        g.make_tensor_output("logits", self.dtype, ("batch", "sequence", vocab_size))
        shape = ("batch", kv_heads, "total_sequence", head_dim)
        for i, (past_names, tensors) in enumerate(zip(past, present)):
            for past_name, tensor, kind in zip(past_names, tensors, ("key", "value")):
                output = f"present.{i}.{kind}"
                g.op.Identity(tensor, outputs=[output])
                g.make_tensor_output(
                    output, self.dtype, g.get_shape(tensor) if g.has_shape(tensor) else shape
                )
                self.cache_bindings.append((past_name, output))

    def build(self) -> None:
        """Appends the whole model to :attr:`builder`."""
        raise NotImplementedError(f"{type(self).__name__} must implement build.")
