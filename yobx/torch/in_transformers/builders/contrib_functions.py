"""
Local functions computing the ``com.microsoft`` operators emitted by the block
builders with standard ONNX operators.

A registered operator takes precedence over a local function with the same domain
and name: onnxruntime runs its fused kernels while a runtime without the contrib
operators, such as onnx-light, evaluates the functions. Every function covers the
inputs and attributes the builders use, the docstrings list the limitations.
Numerical attributes are referenced (``ref_attr_name``), so one function serves every
call in a model. The functions are built with
:class:`~yobx.builder.onnxlight.OnnxLightGraphBuilder`.
"""

from typing import Callable, Dict, Optional, Sequence, Tuple, cast

import numpy as np
from onnx_light.onnx import AttributeProto, FunctionProto, GraphProto, TensorProto
from onnx_light.onnx import helper
from ....builder.onnxlight import OnnxLightGraphBuilder

#: Domain of the functions, the one of the operators they replace.
CONTRIB_DOMAIN = "com.microsoft"

_INT64_MAX = np.iinfo(np.int64).max
_FLOAT = TensorProto.FLOAT


def _ints(*values: int) -> np.ndarray:
    """Returns a 1D int64 constant."""
    return np.array(values, dtype=np.int64)


def _builder(opset: int, inputs: Sequence[Tuple[str, int, int]]) -> OnnxLightGraphBuilder:
    """
    Returns a builder declaring the inputs ``(name, element type, rank)``.
    The element types only drive the shape inference while the function is built:
    the function body is not typed, the floating inputs may be float16 or float32.
    """
    g = OnnxLightGraphBuilder(opset)
    for name, elem_type, rank in inputs:
        # Unknown dimensions: onnx-light does not estimate the memory of a node
        # whose attributes are references.
        g.make_tensor_input(name, elem_type, (None,) * rank)
    return g


def _attribute(g: OnnxLightGraphBuilder, attribute: str, kind: int) -> str:
    """Returns a scalar constant holding the value of a function attribute."""
    ref = AttributeProto()
    ref.name = "value_float" if kind == AttributeProto.FLOAT else "value_int"
    ref.ref_attr_name = attribute
    ref.type = kind
    output = cast(str, g.make_node("Constant", [], attributes=[ref], _infer_shapes=False))
    g.set_type(output, _FLOAT if kind == AttributeProto.FLOAT else TensorProto.INT64)
    g.set_shape(output, ())
    return output


def _dim(g: OnnxLightGraphBuilder, x: str, axis: int) -> str:
    """Returns dimension *axis* of *x* as a 1D int64 tensor."""
    return cast(str, g.op.Shape(x, start=axis, end=axis + 1 if axis != -1 else None))


def _to_float(g: OnnxLightGraphBuilder, x: str) -> str:
    """Casts to float32."""
    return cast(str, g.op.Cast(x, to=_FLOAT))


def _function(
    g: OnnxLightGraphBuilder,
    name: str,
    outputs: Sequence[str],
    attributes: Sequence[str] = (),
    defaults: Optional[Dict[str, object]] = None,
    doc_string: Optional[str] = None,
) -> FunctionProto:
    """Declares the outputs and returns the function built by *g*."""
    defaults = defaults or {}
    g.make_tensor_output(list(outputs))
    function = g.inner_builder.to_function(CONTRIB_DOMAIN)
    function.name = name
    # The annotations come from the element types chosen to build the function,
    # the function is not typed.
    function.ClearField("value_info")
    function.attribute.extend(a for a in attributes if a not in defaults)
    function.attribute_proto.extend(helper.make_attribute(k, v) for k, v in defaults.items())
    if doc_string:
        function.doc_string = doc_string
    return function


def _rms(g: OnnxLightGraphBuilder, x32: str, epsilon: str) -> str:
    """Returns ``x32 / sqrt(mean(x32^2, -1) + epsilon)``."""
    mean = g.op.ReduceMean(g.op.Mul(x32, x32), _ints(-1), keepdims=1)
    return cast(str, g.op.Div(x32, g.op.Sqrt(g.op.Add(mean, epsilon))))


def _scale_or_default(g: OnnxLightGraphBuilder, head_dim: str) -> str:
    """Returns the attribute ``scale`` or ``1/sqrt(head_dim)`` if it is zero."""
    scale = _attribute(g, "scale", AttributeProto.FLOAT)
    default = g.op.Reciprocal(g.op.Sqrt(g.op.Cast(head_dim, to=_FLOAT)))
    return cast(
        str,
        g.op.Where(
            g.op.Equal(scale, np.array(0, dtype=np.float32)),
            g.op.Squeeze(default, _ints(0)),
            scale,
        ),
    )


def make_skip_simplified_layer_normalization(opset: int) -> FunctionProto:
    """
    Returns ``com.microsoft.SkipSimplifiedLayerNormalization``:
    ``s = input + skip`` and ``output = s / sqrt(mean(s^2) + epsilon) * gamma``
    computed in float32. The optional ``bias`` input is not supported.
    """
    g = _builder(opset, [("input", _FLOAT, 3), ("skip", _FLOAT, 3), ("gamma", _FLOAT, 1)])
    total = cast(str, g.op.Add("input", "skip", outputs=["input_skip_bias_sum"]))
    x32 = _to_float(g, total)
    epsilon = _attribute(g, "epsilon", AttributeProto.FLOAT)
    mean2 = g.op.ReduceMean(g.op.Mul(x32, x32), _ints(-1), keepdims=1)
    inv = g.op.Reciprocal(g.op.Sqrt(g.op.Add(mean2, epsilon)), outputs=["inv_std_var"])
    g.op.ReduceMean(x32, _ints(-1), keepdims=1, outputs=["mean"])
    norm = g.op.Mul(g.op.Mul(x32, inv), _to_float(g, "gamma"))
    g.op.CastLike(norm, "input", outputs=["output"])
    return _function(
        g,
        "SkipSimplifiedLayerNormalization",
        ["output", "mean", "inv_std_var", "input_skip_bias_sum"],
        defaults={"epsilon": 1e-12},
        doc_string=make_skip_simplified_layer_normalization.__doc__,
    )


def make_rotary_embedding(opset: int) -> FunctionProto:
    """
    Returns ``com.microsoft.RotaryEmbedding`` for a 3D input
    ``(batch, seq, num_heads * head_size)`` and 2D position ids, non-interleaved.
    The rotated dimension is twice the last dimension of ``cos_cache``,
    the remaining dimensions of every head are left unchanged (partial rotary).
    """
    g = _builder(
        opset,
        [
            ("input", _FLOAT, 3),
            ("position_ids", TensorProto.INT64, 2),
            ("cos_cache", _FLOAT, 2),
            ("sin_cache", _FLOAT, 2),
        ],
    )
    cos = g.op.Unsqueeze(g.op.Gather("cos_cache", "position_ids"), _ints(2))
    sin = g.op.Unsqueeze(g.op.Gather("sin_cache", "position_ids"), _ints(2))
    half = _dim(g, "cos_cache", 1)
    rotary = g.op.Mul(half, _ints(2))
    hidden = _dim(g, "input", 2)
    heads = g.op.Unsqueeze(_attribute(g, "num_heads", AttributeProto.INT), _ints(0))
    # num_heads = 0 means the rotation covers the whole head.
    heads = g.op.Where(g.op.Greater(heads, _ints(0)), heads, g.op.Div(hidden, rotary))
    x = g.op.Reshape("input", g.op.Concat(_ints(0, 0), heads, _ints(-1), axis=0))
    last = _ints(-1)
    x1 = g.op.Slice(x, _ints(0), half, last)
    x2 = g.op.Slice(x, half, rotary, last)
    rest = g.op.Slice(x, rotary, _ints(_INT64_MAX), last)
    first = g.op.Sub(g.op.Mul(x1, cos), g.op.Mul(x2, sin))
    second = g.op.Add(g.op.Mul(x2, cos), g.op.Mul(x1, sin))
    rotated = g.op.Concat(first, second, rest, axis=-1)
    g.op.Reshape(rotated, g.op.Shape("input"), outputs=["output"])
    return _function(
        g,
        "RotaryEmbedding",
        ["output"],
        defaults={
            "num_heads": 0,
            "interleaved": 0,
            "rotary_embedding_dim": 0,
            "scale": 1.0,
            "is_packed_batching": 0,
        },
        doc_string=make_rotary_embedding.__doc__,
    )


def make_group_query_attention(opset: int) -> FunctionProto:
    """
    Returns ``com.microsoft.GroupQueryAttention`` for separate query, key and value
    ``(batch, seq, heads * head_size)`` and a cache ``(batch, kv_heads, past, head_size)``
    the new keys and values are appended to. Query ``i`` of batch ``b`` sits at
    position ``seqlens_k[b] + 1 - seq + i`` and attends the keys up to it (causal,
    right padding). The softmax is computed in float32. Rotary, softcap, local window
    and quantized caches are not supported.
    """
    g = _builder(
        opset,
        [
            ("query", _FLOAT, 3),
            ("key", _FLOAT, 3),
            ("value", _FLOAT, 3),
            ("past_key", _FLOAT, 4),
            ("past_value", _FLOAT, 4),
            ("seqlens_k", TensorProto.INT32, 1),
            ("total_sequence_length", TensorProto.INT32, 0),
        ],
    )
    # The dimensions come from the cache, no integer division by an attribute.
    head_dim = _dim(g, "past_key", 3)
    kv_heads = _dim(g, "past_key", 1)

    def split(x: str) -> str:
        shape = g.op.Concat(_ints(0, 0, -1), head_dim, axis=0)
        return cast(str, g.op.Transpose(g.op.Reshape(x, shape), perm=[0, 2, 1, 3]))

    key = cast(str, g.op.Concat("past_key", split("key"), axis=2, outputs=["present_key"]))
    value = cast(
        str, g.op.Concat("past_value", split("value"), axis=2, outputs=["present_value"])
    )
    # (batch, kv_heads, group, seq, head_size) @ (batch, kv_heads, 1, head_size, total)
    query = g.op.Reshape("query", g.op.Concat(_ints(0, 0), kv_heads, _ints(-1), head_dim, axis=0))
    query = g.op.Transpose(query, perm=[0, 2, 3, 1, 4])
    keys_t = g.op.Transpose(g.op.Unsqueeze(key, _ints(2)), perm=[0, 1, 2, 4, 3])
    scores = g.op.Mul(
        _to_float(g, cast(str, g.op.MatMul(query, keys_t))), _scale_or_default(g, head_dim)
    )
    seq = g.op.Squeeze(_dim(g, "query", 1), _ints(0))
    total = g.op.Squeeze(_dim(g, key, 2), _ints(0))
    one = np.array(1, dtype=np.int64)
    zero = np.array(0, dtype=np.int64)
    lengths = g.op.Cast("seqlens_k", to=TensorProto.INT64)
    past = g.op.Sub(g.op.Add(lengths, one), seq)
    positions = g.op.Add(g.op.Unsqueeze(past, _ints(1)), g.op.Range(zero, seq, one))
    allowed = g.op.LessOrEqual(g.op.Range(zero, total, one), g.op.Unsqueeze(positions, _ints(2)))
    allowed = g.op.Unsqueeze(allowed, _ints(1, 2))
    lowest = np.array(np.finfo(np.float32).min, dtype=np.float32)
    probs = g.op.Softmax(g.op.Where(allowed, scores, lowest), axis=-1)
    output = g.op.MatMul(g.op.CastLike(probs, "query"), g.op.Unsqueeze(value, _ints(2)))
    # (batch, kv_heads, group, seq, head_size) -> (batch, seq, kv_heads * group * head_size)
    output = g.op.Transpose(output, perm=[0, 3, 1, 2, 4])
    g.op.Reshape(output, _ints(0, 0, -1), outputs=["output"])
    return _function(
        g,
        "GroupQueryAttention",
        ["output", "present_key", "present_value"],
        attributes=["num_heads", "kv_num_heads"],
        defaults={"scale": 0.0},
        doc_string=make_group_query_attention.__doc__,
    )


def make_linear_attention_gate(opset: int) -> FunctionProto:
    """
    Returns ``com.microsoft.LinearAttentionGate``:
    ``decay = decay_scale * softplus(a + dt_bias)`` computed in float32 and
    ``beta = sigmoid(b)``.
    """
    g = _builder(
        opset,
        [("a", _FLOAT, 3), ("dt_bias", _FLOAT, 1), ("decay_scale", _FLOAT, 1), ("b", _FLOAT, 3)],
    )
    decay = g.op.Mul("decay_scale", g.op.Softplus(g.op.Add(_to_float(g, "a"), "dt_bias")))
    g.op.CastLike(decay, "a", outputs=["decay"])
    g.op.Sigmoid("b", outputs=["beta"])
    return _function(
        g, "LinearAttentionGate", ["decay", "beta"], doc_string=make_linear_attention_gate.__doc__
    )


def make_gated_rms_norm(opset: int) -> FunctionProto:
    """
    Returns ``com.microsoft.GatedRMSNorm`` with ``activation="silu"``:
    every chunk of ``C = len(scale)`` values of ``X`` is divided by its root mean square,
    multiplied by ``scale`` and by ``silu(gate)``, in float32.
    """
    g = _builder(opset, [("X", _FLOAT, 3), ("scale", _FLOAT, 1), ("gate", _FLOAT, 3)])
    shape = g.op.Shape("X")
    chunks = g.op.Concat(g.op.Shape("X", end=-1), _ints(-1), g.op.Shape("scale"), axis=0)
    x32 = cast(str, g.op.Reshape(_to_float(g, "X"), chunks))
    norm = g.op.Mul(
        _rms(g, x32, _attribute(g, "epsilon", AttributeProto.FLOAT)), _to_float(g, "scale")
    )
    gate = _to_float(g, "gate")
    gated = g.op.Mul(g.op.Reshape(norm, shape), g.op.Mul(gate, g.op.Sigmoid(gate)))
    g.op.CastLike(gated, "X", outputs=["Y"])
    return _function(
        g,
        "GatedRMSNorm",
        ["Y"],
        defaults={"epsilon": 1e-5, "activation": "silu"},
        doc_string=make_gated_rms_norm.__doc__,
    )


def make_causal_conv_with_state(opset: int) -> FunctionProto:
    """
    Returns ``com.microsoft.CausalConvWithState`` with ``channels_last=1``,
    ``activation="silu"`` and no bias: a depthwise causal convolution of
    ``input (batch, length, channels)`` preceded by ``past_state
    (batch, kernel - 1, channels)``. ``present_state`` holds the last ``kernel - 1``
    values. From opset 27, it calls the standard operator.
    """
    g = _builder(
        opset,
        [
            ("input", _FLOAT, 3),
            ("weight", _FLOAT, 3),
            ("bias", _FLOAT, 1),
            ("past_state", _FLOAT, 3),
        ],
    )
    sequence = g.op.Transpose("input", perm=[0, 2, 1])
    state = g.op.Transpose("past_state", perm=[0, 2, 1])
    if opset >= 27:
        output, present = g.op.CausalConvWithState(
            sequence, "weight", "", state, activation="silu", outputs=2
        )
    else:
        full = cast(str, g.op.Concat(state, sequence, axis=2))
        kernel = _dim(g, "weight", 2)
        one = np.array(1, dtype=np.int64)
        zero = np.array(0, dtype=np.int64)
        # Output t reads the padded positions t, ..., t + kernel - 1.
        taps = g.op.Add(
            g.op.Unsqueeze(
                g.op.Range(zero, g.op.Squeeze(_dim(g, "input", 1), _ints(0)), one), _ints(1)
            ),
            g.op.Range(zero, g.op.Squeeze(kernel, _ints(0)), one),
        )
        windows = g.op.Gather(_to_float(g, full), taps, axis=2)
        weight = g.op.Unsqueeze(g.op.Reshape(_to_float(g, "weight"), _ints(0, -1)), _ints(1))
        conv = g.op.ReduceSum(g.op.Mul(windows, weight), _ints(-1), keepdims=0)
        output = g.op.CastLike(g.op.Mul(conv, g.op.Sigmoid(conv)), "input")
        start = g.op.Sub(_dim(g, full, 2), g.op.Sub(kernel, _ints(1)))
        present = g.op.Slice(full, start, _ints(_INT64_MAX), _ints(2))
    g.op.Transpose(output, perm=[0, 2, 1], outputs=["output"])
    g.op.Transpose(present, perm=[0, 2, 1], outputs=["present_state"])
    return _function(
        g,
        "CausalConvWithState",
        ["output", "present_state"],
        defaults={"activation": "silu", "channels_last": 1},
        doc_string=make_causal_conv_with_state.__doc__,
    )


def _delta_rule_step(opset: int) -> GraphProto:
    """Returns the Scan body of the gated delta rule, see :func:`make_linear_attention`."""
    g = _builder(
        opset,
        [
            ("step_state", _FLOAT, 4),
            ("step_query", _FLOAT, 3),
            ("step_key", _FLOAT, 3),
            ("step_value", _FLOAT, 3),
            ("step_decay", _FLOAT, 2),
            ("step_beta", _FLOAT, 2),
        ],
    )
    # A subgraph cannot reuse a name of the function body.
    with g.prefix_name_context("step"):
        decay = g.op.Unsqueeze(g.op.Exp("step_decay"), _ints(2, 3))
        state = g.op.Mul("step_state", decay)
        key = g.op.Unsqueeze("step_key", _ints(3))
        memory = g.op.ReduceSum(g.op.Mul(state, key), _ints(2), keepdims=0)
        delta = g.op.Mul(g.op.Sub("step_value", memory), g.op.Unsqueeze("step_beta", _ints(2)))
        new_state = g.op.Add(
            state, g.op.Mul(key, g.op.Unsqueeze(delta, _ints(2))), outputs=["step_new_state"]
        )
        query = g.op.Unsqueeze("step_query", _ints(3))
        g.op.ReduceSum(g.op.Mul(new_state, query), _ints(2), keepdims=0, outputs=["step_output"])
    g.make_tensor_output(["step_new_state", "step_output"])
    graph = g.inner_builder.to_graph()
    graph.name = "gated_delta_step"
    return graph


def make_linear_attention(opset: int) -> FunctionProto:
    """
    Returns ``com.microsoft.LinearAttention`` for ``update_rule="gated_delta"``,
    ``q_num_heads <= kv_num_heads`` (every query and key head is shared by
    ``kv_num_heads / q_num_heads`` adjacent value heads) and a 4D ``past_state``.
    From opset 29, it calls the standard operator with ``v_num_heads``, before,
    a ``Scan`` runs the recurrence in float32.
    """
    g = _builder(
        opset,
        [
            ("query", _FLOAT, 3),
            ("key", _FLOAT, 3),
            ("value", _FLOAT, 3),
            ("past_state", _FLOAT, 4),
            ("decay", _FLOAT, 3),
            ("beta", _FLOAT, 3),
        ],
    )
    if opset >= 29:
        refs = []
        for name, ref, kind in (
            ("update_rule", "update_rule", AttributeProto.STRING),
            ("scale", "scale", AttributeProto.FLOAT),
            ("q_num_heads", "q_num_heads", AttributeProto.INT),
            ("kv_num_heads", "q_num_heads", AttributeProto.INT),
            ("v_num_heads", "kv_num_heads", AttributeProto.INT),
        ):
            attribute = AttributeProto()
            attribute.name, attribute.ref_attr_name, attribute.type = name, ref, kind
            refs.append(attribute)
        # The attribute values are only known when the function is called.
        g.make_node(
            "LinearAttention",
            ["query", "key", "value", "past_state", "decay", "beta"],
            outputs=["output", "present_state"],
            attributes=refs,
            _infer_shapes=False,
        )
        g.set_type("output", _FLOAT)
        g.set_rank("output", 3)
        g.set_type("present_state", _FLOAT)
        g.set_rank("present_state", 4)
    else:
        # The dimensions come from the state, no integer division by an attribute.
        state = _to_float(g, "past_state")
        key_dim = _dim(g, state, 2)
        value_dim = _dim(g, state, 3)
        kv_heads = _dim(g, state, 1)
        value = g.op.Reshape(
            _to_float(g, "value"), g.op.Concat(_ints(0, 0), kv_heads, value_dim, axis=0)
        )
        repeated_shape = g.op.Concat(g.op.Shape(value, end=3), key_dim, axis=0)

        def repeat_heads(x: str) -> str:
            split = cast(
                str,
                g.op.Reshape(_to_float(g, x), g.op.Concat(_ints(0, 0, -1, 1), key_dim, axis=0)),
            )
            # Expand broadcasts the unit axis to repeat = kv_heads / heads.
            ones = g.op.Concat(
                _ints(1, 1, 1), g.op.Div(kv_heads, _dim(g, split, 2)), _ints(1), axis=0
            )
            return cast(str, g.op.Reshape(g.op.Expand(split, ones), repeated_shape))

        query = g.op.Mul(repeat_heads("query"), _scale_or_default(g, key_dim))
        key = repeat_heads("key")
        final, output = g.op.Scan(
            state,
            query,
            key,
            value,
            _to_float(g, "decay"),
            _to_float(g, "beta"),
            body=_delta_rule_step(opset),
            num_scan_inputs=5,
            scan_input_axes=[1, 1, 1, 1, 1],
            scan_output_axes=[1],
            outputs=2,
        )
        g.op.CastLike(final, "past_state", outputs=["present_state"])
        g.op.CastLike(g.op.Reshape(output, _ints(0, 0, -1)), "query", outputs=["output"])
    return _function(
        g,
        "LinearAttention",
        ["output", "present_state"],
        attributes=["q_num_heads", "kv_num_heads"],
        defaults={"update_rule": "gated_delta", "scale": 0.0, "chunk_size": 64},
        doc_string=make_linear_attention.__doc__,
    )


#: Factories of the local functions, indexed by operator type.
CONTRIB_FUNCTIONS: Dict[str, Callable[[int], FunctionProto]] = {
    "CausalConvWithState": make_causal_conv_with_state,
    "GatedRMSNorm": make_gated_rms_norm,
    "GroupQueryAttention": make_group_query_attention,
    "LinearAttention": make_linear_attention,
    "LinearAttentionGate": make_linear_attention_gate,
    "RotaryEmbedding": make_rotary_embedding,
    "SkipSimplifiedLayerNormalization": make_skip_simplified_layer_normalization,
}
