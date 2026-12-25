"""
Local functions computing the ``com.microsoft`` operators emitted by the block
builders with standard ONNX operators.

A registered operator takes precedence over a local function with the same domain
and name: onnxruntime runs its fused kernels while a runtime without the contrib
operators, such as onnx-light, evaluates the functions. Every function covers the
inputs and attributes the builders use, the docstrings list the limitations.
Numerical attributes are referenced (``ref_attr_name``), so one function serves every
call in a model.
"""

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from onnx_light.onnx import AttributeProto, FunctionProto, GraphProto, NodeProto, TensorProto
from onnx_light.onnx import helper
from onnx_light.onnx.numpy_helper import from_array

#: Domain of the functions, the one of the operators they replace.
CONTRIB_DOMAIN = "com.microsoft"

_INT64_MAX = np.iinfo(np.int64).max


class _Nodes:
    """
    Collects the nodes of a function body or a subgraph.

    :param scope: prefix of the intermediate names, a subgraph cannot reuse
        a name of its parent graph
    """

    def __init__(self, scope: str = "") -> None:
        self.nodes: List[NodeProto] = []
        self.scope = scope
        self._count = 0

    def name(self, prefix: str) -> str:
        """Returns a new intermediate name."""
        self._count += 1
        return f"{self.scope}{prefix}_{self._count}"

    def op(self, op_type: str, inputs: Sequence[str], n_outputs: int = 1, **kwargs) -> List[str]:
        """Appends a node and returns its outputs."""
        outputs = [self.name(op_type.lower()) for _ in range(n_outputs)]
        self.nodes.append(helper.make_node(op_type, list(inputs), outputs, **kwargs))
        return outputs

    def one(self, op_type: str, inputs: Sequence[str], **kwargs) -> str:
        """Appends a single-output node and returns its output."""
        return self.op(op_type, inputs, **kwargs)[0]

    def to(self, op_type: str, inputs: Sequence[str], output: str, **kwargs) -> str:
        """Appends a node writing the given output."""
        self.nodes.append(helper.make_node(op_type, list(inputs), [output], **kwargs))
        return output

    def const(self, value: np.ndarray) -> str:
        """Returns a constant."""
        name = self.name("cst")
        self.nodes.append(helper.make_node("Constant", [], [name], value=from_array(value, name)))
        return name

    def attr(self, attribute: str, kind: int) -> str:
        """Returns a scalar constant holding the value of a function attribute."""
        name = self.name(attribute)
        node = helper.make_node("Constant", [], [name])
        ref = node.attribute.add()
        ref.name = "value_float" if kind == AttributeProto.FLOAT else "value_int"
        ref.ref_attr_name = attribute
        ref.type = kind
        self.nodes.append(node)
        return name

    def int1(self, *values: int) -> str:
        """Returns a 1D int64 constant."""
        return self.const(np.array(values, dtype=np.int64))

    def to_float(self, x: str) -> str:
        """Casts to float32."""
        return self.one("Cast", [x], to=TensorProto.FLOAT)

    def dim(self, x: str, axis: int) -> str:
        """Returns dimension *axis* of *x* as a 1D int64 tensor."""
        return self.one("Shape", [x], start=axis, end=axis + 1 if axis != -1 else None)

    def slice_last(self, x: str, start: str, end: str) -> str:
        """Slices the last axis between two 1D tensors."""
        return self.one("Slice", [x, start, end, self.int1(-1)])


def _function(
    name: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    body: _Nodes,
    opset: int,
    attributes: Sequence[str] = (),
    defaults: Optional[Dict[str, object]] = None,
    doc_string: Optional[str] = None,
) -> FunctionProto:
    defaults = defaults or {}
    return helper.make_function(
        CONTRIB_DOMAIN,
        name,
        list(inputs),
        list(outputs),
        body.nodes,
        [helper.make_opsetid("", opset)],
        attributes=[a for a in attributes if a not in defaults],
        attribute_protos=[helper.make_attribute(k, v) for k, v in defaults.items()],
        doc_string=doc_string,
    )


def _rms(b: _Nodes, x32: str, epsilon: str) -> str:
    """Returns ``x32 / sqrt(mean(x32^2, -1) + epsilon)``."""
    mean = b.one("ReduceMean", [b.one("Mul", [x32, x32]), b.int1(-1)], keepdims=1)
    return b.one("Div", [x32, b.one("Sqrt", [b.one("Add", [mean, epsilon])])])


def _scale_or_default(b: _Nodes, head_dim: str) -> str:
    """Returns the attribute ``scale`` or ``1/sqrt(head_dim)`` if it is zero."""
    scale = b.attr("scale", AttributeProto.FLOAT)
    default = b.one(
        "Reciprocal", [b.one("Sqrt", [b.one("Cast", [head_dim], to=TensorProto.FLOAT)])]
    )
    zero = b.const(np.array(0, dtype=np.float32))
    return b.one(
        "Where", [b.one("Equal", [scale, zero]), b.one("Squeeze", [default, b.int1(0)]), scale]
    )


def make_skip_simplified_layer_normalization(opset: int) -> FunctionProto:
    """
    Returns ``com.microsoft.SkipSimplifiedLayerNormalization``:
    ``s = input + skip`` and ``output = s / sqrt(mean(s^2) + epsilon) * gamma``
    computed in float32. The optional ``bias`` input is not supported.
    """
    b = _Nodes()
    total = b.to("Add", ["input", "skip"], "input_skip_bias_sum")
    x32 = b.to_float(total)
    epsilon = b.attr("epsilon", AttributeProto.FLOAT)
    mean2 = b.one("ReduceMean", [b.one("Mul", [x32, x32]), b.int1(-1)], keepdims=1)
    inv = b.to("Reciprocal", [b.one("Sqrt", [b.one("Add", [mean2, epsilon])])], "inv_std_var")
    b.to("ReduceMean", [x32, b.int1(-1)], "mean", keepdims=1)
    norm = b.one("Mul", [b.one("Mul", [x32, inv]), b.to_float("gamma")])
    b.to("CastLike", [norm, "input"], "output")
    return _function(
        "SkipSimplifiedLayerNormalization",
        ["input", "skip", "gamma"],
        ["output", "mean", "inv_std_var", "input_skip_bias_sum"],
        b,
        opset,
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
    b = _Nodes()
    cos = b.one("Unsqueeze", [b.one("Gather", ["cos_cache", "position_ids"]), b.int1(2)])
    sin = b.one("Unsqueeze", [b.one("Gather", ["sin_cache", "position_ids"]), b.int1(2)])
    half = b.dim("cos_cache", 1)
    rotary = b.one("Mul", [half, b.int1(2)])
    hidden = b.dim("input", 2)
    heads = b.one("Unsqueeze", [b.attr("num_heads", AttributeProto.INT), b.int1(0)])
    # num_heads = 0 means the rotation covers the whole head.
    heads = b.one(
        "Where", [b.one("Greater", [heads, b.int1(0)]), heads, b.one("Div", [hidden, rotary])]
    )
    x = b.one("Reshape", ["input", b.one("Concat", [b.int1(0, 0), heads, b.int1(-1)], axis=0)])
    zero, end = b.int1(0), b.int1(_INT64_MAX)
    x1 = b.slice_last(x, zero, half)
    x2 = b.slice_last(x, half, rotary)
    rest = b.slice_last(x, rotary, end)
    first = b.one("Sub", [b.one("Mul", [x1, cos]), b.one("Mul", [x2, sin])])
    second = b.one("Add", [b.one("Mul", [x2, cos]), b.one("Mul", [x1, sin])])
    rotated = b.one("Concat", [first, second, rest], axis=-1)
    b.to("Reshape", [rotated, b.one("Shape", ["input"])], "output")
    return _function(
        "RotaryEmbedding",
        ["input", "position_ids", "cos_cache", "sin_cache"],
        ["output"],
        b,
        opset,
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
    b = _Nodes()
    # The dimensions come from the cache, no integer division by an attribute.
    head_dim = b.dim("past_key", 3)
    kv_heads = b.dim("past_key", 1)
    perm = [0, 2, 1, 3]

    def split(x: str) -> str:
        shape = b.one("Concat", [b.int1(0, 0, -1), head_dim], axis=0)
        return b.one("Transpose", [b.one("Reshape", [x, shape])], perm=perm)

    key = b.to("Concat", ["past_key", split("key")], "present_key", axis=2)
    value = b.to("Concat", ["past_value", split("value")], "present_value", axis=2)
    # (batch, kv_heads, group, seq, head_size) @ (batch, kv_heads, 1, head_size, total)
    query = b.one(
        "Reshape",
        ["query", b.one("Concat", [b.int1(0, 0), kv_heads, b.int1(-1), head_dim], axis=0)],
    )
    query = b.one("Transpose", [query], perm=[0, 2, 3, 1, 4])
    keys_t = b.one("Transpose", [b.one("Unsqueeze", [key, b.int1(2)])], perm=[0, 1, 2, 4, 3])
    scores = b.one(
        "Mul", [b.to_float(b.one("MatMul", [query, keys_t])), _scale_or_default(b, head_dim)]
    )
    seq = b.one("Squeeze", [b.dim("query", 1), b.int1(0)])
    total = b.one("Squeeze", [b.dim(key, 2), b.int1(0)])
    one = b.const(np.array(1, dtype=np.int64))
    zero = b.const(np.array(0, dtype=np.int64))
    lengths = b.one("Cast", ["seqlens_k"], to=TensorProto.INT64)
    past = b.one("Sub", [b.one("Add", [lengths, one]), seq])
    positions = b.one(
        "Add", [b.one("Unsqueeze", [past, b.int1(1)]), b.one("Range", [zero, seq, one])]
    )
    allowed = b.one(
        "LessOrEqual",
        [b.one("Range", [zero, total, one]), b.one("Unsqueeze", [positions, b.int1(2)])],
    )
    allowed = b.one("Unsqueeze", [allowed, b.int1(1, 2)])
    lowest = b.const(np.array(np.finfo(np.float32).min, dtype=np.float32))
    probs = b.one("Softmax", [b.one("Where", [allowed, scores, lowest])], axis=-1)
    output = b.one(
        "MatMul", [b.one("CastLike", [probs, "query"]), b.one("Unsqueeze", [value, b.int1(2)])]
    )
    # (batch, kv_heads, group, seq, head_size) -> (batch, seq, kv_heads * group * head_size)
    output = b.one("Transpose", [output], perm=[0, 3, 1, 2, 4])
    b.to("Reshape", [output, b.int1(0, 0, -1)], "output")
    return _function(
        "GroupQueryAttention",
        ["query", "key", "value", "past_key", "past_value", "seqlens_k", "total_sequence_length"],
        ["output", "present_key", "present_value"],
        b,
        opset,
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
    b = _Nodes()
    decay = b.one(
        "Mul", ["decay_scale", b.one("Softplus", [b.one("Add", [b.to_float("a"), "dt_bias"])])]
    )
    b.to("CastLike", [decay, "a"], "decay")
    b.to("Sigmoid", ["b"], "beta")
    return _function(
        "LinearAttentionGate",
        ["a", "dt_bias", "decay_scale", "b"],
        ["decay", "beta"],
        b,
        opset,
        doc_string=make_linear_attention_gate.__doc__,
    )


def make_gated_rms_norm(opset: int) -> FunctionProto:
    """
    Returns ``com.microsoft.GatedRMSNorm`` with ``activation="silu"``:
    every chunk of ``C = len(scale)`` values of ``X`` is divided by its root mean square,
    multiplied by ``scale`` and by ``silu(gate)``, in float32.
    """
    b = _Nodes()
    shape = b.one("Shape", ["X"])
    chunks = b.one(
        "Concat", [b.one("Shape", ["X"], end=-1), b.int1(-1), b.one("Shape", ["scale"])], axis=0
    )
    x32 = b.one("Reshape", [b.to_float("X"), chunks])
    norm = b.one(
        "Mul", [_rms(b, x32, b.attr("epsilon", AttributeProto.FLOAT)), b.to_float("scale")]
    )
    gate = b.to_float("gate")
    gated = b.one(
        "Mul", [b.one("Reshape", [norm, shape]), b.one("Mul", [gate, b.one("Sigmoid", [gate])])]
    )
    b.to("CastLike", [gated, "X"], "Y")
    return _function(
        "GatedRMSNorm",
        ["X", "scale", "gate"],
        ["Y"],
        b,
        opset,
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
    b = _Nodes()
    sequence = b.one("Transpose", ["input"], perm=[0, 2, 1])
    state = b.one("Transpose", ["past_state"], perm=[0, 2, 1])
    if opset >= 27:
        output, present = b.op(
            "CausalConvWithState", [sequence, "weight", "", state], n_outputs=2, activation="silu"
        )
    else:
        full = b.one("Concat", [state, sequence], axis=2)
        kernel = b.dim("weight", 2)
        one = b.const(np.array(1, dtype=np.int64))
        zero = b.const(np.array(0, dtype=np.int64))
        squeeze = b.int1(0)
        # Output t reads the padded positions t, ..., t + kernel - 1.
        taps = b.one(
            "Add",
            [
                b.one(
                    "Unsqueeze",
                    [
                        b.one(
                            "Range", [zero, b.one("Squeeze", [b.dim("input", 1), squeeze]), one]
                        ),
                        b.int1(1),
                    ],
                ),
                b.one("Range", [zero, b.one("Squeeze", [kernel, squeeze]), one]),
            ],
        )
        windows = b.one("Gather", [b.to_float(full), taps], axis=2)
        weight = b.one(
            "Unsqueeze", [b.one("Reshape", [b.to_float("weight"), b.int1(0, -1)]), b.int1(1)]
        )
        conv = b.one("ReduceSum", [b.one("Mul", [windows, weight]), b.int1(-1)], keepdims=0)
        output = b.one("CastLike", [b.one("Mul", [conv, b.one("Sigmoid", [conv])]), "input"])
        start = b.one("Sub", [b.dim(full, 2), b.one("Sub", [kernel, b.int1(1)])])
        present = b.one("Slice", [full, start, b.int1(_INT64_MAX), b.int1(2)])
    b.to("Transpose", [output], "output", perm=[0, 2, 1])
    b.to("Transpose", [present], "present_state", perm=[0, 2, 1])
    return _function(
        "CausalConvWithState",
        ["input", "weight", "bias", "past_state"],
        ["output", "present_state"],
        b,
        opset,
        defaults={"activation": "silu", "channels_last": 1},
        doc_string=make_causal_conv_with_state.__doc__,
    )


def _delta_rule_step() -> GraphProto:
    """Returns the Scan body of the gated delta rule, see :func:`make_linear_attention`."""
    b = _Nodes("step_")
    decay = b.one("Unsqueeze", [b.one("Exp", ["decay_t"]), b.int1(2, 3)])
    state = b.one("Mul", ["state", decay])
    key = b.one("Unsqueeze", ["key_t", b.int1(3)])
    memory = b.one("ReduceSum", [b.one("Mul", [state, key]), b.int1(2)], keepdims=0)
    delta = b.one(
        "Mul", [b.one("Sub", ["value_t", memory]), b.one("Unsqueeze", ["beta_t", b.int1(2)])]
    )
    b.to("Add", [state, b.one("Mul", [key, b.one("Unsqueeze", [delta, b.int1(2)])])], "new_state")
    query = b.one("Unsqueeze", ["query_t", b.int1(3)])
    b.to("ReduceSum", [b.one("Mul", ["new_state", query]), b.int1(2)], "output_t", keepdims=0)

    def info(name: str, rank: int):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [None] * rank)

    return helper.make_graph(
        b.nodes,
        "gated_delta_step",
        [
            info("state", 4),
            info("query_t", 3),
            info("key_t", 3),
            info("value_t", 3),
            info("decay_t", 2),
            info("beta_t", 2),
        ],
        [info("new_state", 4), info("output_t", 3)],
    )


def make_linear_attention(opset: int) -> FunctionProto:
    """
    Returns ``com.microsoft.LinearAttention`` for ``update_rule="gated_delta"``,
    ``q_num_heads <= kv_num_heads`` (every query and key head is shared by
    ``kv_num_heads / q_num_heads`` adjacent value heads) and a 4D ``past_state``.
    From opset 29, it calls the standard operator with ``v_num_heads``, before,
    a ``Scan`` runs the recurrence in float32.
    """
    b = _Nodes()
    if opset >= 29:
        node = helper.make_node(
            "LinearAttention",
            ["query", "key", "value", "past_state", "decay", "beta"],
            ["output", "present_state"],
        )
        for name, ref, kind in (
            ("update_rule", "update_rule", AttributeProto.STRING),
            ("scale", "scale", AttributeProto.FLOAT),
            ("q_num_heads", "q_num_heads", AttributeProto.INT),
            ("kv_num_heads", "q_num_heads", AttributeProto.INT),
            ("v_num_heads", "kv_num_heads", AttributeProto.INT),
        ):
            attribute = node.attribute.add()
            attribute.name, attribute.ref_attr_name, attribute.type = name, ref, kind
        b.nodes.append(node)
    else:
        # The dimensions come from the state, no integer division by an attribute.
        state = b.to_float("past_state")
        key_dim = b.dim(state, 2)
        value_dim = b.dim(state, 3)
        kv_heads = b.dim(state, 1)
        value = b.one(
            "Reshape",
            [b.to_float("value"), b.one("Concat", [b.int1(0, 0), kv_heads, value_dim], axis=0)],
        )
        repeated_shape = b.one("Concat", [b.one("Shape", [value], end=3), key_dim], axis=0)

        def repeat_heads(x: str) -> str:
            split = b.one(
                "Reshape",
                [b.to_float(x), b.one("Concat", [b.int1(0, 0, -1, 1), key_dim], axis=0)],
            )
            # Expand broadcasts the unit axis to repeat = kv_heads / heads.
            ones = b.one(
                "Concat",
                [b.int1(1, 1, 1), b.one("Div", [kv_heads, b.dim(split, 2)]), b.int1(1)],
                axis=0,
            )
            return b.one("Reshape", [b.one("Expand", [split, ones]), repeated_shape])

        scale = _scale_or_default(b, key_dim)
        query = b.one("Mul", [repeat_heads("query"), scale])
        key = repeat_heads("key")
        final, output = b.op(
            "Scan",
            [state, query, key, value, b.to_float("decay"), b.to_float("beta")],
            n_outputs=2,
            body=_delta_rule_step(),
            num_scan_inputs=5,
            scan_input_axes=[1, 1, 1, 1, 1],
            scan_output_axes=[1],
        )
        b.to("CastLike", [final, "past_state"], "present_state")
        b.to("CastLike", [b.one("Reshape", [output, b.int1(0, 0, -1)]), "query"], "output")
    return _function(
        "LinearAttention",
        ["query", "key", "value", "past_state", "decay", "beta"],
        ["output", "present_state"],
        b,
        opset,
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
