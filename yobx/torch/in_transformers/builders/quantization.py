"""
Quantizes linear weights with onnx-light's data-free block quantization
(:func:`onnx_light.onnx_core.quantization.quantize_weight`) and provides a local
function computing ``com.microsoft.MatMulNBits`` with standard ONNX operators.

The scales are computed by the operator ``ai.rt::BlockQuantizationScales``
(method :class:`onnx_light.onnx_core.quantization.BlockQuantizationScaleMethod`),
the codes by onnx-light's fixed packing step. Integer formats produce
``MatMulNBits`` inputs, FP8 and FP4 formats a tensor for ``DequantizeLinear``.
No calibration data is needed.
"""

from typing import Dict, List, Tuple, Union

import numpy as np
from onnx_light.onnx import FunctionProto, NodeProto, TensorProto, helper
from onnx_light.onnx.numpy_helper import from_array, to_array
from onnx_light.onnx_core.quantization import (
    BlockQuantizationScaleMethod,
    make_block_quantizer_model,
    quantize_weight as onnx_light_quantize_weight,
)

#: Element type of every supported quantization.
QUANTIZATION_TYPES: Dict[str, int] = {
    "int2": TensorProto.INT2,
    "int4": TensorProto.INT4,
    "int8": TensorProto.INT8,
    "fp8": TensorProto.FLOAT8E4M3FN,
    "fp4": TensorProto.FLOAT4E2M1,
}

#: Number of bits of the quantizations producing ``MatMulNBits`` inputs.
QUANTIZATION_BITS: Dict[str, int] = {"int2": 2, "int4": 4, "int8": 8}

#: Minimum main opset of the quantizations using ``DequantizeLinear`` with a block size.
QUANTIZATION_MIN_OPSET: Dict[str, int] = {"fp8": 21, "fp4": 23}

MATMUL_NBITS_LOCAL_DOMAIN = "yobx.contrib"

#: Domain of the function computing the quantized weight from the float one.
QUANTIZE_WEIGHT_DOMAIN = "yobx.quantization"


def get_quantization_method(
    method: Union[str, BlockQuantizationScaleMethod],
) -> BlockQuantizationScaleMethod:
    """
    Returns the scale method named *method* (case insensitive, such as ``"absmax"``
    or ``"least_squares"``) or *method* itself if it is already a
    :class:`onnx_light.onnx_core.quantization.BlockQuantizationScaleMethod`.
    """
    if isinstance(method, BlockQuantizationScaleMethod):
        return method
    members = BlockQuantizationScaleMethod.__members__
    if not isinstance(method, str) or method.upper() not in members:
        raise ValueError(
            f"Unexpected quantization method {method!r}, "
            f"expected one of {[m.lower() for m in members]}."
        )
    return members[method.upper()]


def check_quantization(quantization: str, block_size: int):
    """Raises an exception if *quantization* or *block_size* is not supported."""
    if quantization not in QUANTIZATION_TYPES:
        raise ValueError(
            f"Unexpected quantization={quantization!r}, "
            f"expected None or one of {sorted(QUANTIZATION_TYPES)}."
        )
    if (
        not isinstance(block_size, int)
        or block_size < (16 if quantization in QUANTIZATION_BITS else 1)
        or block_size & (block_size - 1)
    ):
        raise ValueError(
            f"block_size must be a power of two >= 16 for {quantization!r}, not {block_size}."
        )


def quantize_weight(
    weight: np.ndarray,
    quantization: str,
    block_size: int = 32,
    method: Union[str, BlockQuantizationScaleMethod] = "absmax",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quantizes a ``(N, K)`` weight symmetrically along ``K``, block by block,
    with :func:`onnx_light.onnx_core.quantization.quantize_weight`.

    Integer codes are unsigned and use the implicit ``MatMulNBits`` zero point
    ``2**(bits-1)``, the last block is padded with zero codes. FP8 and FP4
    weights keep the shape ``(N, K)`` and are dequantized by
    ``DequantizeLinear(W_q, scales, axis=1, block_size=block_size)``.

    :param weight: float matrix laid out like :attr:`torch.nn.Linear.weight`,
        it is converted to float32
    :param quantization: a key of :data:`QUANTIZATION_TYPES`
    :param block_size: power of two, at least 16 for integer formats
    :param method: scale method, see :func:`get_quantization_method`
    :return: packed UINT8 codes ``(N, blocks, block_size * bits // 8)`` for
        integer formats or ``W_q`` ``(N, K)`` for FP8 and FP4, and FLOAT32
        scales ``(N, blocks)``
    """
    check_quantization(quantization, block_size)
    if weight.ndim != 2:
        raise ValueError(f"Expected a 2D weight, got shape {weight.shape}.")
    result = onnx_light_quantize_weight(
        np.ascontiguousarray(weight, dtype=np.float32),
        QUANTIZATION_TYPES[quantization],
        block_size,
        get_quantization_method(method),
    )
    if isinstance(result, tuple):
        quantized, scales = result
        return to_array(quantized), to_array(scales)
    return to_array(result.weights), to_array(result.scales)


def dequantize_weight(
    quantized: np.ndarray, scales: np.ndarray, quantization: str, k: int, block_size: int = 32
) -> np.ndarray:
    """
    Reverts :func:`quantize_weight` with onnx-light's reference evaluator and
    returns the ``(N, K)`` float32 weight the exported model multiplies by.

    :param quantized: packed codes or FP8/FP4 weight
    :param scales: FLOAT32 scales ``(N, blocks)``
    :param quantization: a key of :data:`QUANTIZATION_TYPES`
    :param k: original number of columns
    :param block_size: block size
    :return: dequantized weight
    """
    from onnx_light.onnx.reference import ReferenceEvaluator

    check_quantization(quantization, block_size)
    vi = helper.make_tensor_value_info
    bits = QUANTIZATION_BITS.get(quantization)
    if bits is None:
        opset = QUANTIZATION_MIN_OPSET[quantization]
        nodes = [
            helper.make_node(
                "DequantizeLinear", ["B", "scales"], ["Y"], axis=1, block_size=block_size
            )
        ]
        feeds = {"B": quantized, "scales": scales}
    else:
        opset = 18
        nodes = [
            *_dequantize_nbits_nodes(bits),
            helper.make_node("Slice", ["padded_weight", "axis_zero", "k", "axis_one"], ["Y"]),
        ]
        feeds = {"B": quantized, "scales": scales, "k": np.array([k], dtype=np.int64)}
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "dequantize_weight",
            [vi(name, TensorProto.UNDEFINED, None) for name in feeds],
            [vi("Y", TensorProto.FLOAT, None)],
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )
    return ReferenceEvaluator(model).run(None, feeds)[0]


def quantized_weight_name(name: str, quantization: str, block_size: int) -> str:
    """Returns the name of the quantized weight of the linear layer *name*."""
    bits = QUANTIZATION_BITS.get(quantization)
    suffix = f"Q{bits}" if bits is not None else quantization.upper()
    return f"{name}.weight_{suffix}G{block_size}"


def quantize_weight_function_name(quantization: str, block_size: int, transposed: bool) -> str:
    """Returns the name of the function :func:`make_quantize_weight_function` builds."""
    return f"QuantW_{quantization}_G{block_size}{'_T' if transposed else ''}"


def make_quantize_weight_function(
    quantization: str, block_size: int, opset: int, transposed: bool = False
) -> FunctionProto:
    """
    Returns a local function ``QuantW(W, scales)`` computing the quantized weight
    returned by :func:`quantize_weight` from the float weight and its scales with
    standard ONNX operators. It is the fixed packing step of onnx-light's
    quantizer (:func:`onnx_light.onnx_core.quantization.make_block_quantizer_model`),
    the scale search is not included. A rewriting uses it to materialize the
    quantized weight once with ``initializer_calls``.

    :param quantization: a key of :data:`QUANTIZATION_TYPES`
    :param block_size: block size
    :param opset: version of the main ONNX domain, at least 18 for the integer
        quantizations and :data:`QUANTIZATION_MIN_OPSET` for the float ones
    :param transposed: the first input is ``W.T``, shape ``(K, N)``
    :return: the function in domain :data:`QUANTIZE_WEIGHT_DOMAIN`
    """
    check_quantization(quantization, block_size)
    min_opset = QUANTIZATION_MIN_OPSET.get(quantization, 18)
    if opset < min_opset:
        raise ValueError(
            f"Quantization {quantization!r} requires opset >= {min_opset}, not {opset}."
        )
    quantizer = make_block_quantizer_model(
        QUANTIZATION_TYPES[quantization],
        block_size,
        BlockQuantizationScaleMethod.ABSMAX,
        portable=True,
    )
    if quantization in QUANTIZATION_BITS:
        (pack,) = [f for f in quantizer.functions if f.name == "PackMatMulNBits"]
        nodes = list(pack.node)
        output = str(pack.output[0])
    else:
        # The graph computes the scales first, the other nodes only need W and the scales.
        nodes = [n for n in quantizer.graph.node if n.op_type != "BlockQuantizationScales"]
        output = str(quantizer.graph.output[0].name)
    first = "W"
    if transposed:
        first = "WT"
        nodes.insert(0, helper.make_node("Transpose", ["WT"], ["W"], perm=[1, 0]))
    return helper.make_function(
        QUANTIZE_WEIGHT_DOMAIN,
        quantize_weight_function_name(quantization, block_size, transposed),
        [first, "scales"],
        [output],
        nodes,
        [helper.make_opsetid("", opset)],
    )


def matmul_nbits_function_name(bits: int) -> str:
    """Returns the name of the local function :func:`make_matmul_nbits_function` builds."""
    return f"MatMul{bits}Bits"


def _dequantize_nbits_nodes(bits: int) -> List[NodeProto]:
    """
    Returns the nodes unpacking the codes ``B`` and multiplying them by
    ``scales`` into ``padded_weight`` ``(N, blocks * block_size)``.
    """

    def const(name, value):
        return helper.make_node("Constant", [], [name], value=from_array(value, name))

    return [
        # Every byte holds 8 / bits codes, the first one in the lowest bits.
        const("shifts", np.arange(0, 8, bits, dtype=np.uint8)),
        const("mask", np.array((1 << bits) - 1, dtype=np.uint8)),
        const("zero_point_u8", np.array(1 << (bits - 1), dtype=np.uint8)),
        const("axis_last", np.array([-1], dtype=np.int64)),
        const("axis_one", np.array([1], dtype=np.int64)),
        const("axis_zero", np.array([0], dtype=np.int64)),
        helper.make_node("Unsqueeze", ["B", "axis_last"], ["B_expanded"]),
        helper.make_node("BitShift", ["B_expanded", "shifts"], ["shifted"], direction="RIGHT"),
        helper.make_node("BitwiseAnd", ["shifted", "mask"], ["codes_u8"]),
        # (N, blocks, blob_size, 8 / bits) -> (N, blocks, block_size)
        helper.make_node("Shape", ["B"], ["n_blocks"], end=2),
        helper.make_node("Concat", ["n_blocks", "axis_last"], ["codes_shape"], axis=0),
        helper.make_node("Reshape", ["codes_u8", "codes_shape"], ["codes_3d"]),
        helper.make_node("CastLike", ["codes_3d", "scales"], ["codes"]),
        helper.make_node("CastLike", ["zero_point_u8", "scales"], ["zero_point"]),
        helper.make_node("Sub", ["codes", "zero_point"], ["centered"]),
        helper.make_node("Concat", ["n_blocks", "axis_one"], ["scales_shape"], axis=0),
        helper.make_node("Reshape", ["scales", "scales_shape"], ["scales_3d"]),
        helper.make_node("Mul", ["centered", "scales_3d"], ["values"]),
        # (N, blocks * block_size), the caller removes the padding
        helper.make_node("Shape", ["B"], ["n"], end=1),
        helper.make_node("Concat", ["n", "axis_last"], ["weight_shape"], axis=0),
        helper.make_node("Reshape", ["values", "weight_shape"], ["padded_weight"]),
    ]


def make_matmul_nbits_function(bits: int, opset: int = 18) -> FunctionProto:
    """
    Returns a local function equivalent to ``com.microsoft.MatMulNBits`` for the
    inputs produced by :func:`quantize_weight` with *bits* bits
    (no zero point, no bias), named after :func:`matmul_nbits_function_name`
    in domain ``yobx.contrib``.

    It takes ``A``, the packed codes ``B`` and the ``scales`` and accepts the
    attributes ``K``, ``N``, ``bits`` and ``block_size`` like the contrib operator.
    These are informative only: ``K`` is the last dimension of ``A``,
    ``N`` and the block size are given by the shape of ``B``. The weight is
    dequantized in the scale type and cast to the type of ``A`` before the
    multiplication. This lets the caller keep scales in float32 even when
    ``A`` is float16 or bfloat16.

    :param bits: 2, 4 or 8, the number of bits is constant inside the
        function because onnx-light optimizations do not preserve
        ``Constant`` nodes referencing a function attribute
    :param opset: version of the main ONNX domain, at least 18
    :return: the function
    """
    if bits not in (2, 4, 8):
        raise ValueError(f"MatMulNBits quantization supports 2, 4 or 8 bits, not {bits}.")
    if opset < 18:
        raise ValueError(f"The local MatMulNBits function requires opset >= 18, not {opset}.")

    nodes = [
        *_dequantize_nbits_nodes(bits),
        helper.make_node("Shape", ["A"], ["k"], start=-1),
        helper.make_node("Slice", ["padded_weight", "axis_zero", "k", "axis_one"], ["weight"]),
        helper.make_node("Transpose", ["weight"], ["weight_t"], perm=[1, 0]),
        helper.make_node("CastLike", ["weight_t", "A"], ["weight_t_cast"]),
        helper.make_node("MatMul", ["A", "weight_t_cast"], ["Y"]),
    ]
    return helper.make_function(
        MATMUL_NBITS_LOCAL_DOMAIN,
        matmul_nbits_function_name(bits),
        ["A", "B", "scales"],
        ["Y"],
        nodes,
        [helper.make_opsetid("", opset)],
        attributes=["K", "N", "bits", "block_size"],
    )
