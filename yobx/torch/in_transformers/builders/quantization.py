"""
Quantizes linear weights into ``com.microsoft.MatMulNBits`` inputs and provides
a local function computing the same operator with standard ONNX operators.
"""

from typing import Tuple

import numpy as np
from onnx_light.onnx import FunctionProto, helper
from onnx_light.onnx.numpy_helper import from_array

QUANTIZATION_BITS = {"int2": 2, "int4": 4, "int8": 8}

MATMUL_NBITS_LOCAL_DOMAIN = "yobx.contrib"


def matmul_nbits_function_name(bits: int) -> str:
    """Returns the name of the local function :func:`make_matmul_nbits_function` builds."""
    return f"MatMul{bits}Bits"


def make_matmul_nbits_function(bits: int, opset: int = 18) -> FunctionProto:
    """
    Returns a local function equivalent to ``com.microsoft.MatMulNBits`` for the
    inputs produced by :func:`quantize_matmul_nbits` with *bits* bits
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

    def const(name, value):
        return helper.make_node("Constant", [], [name], value=from_array(value, name))

    nodes = [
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
        # (N, blocks * block_size) -> (N, K) without the padding, then Y = A @ W^T
        helper.make_node("Shape", ["B"], ["n"], end=1),
        helper.make_node("Concat", ["n", "axis_last"], ["weight_shape"], axis=0),
        helper.make_node("Reshape", ["values", "weight_shape"], ["padded_weight"]),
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


def quantize_matmul_nbits(
    weight: np.ndarray, bits: int, block_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quantizes a ``(N, K)`` weight symmetrically along ``K``, block by block.

    Every block of *block_size* values gets the scale ``absmax / (2**(bits-1) - 1)``
    (one for an all-zero block). Codes are unsigned and use the implicit
    ``MatMulNBits`` zero point ``2**(bits-1)``, so no zero-point input is needed.
    ``K`` is padded with zeros up to a multiple of *block_size*.

    :param weight: float matrix laid out like :attr:`torch.nn.Linear.weight`
    :param bits: 2, 4 or 8
    :param block_size: power of two, at least 16
    :return: packed UINT8 codes ``(N, blocks, block_size * bits // 8)`` and
        FLOAT32 scales ``(N * blocks,)``
    """
    if bits not in (2, 4, 8):
        raise ValueError(f"MatMulNBits quantization supports 2, 4 or 8 bits, not {bits}.")
    if block_size < 16 or block_size & (block_size - 1):
        raise ValueError(f"block_size must be a power of two >= 16, not {block_size}.")
    if weight.ndim != 2:
        raise ValueError(f"Expected a 2D weight, got shape {weight.shape}.")
    n, k = weight.shape
    blocks = (k + block_size - 1) // block_size
    padded = np.zeros((n, blocks * block_size), dtype=np.float32)
    padded[:, :k] = weight.astype(np.float32)
    padded = padded.reshape(n, blocks, block_size)
    zero_point = 1 << (bits - 1)
    absmax = np.abs(padded).max(axis=-1, keepdims=True)
    scales = np.where(absmax == 0, 1.0, absmax / (zero_point - 1)).astype(np.float32)
    codes = np.clip(np.rint(padded / scales) + zero_point, 0, (1 << bits) - 1).astype(np.uint8)
    per_byte = 8 // bits
    codes = codes.reshape(n, blocks, block_size // per_byte, per_byte)
    packed = np.zeros(codes.shape[:-1], dtype=np.uint8)
    for i in range(per_byte):
        packed |= codes[..., i] << np.uint8(i * bits)
    return packed, scales.reshape(-1)


def dequantize_matmul_nbits(
    packed: np.ndarray, scales: np.ndarray, bits: int, k: int
) -> np.ndarray:
    """
    Reverts :func:`quantize_matmul_nbits` and returns the ``(N, K)`` float32 weight.

    :param packed: UINT8 codes ``(N, blocks, blob_size)``
    :param scales: FLOAT32 scales ``(N * blocks,)``
    :param bits: 2, 4 or 8
    :param k: original number of columns
    :return: dequantized weight
    """
    n, blocks, _ = packed.shape
    per_byte = 8 // bits
    mask = np.uint8((1 << bits) - 1)
    codes = np.stack([(packed >> np.uint8(i * bits)) & mask for i in range(per_byte)], axis=-1)
    codes = codes.reshape(n, blocks, -1).astype(np.float32) - (1 << (bits - 1))
    values = codes * scales.reshape(n, blocks, 1)
    return values.reshape(n, -1)[:, :k]
