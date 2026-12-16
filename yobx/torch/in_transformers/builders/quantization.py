"""Quantizes linear weights into ``com.microsoft.MatMulNBits`` inputs."""

from typing import Tuple

import numpy as np

QUANTIZATION_BITS = {"int2": 2, "int4": 4, "int8": 8}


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
