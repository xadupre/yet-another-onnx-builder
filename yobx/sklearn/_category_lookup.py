"""Provides ONNX lookup helpers for fitted category vocabularies."""

import numpy as np
from .._onnx_shim import onnx
from ..typing import GraphBuilderExtendedProtocol


def search_sorted_categories(
    g: GraphBuilderExtendedProtocol, column: str, keys: np.ndarray, name: str
) -> tuple[str, str]:
    """
    Searches sorted numeric keys while keeping each intermediate the size of the input.

    Returns:
        The int64 category index (0 for a non-match) and a boolean match mask.
    """
    if keys.dtype.kind == "b":
        # Less does not accept boolean tensors; this cast preserves both values.
        lookup_column = g.op.Cast(column, to=onnx.TensorProto.INT64, name=f"{name}_cast")
        keys = keys.astype(np.int64)
    else:
        lookup_column = column
    false = g.op.Less(lookup_column, lookup_column, name=f"{name}_false")
    zero = g.op.Cast(false, to=onnx.TensorProto.INT64, name=f"{name}_zero")
    size = len(keys)
    if not size:
        assert isinstance(zero, str) and isinstance(false, str)
        return zero, false

    key_table = g.make_initializer(f"{name}_keys", keys)
    limit = np.array(size, dtype=np.int64)
    last = np.array(size - 1, dtype=np.int64)
    one = np.array(1, dtype=np.int64)
    two = np.array(2, dtype=np.int64)
    low = zero
    high = g.op.Add(zero, limit, name=f"{name}_high")
    for step in range(size.bit_length()):
        prefix = f"{name}_{step}"
        mid = g.op.Div(g.op.Add(low, high, name=f"{prefix}_sum"), two, name=f"{prefix}_mid")
        valid = g.op.Less(mid, limit, name=f"{prefix}_valid")
        safe_mid = g.op.Where(valid, mid, last, name=f"{prefix}_safe_mid")
        candidate = g.op.Gather(key_table, safe_mid, axis=0, name=f"{prefix}_key")
        below = g.op.Less(candidate, lookup_column, name=f"{prefix}_below")
        low = g.op.Where(
            below, g.op.Add(mid, one, name=f"{prefix}_next"), low, name=f"{prefix}_low"
        )
        high = g.op.Where(below, high, mid, name=f"{prefix}_high")

    valid = g.op.Less(low, limit, name=f"{name}_valid")
    safe_low = g.op.Where(valid, low, last, name=f"{name}_safe_low")
    candidate = g.op.Gather(key_table, safe_low, axis=0, name=f"{name}_candidate")
    equal = g.op.Equal(candidate, lookup_column, name=f"{name}_equal")
    matched = g.op.And(valid, equal, name=f"{name}_matched")
    ordinal = g.op.Where(matched, low, zero, name=f"{name}_ordinal")
    assert isinstance(ordinal, str) and isinstance(matched, str)
    return ordinal, matched
