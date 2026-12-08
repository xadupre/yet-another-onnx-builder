import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from yobx._onnx_shim import onnx

from sklearn.preprocessing import OrdinalEncoder

from ..register import register_sklearn_converter
from ...typing import GraphBuilderExtendedProtocol
from ...helpers.onnx_helper import tensor_dtype_to_np_dtype


@register_sklearn_converter(OrdinalEncoder)
def sklearn_ordinal_encoder(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: OrdinalEncoder,
    X: str,
    name: str = "ordinal_encoder",
) -> str:
    """
    Converts a :class:`sklearn.preprocessing.OrdinalEncoder` into ONNX.

    Each feature column is independently mapped from its category value to an
    integer ordinal (0-based position in the sorted
    :attr:`~sklearn.preprocessing.OrdinalEncoder.categories_`
    list).  When infrequent categories are enabled (``min_frequency`` or
    ``max_categories``), the ordinal is remapped with the per-feature
    mapping computed by :epkg:`scikit-learn` so that every infrequent
    category shares the same ordinal.  Unknown categories and missing
    (``NaN``) inputs are handled via ``Where`` overrides.

    Numeric double categories use a per-row binary search. Other numeric
    inputs use an element-wise comparison against the category vector:

    .. code-block:: text

        X ──Gather(col i)──► col_i  (N×1)
                                │
                Equal(col_i, [[c_0, …, c_{K-1}]])  ──► (N×K) bool
                                │
                        Cast(int64)  ──► (N×K) int64
                                │
              ┌─────────────────┴──────────────────┐
              │                                     │
        ArgMax(axis=1)                    ReduceMax(axis=1)
        (N×1) int64 ordinal           (N×1) int64  any-match flag
              │                                     │
        Cast(float)                       Cast(bool)
              └──── Where(any_match, ordinal, unk) ─┘
                                │
                        Where(IsNaN(col_i), nan_val, …)
                                │
                         feature_i_out  (N×1)

    String inputs do not go through ``Gather``/``Equal`` on strings: one
    ``ai.onnx.ml.LabelEncoder`` per feature maps the whole input to the
    category indices of that feature (``-1`` for unknown values) and
    column *i* is extracted from the resulting int64 tensor.

    All per-feature tensors are concatenated along ``axis=1``.

    :param g: the graph builder to add nodes to
    :param sts: shapes defined by :epkg:`scikit-learn`
    :param outputs: desired output tensor names
    :param estimator: a fitted :class:`~sklearn.preprocessing.OrdinalEncoder`
    :param X: name of the input tensor
    :param name: prefix used for names of nodes added by this converter
    :return: name of the output tensor
    """
    assert isinstance(
        estimator, OrdinalEncoder
    ), f"Unexpected type {type(estimator)} for estimator."
    assert g.has_type(X), f"Missing type for {X!r}{g.get_debug_msg()}"

    itype = g.get_type(X)
    dtype = tensor_dtype_to_np_dtype(itype)

    is_string = itype == onnx.TensorProto.STRING
    if is_string:
        # For string inputs, use the dtype the estimator is configured to produce.
        from ...helpers.onnx_helper import dtype_to_tensor_dtype

        out_itype = dtype_to_tensor_dtype(np.dtype(estimator.dtype))
        out_dtype = np.dtype(estimator.dtype).type
    else:
        out_itype = itype
        out_dtype = dtype

    handle_unknown = estimator.handle_unknown
    unknown_value = getattr(estimator, "unknown_value", None)
    encoded_missing_value = getattr(estimator, "encoded_missing_value", np.nan)

    emv_is_nan = isinstance(encoded_missing_value, float) and math.isnan(encoded_missing_value)
    nan_val = np.array(
        [[np.nan if emv_is_nan else float(encoded_missing_value)]], dtype=out_dtype
    )

    unk_is_nan = (
        isinstance(unknown_value, float) and math.isnan(unknown_value)
        if unknown_value is not None
        else False
    )
    if handle_unknown == "use_encoded_value":
        unk_val = np.array([[np.nan if unk_is_nan else float(unknown_value)]], dtype=out_dtype)
    else:
        unk_val = None  # unused when handle_unknown == 'error'

    infrequent_mappings = (
        getattr(estimator, "_default_to_infrequent_mappings", None)
        if getattr(estimator, "_infrequent_enabled", False)
        else None
    )

    col_tensors: List[str] = []
    for i, cats in enumerate(estimator.categories_):
        col_i: Optional[str] = None
        if is_string:
            ordinal_i64, any_match_bool = _string_feature_code(g, X, i, cats, name)
        else:
            ordinal_i64, any_match_bool, col_i = _numeric_feature_code(g, X, i, cats, dtype, name)

        # Infrequent categories are all mapped to the same ordinal.
        if infrequent_mappings is not None and infrequent_mappings[i] is not None:
            ordinal_i64 = g.op.Gather(
                np.asarray(infrequent_mappings[i], dtype=np.int64),
                ordinal_i64,
                axis=0,
                name=f"{name}_infrequent{i}",
            )

        # Cast ordinal to the output float dtype.
        ordinal = g.op.Cast(ordinal_i64, to=int(out_itype), name=f"{name}_cast_ord{i}")

        # Overrides non-matching rows with unknown_value when applicable.
        if handle_unknown == "use_encoded_value":
            ordinal = g.op.Where(any_match_bool, ordinal, unk_val, name=f"{name}_unk{i}")

        # A NaN category is missing only when it was observed during fitting.
        # Otherwise sklearn treats it as an unknown category.
        has_missing_category = np.issubdtype(cats.dtype, np.number) and np.isnan(cats).any()
        if col_i is not None and has_missing_category:
            is_nan = g.op.IsNaN(col_i, name=f"{name}_isnan{i}")
            ordinal = g.op.Where(is_nan, nan_val, ordinal, name=f"{name}_nan{i}")

        col_tensors.append(ordinal)

    n_features = len(col_tensors)
    if n_features == 1:
        res = g.op.Identity(col_tensors[0], name=name, outputs=outputs)
    else:
        res = g.op.Concat(*col_tensors, axis=1, name=name, outputs=outputs)

    g.set_type_shape_unary_op(res, X, itype=out_itype)
    return res


def _numeric_feature_code(
    g: GraphBuilderExtendedProtocol, X: str, i: int, cats: np.ndarray, dtype: type, name: str
) -> Tuple[str, str, str]:
    """
    Computes the category index of feature *i* for a numerical input.

    Returns:
        the index (N×1 int64, 0 for unknown values), a boolean (N×1) tensor
        telling whether the value is a known category, and column *i*
    """
    col_i = g.op.Gather(X, np.array([i], dtype=np.int64), axis=1, name=f"{name}_col{i}")
    if dtype == np.float64:
        keys = cats.astype(dtype)
        keys = keys[~np.isnan(keys)]
        return (*_double_feature_code(g, col_i, i, keys, name), col_i)
    # Unknown values (including NaN) produce an all-False row.
    cats_row = cats.astype(dtype).reshape(1, -1)
    eq = g.op.Equal(col_i, cats_row, name=f"{name}_eq{i}")
    eq_int = g.op.Cast(eq, to=onnx.TensorProto.INT64, name=f"{name}_cast_int{i}")
    ordinal_i64 = g.op.ArgMax(eq_int, axis=1, keepdims=1, name=f"{name}_argmax{i}")
    any_match_i64 = g.op.ReduceMaxAnyOpset(
        eq_int, np.array([1], dtype=np.int64), keepdims=1, name=f"{name}_any{i}"
    )
    any_match_bool = g.op.Cast(any_match_i64, to=onnx.TensorProto.BOOL, name=f"{name}_match{i}")
    return ordinal_i64, any_match_bool, col_i


def _double_feature_code(
    g: GraphBuilderExtendedProtocol, col: str, i: int, keys: np.ndarray, name: str
) -> Tuple[str, str]:
    """Finds sorted double categories without allocating a row-by-category matrix."""
    false = g.op.Less(col, col, name=f"{name}_false{i}")
    zero = g.op.Cast(false, to=onnx.TensorProto.INT64, name=f"{name}_zero{i}")
    if len(keys) == 0:
        return zero, false

    low = zero
    high = g.op.Add(zero, np.array(len(keys), dtype=np.int64), name=f"{name}_high{i}")
    limit = np.array(len(keys), dtype=np.int64)
    last = np.array(len(keys) - 1, dtype=np.int64)
    one = np.array(1, dtype=np.int64)
    for step in range(len(keys).bit_length()):
        mid = g.op.Div(
            g.op.Add(low, high, name=f"{name}_sum{i}_{step}"),
            np.array(2, dtype=np.int64),
            name=f"{name}_mid{i}_{step}",
        )
        valid = g.op.Less(mid, limit, name=f"{name}_mid_valid{i}_{step}")
        safe_mid = g.op.Where(valid, mid, last, name=f"{name}_safe_mid{i}_{step}")
        candidate = g.op.Gather(keys, safe_mid, axis=0, name=f"{name}_key{i}_{step}")
        below = g.op.Less(candidate, col, name=f"{name}_below{i}_{step}")
        low = g.op.Where(
            below,
            g.op.Add(mid, one, name=f"{name}_next{i}_{step}"),
            low,
            name=f"{name}_lo{i}_{step}",
        )
        high = g.op.Where(below, high, mid, name=f"{name}_hi{i}_{step}")

    valid = g.op.Less(low, limit, name=f"{name}_valid{i}")
    safe_low = g.op.Where(valid, low, last, name=f"{name}_safe_lo{i}")
    candidate = g.op.Gather(keys, safe_low, axis=0, name=f"{name}_candidate{i}")
    equal = g.op.Equal(candidate, col, name=f"{name}_equal{i}")
    matched = g.op.And(valid, equal, name=f"{name}_match{i}")
    return g.op.Where(matched, low, zero, name=f"{name}_ordinal{i}"), matched


def _string_feature_code(
    g: GraphBuilderExtendedProtocol, X: str, i: int, cats: np.ndarray, name: str
) -> Tuple[str, str]:
    """
    Computes the category index of feature *i* for a string input.

    ``ai.onnx.ml.LabelEncoder`` maps every string of *X* to its index in
    ``cats`` (or -1) and column *i* is extracted from that int64 tensor.
    No operator other than ``LabelEncoder`` sees the string tensor, which
    keeps the model compatible with runtimes supporting only a few string
    kernels.

    Returns:
        the index (N×1 int64, 0 for unknown values) and a boolean (N×1)
        tensor telling whether the value is a known category
    """
    keys = [str(c) for c in cats if isinstance(c, str)]
    values = [k for k, c in enumerate(cats) if isinstance(c, str)]
    codes = g.make_node(
        "LabelEncoder",
        [X],
        domain="ai.onnx.ml",
        name=f"{name}_label{i}",
        keys_strings=keys,
        values_int64s=values,
        default_int64=-1,
    )
    g.set_type(codes, onnx.TensorProto.INT64)
    if g.has_shape(X):
        g.set_shape(codes, g.get_shape(X))
    elif g.has_rank(X):
        g.set_rank(codes, g.get_rank(X))
    code_i = g.op.Gather(codes, np.array([i], dtype=np.int64), axis=1, name=f"{name}_code{i}")
    zero = np.array([0], dtype=np.int64)
    any_match_bool = g.op.GreaterOrEqual(code_i, zero, name=f"{name}_match{i}")
    ordinal_i64 = g.op.Max(code_i, zero, name=f"{name}_clip{i}")
    return ordinal_i64, any_match_bool
