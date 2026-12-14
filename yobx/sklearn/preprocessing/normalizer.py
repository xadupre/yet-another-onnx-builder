import numpy as np
from typing import Dict, List, Optional
from sklearn.preprocessing import Normalizer
from yobx._onnx_shim import onnx
from ..register import register_sklearn_converter
from ...typing import GraphBuilderExtendedProtocol
from ...helpers.onnx_helper import tensor_dtype_to_np_dtype


@register_sklearn_converter(Normalizer)
def sklearn_normalizer(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: Normalizer,
    X: str,
    name: str = "normalizer",
) -> str:
    """
    Converts a :class:`sklearn.preprocessing.Normalizer` into ONNX.

    Each sample (row) is scaled independently to unit norm.  The
    ``norm`` parameter selects which norm is used:

    .. code-block:: text

        norm = ReduceL2/L1/Max(|X|, axis=1, keepdims=True)   → (N, 1)
        safe_norm = Where(norm < 10 * eps, 1, norm)            → (N, 1)
        output = X / safe_norm                                 → (N, F)

    When a row has a norm below ``10 * eps`` (zero rows included) it is
    left unchanged (divided by 1), which matches
    :func:`sklearn.preprocessing.normalize`.  Inputs which are not
    ``float32`` or ``float64`` are cast to ``float64`` first, as
    :epkg:`scikit-learn` does.  For ``float64`` inputs, ``ReduceL2`` and
    ``ReduceL1`` are replaced by ``Sqrt(ReduceSum(X * X))`` and
    ``ReduceSum(Abs(X))``.

    Supported values for ``norm``: ``'l2'`` (default), ``'l1'``,
    ``'max'``.

    :param g: the graph builder to add nodes to
    :param sts: shapes defined by :epkg:`scikit-learn`
    :param estimator: a fitted or unfitted ``Normalizer``
    :param outputs: desired output names
    :param X: input tensor name
    :param name: prefix for added node names
    :return: output tensor name
    """
    assert isinstance(estimator, Normalizer), f"Unexpected type {type(estimator)} for estimator."
    assert g.has_type(X), f"Missing type for {X!r}{g.get_debug_msg()}"

    if g.get_type(X) not in (onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE):
        X = g.op.Cast(X, to=onnx.TensorProto.DOUBLE, name=f"{name}_cast")
    return normalize_rows(g, X, estimator.norm, name, outputs=outputs)


def normalize_rows(
    g: GraphBuilderExtendedProtocol,
    X: str,
    norm: str,
    name: str,
    outputs: Optional[List[str]] = None,
) -> str:
    """Emits row normalization that leaves near-zero rows unchanged."""
    itype = g.get_type(X)
    dtype = tensor_dtype_to_np_dtype(itype)

    axes = np.array([1], dtype=np.int64)

    # ReduceL1/ReduceL2 are only used for float32, some runtimes
    # (onnx-light) do not implement them for float64.
    use_reduce_ln = itype == onnx.TensorProto.FLOAT
    if norm == "l2":
        if use_reduce_ln:
            norms = g.op.ReduceL2AnyOpset(X, axes, keepdims=1, name=f"{name}_l2norm")
        else:
            sq_X = g.op.Mul(X, X, name=f"{name}_sq")
            sum_sq = g.op.ReduceSumAnyOpset(sq_X, axes, keepdims=1, name=f"{name}_sumsq")
            norms = g.op.Sqrt(sum_sq, name=f"{name}_l2norm")
    elif norm == "l1":
        if use_reduce_ln:
            norms = g.op.ReduceL1AnyOpset(X, axes, keepdims=1, name=f"{name}_l1norm")
        else:
            abs_X = g.op.Abs(X, name=f"{name}_abs")
            norms = g.op.ReduceSumAnyOpset(abs_X, axes, keepdims=1, name=f"{name}_l1norm")
    elif norm == "max":
        abs_X = g.op.Abs(X, name=f"{name}_abs")
        norms = g.op.ReduceMaxAnyOpset(abs_X, axes, keepdims=1, name=f"{name}_maxnorm")
    else:
        raise ValueError(f"Unknown norm={norm!r} for Normalizer, expected 'l1', 'l2', or 'max'.")

    # Replaces tiny norms with 1 so that these rows are left unchanged,
    # see sklearn.preprocessing._data._handle_zeros_in_scale.
    threshold = np.array([10 * np.finfo(dtype).eps], dtype=dtype)
    one = np.array([1], dtype=dtype)
    is_zero = g.op.Less(norms, threshold, name=f"{name}_is_zero")
    if g.get_opset("") >= 9:
        safe_norms = g.op.Where(is_zero, one, norms, name=f"{name}_safe_norm")
    else:
        mask = g.op.Cast(is_zero, to=itype, name=f"{name}_zero_mask")
        keep = g.op.Sub(one, mask, name=f"{name}_keep_norm")
        safe_norms = g.op.Add(
            g.op.Mul(norms, keep, name=f"{name}_kept_norm"), mask, name=f"{name}_safe_norm"
        )

    res = g.op.Div(X, safe_norms, name=name, outputs=outputs)

    g.set_type_shape_unary_op(res, X)
    return res
