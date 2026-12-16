from typing import Dict, List, Optional
import numpy as np
from yobx._onnx_shim import onnx
from sklearn.preprocessing import OneHotEncoder
from ..register import register_sklearn_converter
from ...typing import GraphBuilderExtendedProtocol
from ...helpers.onnx_helper import dtype_to_tensor_dtype, tensor_dtype_to_np_dtype


def _equal(g: GraphBuilderExtendedProtocol, left: str, right: np.ndarray, name: str) -> str:
    """Compares categories using the broadcasting rules of the target opset."""
    broadcast = {}
    if g.main_opset < 7:
        # Legacy broadcast only expands the right operand, not the input column.
        if right.size > 1:
            left = g.op.Tile(left, np.array([1, right.size], dtype=np.int64), name=f"{name}_tile")
        right = right.reshape(-1)
        broadcast["broadcast"] = 1
    if g.main_opset >= 11 or not np.issubdtype(right.dtype, np.floating):
        return g.op.Equal(left, right, name=name, **broadcast)
    # The smallest representable positive value distinguishes zero from nonzero
    # differences and leaves NaN comparisons false.
    smallest = np.nextafter(right.dtype.type(0), right.dtype.type(1))
    difference = g.op.Abs(g.op.Sub(left, right, name=f"{name}_difference", **broadcast))
    return g.op.Less(difference, np.array(smallest, dtype=right.dtype), name=name, **broadcast)


def _any_match(g: GraphBuilderExtendedProtocol, matches: str) -> str:
    """Returns whether any category matches per row."""
    numeric = g.op.Cast(matches, to=onnx.TensorProto.INT64)
    return g.op.Cast(
        g.op.ReduceMaxAnyOpset(numeric, axes=[1], keepdims=1), to=onnx.TensorProto.BOOL
    )


@register_sklearn_converter(OneHotEncoder)
def sklearn_one_hot_encoder(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: OneHotEncoder,
    X: str,
    name: str = "one_hot_encoder",
) -> str:
    """
    Converts a :class:`sklearn.preprocessing.OneHotEncoder` into ONNX.

    The converter handles all standard configurations of
    :class:`~sklearn.preprocessing.OneHotEncoder`:

    * **Multiple features** – each feature column is processed independently and
      the resulting one-hot blocks are concatenated along the feature axis.
    * **Drop** – when ``drop`` is not ``None`` (e.g. ``'first'`` or ``'if_binary'``),
      the converter uses the fitted :attr:`~sklearn.preprocessing.OneHotEncoder.drop_idx_`
      attribute to skip the dropped category column for each feature.
    * **Infrequent categories** – fitted rare categories are combined into the
      final column. Unknown categories join that column when
      ``handle_unknown='infrequent_if_exist'`` or ``'warn'``.
    * **Unknown handling** – unknowns otherwise produce an all-zero block,
      matching ``handle_unknown='ignore'``. ONNX cannot raise scikit-learn's
      ``handle_unknown='error'`` exception at inference time.

    The conversion for a single feature *i* with categories
    ``[c_0, c_1, …, c_{K-1}]`` is:

    .. code-block:: text

        X ──Gather/Split(col i)──► col_i (N×1)
                                │
                          Equal(col_i, [[c_0,…,c_{K-1}]])  ──► (N×K) bool
                                │
                             Cast(estimator.dtype)          ──► (N×K) output
                                │
                       [Gather(keep_idx)]   (only when drop≠None)
                                │
                             feature_i_out (N×K')

    Before opset 11, floating-point comparison uses ``Less(Abs(Sub(...)), epsilon)``
    because ``Equal`` does not accept floats. Each ``feature_i_out`` is
    concatenated along ``axis=1`` to form the final output.

    :param g: the graph builder to add nodes to
    :param sts: shapes defined by :epkg:`scikit-learn`
    :param outputs: desired output tensor names
    :param estimator: a fitted :class:`~sklearn.preprocessing.OneHotEncoder`
    :param X: name of the input tensor
    :param name: prefix used for names of nodes added by this converter
    :return: name of the output tensor
    :raises ValueError: when no output columns remain after applying ``drop``
    :raises NotImplementedError: when the target opset is older than 6
    """
    assert isinstance(
        estimator, OneHotEncoder
    ), f"Unexpected type {type(estimator)} for estimator."
    assert g.has_type(X), f"Missing type for {X!r}{g.get_debug_msg()}"
    if g.main_opset < 6:
        raise NotImplementedError(f"OneHotEncoder requires opset 6 or later, got {g.main_opset}.")

    itype = g.get_type(X)
    dtype = tensor_dtype_to_np_dtype(itype)

    output_onnx_type = dtype_to_tensor_dtype(np.dtype(estimator.dtype))

    drop_idx: Optional[np.ndarray] = estimator.drop_idx_
    infrequent_indices = getattr(estimator, "_infrequent_indices", None)
    if g.main_opset < 13 and len(estimator.categories_) > 1:
        columns = g.op.Split(
            X,
            split=[1] * len(estimator.categories_),
            axis=1,
            outputs=[
                g.unique_name(f"{name}_column_{i}") for i in range(len(estimator.categories_))
            ],
            name=f"{name}_columns",
        )
    elif len(estimator.categories_) == 1:
        columns = (X,)
    else:
        columns = None

    parts: List[str] = []
    for i, cats in enumerate(estimator.categories_):
        # ------------------------------------------------------------------
        # 1. Extract column i: shape (N, 1)
        # ------------------------------------------------------------------
        col_i = (
            columns[i]
            if columns is not None
            else g.op.Gather(X, np.array([i], dtype=np.int64), axis=1, name=f"{name}_{i}")
        )

        # ------------------------------------------------------------------
        # 2. Compare against each known category: shape (N, K)
        # Each row contains True at the matching category position.
        # Unknown values produce an all-False row (→ all-zero after Cast).
        # ------------------------------------------------------------------
        infrequent = (
            infrequent_indices[i]
            if infrequent_indices is not None and infrequent_indices[i] is not None
            else None
        )
        if infrequent is not None and len(infrequent):
            frequent = np.setdiff1d(np.arange(len(cats)), infrequent)
            indicators = []
            if len(frequent):
                indicators.append(
                    _equal(
                        g, col_i, cats[frequent].astype(dtype).reshape(1, -1), f"{name}_freq_{i}"
                    )
                )
            infrequent_matches = _equal(
                g, col_i, cats[infrequent].astype(dtype).reshape(1, -1), f"{name}_infrequent_{i}"
            )
            infrequent_match = _any_match(g, infrequent_matches)
            if estimator.handle_unknown in {"infrequent_if_exist", "warn"}:
                eq = _equal(g, col_i, cats.astype(dtype).reshape(1, -1), f"{name}_eq_{i}")
                infrequent_match = g.op.Or(infrequent_match, g.op.Not(_any_match(g, eq)))
            indicators.append(infrequent_match)
            eq = (
                g.op.Concat(*indicators, axis=1, name=f"{name}_encoded_{i}")
                if len(indicators) > 1
                else indicators[0]
            )
        else:
            eq = _equal(g, col_i, cats.astype(dtype).reshape(1, -1), f"{name}_eq_{i}")

        # 3. Cast bool → the estimator's output dtype.
        part = g.op.Cast(eq, to=output_onnx_type, name=f"{name}_cast_{i}")

        # ------------------------------------------------------------------
        # 4. Apply drop: remove the column for the dropped category.
        # ------------------------------------------------------------------
        if drop_idx is not None and drop_idx[i] is not None:
            n_cats = len(cats) - len(infrequent) + 1 if infrequent is not None else len(cats)
            drop_col = int(drop_idx[i])
            if infrequent is not None:
                mappings = getattr(estimator, "_default_to_infrequent_mappings", None)
                if mappings is None or mappings[i] is None:
                    raise ValueError(
                        "OneHotEncoder infrequent categories with drop require "
                        "_default_to_infrequent_mappings; this scikit-learn "
                        "version or configuration is not supported."
                    )
                drop_col = int(mappings[i][drop_col])
            keep_indices = np.array([j for j in range(n_cats) if j != drop_col], dtype=np.int64)
            if len(keep_indices) == 0:
                # All categories dropped for this feature – skip entirely.
                continue
            part = g.op.Gather(part, keep_indices, axis=1, name=f"{name}_drop_{i}")

        parts.append(part)

    if not parts:
        raise ValueError(
            f"OneHotEncoder {type(estimator).__name__!r} produces no output: "
            "all feature columns were dropped."
        )

    if len(parts) == 1:
        res = g.op.Identity(parts[0], name=name, outputs=outputs)
    else:
        res = g.op.Concat(*parts, axis=1, name=name, outputs=outputs)

    return res
