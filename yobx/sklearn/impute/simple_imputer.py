import numpy as np
from typing import Dict, List

from sklearn.impute import SimpleImputer
from yobx._onnx_shim import onnx

from ..register import register_sklearn_converter
from ...typing import GraphBuilderExtendedProtocol
from ...helpers.onnx_helper import tensor_dtype_to_np_dtype


def _select_columns(
    g: GraphBuilderExtendedProtocol, X: str, indices: np.ndarray, name: str
) -> str:
    """
    Selects columns *indices* of *X* with one ``Slice`` per run of
    consecutive indices, it also works for string tensors.
    """
    if len(indices) == 0:
        return g.op.Slice(
            X,
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int64),
            name=f"{name}_drop_empty",
        )
    splits = np.flatnonzero(np.diff(indices) != 1) + 1
    pieces = [
        g.op.Slice(
            X,
            np.array([run[0]], dtype=np.int64),
            np.array([run[-1] + 1], dtype=np.int64),
            np.array([1], dtype=np.int64),
            name=f"{name}_drop_empty",
        )
        for run in np.split(indices, splits)
    ]
    if len(pieces) == 1:
        return pieces[0]
    return g.op.Concat(*pieces, axis=1, name=f"{name}_drop_empty")


@register_sklearn_converter(SimpleImputer)
def sklearn_simple_imputer(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: SimpleImputer,
    X: str,
    name: str = "simple_imputer",
) -> str:
    """
    Converts a :class:`sklearn.impute.SimpleImputer` into ONNX.

    All four strategies (``mean``, ``median``, ``most_frequent``,
    ``constant``) store the per-feature fill value in
    ``estimator.statistics_`` after fitting, so the ONNX graph only
    needs to detect missing entries and replace them with those constants.

    Graph structure when ``missing_values`` is :data:`numpy.nan`
    (the default):

    .. code-block:: text

        X ──IsNaN──► nan_mask [N, F]
                          │
        statistics_ ──────┼──► Where ──► output
                          │
        X ─────────────────┘

    When ``missing_values`` is a numeric value the ``IsNaN`` node is
    replaced by an ``Equal`` node:

    .. code-block:: text

        X ──Equal(missing_values)──► mask [N, F]
                                         │
        statistics_ ─────────────────────┼──► Where ──► output
                                         │
        X ─────────────────────────────────┘

    Features without any observed value during training are dropped
    unless ``keep_empty_features=True``, as scikit-learn does.

    ``add_indicator=True`` is not supported and raises
    :class:`NotImplementedError`.

    :param g: the graph builder to add nodes to
    :param sts: shapes defined by :epkg:`scikit-learn`
    :param estimator: a fitted ``SimpleImputer``
    :param outputs: desired output names
    :param X: input name
    :param name: prefix name for the added nodes
    :return: output name
    """
    assert isinstance(
        estimator, SimpleImputer
    ), f"Unexpected type {type(estimator)} for estimator."
    assert g.has_type(X), f"Missing type for {X!r}{g.get_debug_msg()}"

    if getattr(estimator, "add_indicator", False):
        raise NotImplementedError("SimpleImputer with add_indicator=True is not supported.")

    X_input = X
    itype = g.get_type(X)
    dtype = tensor_dtype_to_np_dtype(itype)

    statistics = estimator.statistics_
    valid_mask = np.array(
        [not (isinstance(v, (float, np.floating)) and np.isnan(v)) for v in statistics],
        dtype=bool,
    )
    indices = np.arange(len(statistics), dtype=np.int64)
    drop_columns = not getattr(estimator, "keep_empty_features", False) and not valid_mask.all()
    if drop_columns:
        # scikit-learn drops the features without any observed value
        indices = np.flatnonzero(valid_mask).astype(np.int64)
        if itype == onnx.TensorProto.STRING:
            X = g.op.Compress(X, valid_mask, axis=1, name=f"{name}_drop_empty")
        else:
            X = _select_columns(g, X, indices, name)
        statistics = statistics[valid_mask]

    # statistics_ has shape (n_features,); reshape to (1, n_features) for
    # broadcasting against (N, n_features) inputs.
    stats = statistics.astype(dtype).reshape(1, -1)

    missing_values = estimator.missing_values
    if isinstance(missing_values, (float, np.floating)) and np.isnan(missing_values):
        mask = g.op.IsNaN(X, name=f"{name}_isnan")
    else:
        mv = np.array(missing_values, dtype=dtype)
        mask = g.op.Equal(X, mv, name=f"{name}_equal")

    res = g.op.Where(mask, stats, X, name=name, outputs=outputs)

    if drop_columns:
        g.set_type(res, itype)
        if g.has_shape(X_input):
            g.set_shape(res, (g.get_shape(X_input)[0], len(indices)), allow_zero=True)
    else:
        g.set_type_shape_unary_op(res, X)
    return res
