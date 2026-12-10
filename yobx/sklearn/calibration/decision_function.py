"""
Helpers emitting the ONNX equivalent of ``decision_function`` for the
classifiers which may be wrapped by
:class:`sklearn.calibration.CalibratedClassifierCV`.

The output follows :epkg:`scikit-learn` conventions: shape ``(N,)`` for
binary classifiers and ``(N, C)`` for multiclass classifiers.
"""

from typing import Dict

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import NuSVC, SVC

from ...helpers.onnx_helper import np_dtype_to_tensor_dtype
from ...typing import GraphBuilderExtendedProtocol
from ..ensemble.gradient_boosting import (
    _build_gb_raw_output_legacy,
    _build_gb_raw_output_v5,
    _get_gb_baseline,
)
from ..ensemble.hist_gradient_boosting import (
    _build_hgb_raw_output_legacy,
    _build_hgb_raw_output_v5,
    _check_no_categorical,
    _flatten_hgb_trees,
)
from ..kernel_ridge.kernel_ridge import _emit_kernel_ridge_matrix
from ..register import get_sklearn_converter

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # scikit-learn < 1.6
    FrozenEstimator = None


def unwrap_frozen_estimator(estimator):
    """
    Returns the estimator wrapped by :class:`sklearn.frozen.FrozenEstimator`,
    or *estimator* itself if it is not frozen.

    :param estimator: any estimator
    :return: the innermost non-frozen estimator
    """
    while FrozenEstimator is not None and isinstance(estimator, FrozenEstimator):
        estimator = estimator.estimator
    return estimator


def _cast(g: GraphBuilderExtendedProtocol, X: str, dtype: np.dtype, name: str) -> str:
    """Casts *X* into *dtype* if its type is different."""
    itype = np_dtype_to_tensor_dtype(np.dtype(dtype))
    if g.has_type(X) and g.get_type(X) == itype:
        return X
    return g.op.Cast(X, to=itype, name=name)


def _flatten_binary(g: GraphBuilderExtendedProtocol, scores: str, name: str) -> str:
    """Reshapes ``(N, 1)`` binary scores into ``(N,)``."""
    return g.op.Reshape(scores, np.array([-1], dtype=np.int64), name=name)


def _emit_linear_decision(
    g: GraphBuilderExtendedProtocol, estimator, X: str, dtype: np.dtype, name: str
) -> str:
    """Emits ``X @ coef_.T + intercept_`` for linear classifiers."""
    coef = np.asarray(estimator.coef_).astype(dtype)
    intercept = np.atleast_1d(np.asarray(estimator.intercept_)).astype(dtype)
    if intercept.shape[0] != coef.shape[0]:
        intercept = np.broadcast_to(intercept, (coef.shape[0],)).copy()
    Xc = _cast(g, X, dtype, f"{name}_cast_x")
    decision = g.op.Gemm(Xc, coef, intercept, transB=1, name=f"{name}_decision")
    if coef.shape[0] == 1:
        return _flatten_binary(g, decision, f"{name}_decision_flat")
    return decision


def _emit_svc_pairwise(
    g: GraphBuilderExtendedProtocol, estimator, X: str, dtype: np.dtype, name: str
) -> str:
    """Emits the pairwise SVC decision scores in libsvm class order."""
    if not isinstance(estimator.kernel, str):
        raise NotImplementedError(
            f"Callable kernels are not supported for {type(estimator).__name__!r}."
        )
    n_classes = len(estimator.classes_)
    support_vectors = np.asarray(estimator.support_vectors_)
    dual_coef = np.asarray(estimator.dual_coef_)
    start = np.concatenate([[0], np.cumsum(estimator.n_support_)])
    n_pairs = n_classes * (n_classes - 1) // 2

    weights = np.zeros((support_vectors.shape[0], n_pairs), dtype=np.float64)
    p = 0
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            si = slice(start[i], start[i + 1])
            sj = slice(start[j], start[j + 1])
            weights[si, p] = dual_coef[j - 1, si]
            weights[sj, p] = dual_coef[i, sj]
            p += 1

    Xc = _cast(g, X, dtype, f"{name}_cast_x")
    kernel = _emit_kernel_ridge_matrix(
        g,
        estimator.kernel,
        float(estimator._gamma),
        estimator.degree,
        float(estimator.coef0),
        Xc,
        support_vectors,
        f"{name}_kernel",
        dtype,
    )
    return g.op.Add(
        g.op.MatMul(kernel, weights.astype(dtype), name=f"{name}_kw"),
        np.asarray(estimator.intercept_).astype(dtype),
        name=f"{name}_ovo",
    )


def _emit_svc_votes(
    g: GraphBuilderExtendedProtocol,
    ovo: str,
    n_classes: int,
    dtype: np.dtype,
    name: str,
    zero_votes_first: bool,
) -> str:
    """Counts pairwise SVC votes with the requested zero-score convention."""
    n_pairs = n_classes * (n_classes - 1) // 2
    vote_pos = np.zeros((n_pairs, n_classes), dtype=dtype)
    vote_neg = np.zeros((n_pairs, n_classes), dtype=dtype)
    p = 0
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            vote_pos[p, i] = 1
            vote_neg[p, j] = 1
            p += 1

    zero = np.array(0, dtype=dtype)
    if zero_votes_first:
        is_negative = g.op.Less(ovo, zero, name=f"{name}_lt0")
        is_positive = g.op.Not(is_negative, name=f"{name}_ge0")
    else:
        is_positive = g.op.Greater(ovo, zero, name=f"{name}_gt0")
        is_negative = g.op.Not(is_positive, name=f"{name}_le0")
    positive = g.op.Cast(
        is_positive, to=np_dtype_to_tensor_dtype(np.dtype(dtype)), name=f"{name}_pos"
    )
    negative = g.op.Cast(
        is_negative, to=np_dtype_to_tensor_dtype(np.dtype(dtype)), name=f"{name}_neg"
    )
    return g.op.Add(
        g.op.MatMul(positive, vote_pos, name=f"{name}_votes_pos"),
        g.op.MatMul(negative, vote_neg, name=f"{name}_votes_neg"),
        name=f"{name}_votes",
    )


def _emit_svc_ovr(
    g: GraphBuilderExtendedProtocol, ovo: str, n_classes: int, dtype: np.dtype, name: str
) -> str:
    """Combines pairwise votes and confidence scores into sklearn OvR scores."""
    n_pairs = n_classes * (n_classes - 1) // 2
    conf = np.zeros((n_pairs, n_classes), dtype=dtype)
    p = 0
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            conf[p, i] = 1
            conf[p, j] = -1
            p += 1

    votes = _emit_svc_votes(g, ovo, n_classes, dtype, name, zero_votes_first=True)
    sum_conf = g.op.MatMul(ovo, conf, name=f"{name}_sum_conf")
    denominator = g.op.Mul(
        g.op.Add(
            g.op.Abs(sum_conf, name=f"{name}_abs_conf"),
            np.array(1, dtype=dtype),
            name=f"{name}_abs_conf1",
        ),
        np.array(3, dtype=dtype),
        name=f"{name}_denom",
    )
    transformed = g.op.Div(sum_conf, denominator, name=f"{name}_transformed")
    return g.op.Add(votes, transformed, name=f"{name}_ovr")


def _emit_svc_decision(
    g: GraphBuilderExtendedProtocol, estimator, X: str, dtype: np.dtype, name: str
) -> str:
    """Emits the SVC decision function for binary, OvO, or OvR outputs."""
    ovo = _emit_svc_pairwise(g, estimator, X, dtype, name)
    n_classes = len(estimator.classes_)
    if n_classes == 2:
        return _flatten_binary(g, ovo, f"{name}_ovo_flat")
    if estimator.decision_function_shape != "ovr":
        return ovo
    return _emit_svc_ovr(g, ovo, n_classes, dtype, name)


def _emit_gb_decision(
    g: GraphBuilderExtendedProtocol,
    estimator: GradientBoostingClassifier,
    X: str,
    dtype: np.dtype,
    name: str,
) -> str:
    """Emits :meth:`sklearn.ensemble.GradientBoostingClassifier.decision_function`."""
    estimators = estimator.estimators_
    n_targets = estimators.shape[1]
    baseline = _get_gb_baseline(estimator)
    raw_name = g.unique_name(f"{name}_raw")
    if g.get_opset("ai.onnx.ml") >= 5:
        raw = _build_gb_raw_output_v5(
            g,
            X,
            name,
            estimators,
            estimator.learning_rate,
            n_targets,
            baseline,
            [raw_name],
            itype=g.get_type(X),
        )
    else:
        raw = _build_gb_raw_output_legacy(
            g, X, name, estimators, estimator.learning_rate, n_targets, baseline, [raw_name]
        )
    raw = g.op.Cast(raw, to=np_dtype_to_tensor_dtype(np.dtype(dtype)), name=f"{name}_cast_raw")
    if n_targets == 1:
        return _flatten_binary(g, raw, f"{name}_raw_flat")
    return raw


def _emit_hgb_decision(
    g: GraphBuilderExtendedProtocol,
    estimator: HistGradientBoostingClassifier,
    X: str,
    dtype: np.dtype,
    name: str,
) -> str:
    """Emits :meth:`sklearn.ensemble.HistGradientBoostingClassifier.decision_function`."""
    all_trees, target_ids, n_targets = _flatten_hgb_trees(estimator)
    _check_no_categorical(all_trees)
    baseline = estimator._baseline_prediction
    raw_name = g.unique_name(f"{name}_raw")
    if g.get_opset("ai.onnx.ml") >= 5:
        raw = _build_hgb_raw_output_v5(
            g,
            X,
            name,
            all_trees,
            target_ids,
            n_targets,
            baseline,
            [raw_name],
            itype=g.get_type(X),
        )
    else:
        raw = _build_hgb_raw_output_legacy(
            g, X, name, all_trees, target_ids, n_targets, baseline, [raw_name]
        )
    raw = g.op.Cast(raw, to=np_dtype_to_tensor_dtype(np.dtype(dtype)), name=f"{name}_cast_raw")
    if n_targets == 1:
        return _flatten_binary(g, raw, f"{name}_raw_flat")
    return raw


def _emit_pipeline_decision(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    estimator: Pipeline,
    X: str,
    dtype: np.dtype,
    name: str,
) -> str:
    """Applies the transformers of a pipeline then the decision function of its last step."""
    if len(estimator.steps) > 1:
        transformer = Pipeline(estimator.steps[:-1])
        transformed = g.unique_name(f"{name}_transformed")
        result = get_sklearn_converter(Pipeline)(
            g, sts, [transformed], transformer, X, name=f"{name}_transform"
        )
        X = result if isinstance(result, str) else result[0]
    return emit_decision_function(g, sts, estimator.steps[-1][1], X, dtype, f"{name}_final")


def emit_decision_function(
    g: GraphBuilderExtendedProtocol, sts: Dict, estimator, X: str, dtype: np.dtype, name: str
) -> str:
    """
    Emits the ONNX nodes computing ``estimator.decision_function(X)``.

    Supported estimators:

    * :class:`sklearn.frozen.FrozenEstimator` (the wrapped estimator is used),
    * :class:`sklearn.pipeline.Pipeline` (transformers followed by the
      decision function of the final step),
    * :class:`sklearn.svm.SVC` and :class:`sklearn.svm.NuSVC`,
    * :class:`sklearn.ensemble.GradientBoostingClassifier`,
    * :class:`sklearn.ensemble.HistGradientBoostingClassifier`,
    * any linear classifier exposing ``coef_`` and ``intercept_``.

    :param g: graph builder
    :param sts: shapes and types defined by :epkg:`scikit-learn`
    :param estimator: a fitted classifier exposing ``decision_function``
    :param X: name of the input tensor
    :param dtype: numpy float dtype of the output scores
    :param name: node name prefix
    :return: name of the score tensor, shape ``(N,)`` for binary classifiers,
        ``(N, C)`` otherwise
    :raises NotImplementedError: if the estimator is not supported
    """
    estimator = unwrap_frozen_estimator(estimator)
    if isinstance(estimator, Pipeline):
        return _emit_pipeline_decision(g, sts, estimator, X, dtype, name)
    if isinstance(estimator, (SVC, NuSVC)):
        return _emit_svc_decision(g, estimator, X, dtype, name)
    if isinstance(estimator, GradientBoostingClassifier):
        return _emit_gb_decision(g, estimator, X, dtype, name)
    if isinstance(estimator, HistGradientBoostingClassifier):
        return _emit_hgb_decision(g, estimator, X, dtype, name)
    if hasattr(estimator, "coef_") and hasattr(estimator, "intercept_"):
        return _emit_linear_decision(g, estimator, X, dtype, name)
    raise NotImplementedError(
        f"decision_function is not supported for estimator {type(estimator).__name__!r}."
    )
