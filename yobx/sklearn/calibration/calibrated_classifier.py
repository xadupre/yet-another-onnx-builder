from typing import Dict, List, Tuple

import numpy as np
from yobx._onnx_shim import onnx
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import NuSVC, SVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

from ...helpers.onnx_helper import np_dtype_to_tensor_dtype, tensor_dtype_to_np_dtype
from ...typing import GraphBuilderExtendedProtocol
from .. import has_sklearn
from ..register import get_sklearn_converter, register_sklearn_converter
from .decision_function import emit_decision_function, unwrap_frozen_estimator


def _apply_sigmoid_calibration(
    g: GraphBuilderExtendedProtocol, T: str, calibrator, dtype: np.dtype, name: str
) -> str:
    """
    Apply sigmoid calibration: ``expit(-(a * T + b))``.

    :class:`~sklearn.calibration._SigmoidCalibration` uses
    ``scipy.special.expit(-(a * T + b)) = 1 / (1 + exp(a * T + b))``,
    which is equivalent to ``sigmoid(-(a * T + b))``.

    :param g: graph builder
    :param T: name of input tensor of shape ``(N,)``
    :param calibrator: fitted ``_SigmoidCalibration`` with ``a_`` and ``b_``
    :param dtype: numpy float dtype matching the graph input type
    :param name: node name prefix
    :return: name of calibrated output tensor of shape ``(N,)``
    """
    a = np.array([calibrator.a_], dtype=dtype)
    b = np.array([calibrator.b_], dtype=dtype)
    aT = g.op.Mul(T, a, name=f"{name}_mul_a")
    aTb = g.op.Add(aT, b, name=f"{name}_add_b")
    neg_aTb = g.op.Neg(aTb, name=f"{name}_neg")
    return g.op.Sigmoid(neg_aTb, name=f"{name}_sig")


def _apply_isotonic_calibration(
    g: GraphBuilderExtendedProtocol,
    T: str,
    calibrator: IsotonicRegression,
    dtype: np.dtype,
    name: str,
) -> str:
    """
    Apply isotonic calibration via ``np.interp(T, X_thresholds_, y_thresholds_)``.

    Implements piecewise-linear interpolation between the knot points
    (``X_thresholds_``, ``y_thresholds_``) stored in the fitted
    :class:`~sklearn.isotonic.IsotonicRegression`.

    .. code-block:: text

        T (N,)
          ├──GreaterOrEqual(X_thresh (1,K))──► (N,K) bool
          │       Cast(INT64)──ReduceSum──► bin_count (N,)
          │           Sub(1)──Clip(0, K-2) ──► i0 (N,)
          │                   Add(1) ──────────► i1 (N,)
          │
          ├──Gather(X_thresh, i0)──► x0 (N,)
          ├──Gather(X_thresh, i1)──► x1 (N,)
          ├──Gather(Y_thresh, i0)──► y0 (N,)
          ├──Gather(Y_thresh, i1)──► y1 (N,)
          │
          └──y0 + (T - x0) * (y1 - y0) / (x1 - x0) ──Clip([y_min,y_max])──► (N,)

    :param g: graph builder
    :param T: name of input tensor of shape ``(N,)``
    :param calibrator: fitted :class:`~sklearn.isotonic.IsotonicRegression`
    :param dtype: numpy float dtype matching the graph input type
    :param name: node name prefix
    :return: name of calibrated output tensor of shape ``(N,)``
    """
    X_thresh = calibrator.X_thresholds_.astype(dtype)  # (K,) sorted ascending
    Y_thresh = calibrator.y_thresholds_.astype(dtype)  # (K,)
    K = len(X_thresh)

    if K == 1:
        # Degenerate: all inputs map to the single output value.
        t_zero = g.op.Mul(T, np.array([0], dtype=dtype), name=f"{name}_zero")
        return g.op.Add(t_zero, np.array([Y_thresh[0]], dtype=dtype), name=f"{name}_const")

    # Expand T to (N, 1) for broadcasting against X_thresh (1, K).
    T_2d = g.op.Unsqueeze(T, np.array([1], dtype=np.int64), name=f"{name}_unsq")
    X_arr = X_thresh.reshape(1, -1)  # (1, K) constant

    # Count the number of thresholds T is >= to: (N,) in [0, K].
    ge = g.op.GreaterOrEqual(T_2d, X_arr, name=f"{name}_ge")
    ge_int = g.op.Cast(ge, to=onnx.TensorProto.INT64, name=f"{name}_ge_int")
    bin_count = g.op.ReduceSum(
        ge_int, np.array([1], dtype=np.int64), keepdims=0, name=f"{name}_bincount"
    )  # (N,)

    # Lower-bound knot index: bin_count - 1, clipped to [0, K-2].
    i0_raw = g.op.Sub(bin_count, np.array([1], dtype=np.int64), name=f"{name}_i0raw")
    i0 = g.op.Clip(
        i0_raw,
        np.array([0], dtype=np.int64),
        np.array([K - 2], dtype=np.int64),
        name=f"{name}_i0",
    )  # (N,)
    i1 = g.op.Add(i0, np.array([1], dtype=np.int64), name=f"{name}_i1")  # (N,)

    # Gather knot values at the lower and upper bounds.
    x0 = g.op.Gather(X_thresh, i0, axis=0, name=f"{name}_x0")  # (N,)
    x1 = g.op.Gather(X_thresh, i1, axis=0, name=f"{name}_x1")  # (N,)
    y0 = g.op.Gather(Y_thresh, i0, axis=0, name=f"{name}_y0")  # (N,)
    y1 = g.op.Gather(Y_thresh, i1, axis=0, name=f"{name}_y1")  # (N,)

    # Linear interpolation: y0 + (T - x0) * (y1 - y0) / (x1 - x0).
    dx = g.op.Sub(x1, x0, name=f"{name}_dx")  # (N,)
    dy = g.op.Sub(y1, y0, name=f"{name}_dy")  # (N,)
    dt = g.op.Sub(T, x0, name=f"{name}_dt")  # (N,)

    # Guard against division by zero when x0 == x1 (flat step).
    zero_f = np.array([0], dtype=dtype)
    eps = np.array([1e-7], dtype=dtype)
    dx_safe = g.op.Where(
        g.op.Equal(dx, zero_f, name=f"{name}_dx_eq0"), eps, dx, name=f"{name}_dx_safe"
    )  # (N,)
    slope = g.op.Div(dy, dx_safe, name=f"{name}_slope")  # (N,)
    interp = g.op.Add(
        y0, g.op.Mul(slope, dt, name=f"{name}_slope_dt"), name=f"{name}_interp"
    )  # (N,)

    # Clip to [Y_thresh[0], Y_thresh[-1]] to match np.interp boundary behaviour.
    return g.op.Clip(
        interp,
        np.array([Y_thresh[0]], dtype=dtype),
        np.array([Y_thresh[-1]], dtype=dtype),
        name=f"{name}_clip",
    )


def _apply_temperature_scaling(
    g: GraphBuilderExtendedProtocol,
    predictions: str,
    calibrator,
    is_binary: bool,
    uses_proba: bool,
    dtype: np.dtype,
    name: str,
    prefer_proba: bool,
) -> str:
    """
    Applies temperature scaling: ``softmax(beta_ * logits)``.

    Since scikit-learn 1.10, probabilities are clipped and transformed to
    centered log probabilities. The legacy path follows
    ``sklearn.calibration._convert_to_logits``:

    * binary ``decision_function`` scores ``d`` (shape ``(N,)``) become
      ``[-d, d]``,
    * binary ``predict_proba`` scores ``p`` (shape ``(N,)``) first become
      ``[1 - p, p]`` as done by ``_CalibratedClassifier.predict_proba``,
    * a two-dimensional array is replaced by ``log(P + 1e-12)`` if the whole
      batch looks like probabilities (every value in ``[0, 1]`` and every row
      summing to one), whatever method produced it, and kept unchanged
      otherwise.

    .. code-block:: text

        P (N,C) ──[looks like probabilities?]──► Where(log(P+eps), P)
                ──Mul(beta_)──Softmax(axis=1)──► proba (N,C)

    :param g: graph builder
    :param predictions: name of the base estimator predictions, shape
        ``(N,)`` for binary problems and ``(N, C)`` otherwise
    :param calibrator: fitted ``_TemperatureScaling`` with attribute ``beta_``
    :param is_binary: whether the problem has two classes
    :param uses_proba: whether *predictions* come from ``predict_proba``
    :param dtype: numpy float dtype of *predictions*
    :param name: node name prefix
    :param prefer_proba: whether to use the scikit-learn 1.10 probability transform
    :return: name of the calibrated probabilities, shape ``(N, C)``
    """
    if uses_proba and prefer_proba:
        probabilities = _clip_probabilities(g, predictions, dtype, name)
        if is_binary:
            column = g.op.Unsqueeze(
                probabilities, np.array([1], dtype=np.int64), name=f"{name}_unsq"
            )
            complement = g.op.Sub(np.array([1], dtype=dtype), column, name=f"{name}_one_minus")
            probabilities = g.op.Concat(complement, column, axis=1, name=f"{name}_proba2")
        log_proba = g.op.Log(probabilities, name=f"{name}_log_proba")
        mean = g.op.ReduceMeanAnyOpset(
            log_proba, np.array([1], dtype=np.int64), keepdims=1, name=f"{name}_mean_log"
        )
        logits = g.op.Sub(log_proba, mean, name=f"{name}_center_logits")
    elif is_binary:
        column = g.op.Unsqueeze(predictions, np.array([1], dtype=np.int64), name=f"{name}_unsq")
        if uses_proba:
            complement = g.op.Sub(np.array([1], dtype=dtype), column, name=f"{name}_one_minus")
            predictions = g.op.Concat(complement, column, axis=1, name=f"{name}_proba2")
            logits = _convert_probabilities_to_logits(g, predictions, dtype, name)
        else:
            neg_column = g.op.Neg(column, name=f"{name}_neg")
            logits = g.op.Concat(neg_column, column, axis=1, name=f"{name}_logits2")
    else:
        logits = _convert_probabilities_to_logits(g, predictions, dtype, name)

    beta = np.array(calibrator.beta_, dtype=dtype).reshape((1,))
    scaled = g.op.Mul(logits, beta, name=f"{name}_scaled")
    proba = g.op.Softmax(scaled, axis=1, name=f"{name}_softmax")
    # sklearn replaces probabilities in (1, 1 + 1e-5] by 1.
    one = np.array([1], dtype=dtype)
    above_one = g.op.And(
        g.op.Greater(proba, one, name=f"{name}_gt1"),
        g.op.LessOrEqual(proba, np.array([1 + 1e-5], dtype=dtype), name=f"{name}_le1"),
        name=f"{name}_above_one",
    )
    return g.op.Where(above_one, one, proba, name=f"{name}_clamp")


def _clip_probabilities(
    g: GraphBuilderExtendedProtocol, probabilities: str, dtype: np.dtype, name: str
) -> str:
    """Clips probabilities to the open unit interval before computing logits."""
    eps = np.finfo(dtype).eps
    return g.op.Clip(
        probabilities,
        np.array(eps, dtype=dtype),
        np.array(1 - eps, dtype=dtype),
        name=f"{name}_clip_proba",
    )


def _convert_probabilities_to_logits(
    g: GraphBuilderExtendedProtocol, predictions: str, dtype: np.dtype, name: str
) -> str:
    """
    Replaces *predictions* by ``log(predictions + 1e-12)`` when the whole
    batch looks like probabilities, as ``sklearn.calibration._convert_to_logits``
    does: every value lies in ``[0, 1]`` and every row sum is close to one
    (``numpy.isclose`` default tolerances).

    :param g: graph builder
    :param predictions: name of a tensor of shape ``(N, C)``
    :param dtype: numpy float dtype of *predictions*
    :param name: node name prefix
    :return: name of the logits tensor, shape ``(N, C)``
    """
    in_range = g.op.And(
        g.op.GreaterOrEqual(predictions, np.array([0], dtype=dtype), name=f"{name}_ge0"),
        g.op.LessOrEqual(predictions, np.array([1], dtype=dtype), name=f"{name}_le1p"),
        name=f"{name}_in_range",
    )
    row_sum = g.op.ReduceSum(
        predictions, np.array([1], dtype=np.int64), keepdims=0, name=f"{name}_row_sum"
    )
    # numpy.isclose(row_sum, 1): |row_sum - 1| <= atol + rtol * 1
    sums_to_one = g.op.LessOrEqual(
        g.op.Abs(
            g.op.Sub(row_sum, np.array([1], dtype=dtype), name=f"{name}_sum_m1"),
            name=f"{name}_abs_sum_m1",
        ),
        np.array([1e-8 + 1e-5], dtype=dtype),
        name=f"{name}_sum_close",
    )
    n_out_of_range = g.op.ReduceSum(
        g.op.Cast(g.op.Not(in_range, name=f"{name}_not_range"), to=onnx.TensorProto.INT64),
        keepdims=0,
        name=f"{name}_n_out_range",
    )
    n_bad_sums = g.op.ReduceSum(
        g.op.Cast(g.op.Not(sums_to_one, name=f"{name}_not_sum"), to=onnx.TensorProto.INT64),
        keepdims=0,
        name=f"{name}_n_bad_sums",
    )
    looks_like_proba = g.op.Equal(
        g.op.Add(n_out_of_range, n_bad_sums, name=f"{name}_n_bad"),
        np.array(0, dtype=np.int64),
        name=f"{name}_is_proba",
    )
    log_proba = g.op.Log(
        g.op.Add(predictions, np.array([1e-12], dtype=dtype), name=f"{name}_add_eps"),
        name=f"{name}_log",
    )
    return g.op.Where(looks_like_proba, log_proba, predictions, name=f"{name}_logits")


def _apply_calibrator(
    g: GraphBuilderExtendedProtocol, T: str, calibrator, dtype: np.dtype, name: str
) -> str:
    """
    Dispatches to the appropriate ONNX calibrator implementation.

    :param g: graph builder
    :param T: name of input tensor of shape ``(N,)``
    :param calibrator: fitted calibrator (``_SigmoidCalibration`` or
        :class:`~sklearn.isotonic.IsotonicRegression`)
    :param dtype: numpy float dtype matching the graph input type
    :param name: node name prefix
    :return: name of calibrated output tensor of shape ``(N,)``
    :raises NotImplementedError: for unsupported calibrator types
    """
    if hasattr(calibrator, "a_") and hasattr(calibrator, "b_"):
        return _apply_sigmoid_calibration(g, T, calibrator, dtype, name)
    if isinstance(calibrator, IsotonicRegression):
        return _apply_isotonic_calibration(g, T, calibrator, dtype, name)
    raise NotImplementedError(
        f"Calibrator of type {type(calibrator).__name__!r} is not supported. "
        "Supported calibrators: '_SigmoidCalibration' (sigmoid method), "
        "'IsotonicRegression' (isotonic method) and '_TemperatureScaling' "
        "(temperature method)."
    )


def _get_base_predictions(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    base_est,
    X: str,
    dtype: np.dtype,
    n_classes: int,
    name: str,
    prefer_proba: bool,
) -> Tuple[str, bool]:
    """
    Computes the base estimator's raw predictions that will be fed to the
    calibrators, matching sklearn's version-specific response method priority.

    * If ``decision_function`` is selected, its output is
      computed with :func:`emit_decision_function
      <yobx.sklearn.calibration.decision_function.emit_decision_function>`.
    * If ``predict_proba`` is selected, only the probability of the positive
      class is kept in the binary case.

    :param g: graph builder
    :param sts: shapes/types mapping
    :param base_est: the fitted fold base estimator
    :param X: name of the input tensor (float or double)
    :param dtype: numpy float dtype of the returned predictions
    :param n_classes: number of classes in the outer classifier
    :param name: node name prefix
    :param prefer_proba: whether to use ``predict_proba`` when both methods exist
    :return: tuple ``(predictions_tensor_name, uses_proba)``

        * ``predictions_tensor_name`` — for binary: shape ``(N,)``; for
          multiclass: shape ``(N, C)``
        * ``uses_proba`` — ``True`` when the predictions come from
          ``predict_proba``
    :raises NotImplementedError: when the estimator's ``decision_function``
        cannot be converted or when it has neither ``decision_function``
        nor ``predict_proba``
    """
    is_binary = n_classes == 2
    base_est = unwrap_frozen_estimator(base_est)

    has_proba = hasattr(base_est, "predict_proba")
    if (not prefer_proba or not has_proba) and hasattr(base_est, "decision_function"):
        return emit_decision_function(g, sts, base_est, X, dtype, f"{name}_decision"), False

    if not has_proba:
        raise NotImplementedError(
            f"Base estimator {type(base_est).__name__!r} exposes neither "
            "decision_function nor predict_proba."
        )
    fct = get_sklearn_converter(type(base_est))
    sub_label = g.unique_name(f"{name}_label")
    sub_proba = g.unique_name(f"{name}_proba")
    result = fct(g, sts, [sub_label, sub_proba], base_est, X, name=name)
    proba = result[1] if isinstance(result, (tuple, list)) else sub_proba
    if not g.has_type(proba):
        g.set_type(proba, g.get_type(X))
    proba = g.op.Cast(proba, to=np_dtype_to_tensor_dtype(np.dtype(dtype)), name=f"{name}_cast")

    if is_binary:
        # sklearn uses only the positive-class column: predict_proba[:, 1]
        pos_prob = g.op.Gather(
            proba, np.array(1, dtype=np.int64), axis=1, name=f"{name}_pos_prob"
        )  # (N,)
        return pos_prob, True
    return proba, True


def _temperature_dtype(calibrator, dtype: np.dtype) -> np.dtype:
    """
    Returns the float dtype sklearn uses to apply temperature scaling,
    the promotion of the input dtype with the dtype of ``beta_``
    (``float64`` for a Python float).
    """
    beta = calibrator.beta_
    if (
        isinstance(beta, (np.ndarray, np.generic))
        and beta.dtype == np.float32
        and np.dtype(dtype) == np.float32
    ):
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def _sigmoid_response_dtype(base_est, dtype: np.dtype) -> np.dtype:
    """Returns the dtype of the estimator's probability response."""
    base_est = unwrap_frozen_estimator(base_est)
    if isinstance(base_est, Pipeline):
        base_est = unwrap_frozen_estimator(base_est.steps[-1][1])
    if isinstance(
        base_est,
        (
            AdaBoostClassifier,
            DecisionTreeClassifier,
            ExtraTreeClassifier,
            ExtraTreesClassifier,
            GradientBoostingClassifier,
            HistGradientBoostingClassifier,
            NuSVC,
            RandomForestClassifier,
            SVC,
        ),
    ):
        return np.dtype(np.float64)
    return dtype


@register_sklearn_converter(CalibratedClassifierCV)
def sklearn_calibrated_classifier_cv(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: CalibratedClassifierCV,
    X: str,
    name: str = "calibrated_classifier",
) -> Tuple[str, str]:
    """
    Converts a :class:`sklearn.calibration.CalibratedClassifierCV` into ONNX.

    ``method='sigmoid'`` (Platt scaling), ``method='isotonic'`` and
    ``method='temperature'`` (scikit-learn >= 1.8) are supported, for binary
    and multiclass problems. Probabilities from all cross-validation folds
    are averaged to produce the final estimate (a single fold is used when
    ``ensemble=False`` or with a :class:`sklearn.frozen.FrozenEstimator`).

    Before scikit-learn 1.10, **decision_function** takes priority over
    **predict_proba**. From 1.10 onward, **predict_proba** takes priority and
    feeds isotonic calibration directly or is converted to logits for sigmoid
    and temperature scaling.

    **Sigmoid calibration**:

    .. code-block:: text

        predictions (N,)  ──Mul(a)──Add(b)──Neg──Sigmoid──►  cal_prob (N,)

    **Isotonic calibration** — piecewise-linear mapping via
    :func:`numpy.interp`:

    .. code-block:: text

        T (N,)  ──GreaterOrEqual(X_thresh)──ReduceSum──► bin_idx
                                                              │
                 Gather(X_thresh, Y_thresh) ──► x0,x1,y0,y1 (N,)
                                                              │
                 y0 + (T-x0)*(y1-y0)/(x1-x0) ──Clip──►  cal (N,)

    **Temperature scaling** — one calibrator shared by all classes:

    .. code-block:: text

        predictions ──[to logits]──Mul(beta_)──Softmax──► fold_proba (N,C)

    The conversion to logits follows ``sklearn.calibration._convert_to_logits``
    (binary scores ``d`` become ``[-d, d]``, a batch looking like
    probabilities is replaced by its logarithm). It is computed in the dtype
    of ``beta_`` like scikit-learn does.

    **Binary** (two classes, sigmoid or isotonic):

    .. code-block:: text

        X ──[base estimator]──► predictions (N,)  [decision or pos-class prob]
                                        │
                         [calibrator_0]──► cal_pos (N,)
                                        │
                      [1-cal_pos, cal_pos] ──► fold_proba (N,2)

    **Multiclass** (C classes, sigmoid or isotonic):

    .. code-block:: text

        X ──[base estimator]──► predictions (N,C)  [decision or proba]
            predictions[:,k] ──[calibrator_k]──► cal_k (N,)   (k=0..C-1)
                          ──Concat──ReduceSum/Div──► fold_proba (N,C)

    Fold probabilities are averaged in double precision:

    .. code-block:: text

        fold_proba_0 (1,N,C)
        fold_proba_1 (1,N,C)  ──Concat(axis=0)──ReduceMean(axis=0)──► (N,C)
        ...
            ArgMax(axis=1)──Cast──Gather(classes_)──► label (N,)

    Integer inputs are cast to double first, as scikit-learn does.

    :param g: the graph builder to add nodes to
    :param sts: shapes and types defined by :epkg:`scikit-learn`
    :param outputs: desired output tensor names (label, probabilities)
    :param estimator: a fitted
        :class:`~sklearn.calibration.CalibratedClassifierCV`
    :param X: name of the input tensor
    :param name: prefix used for names of nodes added by this converter
    :return: tuple ``(label_result_name, proba_result_name)``
    :raises NotImplementedError: if the base estimator's decision function
        cannot be converted
    """
    assert isinstance(
        estimator, CalibratedClassifierCV
    ), f"Unexpected type {type(estimator)} for estimator."
    assert g.has_type(X), f"Missing type for {X!r}{g.get_debug_msg()}"

    itype = g.get_type(X)
    if itype not in (onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE):
        X = g.op.Cast(X, to=onnx.TensorProto.DOUBLE, name=f"{name}_cast_input")
        itype = onnx.TensorProto.DOUBLE
    dtype = tensor_dtype_to_np_dtype(itype)

    classes = estimator.classes_
    n_classes = len(classes)
    is_binary = n_classes == 2
    prefer_proba = has_sklearn("1.10")

    fold_probas: List[str] = []

    for fold_idx, cal_clf in enumerate(estimator.calibrated_classifiers_):
        fold_name = f"{name}__fold{fold_idx}"
        base_est = cal_clf.estimator
        calibrators = cal_clf.calibrators
        method = cal_clf.method
        fold_dtype = (
            _temperature_dtype(calibrators[0], dtype) if method == "temperature" else dtype
        )
        if (
            prefer_proba
            and method == "sigmoid"
            and hasattr(unwrap_frozen_estimator(base_est), "predict_proba")
        ):
            fold_dtype = _sigmoid_response_dtype(base_est, dtype)
        predictions, uses_proba = _get_base_predictions(
            g, sts, base_est, X, fold_dtype, n_classes, fold_name, prefer_proba
        )
        if prefer_proba and uses_proba and method == "sigmoid":
            probabilities = _clip_probabilities(g, predictions, fold_dtype, fold_name)
            complement = g.op.Sub(
                np.array([1], dtype=fold_dtype), probabilities, name=f"{fold_name}_one_minus_p"
            )
            odds = g.op.Div(probabilities, complement, name=f"{fold_name}_odds")
            predictions = g.op.Log(odds, name=f"{fold_name}_logit")

        if method == "temperature":
            fold_proba = _apply_temperature_scaling(
                g,
                predictions,
                calibrators[0],
                is_binary,
                uses_proba,
                fold_dtype,
                f"{fold_name}_temperature",
                prefer_proba,
            )
        elif is_binary:
            # predictions: (N,) — the single raw score / positive-class prob.
            cal_prob = _apply_calibrator(
                g, predictions, calibrators[0], fold_dtype, f"{fold_name}_cal0"
            )  # (N,)

            # Reconstruct [1 - cal_prob, cal_prob] → (N, 2).
            one_minus = g.op.Sub(
                np.array([1], dtype=fold_dtype), cal_prob, name=f"{fold_name}_one_minus"
            )
            cal_2d_0 = g.op.Unsqueeze(
                one_minus, np.array([1], dtype=np.int64), name=f"{fold_name}_unsq0"
            )  # (N, 1)
            cal_2d_1 = g.op.Unsqueeze(
                cal_prob, np.array([1], dtype=np.int64), name=f"{fold_name}_unsq1"
            )  # (N, 1)
            fold_proba = g.op.Concat(
                cal_2d_0, cal_2d_1, axis=1, name=f"{fold_name}_concat"
            )  # (N, 2)

        else:
            # predictions: (N, C) — one column per class.
            cal_cols: List[str] = []
            for k, calibrator in enumerate(calibrators):
                # Extract class-k score/probability column → (N,).
                pred_k = g.op.Gather(
                    predictions,
                    np.array(k, dtype=np.int64),
                    axis=1,
                    name=f"{fold_name}_pred_k{k}",
                )
                cal_k = _apply_calibrator(
                    g, pred_k, calibrator, fold_dtype, f"{fold_name}_cal_k{k}"
                )  # (N,)
                cal_k_2d = g.op.Unsqueeze(
                    cal_k, np.array([1], dtype=np.int64), name=f"{fold_name}_unsq_k{k}"
                )  # (N, 1)
                cal_cols.append(cal_k_2d)

            fold_proba_unnorm = g.op.Concat(
                *cal_cols, axis=1, name=f"{fold_name}_concat_cal"
            )  # (N, C)
            row_sum = g.op.ReduceSum(
                fold_proba_unnorm,
                np.array([1], dtype=np.int64),
                keepdims=1,
                name=f"{fold_name}_row_sum",
            )  # (N, 1)
            zero_sum = g.op.Equal(
                row_sum, np.array(0, dtype=fold_dtype), name=f"{fold_name}_zero_sum"
            )
            denominator = g.op.Where(
                zero_sum, np.array(1, dtype=fold_dtype), row_sum, name=f"{fold_name}_denominator"
            )
            normalized = g.op.Div(fold_proba_unnorm, denominator, name=f"{fold_name}_divide")
            fold_proba = g.op.Where(
                zero_sum,
                np.array(1 / n_classes, dtype=fold_dtype),
                normalized,
                name=f"{fold_name}_norm",
            )

        # Since 1.10, temperature scaling preserves the calibrated probability dtype.
        if not (prefer_proba and method == "temperature"):
            fold_proba = g.op.Cast(
                fold_proba, to=onnx.TensorProto.DOUBLE, name=f"{fold_name}_cast_double"
            )
        # Unsqueeze to (1, N, C) for stacking across folds.
        fold_proba_3d = g.op.Unsqueeze(
            fold_proba, np.array([0], dtype=np.int64), name=f"{fold_name}_unsq_fold"
        )  # (1, N, C)
        fold_probas.append(fold_proba_3d)

    # Average calibrated probabilities across all folds.
    if len(fold_probas) == 1:
        avg_proba = g.op.Squeeze(
            fold_probas[0], np.array([0], dtype=np.int64), name=f"{name}_squeeze_single"
        )  # (N, C)
    else:
        stacked = g.op.Concat(*fold_probas, axis=0, name=f"{name}_stack_folds")  # (K, N, C)
        avg_proba = g.op.ReduceMean(
            stacked, np.array([0], dtype=np.int64), keepdims=0, name=f"{name}_mean_folds"
        )  # (N, C)

    # Derive predicted class labels from the averaged probabilities before
    # they are cast into the output type to preserve the ties.
    label_idx_raw = g.op.ArgMax(avg_proba, axis=1, keepdims=0, name=f"{name}_argmax")
    label_idx = g.op.Cast(label_idx_raw, to=onnx.TensorProto.INT64, name=f"{name}_cast_idx")

    if np.issubdtype(classes.dtype, np.integer):
        classes_arr = classes.astype(np.int64)
        label = g.op.Gather(
            classes_arr, label_idx, axis=0, name=f"{name}_label", outputs=outputs[:1]
        )
        g.set_type(label, onnx.TensorProto.INT64)
    else:
        # LabelEncoder is supported by more runtimes than Gather on strings.
        label = g.make_node(
            "LabelEncoder",
            [label_idx],
            domain="ai.onnx.ml",
            keys_int64s=list(range(n_classes)),
            values_strings=classes.astype(str).tolist(),
            name=f"{name}_label_str",
            outputs=outputs[:1],
        )
        g.set_type(label, onnx.TensorProto.STRING)
        if g.has_shape(label_idx):
            g.set_shape(label, g.get_shape(label_idx))

    proba = g.op.Cast(avg_proba, to=itype, name=f"{name}_proba", outputs=outputs[1:])
    return label, proba
