from typing import Dict, List, Tuple, Union
import numpy as np
from yobx._onnx_shim import onnx
from sklearn.svm import NuSVC, NuSVR, SVC, SVR
from ..register import register_sklearn_converter
from ...typing import GraphBuilderExtendedProtocol

# Mapping from sklearn kernel names to ONNX kernel type strings.
_KERNEL_MAP = {"linear": "LINEAR", "poly": "POLY", "rbf": "RBF", "sigmoid": "SIGMOID"}

_SVC_TYPES = (SVC, NuSVC)
_SVR_TYPES = (SVR, NuSVR)


def _get_kernel_params(estimator) -> Tuple[str, List[float]]:
    """
    Returns the ONNX kernel type string and kernel parameters list.

    ONNX ``kernel_params`` is ``[gamma, coef0, degree]``.
    """
    kernel = estimator.kernel
    if isinstance(kernel, str):
        kernel_type = _KERNEL_MAP.get(kernel)
        if kernel_type is None:
            raise NotImplementedError(
                f"Kernel {kernel!r} is not supported. Supported kernels: {list(_KERNEL_MAP)}."
            )
    else:
        raise NotImplementedError(
            "Callable kernels are not supported. "
            "Use a string kernel name ('linear', 'poly', 'rbf', 'sigmoid')."
        )

    gamma = float(estimator._gamma) if kernel != "linear" else 0.0
    coef0 = float(estimator.coef0)
    degree = float(estimator.degree)
    return kernel_type, [gamma, coef0, degree]


@register_sklearn_converter(_SVC_TYPES)
def sklearn_svc(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: Union[SVC, NuSVC],
    X: str,
    name: str = "svc",
) -> Union[str, Tuple[str, ...]]:
    """
    Converts a :class:`sklearn.svm.SVC` or :class:`sklearn.svm.NuSVC` into ONNX
    using ``SVMClassifier`` or standard ONNX operators for multiclass scores.

    **Supported kernels**: ``'linear'``, ``'poly'``, ``'rbf'``, ``'sigmoid'``.
    Callable kernels are not supported.

    When the estimator was trained with ``probability=True`` (i.e., it exposes
    :meth:`predict_proba`), the converter includes the Platt scaling calibration
    parameters ``prob_a`` / ``prob_b`` in the ``SVMClassifier`` node, which
    causes the ONNX runtime to output calibrated probabilities automatically.
    The output is then the tuple ``(label, probabilities)``.  Without
    ``probability=True``, only the predicted label is returned by default.
    :class:`~yobx.sklearn.ConvertOptions` can additionally request decision scores.

    **Coefficient layout** for the ``SVMClassifier`` node:

    * *Binary* (2 classes): ONNX coefficients = ``-dual_coef_.flatten()``,
      ``rho = -intercept_``.
    * *Multiclass* (≥ 3 classes, OvO): ONNX coefficients = ``dual_coef_.flatten()``,
      ``rho = intercept_``.

    :param g: the graph builder to add nodes to
    :param sts: shapes defined by :epkg:`scikit-learn`
    :param outputs: desired output names (label, optional probabilities and scores)
    :param estimator: a fitted ``SVC`` or ``NuSVC``
    :param X: input tensor name
    :param name: prefix for added node names
    :return: label tensor name, or tuple including requested probabilities and scores
    """
    assert isinstance(estimator, _SVC_TYPES), f"Unexpected type {type(estimator)} for estimator."
    assert g.has_type(X), f"Missing type for {X!r}{g.get_debug_msg()}"

    classes = estimator.classes_
    n_classes = len(classes)
    is_binary = n_classes == 2
    has_proba = hasattr(estimator, "predict_proba") and estimator.probability
    emit_proba = has_proba and len(outputs) > 1
    emit_decision = g.convert_options.has("decision_function", estimator, name) and len(
        outputs
    ) > (2 if emit_proba else 1)
    if estimator.break_ties and estimator.decision_function_shape == "ovo":
        raise ValueError("break_ties=True requires decision_function_shape='ovr'.")
    if n_classes > 2 and (estimator.break_ties or emit_decision):
        from ..calibration.decision_function import (
            _emit_svc_ovr,
            _emit_svc_pairwise,
            _emit_svc_votes,
        )
        from ._multiclass_probability import emit_multiclass_probabilities

        ovo = _emit_svc_pairwise(g, estimator, X, np.float64, f"{name}_pairwise")
        scores = (
            _emit_svc_ovr(g, ovo, n_classes, np.float64, f"{name}_decision")
            if estimator.decision_function_shape == "ovr"
            else ovo
        )
        votes = (
            scores
            if estimator.break_ties
            else _emit_svc_votes(
                g, ovo, n_classes, np.float64, f"{name}_prediction", zero_votes_first=False
            )
        )
        winner = g.op.ArgMax(votes, axis=1, keepdims=0, name=f"{name}_winner")
        if np.issubdtype(classes.dtype, np.integer) or classes.dtype == np.bool_:
            label = g.op.Gather(
                classes.astype(np.int64),
                winner,
                axis=0,
                name=f"{name}_label",
                outputs=outputs[:1],
            )
        elif np.issubdtype(classes.dtype, np.floating):
            label = g.op.Gather(
                classes.astype(np.float64),
                winner,
                axis=0,
                name=f"{name}_label",
                outputs=outputs[:1],
            )
        else:
            label = g.make_node(
                "LabelEncoder",
                [winner],
                outputs=outputs[:1],
                domain="ai.onnx.ml",
                name=f"{name}_label",
                keys_int64s=list(range(n_classes)),
                values_strings=classes.astype(str).tolist(),
                default_string="",
            )
            g.set_type(label, onnx.TensorProto.STRING)
        results = [label]
        if emit_proba:
            proba = g.unique_name(f"{name}_proba_double")
            emit_multiclass_probabilities(g, estimator, ovo, proba, f"{name}_probabilities")
            proba_type = (
                onnx.TensorProto.DOUBLE
                if g.get_type(X) == onnx.TensorProto.DOUBLE
                else onnx.TensorProto.FLOAT
            )
            result = g.op.Cast(proba, to=proba_type, name=f"{name}_proba", outputs=outputs[1:2])
            results.append(result)
        if emit_decision:
            score_type = (
                onnx.TensorProto.DOUBLE
                if g.get_type(X) == onnx.TensorProto.DOUBLE
                else onnx.TensorProto.FLOAT
            )
            decision = g.op.Cast(
                scores,
                to=score_type,
                name=f"{name}_scores",
                outputs=outputs[len(results) : len(results) + 1],
            )
            results.append(decision)
        return results[0] if len(results) == 1 else tuple(results)

    kernel_type, kernel_params = _get_kernel_params(estimator)

    # Build coefficient and rho arrays.
    # Binary SVC: sklearn decision function is  dual_coef_[0] @ K + intercept_
    # ONNX SVMClassifier uses the negated convention for binary classifiers.
    if is_binary:
        coefficients = (-estimator.dual_coef_).astype(np.float32).flatten().tolist()
        rho = (-estimator.intercept_).astype(np.float64).tolist()
    else:
        coefficients = estimator.dual_coef_.astype(np.float32).flatten().tolist()
        rho = estimator.intercept_.astype(np.float64).tolist()

    support_vectors = estimator.support_vectors_.astype(np.float32).flatten().tolist()
    vectors_per_class = estimator.n_support_.tolist()

    # Class label attributes.
    if np.issubdtype(classes.dtype, np.integer):
        label_kwargs: Dict = {"classlabels_ints": classes.astype(np.int64).tolist()}
    else:
        label_kwargs = {"classlabels_strings": classes.astype(str).tolist()}

    # Probability attributes.
    if has_proba and emit_proba:
        proba_kwargs: Dict = {
            "prob_a": estimator.probA_.astype(np.float32).tolist(),
            "prob_b": estimator.probB_.astype(np.float32).tolist(),
        }
    else:
        proba_kwargs = {}

    post_transform = "NONE"

    # Emit SVMClassifier node (ai.onnx.ml domain).
    # The node always produces 2 outputs (label + scores/proba). Pass the
    # requested output names when available; fall back to auto-generated names.
    if emit_proba:
        node_outputs: List[str] = list(outputs[:2])
    else:
        node_outputs = [outputs[0], f"{name}_proba_unused"]

    result = g.make_node(
        "SVMClassifier",
        [X],
        outputs=node_outputs,
        domain="ai.onnx.ml",
        name=name,
        kernel_type=kernel_type,
        kernel_params=[float(v) for v in kernel_params],
        support_vectors=support_vectors,
        vectors_per_class=vectors_per_class,
        coefficients=coefficients,
        rho=[float(v) for v in rho],  # type: ignore
        post_transform=post_transform,
        **label_kwargs,
        **proba_kwargs,
    )

    if isinstance(result, (list, tuple)):
        label, proba = result[0], result[1]  # type: ignore
    else:
        label = result
        proba = node_outputs[1]

    results = [label, proba] if emit_proba else [label]
    if emit_decision:
        from ..calibration.decision_function import emit_decision_function

        decision = emit_decision_function(g, sts, estimator, X, np.float64, f"{name}_decision")
        score_type = (
            onnx.TensorProto.DOUBLE
            if g.get_type(X) == onnx.TensorProto.DOUBLE
            else onnx.TensorProto.FLOAT
        )
        decision = g.op.Cast(
            decision,
            to=score_type,
            name=f"{name}_scores",
            outputs=outputs[len(results) : len(results) + 1],
        )
        results.append(decision)
    return results[0] if len(results) == 1 else tuple(results)


@register_sklearn_converter(_SVR_TYPES)
def sklearn_svr(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: Union[SVR, NuSVR],
    X: str,
    name: str = "svr",
) -> str:
    """
    Converts a :class:`sklearn.svm.SVR` or :class:`sklearn.svm.NuSVR` into ONNX
    using the ``SVMRegressor`` operator from the ``ai.onnx.ml`` domain.

    **Supported kernels**: ``'linear'``, ``'poly'``, ``'rbf'``, ``'sigmoid'``.
    Callable kernels are not supported.

    Graph structure:

    .. code-block:: text

        X  ──SVMRegressor──►  predictions (N,1)

    :param g: the graph builder to add nodes to
    :param sts: shapes defined by :epkg:`scikit-learn`
    :param outputs: desired output names
    :param estimator: a fitted ``SVR`` or ``NuSVR``
    :param X: input tensor name
    :param name: prefix for added node names
    :return: output tensor name
    """
    assert isinstance(estimator, _SVR_TYPES), f"Unexpected type {type(estimator)} for estimator."
    assert g.has_type(X), f"Missing type for {X!r}{g.get_debug_msg()}"

    kernel_type, kernel_params = _get_kernel_params(estimator)

    coefficients = estimator.dual_coef_.astype(np.float32).flatten().tolist()
    support_vectors = estimator.support_vectors_.astype(np.float32).flatten().tolist()
    n_supports = int(estimator.dual_coef_.shape[1])
    rho = estimator.intercept_.astype(np.float64).tolist()

    result = g.make_node(
        "SVMRegressor",
        [X],
        outputs=outputs,
        domain="ai.onnx.ml",
        name=name,
        kernel_type=kernel_type,
        kernel_params=[float(v) for v in kernel_params],
        support_vectors=support_vectors,
        coefficients=coefficients,
        n_supports=n_supports,
        rho=[float(v) for v in rho],  # type: ignore
        post_transform="NONE",
        one_class=0,
    )

    return result
