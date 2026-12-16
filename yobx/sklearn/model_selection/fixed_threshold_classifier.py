from typing import Dict, List, Tuple, Union

import numpy as np
from yobx._onnx_shim import onnx
from sklearn.model_selection import FixedThresholdClassifier

from ...helpers.onnx_helper import tensor_dtype_to_np_dtype
from ...typing import GraphBuilderExtendedProtocol
from ..calibration.decision_function import emit_decision_function
from ..register import get_sklearn_converter, register_sklearn_converter


@register_sklearn_converter(FixedThresholdClassifier, sklearn_version="1.5")
def sklearn_fixed_threshold_classifier(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: FixedThresholdClassifier,
    X: str,
    name: str = "fixed_threshold_classifier",
) -> Union[str, Tuple[str, str]]:
    """Converts a binary FixedThresholdClassifier with a fitted estimator into ONNX."""
    assert g.has_type(X), f"Missing type for {X!r}{g.get_debug_msg()}"
    inner = getattr(estimator, "estimator_", estimator.estimator)
    classes = estimator.classes_
    if len(classes) != 2:
        raise ValueError(f"FixedThresholdClassifier requires two classes, got {classes!r}.")

    use_proba = estimator.response_method == "predict_proba" or (
        estimator.response_method == "auto" and hasattr(inner, "predict_proba")
    )
    if estimator.response_method not in ("auto", "predict_proba", "decision_function"):
        raise ValueError(f"Unsupported response_method={estimator.response_method!r}.")
    if use_proba and not hasattr(inner, "predict_proba"):
        raise ValueError(f"{type(inner).__name__} does not expose predict_proba.")
    if not use_proba and not hasattr(inner, "decision_function"):
        raise ValueError(f"{type(inner).__name__} does not expose decision_function.")

    probas = None
    if use_proba or len(outputs) > 1:
        inner_outputs = [g.unique_name(f"{name}_inner_label")]
        if hasattr(inner, "predict_proba"):
            inner_outputs.append(g.unique_name(f"{name}_inner_proba"))
        inner_fct = get_sklearn_converter(type(inner))
        converted = inner_fct(g, sts, inner_outputs, inner, X, name=f"{name}_inner")
        probas = converted[1] if isinstance(converted, tuple) and len(converted) > 1 else None
    positive = (
        1
        if estimator.pos_label is None
        else int(np.flatnonzero(classes == estimator.pos_label)[0])
    )
    negative = 1 - positive
    if use_proba:
        if probas is None:
            raise NotImplementedError(f"{type(inner).__name__} does not export probabilities.")
        score = g.op.Gather(
            probas, np.array(positive, dtype=np.int64), axis=1, name=f"{name}_score"
        )
    else:
        dtype = tensor_dtype_to_np_dtype(g.get_type(X))
        if np.issubdtype(dtype, np.integer):
            dtype = np.dtype(np.float64)
        score = emit_decision_function(g, sts, inner, X, dtype, f"{name}_decision")
        if positive == 0:
            score = g.op.Neg(score, name=f"{name}_negate")

    threshold = 0.5 if use_proba else 0.0
    if estimator.threshold != "auto":
        threshold = estimator.threshold
    score_type = g.get_type(score) if g.has_type(score) else g.get_type(X)
    score_dtype = tensor_dtype_to_np_dtype(score_type)
    passed = g.op.GreaterOrEqual(
        score, np.array(threshold, dtype=score_dtype), name=f"{name}_threshold"
    )
    index = g.op.Cast(passed, to=onnx.TensorProto.INT64, name=f"{name}_index")
    label_indices = g.op.Gather(
        np.array([negative, positive], dtype=np.int64), index, name=f"{name}_class_index"
    )
    if np.issubdtype(classes.dtype, np.integer):
        labels = classes.astype(np.int64)
        label_type = onnx.TensorProto.INT64
    else:
        labels = classes.astype(str)
        label_type = onnx.TensorProto.STRING
    label = g.op.Gather(labels, label_indices, name=f"{name}_label", outputs=outputs[:1])
    g.set_type(label, label_type)
    if len(outputs) > 1:
        if probas is None:
            raise NotImplementedError(f"{type(inner).__name__} does not export probabilities.")
        proba = g.op.Identity(probas, name=f"{name}_proba", outputs=outputs[1:])
        return label, proba
    return label
