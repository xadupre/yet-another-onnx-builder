from typing import Dict, List, Tuple, Union

from sklearn.frozen import FrozenEstimator

from ...typing import GraphBuilderExtendedProtocol
from ..register import get_sklearn_converter, register_sklearn_converter


@register_sklearn_converter(FrozenEstimator, sklearn_version="1.6")
def sklearn_frozen_estimator(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: FrozenEstimator,
    *X: str,
    name: str = "frozen",
) -> Union[str, Tuple[str, ...]]:
    """
    Converts a :class:`sklearn.frozen.FrozenEstimator` into ONNX.

    A frozen estimator predicts exactly like the estimator it wraps,
    the conversion is delegated to the converter of the wrapped estimator.

    :param g: the graph builder to add nodes to
    :param sts: shapes and types defined by :epkg:`scikit-learn`
    :param outputs: desired output tensor names
    :param estimator: a :class:`~sklearn.frozen.FrozenEstimator`
    :param X: names of the input tensors
    :param name: prefix used for names of nodes added by this converter
    :return: the outputs of the wrapped estimator's converter
    """
    assert isinstance(
        estimator, FrozenEstimator
    ), f"Unexpected type {type(estimator)} for estimator."
    inner = estimator.estimator
    fct = get_sklearn_converter(type(inner))
    return fct(g, sts, outputs, inner, *X, name=name)
