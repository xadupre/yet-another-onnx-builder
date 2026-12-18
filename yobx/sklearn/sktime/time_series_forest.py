import numpy as np

from ..._onnx_shim import onnx
from ...helpers.onnx_helper import tensor_dtype_to_np_dtype
from ..register import get_sklearn_converter


def convert_time_series_forest(g, sts, outputs, estimator, X, name):
    """Converts fitted sktime intervals and their scikit-learn regression trees."""
    estimator.check_is_fitted()
    shape = g.get_shape(X)
    if len(shape) != 3 or shape[1:] != (1, estimator.series_length):
        raise ValueError(
            "TimeSeriesForestRegressor expects input shape "
            f"(batch, 1, {estimator.series_length}), got {shape}."
        )

    axis = np.array([1], dtype=np.int64)
    series = g.op.SqueezeAnyOpset(X, axis)
    dtype = tensor_dtype_to_np_dtype(g.get_type(X))
    if dtype.kind in "biu":
        series = g.op.Cast(series, to=onnx.TensorProto.DOUBLE)
        dtype = np.dtype(np.float64)

    features = {}
    predictions = []
    for i, (tree, intervals) in enumerate(zip(estimator.estimators_, estimator.intervals_)):
        columns = []
        for start, end in intervals:
            key = (start, end)
            if key not in features:
                segment = g.op.Slice(
                    series,
                    np.array([start], dtype=np.int64),
                    np.array([end], dtype=np.int64),
                    axis,
                )
                mean = g.op.ReduceMeanAnyOpset(segment, axis, keepdims=1)
                centered = g.op.Sub(segment, mean)
                std = g.op.Sqrt(
                    g.op.ReduceMeanAnyOpset(g.op.Mul(centered, centered), axis, keepdims=1)
                )

                # sktime uses a double-precision time index for the least-squares slope.
                time = np.arange(1, end - start + 1, dtype=np.float64)
                segment64 = g.op.Cast(segment, to=onnx.TensorProto.DOUBLE)
                mean64 = g.op.Cast(mean, to=onnx.TensorProto.DOUBLE)
                slope_numerator = g.op.Sub(
                    g.op.ReduceMeanAnyOpset(g.op.Mul(segment64, time), axis, keepdims=1),
                    g.op.Mul(mean64, np.array(time.sum())),
                )
                slope = g.op.Div(slope_numerator, np.array(len(time) * time.var()))
                features[key] = (mean, std, slope)
            columns.extend(features[key])

        # sktime rounds the interval features to float32 before evaluating each tree.
        x_tree = g.op.Concat(
            *(g.op.Cast(column, to=onnx.TensorProto.FLOAT) for column in columns), axis=1
        )
        convert_tree = get_sklearn_converter(type(tree))
        prediction = convert_tree(
            g,
            sts,
            [g.unique_name(f"{name}_prediction_{i}")],
            tree,
            x_tree,
            name=f"{name}_tree_{i}",
        )
        predictions.append(g.op.Cast(prediction, to=onnx.TensorProto.DOUBLE))

    if len(predictions) == 1:
        return g.op.SqueezeAnyOpset(predictions[0], axis, outputs=outputs, name=name)
    return g.op.ReduceMeanAnyOpset(
        g.op.Concat(*predictions, axis=1), axis, keepdims=0, outputs=outputs, name=name
    )
