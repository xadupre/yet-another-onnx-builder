import numpy as np
from sklearn import impute
from sklearn.utils.validation import check_is_fitted

from ..register import get_sklearn_converter, has_sklearn_converter, register_sklearn_converter
from ..._onnx_shim import onnx
from ...helpers.onnx_helper import tensor_dtype_to_np_dtype
from ...typing import GraphBuilderExtendedProtocol
from .simple_imputer import sklearn_simple_imputer

if "IterativeImputer" not in vars(impute):
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401

from sklearn.impute import IterativeImputer  # noqa: E402


@register_sklearn_converter(IterativeImputer, sklearn_version="1.9.1")
def sklearn_iterative_imputer(
    g: GraphBuilderExtendedProtocol,
    sts: dict,
    outputs: list[str],
    estimator: IterativeImputer,
    X: str,
    name: str = "iterative_imputer",
) -> str:
    """
    Converts a fitted :class:`sklearn.impute.IterativeImputer` into ONNX.

    Applies the fitted initial imputer, then replays the learned sequence in
    order. Each step clips its regression predictions to the fitted bounds
    and replaces only the entries that were originally missing.

    Requires scikit-learn 1.9.1 or later. Supports float32 and float64 tensors
    and inner estimators with a registered converter that emits one prediction
    per row. Posterior sampling, missing indicators, and features that were
    entirely missing during fit are not supported.
    """
    check_is_fitted(estimator, "imputation_sequence_")
    if estimator.sample_posterior:
        raise NotImplementedError("IterativeImputer with sample_posterior=True is not supported.")
    if estimator.add_indicator:
        raise NotImplementedError("IterativeImputer with add_indicator=True is not supported.")
    if estimator._is_empty_feature.any():
        raise NotImplementedError(
            "IterativeImputer does not support features entirely missing during fit."
        )

    itype = g.get_type(X)
    if itype not in (onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE):
        raise NotImplementedError("IterativeImputer requires float32 or float64 input.")
    dtype = tensor_dtype_to_np_dtype(itype)

    if not estimator.imputation_sequence_:
        return sklearn_simple_imputer(g, sts, outputs, estimator.initial_imputer_, X, name=name)

    initial = sklearn_simple_imputer(
        g, sts, [g.unique_name(f"{name}_initial")], estimator.initial_imputer_, X, name=name
    )
    missing = estimator.missing_values
    mask = (
        g.op.IsNaN(X, name=name)
        if np.isnan(missing)
        else g.op.Equal(X, np.array(missing, dtype=dtype), name=name)
    )
    current = initial
    for step, (feature, neighbors, regressor) in enumerate(estimator.imputation_sequence_):
        step_name = f"{name}_{step}"
        if not has_sklearn_converter(type(regressor)):
            raise NotImplementedError(
                f"IterativeImputer has no converter for inner estimator "
                f"{type(regressor).__name__}."
            )
        column = np.array([feature], dtype=np.int64)
        missing_column = g.op.Gather(mask, np.int64(feature), axis=1, name=f"{step_name}_mask")
        rows = g.op.Squeeze(
            g.op.NonZero(missing_column, name=step_name),
            np.array([0], dtype=np.int64),
            name=step_name,
        )
        g.set_type(rows, onnx.TensorProto.INT64)
        g.set_rank(rows, 1)
        has_missing = g.op.Greater(g.op.Size(rows, name=step_name), np.int64(0), name=step_name)

        branch = g.make_subset_builder([current, rows])
        with branch.prefix_name_context(g.unique_name(f"{step_name}_branch")):
            selected = branch.op.Gather(current, rows, axis=0, name=step_name)
            features = branch.op.Gather(
                selected, neighbors.astype(np.int64), axis=1, name=f"{step_name}_neighbors"
            )
            branch.set_type(features, itype)
            branch.set_shape(features, ("missing_rows", len(neighbors)))
            predict = get_sklearn_converter(type(regressor))
            prediction = predict(
                branch,
                sts,
                [branch.unique_name(f"{step_name}_prediction")],
                regressor,
                features,
                name=step_name,
            )
            if not isinstance(prediction, str):
                raise NotImplementedError("IterativeImputer requires one prediction output.")
            if not branch.has_type(prediction) or branch.get_type(prediction) != itype:
                prediction = branch.op.Cast(prediction, to=itype, name=step_name)
            prediction = branch.op.Reshape(
                prediction, np.array([-1], dtype=np.int64), name=step_name
            )
            lower, upper = estimator._min_value[feature], estimator._max_value[feature]
            if lower != -np.inf:
                prediction = branch.op.Max(
                    prediction, np.array(lower, dtype=dtype), name=step_name
                )
            if upper != np.inf:
                prediction = branch.op.Min(
                    prediction, np.array(upper, dtype=dtype), name=step_name
                )

            row_indices = branch.op.Unsqueeze(rows, np.array([1], dtype=np.int64), name=step_name)
            columns = branch.op.Expand(column, branch.op.Shape(row_indices), name=step_name)
            indices = branch.op.Concat(row_indices, columns, axis=1, name=step_name)
            updated = branch.op.ScatterND(current, indices, prediction, name=step_name)
        branch.make_tensor_output(updated, elem_type=itype)
        then_graph = branch.to_native(optimize=False).graph
        then_graph.ClearField("input")

        unchanged = g.make_subset_builder([current])
        with unchanged.prefix_name_context(g.unique_name(f"{step_name}_unchanged")):
            unchanged_output = unchanged.op.Identity(current, name=f"{step_name}_unchanged")
        unchanged.make_tensor_output(unchanged_output, elem_type=itype)
        else_graph = unchanged.to_native(optimize=False).graph
        else_graph.ClearField("input")
        current = g.op.If(
            has_missing, then_branch=then_graph, else_branch=else_graph, name=step_name
        )
        g.set_type(current, itype)

    # Scikit-learn uses only the initial imputation when the whole input is missing.
    all_missing = g.op.Cast(
        g.op.ReduceMin(
            g.op.Cast(mask, to=onnx.TensorProto.INT64, name=name), keepdims=0, name=name
        ),
        to=onnx.TensorProto.BOOL,
        name=name,
    )
    result = g.op.Where(all_missing, initial, current, outputs=outputs, name=name)
    g.set_type_shape_unary_op(result, X)
    return result
