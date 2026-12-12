import numpy as np
from typing import Dict, List, Optional, Union
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer
from ...typing import GraphBuilderExtendedProtocol
from ...builder.onnxlight import FunctionOptions
from ..register import register_sklearn_converter, get_sklearn_converter
from ..convert import wrap_step_as_function, wrap_step


def _resolve_columns(
    columns: Union[list, slice, np.ndarray],
    n_features: int,
    feature_names_in: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Converts various column specifications to a 1-D ``int64`` numpy array.

    Supported input formats:

    * A Python :class:`slice` (e.g. ``slice(0, 3)``).
    * A boolean array / list of booleans.
    * A list or array of integer indices.
    * A list or array of string column names (requires *feature_names_in*).

    :param columns: the column specification as stored in
        :attr:`sklearn.compose.ColumnTransformer.transformers_`.
    :param n_features: total number of input features (used to resolve slices).
    :param feature_names_in: feature names as stored in
        :attr:`sklearn.compose.ColumnTransformer.feature_names_in_`; required
        when *columns* contains string names rather than integer positions.
    :return: 1-D ``int64`` array of column indices.
    :raises ValueError: when *columns* contains string names but
        *feature_names_in* is ``None``.
    """
    if isinstance(columns, slice):
        return np.arange(*columns.indices(n_features), dtype=np.int64)
    col_array = np.asarray(columns)
    if col_array.dtype == bool:
        return np.where(col_array)[0].astype(np.int64)
    if col_array.dtype.kind in ("U", "S", "O"):
        # dtype.kind "U" = Unicode string, "S" = byte string, "O" = object
        # (pandas stores string columns as object arrays).
        # Map column names to integer positions.
        if feature_names_in is None:
            raise ValueError(
                "ColumnTransformer was fitted with string column names but "
                "feature_names_in_ is not available on the estimator."
            )
        name_to_idx = {name: idx for idx, name in enumerate(feature_names_in)}
        return np.array([name_to_idx[c] for c in col_array], dtype=np.int64)
    return col_array.astype(np.int64)


def _is_passthrough(transformer) -> bool:
    """
    Returns ``True`` when *transformer* acts as an identity (passthrough).

    :class:`sklearn.compose.ColumnTransformer` internally replaces the
    ``'passthrough'`` string with a
    :class:`~sklearn.preprocessing.FunctionTransformer` whose ``func``
    attribute is ``None`` (identity).  This helper detects both forms.

    :param transformer: the (possibly fitted) transformer object.
    :return: ``True`` if the transformer is a passthrough.
    """
    if transformer == "passthrough":
        return True
    if isinstance(transformer, FunctionTransformer) and transformer.func is None:
        return True
    return False


@register_sklearn_converter(ColumnTransformer)
def sklearn_column_transformer(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: ColumnTransformer,
    *X: str,
    name: str = "column_transformer",
    function_options: Optional[FunctionOptions] = None,
) -> str:
    """
    Converts a :class:`sklearn.compose.ColumnTransformer` into ONNX.

    The converter:

    1. Iterates over :attr:`~sklearn.compose.ColumnTransformer.transformers_`
       (the *fitted* transformer list).
    2. For each entry it selects the requested feature columns from the input
       tensor with an ONNX ``Gather`` node (``axis=1``).
    3. Transformers flagged as ``'drop'`` are skipped entirely.
    4. Passthrough transformers (the ``'passthrough'`` string or a
       :class:`~sklearn.preprocessing.FunctionTransformer` with ``func=None``)
       contribute the gathered sub-matrix directly.
    5. All remaining transformers are converted via their own registered
       converter using :func:`~yobx.sklearn.register.get_sklearn_converter`.
    6. All partial outputs are concatenated along the feature axis with an ONNX
       ``Concat`` node (``axis=-1``).

    .. code-block:: text

        X ──Gather(cols_A)──► X_A ──converter_A──► out_A ──┐
          ──Gather(cols_B)──► X_B ──converter_B──► out_B ──┤ Concat ──► output
          ──Gather(cols_C)──► X_C ──(passthrough)──────────┘

    :param g: the graph builder to add nodes to
    :param sts: shapes and types defined by :epkg:`scikit-learn`
    :param outputs: desired output tensor names
    :param estimator: a fitted :class:`~sklearn.compose.ColumnTransformer`
    :param X: name of the input tensor
    :param name: prefix used for names of nodes added by this converter
    :param function_options: function options
    :return: name of the output tensor
    :raises ValueError: when all transformers are ``'drop'`` (empty output)
    """
    assert isinstance(
        estimator, ColumnTransformer
    ), f"Unexpected type {type(estimator)} for estimator."
    assert all(g.has_type(x) for x in X), f"Missing type for {X!r}{g.get_debug_msg()}"
    assert all(g.has_shape(x) for x in X), f"Missing shape for {X!r}{g.get_debug_msg()}"
    shapes = [g.get_shape(x) for x in X]
    unique_shape = set(shapes)
    is_columns = len(unique_shape) == 1 and next(iter(unique_shape))[1] == 1

    n_features = estimator.n_features_in_
    feature_names_in = getattr(estimator, "feature_names_in_", None)

    parts: List[str] = []
    for trans_name, transformer, columns in estimator.transformers_:
        if transformer == "drop":
            continue

        col_indices = _resolve_columns(columns, n_features, feature_names_in)

        # Select the subset of features for this transformer.
        if len(X) == 1:
            X_sub = g.op.Gather(*X, col_indices, axis=1, name=f"{name}__{trans_name}")
            X_subs = [X_sub]
        elif is_columns and all(isinstance(i, (int, np.int64)) for i in col_indices):
            X_subs = [X[i] for i in col_indices]
        else:
            raise NotImplementedError(
                f"Unable to grab columns {col_indices} ({[type(i) for i in col_indices]}) "
                f"from inputs {X}, shapes={shapes}, {is_columns=}{g.get_debug_msg()}"
            )

        if _is_passthrough(transformer):
            parts.extend(X_subs)
        else:
            try:
                fct = get_sklearn_converter(type(transformer))
            except ValueError as e:
                raise ValueError(
                    f"No ONNX converter registered for transformer {trans_name!r} "
                    f"of type {type(transformer)!r} inside {type(estimator).__name__!r}."
                ) from e
            sub_outputs = [g.unique_name(f"{name}__{trans_name}_out")]
            step_node_name = f"{name}__{trans_name}"

            is_container = isinstance(transformer, (Pipeline, ColumnTransformer, FeatureUnion))
            if function_options and function_options.export_as_function and not is_container:
                with g.prefix_name_context(step_node_name):
                    wrap_step_as_function(
                        g,  # type: ignore
                        function_options,
                        transformer,
                        X_subs,
                        sub_outputs,
                        fct,
                        step_node_name,
                    )
            else:
                with g.prefix_name_context(step_node_name):
                    wrap_step(
                        g,
                        sts,
                        function_options,
                        is_container,
                        transformer,
                        X_subs,
                        sub_outputs,
                        fct,
                        step_node_name,
                    )
            parts.append(sub_outputs[0])

    if not parts:
        raise ValueError(
            f"ColumnTransformer {type(estimator).__name__!r} produces no output: "
            "all transformers are 'drop'."
        )

    if len(parts) == 1:
        res = g.op.Identity(parts[0], name=name, outputs=outputs)
    else:
        res = g.op.Concat(*parts, axis=-1, name=name, outputs=outputs)

    return res
