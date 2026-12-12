from functools import wraps

import numpy as np
import onnx_light.onnx.helper as oh
from sklearn.base import is_regressor
from yobx._onnx_shim import onnx
from ...helpers.onnx_helper import tensor_dtype_to_np_dtype

NODE_MODE_MEMBER = 6  # ai.onnx.ml TreeEnsemble BRANCH_MEMBER


def _encode_column(g, column, categories, name):
    """Maps fitted category values to ordinals, with NaN for non-matches."""
    itype = g.get_type(column)
    if not categories.size:
        return g.op.Expand(
            np.array(np.nan, dtype=np.float32), g.op.Shape(column, name=name), name=name
        )
    if itype == onnx.TensorProto.STRING:
        if not all(isinstance(value, str) for value in categories):
            raise NotImplementedError("Expected string values in the fitted tree categories.")
        labels = g.make_node(
            "LabelEncoder",
            [column],
            domain="ai.onnx.ml",
            keys_strings=categories.tolist(),
            values_int64s=list(range(categories.size)),
            default_int64=-1,
            name=name,
        )
        g.set_type(labels, onnx.TensorProto.INT64)
        if g.has_shape(column):
            g.set_shape(labels, g.get_shape(column))
        code = g.op.Cast(labels, to=onnx.TensorProto.FLOAT, name=name)
    else:
        dtype = tensor_dtype_to_np_dtype(itype)
        if categories.dtype.kind not in "biuf" or np.dtype(dtype).kind not in "biuf":
            raise NotImplementedError("Tree categories must be numeric, boolean, or strings.")
        keys = categories.astype(dtype)
        if keys.tolist() != categories.tolist():
            raise NotImplementedError(
                "The ONNX input type cannot represent the fitted tree categories exactly."
            )
        # Compare before casting feature values to float32, as sklearn does.
        matches = g.op.Equal(column, keys.reshape(1, -1), name=name)
        encoded = g.op.Where(
            matches,
            np.arange(categories.size, dtype=np.float32).reshape(1, -1),
            np.array(-1, dtype=np.float32),
            name=name,
        )
        code = g.op.ReduceMaxAnyOpset(encoded, np.array([1], dtype=np.int64), name=name)
    return g.op.Where(
        g.op.Less(code, np.array(0, dtype=np.float32), name=name),
        np.array(np.nan, dtype=np.float32),
        code,
        name=name,
    )


def with_categorical_input(converter):
    """Applies sklearn's fitted ordinal encoding before the tree converter runs."""

    @wraps(converter)
    def wrapped(g, sts, outputs, estimator, X, *columns, **kwargs):
        counts = getattr(estimator, "_categorical_counts", None)
        if counts is None:
            return converter(g, sts, outputs, estimator, X, *columns, **kwargs)
        if g.get_opset("ai.onnx.ml") < 5:
            raise NotImplementedError("Native categorical trees require ai.onnx.ml opset 5.")
        if is_regressor(estimator) and estimator.n_outputs_ > 1:
            raise NotImplementedError(
                "Multi-output categorical tree regression is not supported."
            )
        encoder = getattr(estimator, "_categorical_encoder", None)
        if encoder is None:
            raise NotImplementedError(
                "Native categorical trees require a fitted category encoder."
            )

        name = f"{kwargs.get('name', 'tree')}_categorical"
        features = (X, *columns)
        matrix = len(features) == 1 and len(counts) > 1
        if matrix:
            features = (X,) * len(counts)
        elif len(features) != len(counts):
            raise NotImplementedError("Expected one input matrix or one input per tree feature.")

        encoded_features = []
        fitted_categories = iter(encoder.categories_)
        for i, (column, n_categories) in enumerate(zip(features, counts)):
            is_string = g.get_type(column) == onnx.TensorProto.STRING
            if matrix and not is_string:
                column = g.op.Gather(column, np.array([i], dtype=np.int64), axis=1, name=name)
            if n_categories >= 0:
                column = _encode_column(g, column, next(fitted_categories)[:n_categories], name)
            elif is_string:
                raise NotImplementedError("Numeric tree features require numeric ONNX inputs.")
            else:
                column = g.op.Cast(column, to=onnx.TensorProto.FLOAT, name=name)
            if matrix and is_string:
                # Encode strings before gathering so Gather only sees numeric data.
                column = g.op.Gather(column, np.array([i], dtype=np.int64), axis=1, name=name)
            encoded_features.append(column)
        encoded = (
            encoded_features[0]
            if len(encoded_features) == 1
            else g.op.Concat(*encoded_features, axis=1, name=name)
        )
        return converter(g, sts, outputs, estimator, encoded, **kwargs)

    return wrapped


def categorical_memberships(tree):
    """Decodes the fitted ordinal categories routed left by each categorical split."""
    kinds = getattr(tree, "split_kind", None)
    if kinds is None or not np.any(kinds > 0):
        return {}
    from sklearn.tree._utils import (
        SPLIT_CATEGORICAL_BITSET,
        SPLIT_CATEGORICAL_HASH,
        _py_mix_uint32,
    )

    memberships = {}
    for node in np.flatnonzero(kinds > 0):
        words = tree._left_cat_bitset[node]
        codes = range(tree._n_categories[tree.feature[node]])
        if kinds[node] == SPLIT_CATEGORICAL_BITSET:
            bits = words.dtype.itemsize * 8
            left = [code for code in codes if (int(words[code // bits]) >> (code % bits)) & 1]
        elif kinds[node] == SPLIT_CATEGORICAL_HASH:
            left = [code for code in codes if _py_mix_uint32(int(words[0]) ^ code) & 1]
        else:
            raise NotImplementedError(f"Unsupported sklearn tree split kind {kinds[node]}.")
        # A missing-only split can have no matching categories. -1 is not an ordinal.
        memberships[node] = [*(left or [-1]), np.nan]
    return memberships


def membership_attribute(values, itype):
    """Packs the NaN-delimited membership sets in node order."""
    if not values:
        return {}
    dtype = tensor_dtype_to_np_dtype(itype)
    return {
        "membership_values": oh.make_tensor(
            "membership_values", itype, (len(values),), np.asarray(values, dtype=dtype)
        )
    }
