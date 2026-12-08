from typing import Dict, List

import numpy as np
from sklearn.preprocessing import LabelBinarizer
from yobx._onnx_shim import onnx

from ..register import register_sklearn_converter
from ...typing import GraphBuilderExtendedProtocol
from ...helpers.onnx_helper import np_dtype_to_tensor_dtype, tensor_dtype_to_np_dtype


@register_sklearn_converter(LabelBinarizer)
def sklearn_label_binarizer(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: LabelBinarizer,
    X: str,
    name: str = "label_binarizer",
) -> str:
    """Converts a fitted LabelBinarizer to a dense integer tensor."""
    if estimator.sparse_output:
        raise NotImplementedError("LabelBinarizer sparse_output=True is not supported.")

    itype = g.get_type(X)
    signed_types = {
        onnx.TensorProto.INT8,
        onnx.TensorProto.INT16,
        onnx.TensorProto.INT32,
        onnx.TensorProto.INT64,
    }
    out_type = itype if itype in signed_types else onnx.TensorProto.INT64
    out_dtype = tensor_dtype_to_np_dtype(out_type)
    negative = np.asarray(estimator.neg_label).astype(out_dtype)
    positive = np.asarray(estimator.pos_label).astype(out_dtype)
    compute_type = onnx.TensorProto.INT64 if out_type == onnx.TensorProto.INT16 else out_type
    if compute_type != out_type:
        negative = negative.astype(np.int64)
        positive = positive.astype(np.int64)

    def output(condition, when_true, when_false):
        if compute_type == out_type:
            return g.op.Where(condition, when_true, when_false, name=name, outputs=outputs)
        wide = g.op.Where(condition, when_true, when_false, name=f"{name}_wide")
        return g.op.Cast(wide, to=out_type, name=name, outputs=outputs)

    if estimator.y_type_ == "multilabel-indicator":
        values = g.op.Cast(X, to=compute_type, name=f"{name}_cast")
        is_zero = g.op.Equal(values, np.zeros_like(negative), name=f"{name}_zero")
        nonzero = values if estimator.pos_label == 1 else positive
        return output(is_zero, negative, nonzero)

    classes = estimator.classes_
    multiclass = None
    if len(classes) <= 2:
        if g.get_opset("") < 11:
            raise NotImplementedError(
                "LabelBinarizer with one or two fitted classes requires ONNX opset 11."
            )
        if len(classes) == 1 and itype in signed_types:
            limits = np.iinfo(out_dtype)
            if not limits.min <= estimator.neg_label <= limits.max:
                raise NotImplementedError(
                    "LabelBinarizer cannot represent neg_label in the input integer dtype."
                )
        # ORT does not support Unique(uint64), and onnx-light cannot cast uint64.
        if itype == onnx.TensorProto.UINT64:
            values = g.op.Reshape(X, np.array([-1], dtype=np.int64), name=f"{name}_flat")
            first = g.op.Gather(values, np.array(0, dtype=np.int64), name=f"{name}_first")
            different = g.op.Not(g.op.Equal(values, first), name=f"{name}_different")
            indices = g.op.NonZero(different, name=f"{name}_different_indices")
            indices = g.op.Concat(
                indices, np.zeros((1, 1), dtype=np.int64), axis=1, name=f"{name}_indices"
            )
            second_index = g.op.Gather(
                indices, np.array(0, dtype=np.int64), axis=1, name=f"{name}_second_index"
            )
            second = g.op.Gather(values, second_index, name=f"{name}_second")
            third = g.op.And(
                different, g.op.Not(g.op.Equal(values, second)), name=f"{name}_third"
            )
            count = g.op.Size(g.op.NonZero(third), name=f"{name}_third_count")
            multiclass = g.op.Greater(
                count, np.array(0, dtype=np.int64), name=f"{name}_multiclass"
            )
        else:
            unique_input = X
            if itype in {
                onnx.TensorProto.BOOL,
                onnx.TensorProto.INT16,
                onnx.TensorProto.INT32,
                onnx.TensorProto.UINT8,
                onnx.TensorProto.UINT16,
                onnx.TensorProto.UINT32,
            }:
                unique_input = g.op.Cast(X, to=onnx.TensorProto.INT64, name=f"{name}_unique_cast")
            unique, _, _, _ = g.op.Unique(
                unique_input, sorted=0, outputs=4, name=f"{name}_unique"
            )
            count = g.op.Size(unique, name=f"{name}_unique_count")
            multiclass = g.op.Greater(
                count, np.array(2, dtype=np.int64), name=f"{name}_multiclass"
            )

    numeric_classes = np.issubdtype(classes.dtype, np.number) or classes.dtype == np.bool_
    valid_columns = np.ones(len(classes), dtype=np.bool_)
    if itype == onnx.TensorProto.STRING:
        values = g.make_node(
            "LabelEncoder",
            [X],
            domain="ai.onnx.ml",
            name=f"{name}_encode",
            keys_strings=classes.astype(str).tolist(),
            values_int64s=([-1] * len(classes) if numeric_classes else list(range(len(classes)))),
            default_int64=-1,
        )
        class_values = np.arange(len(classes), dtype=np.int64)
    else:
        values = X
        input_dtype = tensor_dtype_to_np_dtype(itype)
        if np.issubdtype(input_dtype, np.integer):
            class_values = classes.astype(input_dtype)
        elif numeric_classes:
            compare_dtype = np.result_type(input_dtype, classes.dtype)
            class_values = classes.astype(compare_dtype)
            if compare_dtype != input_dtype:
                values = g.op.Cast(
                    X, to=np_dtype_to_tensor_dtype(compare_dtype), name=f"{name}_compare_cast"
                )
        else:
            class_values = np.zeros(len(classes), dtype=input_dtype)
            valid_columns.fill(False)
        # sklearn's searchsorted selects the first duplicate unless it reorders columns.
        if np.array_equal(class_values, np.sort(class_values)):
            valid_columns[1:] &= class_values[1:] != class_values[:-1]

    values = g.op.Reshape(values, np.array([-1, 1], dtype=np.int64), name=f"{name}_reshape")
    match = g.op.Equal(values, class_values.reshape(1, -1), name=f"{name}_matches")
    if not valid_columns.all():
        match = g.op.And(match, valid_columns.reshape(1, -1), name=f"{name}_valid_columns")
    if len(classes) == 1:
        match = g.op.And(match, multiclass, name=f"{name}_single")
    elif len(classes) == 2:
        start = g.op.Cast(g.op.Not(multiclass, name=f"{name}_binary"), to=onnx.TensorProto.INT64)
        start = g.op.Reshape(start, np.array([1], dtype=np.int64), name=f"{name}_start")
        match = g.op.Slice(
            match,
            start,
            np.array([2], dtype=np.int64),
            np.array([1], dtype=np.int64),
            name=f"{name}_columns",
        )
    return output(match, positive, negative)
