"""Builds the multiclass probability coupling used by fitted SVC models."""

import numpy as np
from onnx_light.onnx import helper, numpy_helper
from yobx._onnx_shim import onnx

from ...typing import GraphBuilderExtendedProtocol


def _coupling_body(q: str, n_classes: int, opset: int, name: str):
    """Creates one vectorized coordinate-descent iteration for every input row."""
    nodes = []
    initializers = []

    def constant(suffix, value):
        tensor_name = f"{name}_{suffix}"
        initializers.append(numpy_helper.from_array(np.asarray(value), name=tensor_name))
        return tensor_name

    def emit(op_type, *inputs, **attributes):
        output = f"{name}_v{len(nodes)}"
        nodes.append(helper.make_node(op_type, list(inputs), [output], **attributes))
        return output

    def axes_op(op_type, value, axes, since, **attributes):
        if opset >= since:
            return emit(op_type, value, axes, **attributes)
        axis_values = [1] if axes == axis1 else [2]
        return emit(op_type, value, axes=axis_values, **attributes)

    axis1 = constant("axis1", np.array([1], dtype=np.int64))
    axis2 = constant("axis2", np.array([2], dtype=np.int64))
    zero = constant("zero", np.array(0, dtype=np.float64))
    one = constant("one", np.array(1, dtype=np.float64))
    two = constant("two", np.array(2, dtype=np.float64))
    tolerance = constant("tolerance", np.array(0.005 / n_classes, dtype=np.float64))
    p_in = f"{name}_p_in"
    q_p = emit("MatMul", q, axes_op("Unsqueeze", p_in, axis2, 13))
    q_p = axes_op("Squeeze", q_p, axis2, 13)
    p_q_p = axes_op("ReduceSum", emit("Mul", p_in, q_p), axis1, 13, keepdims=1)
    error = emit("Abs", emit("Sub", q_p, p_q_p))
    error = axes_op("ReduceMax", error, axis1, 18, keepdims=1)
    active = emit("Not", emit("Less", error, tolerance))
    q_rows = [f"{name}_q_row{i}" for i in range(n_classes)]
    if opset < 13:
        nodes.append(helper.make_node("Split", [q], q_rows, axis=1, split=[1] * n_classes))
    else:
        split = constant("split_sizes", np.ones(n_classes, dtype=np.int64))
        nodes.append(helper.make_node("Split", [q, split], q_rows, axis=1))
    p = p_in
    for i in range(n_classes):
        index = constant(f"index{i}", np.array([i], dtype=np.int64))
        basis = np.zeros((1, n_classes), dtype=np.float64)
        basis[0, i] = 1
        basis_name = constant(f"basis{i}", basis)
        q_row = axes_op("Squeeze", q_rows[i], axis1, 13)
        diagonal = emit("Gather", q_row, index, axis=1)
        q_p_i = emit("Gather", q_p, index, axis=1)
        delta = emit("Div", emit("Sub", p_q_p, q_p_i), diagonal)
        delta = emit("Where", active, delta, zero)
        scale = emit("Add", one, delta)
        p = emit("Div", emit("Add", p, emit("Mul", delta, basis_name)), scale)
        adjustment = emit(
            "Mul", delta, emit("Add", emit("Mul", delta, diagonal), emit("Mul", two, q_p_i))
        )
        p_q_p = emit("Div", emit("Add", p_q_p, adjustment), emit("Mul", scale, scale))
        q_p = emit("Div", emit("Add", q_p, emit("Mul", delta, q_row)), scale)

    active_int = emit("Cast", active, to=onnx.TensorProto.INT64)
    any_active = emit("ReduceMax", active_int, keepdims=0)
    continue_loop = emit("Greater", any_active, constant("zero_i64", np.array(0, dtype=np.int64)))
    cond_out = f"{name}_cond_out"
    p_out = f"{name}_p_out"
    nodes.append(helper.make_node("Identity", [continue_loop], [cond_out]))
    nodes.append(helper.make_node("Identity", [p], [p_out]))
    return helper.make_graph(
        nodes,
        f"{name}_body",
        [
            helper.make_tensor_value_info(f"{name}_iter", onnx.TensorProto.INT64, []),
            helper.make_tensor_value_info(f"{name}_cond_in", onnx.TensorProto.BOOL, []),
            helper.make_tensor_value_info(p_in, onnx.TensorProto.DOUBLE, [None, n_classes]),
        ],
        [
            helper.make_tensor_value_info(cond_out, onnx.TensorProto.BOOL, []),
            helper.make_tensor_value_info(p_out, onnx.TensorProto.DOUBLE, [None, n_classes]),
        ],
        initializers,
    )


def emit_multiclass_probabilities(
    g: GraphBuilderExtendedProtocol, estimator, ovo: str, output: str, name: str
) -> str:
    """Emits calibrated pairwise probabilities and their multiclass coupling."""
    n_classes = len(estimator.classes_)
    n_pairs = n_classes * (n_classes - 1) // 2
    left = np.zeros((n_pairs, n_classes * n_classes), dtype=np.float64)
    right = np.zeros_like(left)
    pair = 0
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            left[pair, i * n_classes + j] = 1
            right[pair, j * n_classes + i] = 1
            pair += 1

    logits = g.op.Add(
        g.op.Mul(ovo, np.asarray(estimator.probA_, dtype=np.float64), name=f"{name}_scale"),
        np.asarray(estimator.probB_, dtype=np.float64),
        name=f"{name}_logits",
    )
    probabilities = g.op.Sigmoid(g.op.Neg(logits, name=f"{name}_neg"), name=f"{name}_sigmoid")
    probabilities = g.op.Min(
        g.op.Max(probabilities, np.array(1e-7, dtype=np.float64), name=f"{name}_clip_low"),
        np.array(1 - 1e-7, dtype=np.float64),
        name=f"{name}_clip_high",
    )
    inverse = g.op.Sub(np.array(1, dtype=np.float64), probabilities, name=f"{name}_inverse")
    pairwise = g.op.Add(
        g.op.MatMul(probabilities, left, name=f"{name}_left"),
        g.op.MatMul(inverse, right, name=f"{name}_right"),
        name=f"{name}_pairs",
    )
    pairwise = g.op.Reshape(
        pairwise, np.array([-1, n_classes, n_classes], dtype=np.int64), name=f"{name}_matrix"
    )
    transposed = g.op.Transpose(pairwise, perm=[0, 2, 1], name=f"{name}_transpose")
    diagonal = g.op.ReduceSumAnyOpset(
        g.op.Mul(transposed, transposed, name=f"{name}_squared"),
        np.array([2], dtype=np.int64),
        keepdims=1,
        name=f"{name}_diagonal",
    )
    q = g.op.Sub(
        g.op.Mul(diagonal, np.eye(n_classes, dtype=np.float64), name=f"{name}_diag_matrix"),
        g.op.Mul(pairwise, transposed, name=f"{name}_products"),
        name=f"{name}_q",
    )
    shape = g.op.Add(
        g.op.Mul(
            g.op.Shape(ovo, name=f"{name}_shape"),
            np.array([1, 0], dtype=np.int64),
            name=f"{name}_batch",
        ),
        np.array([0, n_classes], dtype=np.int64),
        name=f"{name}_p_shape",
    )
    initial = g.op.Expand(
        np.full((1, n_classes), 1 / n_classes, dtype=np.float64), shape, name=f"{name}_initial"
    )
    body = _coupling_body(q, n_classes, g.get_opset(""), f"{name}_loop")
    iterations = g.make_initializer(f"{name}_iterations", np.array(max(100, n_classes), np.int64))
    condition = g.make_initializer(f"{name}_condition", np.array(True, dtype=np.bool_))
    g.make_node("Loop", [iterations, condition, initial], outputs=[output], body=body, name=name)
    g.set_type(output, onnx.TensorProto.DOUBLE)
    return output
