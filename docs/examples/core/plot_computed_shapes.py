"""
.. _l-plot-computed-shapes:

Computed Shapes: Add + Concat + Reshape
=====================================

This example compares onnx-light's ONNX-compatible shape inference with its
symbolic inference API. ``ShapesContext`` provides the same symbolic descriptors
directly, including constraints, without a separate yobx inference adapter.

See :ref:`l-design-shape` for the native inference design.
"""

import numpy
import pandas
import onnxruntime
from onnx_light import onnx
from onnx_light.onnx import helper, numpy_helper, shape_inference
from onnx_light.onnx_core.expressions import evaluate_expression
from onnx_light.onnx_core.shape_inference import ShapesContext, infer_shapes_model


def model_shapes(model: onnx.ModelProto) -> dict:
    """Returns shape annotations from a native model."""
    shapes = {}
    for info in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
        tensor_type = info.type.tensor_type
        if tensor_type.HasField("shape"):
            shapes[str(info.name)] = tuple(
                (
                    str(dim.dim_param)
                    if dim.dim_param
                    else (dim.dim_value if dim.HasField("dim_value") else None)
                )
                for dim in tensor_type.shape.dim
            )
    return shapes


def make_shape_comparison_table(model: onnx.ModelProto) -> pandas.DataFrame:
    """Builds a comparison of the two native inference interfaces."""
    compatible = onnx.ModelProto()
    compatible.CopyFrom(model)
    shape_inference.infer_shapes(compatible, strict_mode=True)
    symbolic = onnx.ModelProto()
    symbolic.CopyFrom(model)
    infer_shapes_model(symbolic)
    return pandas.DataFrame(
        {"onnx_compatible": model_shapes(compatible), "symbolic": model_shapes(symbolic)}
    )


# %%
# Build a symbolic model
# ----------------------

model = helper.make_model(
    helper.make_graph(
        [
            helper.make_node("Add", ["X", "Y"], ["added"]),
            helper.make_node("Concat", ["added", "X"], ["concat_out"], axis=2),
            helper.make_node("Reshape", ["concat_out", "reshape_shape"], ["Z"]),
        ],
        "add_concat_reshape",
        [
            helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, ["batch", "seq", "d"]),
            helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, ["batch", "seq", "d"]),
        ],
        [helper.make_tensor_value_info("Z", onnx.TensorProto.FLOAT, [None, None, None])],
        [numpy_helper.from_array(numpy.array([0, 0, -1], dtype=numpy.int64), "reshape_shape")],
    ),
    opset_imports=[helper.make_opsetid("", 18)],
    ir_version=10,
)

print(make_shape_comparison_table(model).to_string())

# %%
# Read and evaluate native symbolic descriptors
# --------------------------------------------
#
# No model copy or second adapter is needed to inspect shapes.

context = ShapesContext()
context.compute_shape_model(model)
dimensions = {"batch": 2, "seq": 5, "d": 8}
concrete_shapes = {}
for name in ("X", "Y", "added", "concat_out", "Z"):
    shape = context.get(name).shape.dims()
    concrete_shapes[name] = tuple(
        evaluate_expression(dim, dimensions) if isinstance(dim, str) else dim for dim in shape
    )
    print(f"{name:15s} symbolic={shape}, concrete={concrete_shapes[name]}")

# %%
# Verify with actual execution
# ----------------------------

feeds = {
    "X": numpy.random.rand(2, 5, 8).astype(numpy.float32),
    "Y": numpy.random.rand(2, 5, 8).astype(numpy.float32),
}
session = onnxruntime.InferenceSession(
    model.SerializeToString(), providers=["CPUExecutionProvider"]
)
for output, value in zip(session.get_outputs(), session.run(None, feeds)):
    assert value.shape == concrete_shapes[output.name]
    print(f"{output.name}: actual={value.shape}, inferred={concrete_shapes[output.name]}")

# %%
# Data-dependent dimensions and output constraints
# ------------------------------------------------
#
# NonZero introduces a dimension depending on input values. Native constraints
# relate it to named output annotations; it cannot be evaluated from input
# dimensions alone.

for output_shape in ([None, None], ["rank", "nnz"]):
    nonzero_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("NonZero", ["X"], ["nz"])],
            "nonzero",
            [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, ["batch", "seq"])],
            [helper.make_tensor_value_info("nz", onnx.TensorProto.INT64, output_shape)],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    nonzero_context = ShapesContext()
    nonzero_context.compute_shape_model(nonzero_model)
    print(f"output annotation: {output_shape}")
    print("inferred:", nonzero_context.get("nz").shape.dims())
    print("constraints:", nonzero_context.constraints())
