import unittest
import numpy as np
from yobx._onnx_shim import onnx
import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from yobx.ext_test_case import ExtTestCase
from onnx_light.onnx_core.expressions import evaluate_expression
from onnx_light.onnx_core.shape_inference import ShapesContext

TFLOAT = onnx.TensorProto.FLOAT


class TestExampleShapeExpressions(ExtTestCase):
    """Validates the shape inference example in docs/examples/core/plot_shape_expressions.py."""

    def test_concat_symbolic_shape(self):
        model = oh.make_model(
            oh.make_graph(
                [oh.make_node("Concat", ["X", "Y"], ["Z"], axis=1)],
                "concat_graph",
                [
                    oh.make_tensor_value_info("X", TFLOAT, ["batch", "seq1"]),
                    oh.make_tensor_value_info("Y", TFLOAT, ["batch", "seq2"]),
                ],
                [oh.make_tensor_value_info("Z", TFLOAT, [None, None])],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
            ir_version=10,
        )
        builder = ShapesContext()
        builder.set_opset_version("", 18)
        builder.compute_shape_model(model)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in builder.get("X").shape.dims()),
            ("batch", "seq1"),
        )
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in builder.get("Y").shape.dims()),
            ("batch", "seq2"),
        )
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in builder.get("Z").shape.dims()),
            ("batch", "seq1+seq2"),
        )

    def test_concat_evaluate_shape(self):
        model = oh.make_model(
            oh.make_graph(
                [oh.make_node("Concat", ["X", "Y"], ["Z"], axis=1)],
                "concat_graph",
                [
                    oh.make_tensor_value_info("X", TFLOAT, ["batch", "seq1"]),
                    oh.make_tensor_value_info("Y", TFLOAT, ["batch", "seq2"]),
                ],
                [oh.make_tensor_value_info("Z", TFLOAT, [None, None])],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
            ir_version=10,
        )
        builder = ShapesContext()
        builder.set_opset_version("", 18)
        builder.compute_shape_model(model)
        context = dict(batch=2, seq1=5, seq2=7)
        self.assertEqual(
            tuple(
                evaluate_expression(dim, context) if isinstance(dim, str) else dim
                for dim in builder.get("Z").shape.dims()
            ),
            (2, 12),
        )

    def test_reshape_exact_division_expression(self):
        model = oh.make_model(
            oh.make_graph(
                [oh.make_node("Reshape", ["X", "shape"], ["Xr"])],
                "reshape_graph",
                [oh.make_tensor_value_info("X", TFLOAT, ["a", "b", "c"])],
                [oh.make_tensor_value_info("Xr", TFLOAT, [None, None, None, None])],
                [onh.from_array(np.array([0, 0, 2, -1], dtype=np.int64), name="shape")],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
            ir_version=10,
        )
        builder = ShapesContext()
        builder.set_opset_version("", 18)
        builder.compute_shape_model(model)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in builder.get("Xr").shape.dims()),
            ("a", "b", 2, "c/:2"),
        )
        self.assertEqual(
            tuple(
                evaluate_expression(dim, dict(a=3, b=4, c=6)) if isinstance(dim, str) else dim
                for dim in builder.get("Xr").shape.dims()
            ),
            (3, 4, 2, 3),
        )

    def test_split_ceil_division_expression(self):
        model = oh.make_model(
            oh.make_graph(
                [
                    oh.make_node("Concat", ["X", "Y"], ["xy"], axis=1),
                    oh.make_node("Split", ["xy"], ["S1", "S2"], axis=1, num_outputs=2),
                ],
                "split_graph",
                [
                    oh.make_tensor_value_info("X", TFLOAT, ["a", "b"]),
                    oh.make_tensor_value_info("Y", TFLOAT, ["a", "c"]),
                ],
                [
                    oh.make_tensor_value_info("S1", TFLOAT, [None, None]),
                    oh.make_tensor_value_info("S2", TFLOAT, [None, None]),
                ],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
            ir_version=10,
        )
        builder = ShapesContext()
        builder.set_opset_version("", 18)
        builder.compute_shape_model(model)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in builder.get("xy").shape.dims()),
            ("a", "b+c"),
        )
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in builder.get("S1").shape.dims()),
            ("a", "(1+b+c)//2"),
        )
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in builder.get("S2").shape.dims()),
            ("a", "(b+c)//2"),
        )
        context = dict(a=3, b=4, c=6)
        self.assertEqual(
            tuple(
                evaluate_expression(dim, context) if isinstance(dim, str) else dim
                for dim in builder.get("S1").shape.dims()
            ),
            (3, 5),
        )
        self.assertEqual(
            tuple(
                evaluate_expression(dim, context) if isinstance(dim, str) else dim
                for dim in builder.get("S2").shape.dims()
            ),
            (3, 5),
        )
        odd_context = dict(a=3, b=4, c=7)
        self.assertEqual(
            tuple(
                evaluate_expression(dim, odd_context) if isinstance(dim, str) else dim
                for dim in builder.get("S1").shape.dims()
            ),
            (3, 6),
        )
        self.assertEqual(
            tuple(
                evaluate_expression(dim, odd_context) if isinstance(dim, str) else dim
                for dim in builder.get("S2").shape.dims()
            ),
            (3, 5),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
