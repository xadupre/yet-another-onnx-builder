"""Checks the native inference API used by model inspection helpers."""

import unittest

import numpy
from onnx_light import onnx
from onnx_light.onnx import helper, numpy_helper
from onnx_light.onnx_core.expressions import evaluate_expression
from onnx_light.onnx_core.shape_inference import ShapesContext, SymTensor, infer_shapes_model


class TestNativeShapesContext(unittest.TestCase):
    @staticmethod
    def make_model(shape=("N", 3), op_type="Add", domain=""):
        """Creates a symbolic binary model with native protos."""
        return helper.make_model(
            helper.make_graph(
                [helper.make_node(op_type, ["X", "Y"], ["Z"], domain=domain)],
                "symbolic",
                [
                    helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, shape),
                    helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 3]),
                ],
                [helper.make_tensor_value_info("Z", onnx.TensorProto.FLOAT, None)],
            ),
            opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("custom", 1)],
            ir_version=10,
        )

    def test_symbolic_add_and_serialization(self):
        model = self.make_model()
        model.producer_name = "test-producer"
        model.doc_string = "preserved"
        original = model.SerializeToString()
        context = ShapesContext()
        context.compute_shape_model(model)
        self.assertEqual(context.get("Z").shape.dims(), ["N", 3])
        self.assertEqual(context.get("Z").dtype, onnx.TensorProto.FLOAT)
        self.assertEqual(model.SerializeToString(), original)
        context.apply_inferred_shapes_to_model(model)
        restored = onnx.ModelProto()
        restored.ParseFromString(model.SerializeToString())
        self.assertEqual(restored.producer_name, "test-producer")
        self.assertEqual(restored.doc_string, "preserved")
        dims = restored.graph.output[0].type.tensor_type.shape.dim
        self.assertEqual(str(dims[0].dim_param), "N")
        self.assertEqual(dims[1].dim_value, 3)

    def test_native_incremental_inference(self):
        for shape in ([2, 3], ["", 3], [], ["N", 3]):
            with self.subTest(shape=shape):
                context = ShapesContext()
                context.set_opset_version("", 18)
                context.set("X", SymTensor(onnx.TensorProto.FLOAT, shape))
                context.compute_shape_node(helper.make_node("Identity", ["X"], ["Y"]))
                self.assertEqual(context.get("Y").shape.dims(), shape)
                self.assertEqual(context.get("Y").dtype, onnx.TensorProto.FLOAT)

    def test_native_shape_values_and_reshape(self):
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Shape", ["X"], ["shape"]),
                    helper.make_node("Reshape", ["X", "shape"], ["Y"]),
                    helper.make_node("Reshape", ["Y", "flat"], ["Z"]),
                ],
                "shape_values",
                [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, ["N", 3])],
                [helper.make_tensor_value_info("Z", onnx.TensorProto.FLOAT, None)],
                [numpy_helper.from_array(numpy.array([-1], dtype=numpy.int64), name="flat")],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=10,
        )
        context = ShapesContext()
        context.compute_shape_model(model)
        self.assertEqual(context.get("shape").value_as_shape().dims(), ["N", 3])
        self.assertEqual(context.get("Y").shape.dims(), ["N", 3])
        self.assertEqual(
            [evaluate_expression(dim, {"N": 4}) for dim in context.get("Z").shape.dims()], [12]
        )
        inferred = onnx.ModelProto()
        inferred.CopyFrom(model)
        infer_shapes_model(inferred)
        self.assertEqual(
            str(inferred.graph.output[0].type.tensor_type.shape.dim[0].dim_param),
            context.get("Z").shape.dims()[0],
        )

    def test_unknown_operator_does_not_fallback(self):
        with self.assertRaises(ValueError):
            ShapesContext().compute_shape_model(
                self.make_model(op_type="Unknown", domain="custom")
            )

    def test_custom_native_callback(self):
        context = ShapesContext()
        calls = []

        def callback(context, node):
            calls.append(str(node.op_type))
            context.set(str(node.output[0]), context.get(str(node.input[0])))

        context.set_custom_shape_inference_function("custom", "Unknown", callback)
        context.compute_shape_model(self.make_model(op_type="Unknown", domain="custom"))
        self.assertEqual(calls, ["Unknown"])
        self.assertEqual(context.get("Z").shape.dims(), ["N", 3])


if __name__ == "__main__":
    unittest.main()
