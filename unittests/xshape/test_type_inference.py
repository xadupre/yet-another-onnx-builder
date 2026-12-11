import unittest
from onnx_light import onnx
import onnx_light.onnx.helper as oh
from yobx.ext_test_case import ExtTestCase
from yobx.xshape import NativeShapeInference, InferenceMode

TFLOAT = onnx.TensorProto.FLOAT
TINT64 = onnx.TensorProto.INT64

_mkv_ = oh.make_tensor_value_info


class TestRunModelTypeInference(ExtTestCase):
    def _make_model(self, nodes, inputs, outputs):
        return oh.make_model(
            oh.make_graph(nodes, "g", inputs, outputs),
            opset_imports=[oh.make_opsetid("", 18)],
            ir_version=10,
        )

    def test_run_model_type_only_relu(self):
        model = self._make_model(
            [oh.make_node("Relu", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model, inference=InferenceMode.TYPE)
        self.assertEqual(b.get_type("X"), TFLOAT)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertFalse(b.has_shape("Y"))

    def test_run_model_type_only_cast(self):
        model = self._make_model(
            [oh.make_node("Cast", ["X"], ["Y"], to=TINT64)],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TINT64, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model, inference=InferenceMode.TYPE)
        self.assertEqual(b.get_type("X"), TFLOAT)
        self.assertEqual(b.get_type("Y"), TINT64)

    def test_run_model_type_only_input_output_names(self):
        model = self._make_model(
            [oh.make_node("Relu", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model, inference=InferenceMode.TYPE)
        self.assertEqual(b.input_names, ["X"])
        self.assertEqual(b.output_names, ["Y"])

    def test_run_model_type_only_with_shape_inference(self):
        """Verify that SHAPE mode still works and infers shapes."""
        model = self._make_model(
            [oh.make_node("Relu", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model, inference=InferenceMode.SHAPE)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertTrue(b.has_shape("Y"))

    def test_run_model_type_only_string_compat(self):
        """Verify that string values are still accepted for backward compat."""
        model = self._make_model(
            [oh.make_node("Relu", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model, inference="type")
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertFalse(b.has_shape("Y"))

    def test_run_model_type_only_with_function(self):
        relu_node = oh.make_node("Relu", ["X"], ["Y"])
        func = oh.make_function(
            domain="test",
            fname="MyRelu",
            inputs=["X"],
            outputs=["Y"],
            nodes=[relu_node],
            opset_imports=[oh.make_opsetid("", 18)],
        )
        model = oh.make_model(
            oh.make_graph(
                [oh.make_node("MyRelu", ["A"], ["B"], domain="test")],
                "g",
                [_mkv_("A", TFLOAT, [3, 4])],
                [_mkv_("B", TFLOAT, [3, 4])],
            ),
            opset_imports=[oh.make_opsetid("", 18), oh.make_opsetid("test", 1)],
            ir_version=10,
            functions=[func],
        )
        b = NativeShapeInference()
        b.run_model(model, inference=InferenceMode.TYPE)
        self.assertEqual(b.get_type("A"), TFLOAT)
        self.assertEqual(b.get_type("B"), TFLOAT)

    def test_run_model_invalid_inference_mode(self):
        model = self._make_model(
            [oh.make_node("Relu", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        self.assertRaise(lambda: b.run_model(model, inference="unknown"), ValueError)


if __name__ == "__main__":
    unittest.main(verbosity=2)
