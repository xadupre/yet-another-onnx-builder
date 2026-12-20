import unittest

import numpy as np
from onnx_light import onnx
from sklearn.tree import DecisionTreeRegressor

from yobx.sklearn import ConvertOptions, SklearnOnnxLightGraphBuilder, to_onnx
from yobx.builder.onnxlight import FunctionOptions


class TestSklearnOnnxLightGraphBuilder(unittest.TestCase):
    def test_converter_specific_names_are_unique(self):
        builder = SklearnOnnxLightGraphBuilder(18)
        self.assertNotEqual(builder.unique_node_name("value"), builder.unique_node_name("value"))
        self.assertNotEqual(
            builder.unique_function_name("function"), builder.unique_function_name("function")
        )

    def test_native_export_preserves_named_boundary(self):
        builder = SklearnOnnxLightGraphBuilder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2,))
        with builder.converter_scope(self.test_native_export_preserves_named_boundary, self):
            builder.op.Relu("X", outputs=["boundary"])
            builder.op.Identity("boundary", outputs=["Y"])
        builder.make_tensor_output("Y")

        model = builder.to_onnx(optimize=True, keep_names=("boundary",)).proto
        self.assertEqual(["Y"], [str(output.name) for output in model.graph.output])
        boundary = next(node for node in model.graph.node if "boundary" in node.output)
        self.assertIn("converter", [str(prop.key) for prop in boundary.metadata_props])

    def test_function_child_preserves_conversion_options(self):
        x = np.arange(20, dtype=np.float32).reshape(10, 2)
        estimator = DecisionTreeRegressor(max_depth=2).fit(x, x[:, 0])
        artifact = to_onnx(
            estimator,
            (x,),
            convert_options=ConvertOptions(decision_leaf=True),
            function_options=FunctionOptions(
                export_as_function=True, name="ignored", domain="sklearn.local"
            ),
        )
        self.assertIsInstance(artifact.builder, SklearnOnnxLightGraphBuilder)
        self.assertEqual(
            ["predictions", "decision_leaf"],
            [str(output.name) for output in artifact.proto.graph.output],
        )


if __name__ == "__main__":
    unittest.main()
