"""Checks native inference against the published wheel's backend test models."""

import unittest
import onnx_light
from onnx_light.onnx.backend import collect_test_cases
from packaging.version import Version

from onnx_light.onnx_core.shape_inference import ShapesContext


class TestNativeBackendShapes(unittest.TestCase):
    def test_backend_shapes(self):
        for op in (
            "Add",
            "MatMul",
            "Gemm",
            "Reshape",
            "Shape",
            "Transpose",
            "Squeeze",
            "Unsqueeze",
        ):
            for case in collect_test_cases(op):
                with self.subTest(case=case.name):
                    if case.name == "test_cc_squeeze_all_singleton" and Version(
                        onnx_light.__version__
                    ) < Version("0.1.31"):
                        self.skipTest("xadupre/onnx-light#5175")
                    model = case.model
                    inference = ShapesContext()
                    inference.set_opset_version("", 18)
                    inference.compute_shape_model(model)
                    for output in model.graph.output:
                        tensor = output.type.tensor_type
                        if tensor.HasField("shape"):
                            expected = tuple(
                                str(dim.dim_param) if dim.dim_param else dim.dim_value
                                for dim in tensor.shape.dim
                            )
                            self.assertEqual(
                                tuple(
                                    None if dim == "" else dim
                                    for dim in inference.get(str(output.name)).shape.dims()
                                ),
                                expected,
                            )


if __name__ == "__main__":
    unittest.main()
