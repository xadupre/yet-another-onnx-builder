"""Checks native type inference against the published backend test models."""

import unittest
from onnx_light.onnx.backend import collect_test_cases
from onnx_light.onnx_core.shape_inference import ShapesContext


class TestNativeBackendTypes(unittest.TestCase):
    def test_backend_types(self):
        for op in ("Add", "Cast", "Equal", "MatMul", "Shape", "Reshape", "Transpose"):
            for case in collect_test_cases(op):
                with self.subTest(case=case.name):
                    context = ShapesContext()
                    context.compute_shape_model(case.model)
                    for output in case.model.graph.output:
                        self.assertEqual(
                            context.get(str(output.name)).dtype, output.type.tensor_type.elem_type
                        )


if __name__ == "__main__":
    unittest.main()
