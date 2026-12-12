"""Tests for Torch shape predicates and native shape annotation compatibility."""

import unittest
from yobx.ext_test_case import ExtTestCase, requires_torch
from yobx.torch.shape_helper import (
    all_float,
    all_int,
    all_int_or_float,
    is_static_shape,
    is_static_dimension,
)


class TestShapeHelper(ExtTestCase):
    def test_all_int(self):
        self.assertTrue(all_int([1, 2, 3]))
        self.assertFalse(all_int([1, "a", 3]))
        self.assertFalse(all_int([1.0, 2]))
        self.assertTrue(all_int(()))

    def test_all_float(self):
        self.assertTrue(all_float([1.0, 2.5]))
        self.assertFalse(all_float([1.0, 2]))
        self.assertTrue(all_float(()))

    def test_all_int_or_float(self):
        self.assertTrue(all_int_or_float([1, 2.0, 3]))
        self.assertFalse(all_int_or_float([1, "a"]))

    def test_is_static_shape_none(self):
        self.assertFalse(is_static_shape(None))

    def test_is_static_shape_static(self):
        self.assertTrue(is_static_shape((3, 4, 5)))

    def test_is_static_shape_dynamic(self):
        self.assertFalse(is_static_shape((3, "batch", 5)))

    def test_is_static_dimension_int(self):
        self.assertTrue(is_static_dimension(5))

    def test_is_static_dimension_str(self):
        self.assertFalse(is_static_dimension("batch"))

    @requires_torch("2.0")
    def test_is_static_dimension_dim(self):
        import torch

        d = torch.export.Dim("batch", min=2, max=10)
        self.assertFalse(is_static_dimension(d))


class TestNativeDeclaredShapeCompatibility(ExtTestCase):
    """Compares shape compatibility with native inferred output annotations."""

    def _infer_identity(self, input_shape, output_shape):
        from onnx_light.onnx import TensorProto, helper
        from onnx_light.onnx_core.shape_inference import ShapesContext

        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("Identity", ["X"], ["Y"])],
                "compatibility",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape)],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, output_shape)],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        inference = ShapesContext()
        inference.compute_shape_model(model)
        return inference

    def test_compare_both_static_compatible(self):
        """Preserves matching static output annotations."""
        inference = self._infer_identity((1, 2), (1, 2))
        self.assertEqual(tuple(inference.get("Y").shape.dims()), (1, 2))

    def test_compare_both_static_incompatible(self):
        """Replaces a stale static annotation with the native inferred shape."""
        inference = self._infer_identity((1, 2), (1, 3))
        self.assertEqual(tuple(inference.get("Y").shape.dims()), (1, 2))

    def test_compare_int_str_compatible(self):
        """Resolves a symbolic output annotation against a static dimension."""
        inference = self._infer_identity((1, 2), (1, "D"))
        self.assertEqual(tuple(inference.get("Y").shape.dims()), (1, 2))
        self.assertTrue(inference.has_constraint("D", "2"))

    def test_compare_same_dynamic_name(self):
        """Preserves identical symbolic dimension names."""
        inference = self._infer_identity(("D", 2), ("D", 2))
        self.assertEqual(tuple(inference.get("Y").shape.dims()), ("D", 2))

    def test_compare_different_dynamic_names(self):
        """Records native equality constraints between different symbolic names."""
        inference = self._infer_identity(("D1",), ("D2",))
        self.assertTrue(inference.has_constraint("D1", "D2"))

    def test_compare_rank_mismatch(self):
        """Replaces an output annotation whose rank disagrees with inference."""
        inference = self._infer_identity((1, 2), (1, 2, 3))
        self.assertEqual(tuple(inference.get("Y").shape.dims()), (1, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
