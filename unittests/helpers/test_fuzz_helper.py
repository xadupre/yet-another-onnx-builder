import importlib.util
import unittest

from yobx.ext_test_case import ExtTestCase


@unittest.skipUnless(importlib.util.find_spec("onnx_light"), "onnx-light wheel is not installed")
class TestFuzzHelper(ExtTestCase):
    def test_fuzz_model_is_deterministic(self):
        from yobx.helpers.fuzz_helper import fuzz_model

        model1, feeds1 = fuzz_model(3)
        model2, feeds2 = fuzz_model(3)
        self.assertEqual(model1.SerializeToString(), model2.SerializeToString())
        self.assertEqual(sorted(feeds1), sorted(feeds2))

    def test_fuzz_model_invalid(self):
        from yobx.helpers.fuzz_helper import fuzz_model

        self.assertRaise(lambda: fuzz_model(0, n_nodes=0), ValueError)

    def test_fuzz_optimization(self):
        from yobx.helpers.fuzz_helper import fuzz_optimization

        results = fuzz_optimization(range(5))
        self.assertEqual(sorted(results), [0, 1, 2, 3, 4])

    def test_fuzz_to_onnx(self):
        from yobx.helpers.fuzz_helper import fuzz_to_onnx

        results = fuzz_to_onnx(range(5))
        self.assertEqual(sorted(results), [0, 1, 2, 3, 4])

    def test_fuzz_scalar_and_empty(self):
        from yobx.helpers.fuzz_helper import fuzz_optimization, fuzz_to_onnx

        for fuzz in (fuzz_optimization, fuzz_to_onnx):
            for shape in ((), (0, 4)):
                with self.subTest(fuzz=fuzz.__name__, shape=shape):
                    self.assertLessEqual(fuzz([0], shape=shape)[0], 1e-5 if not shape else 0)

    def test_fuzz_to_onnx_options(self):
        from yobx.helpers.fuzz_helper import fuzz_to_onnx

        results = fuzz_to_onnx(
            range(3), target_opset=21, dynamic_shapes=({0: "batch"}, {0: "batch"})
        )
        self.assertEqual(sorted(results), [0, 1, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
