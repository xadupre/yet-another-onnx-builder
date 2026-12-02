import unittest
import numpy as np
from sklearn.preprocessing import Normalizer, OrdinalEncoder
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnNormalizerConverters(ExtTestCase):
    def test_model_normalizer_max_and_zero_rows(self):
        # norm="max" divides by the maximum absolute value, and a row of
        # zeros stays zeros
        x = np.array([[-3, 1, 2], [0, 0, 0], [1, -0.5, 0.25], [-1, -2, -4]], dtype=np.float64)
        for norm in ["max", "l1", "l2"]:
            for dtype in [np.float32, np.float64]:
                with self.subTest(norm=norm, dtype=dtype):
                    xd = x.astype(dtype)
                    model = Normalizer(norm=norm).fit(xd)
                    model_onnx = to_onnx(model, (xd,), target_opset=TARGET_OPSET)
                    dump_data_and_model(
                        xd, model, model_onnx, basename=f"SklearnNormalizer{norm}Zero"
                    )

    def test_model_normalizer_max_int64(self):
        x = np.array([[-3, 1, 2], [0, 0, 0], [1, -5, 4]], dtype=np.int64)
        model = Normalizer(norm="max").fit(x)
        model_onnx = to_onnx(model, (x,), target_opset=TARGET_OPSET)
        dump_data_and_model(x, model, model_onnx, basename="SklearnNormalizerMaxInt64")

    def test_model_normalizer_tiny_rows(self):
        # scikit-learn leaves rows whose norm is below 10 * eps unchanged
        for norm, dtype in [
            ("max", np.float32),
            ("max", np.float64),
            ("l1", np.float64),
            ("l2", np.float64),
        ]:
            eps = np.finfo(dtype).eps
            x = np.array([[eps, 0, -eps], [1, -0.5, 0.25], [eps * 100, 0, 0]], dtype=dtype)
            with self.subTest(norm=norm, dtype=dtype):
                model = Normalizer(norm=norm).fit(x)
                model_onnx = to_onnx(model, (x,), target_opset=TARGET_OPSET)
                dump_data_and_model(x, model, model_onnx, basename=f"SklearnNormalizer{norm}Tiny")

    def test_model_ordinal_encoder_infrequent_categories_per_feature(self):
        data = np.array([["a", "a"], ["a", "b"], ["b", "b"], ["c", "b"], ["c", "c"]])
        test_data = np.array([[a, b] for a in "abc" for b in "abc"])
        # The two columns have different infrequent category mappings.
        for params in ({"min_frequency": 2}, {"max_categories": 2}):
            with self.subTest(**params):
                model = OrdinalEncoder(**params).fit(data)
                model_onnx = to_onnx(model, (data,), target_opset=TARGET_OPSET)
                dump_data_and_model(
                    test_data, model, model_onnx, basename="SklearnOrdinalEncoderInfrequent"
                )

    def test_exported_small_float_rows(self):
        # skl2onnx#1310
        x = np.array([[1e-9, 0], [3, 4], [0, 0]], np.float32)
        for norm in ("l1", "l2"):
            with self.subTest(norm=norm):
                model = Normalizer(norm=norm).fit(x)
                model_onnx = to_onnx(model, (x[:1],), target_opset=TARGET_OPSET)
                dump_data_and_model(
                    x, model, model_onnx, basename="SklearnNormalizerSmallRows", atol=0
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
