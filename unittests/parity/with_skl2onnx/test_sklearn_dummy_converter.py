import unittest
import numpy as np
from sklearn.dummy import DummyClassifier
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnDummyConverters(ExtTestCase):
    def test_weighted_majority_with_close_priors(self):
        # skl2onnx#1309
        data = np.array([[0.0], [1.0]], dtype=np.float64)
        for strategy in ("prior", "most_frequent"):
            with self.subTest(strategy=strategy):
                model = DummyClassifier(strategy=strategy).fit(
                    data, [0, 1], sample_weight=[1.0, 1.0 + 1e-8]
                )
                model_onnx = to_onnx(model, (data,), target_opset=TARGET_OPSET)
                dump_data_and_model(
                    data, model, model_onnx, basename=f"SklearnDummyClosePriors{strategy}"
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
