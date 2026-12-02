import unittest
import numpy as np
from sklearn.datasets import make_regression
from sklearn.ensemble import HistGradientBoostingRegressor
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnEnsemble2026Converters(ExtTestCase):
    def test_model_hgb_regressor_log_link(self):
        # poisson and gamma losses predict exp(raw prediction)
        X, y = make_regression(n_features=5, n_samples=200, random_state=42)
        y = np.exp(y / np.abs(y).max())
        for loss in ("poisson", "gamma"):
            with self.subTest(loss=loss):
                model = HistGradientBoostingRegressor(loss=loss, max_iter=5, max_depth=2).fit(
                    X, y
                )
                model_onnx = to_onnx(model, (X,), target_opset=TARGET_OPSET)
                dump_data_and_model(X, model, model_onnx, basename=f"SklearnHGB{loss}", atol=1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
