import unittest
import numpy as np
from yobx.ext_test_case import ExtTestCase, requires_lightgbm
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


@requires_lightgbm()
class TestLightGbmObjectiveFunctions(ExtTestCase):
    def test_signed_square_regression(self):
        # onnxmltools#857
        from lightgbm import LGBMRegressor

        X = np.arange(-16, 16, dtype=np.float64).reshape(-1, 1)
        y = X[:, 0] * np.abs(X[:, 0])
        for use_sqrt in (True, False):
            with self.subTest(reg_sqrt=use_sqrt):
                model = LGBMRegressor(
                    reg_sqrt=use_sqrt,
                    n_estimators=3,
                    num_leaves=4,
                    min_child_samples=1,
                    learning_rate=0.8,
                    n_jobs=1,
                    verbosity=-1,
                ).fit(X, y)
                expected = model.predict(X)
                self.assertLess(expected.min(), 0)
                self.assertGreater(expected.max(), 0)
                model_onnx = to_onnx(model, (X,), target_opset=TARGET_OPSET)
                dump_data_and_model(
                    X, model, model_onnx, basename="LightGbmSignedSquare", atol=1e-4
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
