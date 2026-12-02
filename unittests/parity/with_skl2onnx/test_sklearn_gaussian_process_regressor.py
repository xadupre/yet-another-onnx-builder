import unittest
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnGaussianProcessRegressor(ExtTestCase):
    def test_matern_distance(self):
        # skl2onnx#1326
        X = np.array([[0.0], [1.0], [3.0]], dtype=np.float64)
        query = np.array([[0.25], [2.5]], dtype=np.float64)
        for kernel in (Matern(nu=0.5), Matern(nu=1.5), Matern(nu=2.5), RBF()):
            with self.subTest(kernel=kernel):
                model = GaussianProcessRegressor(kernel=kernel, optimizer=None).fit(
                    X, [0.0, 1.0, -1.0]
                )
                model_onnx = to_onnx(model, (X[:1],), target_opset=TARGET_OPSET)
                dump_data_and_model(
                    query, model, model_onnx, basename="SklearnGPMatern", atol=1e-6
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
