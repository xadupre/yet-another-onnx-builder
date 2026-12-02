import unittest
import numpy as np
from sklearn.ensemble import BaggingClassifier
from sklearn.svm import LinearSVC
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnBaggingConverters(ExtTestCase):
    def test_hard_votes_count_estimators(self):
        # skl2onnx#1327
        X = np.arange(-8, 8, dtype=np.float64).reshape(-1, 1)
        model = BaggingClassifier(LinearSVC(random_state=2), n_estimators=3, random_state=7).fit(
            X, X[:, 0] > 0
        )
        model_onnx = to_onnx(model, (X,), target_opset=TARGET_OPSET)
        for indices in ([1], [1, 14, 3], [1, 14, 3, 12, 2]):
            with self.subTest(indices=indices):
                dump_data_and_model(
                    X[indices], model, model_onnx, basename="SklearnBaggingHardVotes", atol=1e-6
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
