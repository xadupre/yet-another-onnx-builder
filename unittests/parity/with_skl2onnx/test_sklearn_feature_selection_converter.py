import unittest
import numpy as np
from sklearn.feature_selection import VarianceThreshold
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnFeatureSelectionConverters(ExtTestCase):
    def test_variance_threshold_first_feature_only(self):
        # skl2onnx#1325
        X = np.array([[1, 0], [2, 0], [3, 0]], dtype=np.float32)
        model = VarianceThreshold().fit(X)
        model_onnx = to_onnx(model, (X,), target_opset=TARGET_OPSET)
        dump_data_and_model(X, model, model_onnx, basename="SklearnSelectFirstFeature")

    def test_variance_threshold_boolean(self):
        # onnx/sklearn-onnx#1357
        train = np.array([[False, True, True], [True, True, False], [False, True, False]])
        query = np.array([[True, False, True], [False, False, False]])
        model = VarianceThreshold().fit(train)
        model_onnx = to_onnx(model, (train[:1],), target_opset=TARGET_OPSET)
        dump_data_and_model(query, model, model_onnx, basename="SklearnSelectBoolean", atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
