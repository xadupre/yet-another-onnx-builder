import unittest
import numpy as np
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsOneClassifier
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnMulticlassConverters(ExtTestCase):
    def test_ovo_original_labels(self):
        X, y = load_iris(return_X_y=True)
        for classes in ([3, 5, 8], np.array([3, 5, 8], dtype=np.uint8), ["low", "middle", "top"]):
            with self.subTest(classes=classes):
                model = OneVsOneClassifier(LogisticRegression(max_iter=1000)).fit(
                    X, np.asarray(classes)[y]
                )
                model_onnx = to_onnx(model, (X,), target_opset=TARGET_OPSET)
                dump_data_and_model(X, model, model_onnx, basename="SklearnOvOLabels")

    def test_model_qda_label_shape(self):
        # the label is 1D, like predict
        X = np.array([[-1, -1], [-2, -1], [-3, -2], [1, 1], [2, 1], [3, 2]], dtype=np.float64)
        y = np.array([1, 1, 1, 2, 2, 2])
        X_test = np.array([[-0.8, -1], [0.8, 1], [0.1, 0.2]], dtype=np.float64)
        model = QuadraticDiscriminantAnalysis().fit(X, y)
        model_onnx = to_onnx(model, (X,), target_opset=TARGET_OPSET)
        self.assertEqual(len(model_onnx.graph.output[0].type.tensor_type.shape.dim), 1)
        dump_data_and_model(X_test, model, model_onnx, basename="SklearnQDALabel")


if __name__ == "__main__":
    unittest.main(verbosity=2)
