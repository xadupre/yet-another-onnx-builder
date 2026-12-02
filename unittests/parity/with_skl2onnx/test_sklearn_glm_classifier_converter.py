import unittest
import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier, SGDOneClassSVM
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnGLMClassifierConverters(ExtTestCase):
    def test_model_logistic_regression_int64_labels(self):
        for dtype in [np.float64]:
            X = np.array([[-2.0], [-1.0], [1.0], [2.0]], dtype=dtype)
            for labels in [
                (0, 1),
                (2**31, 2**31 + 1),
                (-(2**31) - 2, -(2**31) - 1),
                (2**53, 2**53 + 1),
                (-(2**53) - 1, -(2**53)),
                (-(2**63), 2**63 - 1),
                (2**63 - 2, 2**63 - 1),
            ]:
                with self.subTest(dtype=dtype, labels=labels):
                    y = np.repeat(np.array(labels, dtype=np.int64), 2)
                    model = LogisticRegression().fit(X, y)
                    np.testing.assert_array_equal(model.predict(X), y)
                    model_onnx = to_onnx(model, (X,), target_opset=TARGET_OPSET)
                    dump_data_and_model(X, model, model_onnx, basename="SklearnLRInt64Labels")

    def test_model_sgd_multi_class_modified_huber_label(self):
        # Rows whose scores are all below -1 get the same clipped probability
        # for every class: the label must follow the decision function.
        rng = np.random.RandomState(0)
        X = rng.randn(60, 4)
        y = (X[:, 0] + X[:, 1] > 0).astype(int) + (X[:, 2] > 0.5)
        model = SGDClassifier(loss="modified_huber", random_state=0).fit(X, y)
        proba = model.predict_proba(X)
        self.assertTrue((proba.max(axis=1) == proba.min(axis=1)).any())
        model_onnx = to_onnx(model, (X,), target_opset=TARGET_OPSET)
        dump_data_and_model(X, model, model_onnx, basename="SklearnSGDModifiedHuber")

    def test_sgd_oneclass_svm_zero_score_is_an_inlier(self):
        train = np.array([[0.25], [0.5], [1.0], [2.0], [4.0]], dtype=np.float32)
        model = SGDOneClassSVM(fit_intercept=False, random_state=19).fit(train)
        data = np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)
        self.assertEqual(model.decision_function(data)[1], 0)
        model_onnx = to_onnx(model, (data,), target_opset=TARGET_OPSET)
        dump_data_and_model(data, model, model_onnx, basename="SklearnSGDOneClassSVMZeroScore")


if __name__ == "__main__":
    unittest.main(verbosity=2)
