import unittest
import numpy as np
import onnxruntime
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsOneClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from yobx.ext_test_case import ExtTestCase
from yobx.reference import ExtendedReferenceEvaluator
from yobx.sklearn import ConvertOptions, to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnMulticlassConverters(ExtTestCase):
    def _check_ovo_scores(self, model, X):
        model_onnx = to_onnx(
            model,
            (X[:1],),
            target_opset=TARGET_OPSET,
            convert_options=ConvertOptions(decision_function=True),
        )
        feeds = {model_onnx.graph.input[0].name: X}
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = onnxruntime.InferenceSession(
            model_onnx.SerializeToString(),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        for backend, results in (
            ("onnx-light", ExtendedReferenceEvaluator(model_onnx).run(None, feeds)),
            ("onnxruntime", session.run(None, feeds)),
        ):
            with self.subTest(backend=backend):
                np.testing.assert_array_equal(results[0], model.predict(X))
                np.testing.assert_allclose(results[1], model.decision_function(X), atol=1e-5)

    def test_ovo_original_labels(self):
        # onnx/sklearn-onnx#1328
        X, y = load_iris(return_X_y=True)
        X = X.astype(np.float32)
        for classes in ([3, 5, 8], np.array([3, 5, 8], dtype=np.uint8), ["low", "middle", "top"]):
            with self.subTest(classes=classes):
                model = OneVsOneClassifier(LogisticRegression(max_iter=1000)).fit(
                    X, np.asarray(classes)[y]
                )
                self._check_ovo_scores(model, X)

    def test_ovo_binary_scores(self):
        X, y = load_iris(return_X_y=True)
        X = X.astype(np.float32)
        for base in (LogisticRegression(max_iter=1000), DecisionTreeClassifier(max_depth=3)):
            with self.subTest(base=type(base).__name__):
                model = OneVsOneClassifier(base).fit(X[y < 2], y[y < 2])
                self._check_ovo_scores(model, X)

    def test_ovo_integer_features_preserve_precision(self):
        X = (2**24 + np.arange(12, dtype=np.int64)).reshape(-1, 1)
        y = np.repeat([10, 20, 30], 4)
        model = OneVsOneClassifier(make_pipeline(StandardScaler(), LogisticRegression())).fit(
            X, y
        )
        self._check_ovo_scores(model, X)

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
