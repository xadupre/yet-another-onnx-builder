import unittest

import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import GaussianRandomProjection
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

from yobx.ext_test_case import ExtTestCase, requires_sklearn
from yobx.reference import ExtendedReferenceEvaluator
from yobx.sklearn import to_onnx
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnDecember15(ExtTestCase):
    """Checks newly added sklearn-onnx converter regressions from December 15, 2026."""

    def _check_transform(self, model, train, query, target_opset=TARGET_OPSET):
        onx = to_onnx(model, (train[:1],), target_opset=target_opset)
        expected = model.transform(query)
        if hasattr(expected, "toarray"):
            expected = expected.toarray()
        feeds = {onx.graph.input[0].name: query}
        actual = ExtendedReferenceEvaluator(onx).run(None, feeds)[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        session = self.check_ort(onx)
        np.testing.assert_allclose(session.run(None, feeds)[0], expected, rtol=1e-5, atol=1e-6)
        return onx

    def _check_classifier(self, model, train, query, target_opset=TARGET_OPSET):
        onx = to_onnx(model, (train[:1],), target_opset=target_opset)
        feeds = {onx.graph.input[0].name: query}
        results = [ExtendedReferenceEvaluator(onx).run(None, feeds)]
        results.append(self.check_ort(onx).run(None, feeds))
        for actual in results:
            np.testing.assert_array_equal(actual[0].ravel(), model.predict(query))
            if len(actual) > 1:
                np.testing.assert_allclose(
                    actual[1], model.predict_proba(query), rtol=1e-5, atol=1e-6, equal_nan=True
                )
        return onx

    def test_sublinear_tf_old_opsets(self):
        # onnx/sklearn-onnx#1354
        x = np.array([[0, 1, 3], [0.25, 0, 0]], dtype=np.float32)
        model = TfidfTransformer(norm=None, use_idf=False, sublinear_tf=True).fit(x)
        for opset in (7, 8, TARGET_OPSET):
            with self.subTest(opset=opset):
                self._check_transform(model, x, x, target_opset=opset)

    def test_gaussian_random_projection_integer(self):
        # onnx/sklearn-onnx#1353
        from sklearn.pipeline import make_pipeline

        for dtype in (np.int32, np.int64):
            x = np.array([[1, 2, 0], [3, 0, -2], [0, 4, 5]], dtype=dtype)
            for chained in (False, True):
                with self.subTest(dtype=dtype, chained=chained):
                    first = GaussianRandomProjection(n_components=2, random_state=42)
                    model = (
                        make_pipeline(
                            first, GaussianRandomProjection(n_components=1, random_state=43)
                        )
                        if chained
                        else first
                    ).fit(x)
                    self._check_transform(model, x, x)

    def test_multiclass_log_loss_saturated_probabilities(self):
        # onnx/sklearn-onnx#1352
        x = np.arange(6, dtype=np.float32).reshape(-1, 1)
        model = SGDClassifier(loss="log_loss", random_state=0).fit(x, [0, 0, 1, 1, 2, 2])
        model.coef_[:] = [[1], [2], [-1]]
        model.intercept_[:] = 0
        self._check_classifier(model, x, np.array([[20], [1]], dtype=np.float32))

    def test_hard_vote_uses_member_prediction(self):
        # onnx/sklearn-onnx#1351
        x = np.arange(6, dtype=np.float32).reshape(-1, 1)
        model = VotingClassifier(
            [("sgd", SGDClassifier(loss="modified_huber", random_state=0))],
            voting="hard",
            flatten_transform=False,
        ).fit(x, [10, 10, 20, 20, 30, 30])
        model.estimators_[0].coef_[:] = [[1], [2], [-1]]
        model.estimators_[0].intercept_[:] = 0
        query = np.array([[1], [-1]], dtype=np.float32)
        np.testing.assert_array_equal(model.transform(query), [[1], [2]])
        self._check_classifier(model, x, query)

    def test_ovr_probability_ties(self):
        # onnx/sklearn-onnx#1349
        x = np.array([[0], [0], [1], [1]], dtype=np.float32)
        for labels in ([10, 20, 30, 30], [20, 30, 10, 10], [10, 20, 20, 20]):
            model = OneVsRestClassifier(DecisionTreeClassifier(random_state=0)).fit(x, labels)
            for opset in (11, TARGET_OPSET):
                with self.subTest(labels=labels, opset=opset):
                    self._check_classifier(model, x, x, target_opset=opset)

    def test_ovr_zero_probability_rows(self):
        # onnx/sklearn-onnx#1349
        x = np.eye(3, dtype=np.float32)
        model = OneVsRestClassifier(DecisionTreeClassifier(random_state=0)).fit(x, [10, 20, 30])
        query = np.vstack([x, np.zeros((1, 3), dtype=np.float32)])
        self._check_classifier(model, x, query, target_opset=22)

    @requires_sklearn("1.5")
    def test_exported_decision_threshold(self):
        # onnx/sklearn-onnx#1350
        from sklearn.model_selection import FixedThresholdClassifier

        x = np.linspace(-2, 2, 41, dtype=np.float32).reshape(-1, 1)
        y = (x[:, 0] > 0).astype(np.int64)
        for base in (
            LogisticRegression(),
            make_pipeline(StandardScaler(), LogisticRegression()),
            LinearSVC(),
            SVC(),
            SVC(probability=True, random_state=0),
        ):
            for pos_label in (0, 1):
                with self.subTest(base=type(base).__name__, pos_label=pos_label):
                    model = FixedThresholdClassifier(
                        base,
                        threshold=0.5,
                        response_method="decision_function",
                        pos_label=pos_label,
                    ).fit(x, y)
                    self._check_classifier(model, x, x)

    @requires_sklearn("1.5")
    def test_decision_threshold_score_types(self):
        # onnx/sklearn-onnx#1350
        from sklearn.model_selection import FixedThresholdClassifier

        for base, dtype in (
            (LogisticRegression(), np.float64),
            (GradientBoostingClassifier(loss="exponential", random_state=0), np.float32),
        ):
            with self.subTest(base=type(base).__name__):
                x = np.linspace(-2, 2, 40, dtype=dtype).reshape(-1, 1)
                y = (x[:, 0] > 0).astype(np.int64)
                model = FixedThresholdClassifier(
                    base, threshold=0.0, response_method="decision_function"
                ).fit(x, y)
                self._check_classifier(model, x, x)


if __name__ == "__main__":
    unittest.main(verbosity=2)
