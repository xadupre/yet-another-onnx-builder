"""
Unit tests for the TunedThresholdClassifierCV converter.
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from yobx.ext_test_case import ExtTestCase, requires_sklearn
from yobx.reference import ExtendedReferenceEvaluator
from yobx.sklearn import to_onnx


class TestModelSelectionRegistration(unittest.TestCase):
    def test_optional_imports_are_independent(self):
        source = (
            Path(__file__).resolve().parents[3] / "yobx/sklearn/model_selection/__init__.py"
        ).read_text(encoding="utf-8")
        modules = ("tuned_threshold_classifier_cv", "fixed_threshold_classifier")
        for failing in modules:
            with self.subTest(failing=failing), tempfile.TemporaryDirectory() as directory:
                package = Path(directory) / "test_model_selection"
                package.mkdir()
                (package / "__init__.py").write_text(source, encoding="utf-8")
                for module in ("grid_search", "halving_search", "random_search", *modules):
                    content = "raise ImportError('unavailable')\n" if module == failing else ""
                    (package / f"{module}.py").write_text(content, encoding="utf-8")
                successful = next(module for module in modules if module != failing)
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import sys, test_model_selection as p; p.register(); "
                            f"assert 'test_model_selection.{successful}' in sys.modules"
                        ),
                    ],
                    cwd=directory,
                    check=True,
                )


@requires_sklearn("1.5")
class TestSklearnTunedThresholdClassifierCV(ExtTestCase):

    _X, _y = make_classification(n_samples=200, n_features=4, random_state=0)
    _X = _X.astype(np.float32)

    def _check_classifier(self, clf, X, dtypes=(np.float32, np.float64), atol=1e-5):
        """Convert, run, and compare classifier outputs."""
        for dtype in dtypes:
            Xd = X.astype(dtype)
            onx = to_onnx(clf, (Xd,), target_opset=21)

            output_names = [o.name for o in onx.proto.graph.output]
            self.assertEqual(len(output_names), 2, f"Expected 2 outputs, got {output_names}")

            ref = ExtendedReferenceEvaluator(onx)
            results = ref.run(None, {"X": Xd})
            label, proba = results[0], results[1]

            expected_label = clf.predict(Xd)
            expected_proba = clf.predict_proba(Xd).astype(dtype)

            self.assertEqualArray(expected_label, label)
            self.assertEqualArray(expected_proba, proba, atol=atol)

            sess = self.check_ort(onx)
            ort_results = sess.run(None, {"X": Xd})
            self.assertEqualArray(expected_label, ort_results[0])
            self.assertEqualArray(expected_proba, ort_results[1], atol=atol)

    def test_prefit_logistic_regression(self):
        """TunedThresholdClassifierCV with cv='prefit' wrapping LogisticRegression."""
        from sklearn.model_selection import TunedThresholdClassifierCV

        base = LogisticRegression(solver="lbfgs").fit(self._X, self._y)
        clf = TunedThresholdClassifierCV(base, cv="prefit", refit=False)
        clf.fit(self._X, self._y)
        self._check_classifier(clf, self._X)

    def test_cv_logistic_regression(self):
        """TunedThresholdClassifierCV with default CV wrapping LogisticRegression."""
        from sklearn.model_selection import TunedThresholdClassifierCV

        clf = TunedThresholdClassifierCV(LogisticRegression(solver="lbfgs"))
        clf.fit(self._X, self._y)
        self._check_classifier(clf, self._X)

    def test_in_pipeline(self):
        """TunedThresholdClassifierCV used inside a Pipeline."""
        # Fit the inner estimator first (needed for cv='prefit').
        from sklearn.model_selection import TunedThresholdClassifierCV

        base_pipe = Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(solver="lbfgs"))]
        ).fit(self._X, self._y)
        clf = Pipeline(
            [
                ("scaler", base_pipe.named_steps["scaler"]),
                (
                    "clf",
                    TunedThresholdClassifierCV(
                        base_pipe.named_steps["clf"], cv="prefit", refit=False
                    ),
                ),
            ]
        )
        clf.fit(self._X, self._y)
        self._check_classifier(clf, self._X)

    def test_float64_input(self):
        """Converter works with float64 inputs."""
        from sklearn.model_selection import TunedThresholdClassifierCV

        X64 = self._X.astype(np.float64)
        base = LogisticRegression(solver="lbfgs").fit(X64, self._y)
        clf = TunedThresholdClassifierCV(base, cv="prefit", refit=False)
        clf.fit(X64, self._y)
        self._check_classifier(clf, X64, dtypes=(np.float64,))


@requires_sklearn("1.5")
class TestSklearnFixedThresholdClassifier(ExtTestCase):
    @requires_sklearn("1.6")
    def test_prefit_estimator_without_fitting_wrapper(self):
        from sklearn.model_selection import FixedThresholdClassifier

        x = np.linspace(-2, 2, 41, dtype=np.float64).reshape(-1, 1)
        base = LogisticRegression().fit(x, (x[:, 0] > 0).astype(np.int64))
        model = FixedThresholdClassifier(base, threshold=0.7)
        onx = to_onnx(model, (x[:1],), target_opset=21)
        for actual in (
            ExtendedReferenceEvaluator(onx).run(None, {"X": x}),
            self.check_ort(onx).run(None, {"X": x}),
        ):
            self.assertEqualArray(model.predict(x), actual[0])
            self.assertEqualArray(model.predict_proba(x), actual[1], atol=1e-10)

    def test_integer_input_decision_threshold(self):
        from sklearn.model_selection import FixedThresholdClassifier

        x = np.arange(-12, 13, dtype=np.int64).reshape(-1, 1)
        model = FixedThresholdClassifier(
            LinearSVC(random_state=0), threshold=0.5, response_method="decision_function"
        ).fit(x, (x[:, 0] > 0).astype(np.int64))
        onx = to_onnx(model, (x[:1],), target_opset=21)
        expected = model.predict(x)
        self.assertEqualArray(expected, ExtendedReferenceEvaluator(onx).run(None, {"X": x})[0])
        self.assertEqualArray(expected, self.check_ort(onx).run(None, {"X": x})[0])

    def test_decision_only_unregistered_estimator(self):
        from sklearn.model_selection import FixedThresholdClassifier

        class CustomLinearSVC(LinearSVC):
            pass

        x = np.linspace(-2, 2, 41, dtype=np.float32).reshape(-1, 1)
        model = FixedThresholdClassifier(
            CustomLinearSVC(), response_method="decision_function"
        ).fit(x, (x[:, 0] > 0).astype(np.int64))
        onx = to_onnx(model, (x[:1],), target_opset=21)
        self.assertEqual(len(onx.proto.graph.output), 1)
        self.assertEqualArray(
            model.predict(x), ExtendedReferenceEvaluator(onx).run(None, {"X": x})[0]
        )
        self.assertEqualArray(model.predict(x), self.check_ort(onx).run(None, {"X": x})[0])

    def test_auto_probability_threshold(self):
        from sklearn.model_selection import FixedThresholdClassifier

        x = np.linspace(-2, 2, 41, dtype=np.float64).reshape(-1, 1)
        model = FixedThresholdClassifier(LogisticRegression(), threshold=0.7, pos_label=0).fit(
            x, (x[:, 0] > 0).astype(np.int64)
        )
        onx = to_onnx(model, (x[:1],), target_opset=21)
        for actual in (
            ExtendedReferenceEvaluator(onx).run(None, {"X": x}),
            self.check_ort(onx).run(None, {"X": x}),
        ):
            self.assertEqualArray(model.predict(x), actual[0])
            self.assertEqualArray(model.predict_proba(x), actual[1], atol=1e-10)

    def test_explicit_decision_threshold_and_positive_label(self):
        from sklearn.model_selection import FixedThresholdClassifier

        x = np.linspace(-2, 2, 41, dtype=np.float32).reshape(-1, 1)
        y = (x[:, 0] > 0).astype(np.int64)
        for base in (LogisticRegression(), LinearSVC()):
            for pos_label in (0, 1):
                with self.subTest(base=type(base).__name__, pos_label=pos_label):
                    model = FixedThresholdClassifier(
                        base,
                        threshold=0.5,
                        response_method="decision_function",
                        pos_label=pos_label,
                    ).fit(x, y)
                    onx = to_onnx(model, (x[:1],), target_opset=21)
                    for actual in (
                        ExtendedReferenceEvaluator(onx).run(None, {"X": x}),
                        self.check_ort(onx).run(None, {"X": x}),
                    ):
                        self.assertEqualArray(model.predict(x), actual[0])
                        if len(actual) > 1:
                            self.assertEqualArray(
                                model.predict_proba(x).astype(actual[1].dtype),
                                actual[1],
                                atol=1e-5,
                            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
