"""
Unit tests for the FrozenEstimator converter.
"""

import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from yobx.ext_test_case import ExtTestCase, requires_sklearn
from yobx.reference import ExtendedReferenceEvaluator
from yobx.sklearn import to_onnx


@requires_sklearn("1.6")
class TestSklearnFrozenEstimator(ExtTestCase):
    def test_frozen_classifier_pipeline(self):
        from sklearn.frozen import FrozenEstimator

        rng = np.random.default_rng(0)
        X = rng.standard_normal((30, 3)).astype(np.float32)
        y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
        model = FrozenEstimator(make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y))
        onx = to_onnx(model, (X,))
        for runtime in [ExtendedReferenceEvaluator(onx), self.check_ort(onx)]:
            label, proba = runtime.run(None, {"X": X})
            self.assertEqualArray(model.predict(X), label)
            self.assertEqualArray(model.predict_proba(X).astype(np.float32), proba, atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
