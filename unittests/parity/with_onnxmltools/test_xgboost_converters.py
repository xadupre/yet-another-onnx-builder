import unittest
import numpy as np
from yobx.ext_test_case import ExtTestCase, has_onnxruntime, requires_sklearn, requires_xgboost
from yobx.reference import ExtendedReferenceEvaluator
from yobx.sklearn import to_onnx

TARGET_OPSET = 21


@requires_sklearn("1.4")
@requires_xgboost("3.0")
class TestXGBoostOnnxmltoolsParity(ExtTestCase):
    """Checks the onnxmltools xgboost regressions merged in December 2026."""

    def _run(self, onx, x):
        results = [("onnx-light", ExtendedReferenceEvaluator(onx).run(None, {"X": x}))]
        if has_onnxruntime():
            results.append(("onnxruntime", self.check_ort(onx).run(None, {"X": x})))
        return results

    def test_xgb_early_stopping_num_parallel_tree(self):
        # onnx/onnxmltools#824
        from xgboost import XGBClassifier, XGBRegressor

        rng = np.random.RandomState(0)
        x = rng.randn(500, 5).astype(np.float32)
        params = {
            "n_estimators": 100,
            "num_parallel_tree": 3,
            "max_depth": 3,
            "learning_rate": 0.5,
            "early_stopping_rounds": 5,
        }
        cases = [
            ("regressor", XGBRegressor(**params), x[:, 0] * 2 + x[:, 1] ** 2),
            ("binary", XGBClassifier(**params), (x[:, 0] > 0).astype(np.int64)),
        ]
        for name, model, y in cases:
            model.fit(x[:400], y[:400], eval_set=[(x[400:], y[400:])], verbose=False)
            self.assertLess(model.best_iteration + 1, params["n_estimators"])
            onx = to_onnx(model, (x,), target_opset=TARGET_OPSET)
            for backend, got in self._run(onx, x):
                with self.subTest(model=name, backend=backend):
                    if name == "regressor":
                        np.testing.assert_allclose(
                            model.predict(x), got[0].ravel(), atol=1e-4, rtol=1e-4
                        )
                    else:
                        np.testing.assert_allclose(model.predict_proba(x), got[1], atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
