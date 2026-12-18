import unittest
from importlib.util import find_spec

import numpy as np

from yobx import to_onnx
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx as sklearn_to_onnx


@unittest.skipUnless(find_spec("sktime"), "sktime is not installed")
class TestSktimeTimeSeriesForestRegressor(ExtTestCase):
    def test_predict(self):
        from sktime.regression.interval_based import TimeSeriesForestRegressor

        rng = np.random.default_rng(42)
        for dtype, opset, n_estimators in (
            (np.float32, 21, 5),
            (np.float64, 18, 5),
            (np.int64, 21, 1),
        ):
            with self.subTest(dtype=dtype, opset=opset):
                X = (rng.normal(size=(30, 1, 16)) * 10).astype(dtype)
                y = rng.normal(size=len(X))
                model = TimeSeriesForestRegressor(n_estimators=n_estimators, random_state=42).fit(
                    X, y
                )
                export = sklearn_to_onnx if opset == 18 else to_onnx
                artifact = export(model, (X,), input_names=["series"], target_opset=opset)
                session = self.check_ort(artifact)
                test_inputs = (rng.normal(size=(7, 1, 16)) * 10).astype(dtype)
                expected = model.predict(test_inputs)
                (actual,) = session.run(None, {"series": test_inputs})
                self.assertGreater(np.ptp(expected), 0)
                self.assertEqualArray(expected, actual, atol=1e-6)

    def test_unfitted(self):
        from sktime.exceptions import NotFittedError
        from sktime.regression.interval_based import TimeSeriesForestRegressor

        with self.assertRaises(NotFittedError):
            to_onnx(TimeSeriesForestRegressor(), (np.zeros((1, 1, 16)),))

    def test_wrong_series_length(self):
        from sktime.regression.interval_based import TimeSeriesForestRegressor

        X = np.zeros((3, 1, 16), dtype=np.float32)
        model = TimeSeriesForestRegressor(n_estimators=1).fit(X, np.arange(len(X)))
        with self.assertRaisesRegex(ValueError, "expects input shape"):
            to_onnx(model, (X[:, :, :-1],))


if __name__ == "__main__":
    unittest.main(verbosity=2)
