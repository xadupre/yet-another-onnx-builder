import unittest

import numpy as np
import pytest

from yobx import to_onnx
from yobx.ext_test_case import ExtTestCase, requires_tensorflow


@requires_tensorflow()
class TestSktimeMLPRegressor(ExtTestCase):
    def test_predict(self):
        sktime_mlp = pytest.importorskip("sktime.regression.deep_learning.mlp")
        from onnxruntime import InferenceSession

        X = np.random.default_rng(42).normal(size=(8, 2, 5)).astype(np.float32)
        model = sktime_mlp.MLPRegressor(n_epochs=1, batch_size=8, random_state=42)
        model.fit(X, X[:, 0, 0] - X[:, 1, 0])

        artifact = to_onnx(model, (X,), target_opset=21)
        session = InferenceSession(
            artifact.proto.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        test_inputs = X[:3]
        result = session.run(None, {session.get_inputs()[0].name: test_inputs})[0]
        self.assertEqualArray(model.predict(test_inputs), result, atol=1e-5)
        self.assertEqual(result.shape, (3,))

    def test_unfitted(self):
        sktime_mlp = pytest.importorskip("sktime.regression.deep_learning.mlp")
        from sktime.exceptions import NotFittedError

        with self.assertRaises(NotFittedError):
            to_onnx(sktime_mlp.MLPRegressor(), (np.zeros((1, 2, 5), dtype=np.float32),))


if __name__ == "__main__":
    unittest.main(verbosity=2)
