import subprocess
import sys
import textwrap
import unittest
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class MyPipeline(Pipeline):
    pass


class TestSklearnIssues2026(ExtTestCase):
    def test_issue_1248_pipeline_subclass(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((50, 4))
        y = rng.integers(0, 2, 50)
        pipe = MyPipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])
        pipe.fit(X, y)
        model_onnx = to_onnx(pipe, (X,), target_opset=TARGET_OPSET)
        dump_data_and_model(X, pipe, model_onnx, basename="SklearnPipelineSubclass")

    def test_pipeline_opset_26(self):
        data = np.array([[0, 0], [1, 1]], dtype=np.float32)
        model = Pipeline([("scaler", StandardScaler())]).fit(data)
        model_onnx = to_onnx(model, (data,), target_opset=26)
        self.assertEqual(
            next(op.version for op in model_onnx.opset_import if op.domain == ""), 26
        )
        dump_data_and_model(data, model, model_onnx, basename="SklearnPipelineOpset26")

    def test_import_without_passive_aggressive(self):
        # scikit-learn 1.10 removed PassiveAggressiveClassifier and
        # PassiveAggressiveRegressor, yobx must still import and convert.
        code = textwrap.dedent("""
            import numpy as np
            import sklearn.linear_model as lm

            for name in ("PassiveAggressiveClassifier", "PassiveAggressiveRegressor"):
                if hasattr(lm, name):
                    delattr(lm, name)

            from sklearn.linear_model import LogisticRegression
            from yobx.sklearn import to_onnx

            X = np.array([[0, 1], [1, 0], [0.5, 0.5]], dtype=np.float32)
            y = np.array([1, 0, 1], dtype=np.int64)
            to_onnx(LogisticRegression().fit(X, y), (X,))
            """)
        res = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
