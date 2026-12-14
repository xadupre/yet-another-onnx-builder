"""
Unit tests for yobx.sklearn.preprocessing.OrdinalEncoder converter.
"""

import unittest
import numpy as np
from yobx.ext_test_case import ExtTestCase, requires_sklearn, requires_onnxruntime
from yobx.reference import ExtendedReferenceEvaluator


@requires_sklearn("1.4")
class TestOrdinalEncoder(ExtTestCase):
    def _make_data(self, dtype=np.float32):
        X = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [1.0, 2.0], [2.0, 1.0]], dtype=dtype)
        return X

    def _run_test(self, enc, X_train, X_test, dtype):
        from yobx.sklearn import to_onnx

        onx = to_onnx(enc, (X_train,), target_opset=21)

        expected = enc.transform(X_test).astype(dtype)

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X": X_test})[0]
        self.assertEqualArray(expected, result, atol=1e-6)

        sess = self.check_ort(onx)
        ort_result = sess.run(None, {"X": X_test})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    def test_ordinal_encoder_float32(self):
        """Basic multi-feature ordinal encoding with float32 inputs."""
        from sklearn.preprocessing import OrdinalEncoder

        X = self._make_data(np.float32)
        enc = OrdinalEncoder()
        enc.fit(X)
        self._run_test(enc, X, X, np.float32)

    def test_ordinal_encoder_float64(self):
        """Basic multi-feature ordinal encoding with float64 inputs."""
        from sklearn.preprocessing import OrdinalEncoder

        X = self._make_data(np.float64)
        enc = OrdinalEncoder()
        enc.fit(X)
        self._run_test(enc, X, X, np.float64)

    def test_ordinal_encoder_single_feature_float32(self):
        """Single feature with float32."""
        from sklearn.preprocessing import OrdinalEncoder

        X = np.array([[1.0], [2.0], [3.0], [1.0]], dtype=np.float32)
        enc = OrdinalEncoder()
        enc.fit(X)
        self._run_test(enc, X, X, np.float32)

    def test_ordinal_encoder_single_feature_float64(self):
        """Single feature with float64."""
        from sklearn.preprocessing import OrdinalEncoder

        X = np.array([[1.0], [2.0], [3.0], [1.0]], dtype=np.float64)
        enc = OrdinalEncoder()
        enc.fit(X)
        self._run_test(enc, X, X, np.float64)

    def test_ordinal_encoder_unknown_use_encoded_value_float32(self):
        """Unknown categories mapped to unknown_value=-1 with float32."""
        from sklearn.preprocessing import OrdinalEncoder

        X_train = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, 0.0]], dtype=np.float32)
        X_test = np.array([[1.0, 0.0], [99.0, 1.0], [2.0, 99.0]], dtype=np.float32)

        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        enc.fit(X_train)
        self._run_test(enc, X_train, X_test, np.float32)

    def test_ordinal_encoder_unknown_use_encoded_value_float64(self):
        """Unknown categories mapped to unknown_value=-1 with float64."""
        from sklearn.preprocessing import OrdinalEncoder

        X_train = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, 0.0]], dtype=np.float64)
        X_test = np.array([[1.0, 0.0], [99.0, 1.0], [2.0, 99.0]], dtype=np.float64)

        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        enc.fit(X_train)
        self._run_test(enc, X_train, X_test, np.float64)

    def test_ordinal_encoder_boolean_with_nan_unknown(self):
        from sklearn.preprocessing import OrdinalEncoder

        train = np.array([[True, True], [False, True]])
        query = np.array([[True, False], [False, True]])
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan).fit(train)
        self._run_test(enc, train, query, np.float64)

    def test_ordinal_encoder_graph_contains_equal_argmax(self):
        """Check graph structure: Equal and ArgMax nodes must appear."""
        from sklearn.preprocessing import OrdinalEncoder
        from yobx.sklearn import to_onnx

        X = self._make_data(np.float32)
        enc = OrdinalEncoder()
        enc.fit(X)

        onx = to_onnx(enc, (X,), target_opset=21)
        op_types = [n.op_type for n in onx.proto.graph.node]
        self.assertIn("Equal", op_types)
        self.assertTrue(any(op_type in {"ArgMax", "TopK"} for op_type in op_types))
        self.assertIn("Concat", op_types)

    def test_ordinal_encoder_in_pipeline(self):
        """OrdinalEncoder in a sklearn Pipeline followed by LinearRegression."""
        from sklearn.preprocessing import OrdinalEncoder
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LinearRegression
        from yobx.sklearn import to_onnx

        X = self._make_data(np.float32)
        y = np.array([1.0, 2.0, 3.0, 1.0, 2.0], dtype=np.float32)
        pipe = Pipeline([("enc", OrdinalEncoder()), ("reg", LinearRegression())])
        pipe.fit(X, y)

        onx = to_onnx(pipe, (X,), target_opset=21)
        sess = self.check_ort(onx)
        ort_result = sess.run(None, {"X": X})[0]

        expected = pipe.predict(X).astype(np.float32).reshape(-1, 1)
        self.assertEqualArray(expected, ort_result, atol=1e-4)

    @requires_onnxruntime()
    def test_ordinal_encoder_string_input(self):
        """OrdinalEncoder with string categorical input (dtype=object)."""
        from sklearn.preprocessing import OrdinalEncoder
        from yobx.sklearn import to_onnx

        X_train = np.array([["a", "x"], ["b", "y"], ["c", "x"], ["a", "z"]], dtype=object)
        X_test = np.array([["a", "x"], ["b", "z"], ["c", "y"]], dtype=object)
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        enc.fit(X_train)

        onx = to_onnx(enc, (X_train,), target_opset=21)
        expected = enc.transform(X_test)

        sess = self.check_ort(onx)
        ort_result = sess.run(None, {"X": X_test})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    @requires_onnxruntime()
    def test_ordinal_encoder_string_single_feature(self):
        """OrdinalEncoder with a single string feature column."""
        from sklearn.preprocessing import OrdinalEncoder
        from yobx.sklearn import to_onnx

        X = np.array([["apple"], ["banana"], ["cherry"], ["apple"], ["banana"]], dtype=object)
        enc = OrdinalEncoder()
        enc.fit(X)

        onx = to_onnx(enc, (X,), target_opset=21)
        expected = enc.transform(X)

        sess = self.check_ort(onx)
        ort_result = sess.run(None, {"X": X})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
