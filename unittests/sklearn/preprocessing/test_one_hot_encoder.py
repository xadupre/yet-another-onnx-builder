"""
Unit tests for yobx.sklearn.preprocessing.OneHotEncoder converter.
"""

import unittest
import warnings
import numpy as np
from yobx.ext_test_case import ExtTestCase, requires_sklearn, requires_onnxruntime
from yobx.reference import ExtendedReferenceEvaluator


@requires_sklearn("1.4")
class TestOneHotEncoder(ExtTestCase):
    def test_opset_six_legacy_category_broadcasting(self):
        from onnx_light.onnx import checker
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        for dtype in (np.float32, np.int64):
            with self.subTest(dtype=dtype):
                x = np.array([[1], [1], [2], [3]], dtype=dtype)
                query = np.array([[3], [4], [1]], dtype=dtype)
                model = OneHotEncoder(
                    sparse_output=False, min_frequency=2, handle_unknown="infrequent_if_exist"
                ).fit(x)
                onx = to_onnx(model, (x[:1],), target_opset=6)
                checker.check_model(onx.proto)
                comparison_ops = {"Equal", "Sub", "Less"}
                comparisons = [n for n in onx.proto.graph.node if n.op_type in comparison_ops]
                self.assertTrue(comparisons)
                for node in comparisons:
                    self.assertEqual({a.name: a.i for a in node.attribute}["broadcast"], 1)
                expected = model.transform(query)
                actual = ExtendedReferenceEvaluator(onx).run(None, {"X": query})[0]
                self.assertEqualArray(expected, actual)

    def test_rejects_opset_before_six(self):
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        x = np.array([[1], [2]], dtype=np.float32)
        with self.assertRaisesRegex(NotImplementedError, "requires opset 6 or later"):
            to_onnx(OneHotEncoder().fit(x), (x,), target_opset=5)

    def test_infrequent_drop_missing_mapping(self):
        """Checks that an unavailable mapping fails with a clear error."""
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        X = np.array([[1], [1], [2], [3]], dtype=np.int64)
        enc = OneHotEncoder(min_frequency=2, drop="first").fit(X)
        del enc._default_to_infrequent_mappings
        with self.assertRaisesRegex(ValueError, "infrequent categories with drop require"):
            to_onnx(enc, (X,), target_opset=21)

    def test_one_hot_encoder_infrequent_unknown_and_drop(self):
        """Checks grouped rare categories, unknowns, and dropped encoded columns."""
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        X = np.array([[1], [1], [2], [3]], dtype=np.int64)
        query = np.array([[1], [2], [3], [4]], dtype=np.int64)
        for drop in (None, "first", "if_binary"):
            with self.subTest(drop=drop):
                enc = OneHotEncoder(
                    sparse_output=False,
                    min_frequency=2,
                    handle_unknown="infrequent_if_exist",
                    drop=drop,
                    dtype=np.float32,
                ).fit(X)
                onx = to_onnx(enc, (X,), target_opset=21)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    expected = enc.transform(query)
                self.assertEqualArray(
                    expected, ExtendedReferenceEvaluator(onx).run(None, {"X": query})[0]
                )
                self.assertEqualArray(expected, self.check_ort(onx).run(None, {"X": query})[0])

    def test_one_hot_encoder_integer_input_output_dtype(self):
        """Checks that integer inputs produce the encoder's requested output dtype."""
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        X = np.array([[1], [2], [3]], dtype=np.int64)
        query = np.array([[2], [4]], dtype=np.int64)
        for dtype in (np.float32, np.float64, np.bool_):
            with self.subTest(dtype=dtype):
                enc = OneHotEncoder(
                    sparse_output=False, handle_unknown="ignore", dtype=dtype
                ).fit(X)
                onx = to_onnx(enc, (X,), target_opset=21)
                expected = enc.transform(query)
                result = ExtendedReferenceEvaluator(onx).run(None, {"X": query})[0]
                self.assertEqual(expected.dtype, result.dtype)
                self.assertEqualArray(expected, result)

                ort_result = self.check_ort(onx).run(None, {"X": query})[0]
                self.assertEqual(expected.dtype, ort_result.dtype)
                self.assertEqualArray(expected, ort_result)

    def test_one_hot_encoder_basic(self):
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        X = np.array([[1.0, 2.0], [3.0, 4.0], [1.0, 4.0]], dtype=np.float32)
        enc = OneHotEncoder(handle_unknown="ignore")
        enc.fit(X)

        onx = to_onnx(enc, (X,), target_opset=21)

        # Check graph contains Equal and Cast nodes
        op_types = [n.op_type for n in onx.proto.graph.node]
        self.assertIn("Equal", op_types)
        self.assertIn("Cast", op_types)
        self.assertIn("Concat", op_types)

        # Check numerical output
        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X": X})[0]
        expected = enc.transform(X).toarray()
        self.assertEqualArray(expected, result, atol=1e-5)

        sess = self.check_ort(onx)
        ort_result = sess.run(None, {"X": X})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_one_hot_encoder_single_feature(self):
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        X = np.array([[1.0], [2.0], [3.0], [1.0]], dtype=np.float32)
        enc = OneHotEncoder(handle_unknown="ignore")
        enc.fit(X)

        onx = to_onnx(enc, (X,), target_opset=21)

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X": X})[0]
        expected = enc.transform(X).toarray()
        self.assertEqualArray(expected, result, atol=1e-5)

        sess = self.check_ort(onx)
        ort_result = sess.run(None, {"X": X})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_one_hot_encoder_drop_first(self):
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        X = np.array([[1.0, 2.0], [3.0, 4.0], [1.0, 4.0]], dtype=np.float32)
        enc = OneHotEncoder(drop="first", handle_unknown="ignore")
        enc.fit(X)

        onx = to_onnx(enc, (X,), target_opset=21)

        op_types = [n.op_type for n in onx.proto.graph.node]
        self.assertIn("Equal", op_types)
        self.assertIn("Cast", op_types)

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X": X})[0]
        expected = enc.transform(X).toarray()
        self.assertEqualArray(expected, result, atol=1e-5)

        sess = self.check_ort(onx)
        ort_result = sess.run(None, {"X": X})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_one_hot_encoder_drop_if_binary(self):
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        # Binary feature (2 categories) and multi-category feature
        X = np.array([[0.0, 1.0], [1.0, 2.0], [0.0, 3.0], [1.0, 1.0]], dtype=np.float32)
        enc = OneHotEncoder(drop="if_binary", handle_unknown="ignore")
        enc.fit(X)

        onx = to_onnx(enc, (X,), target_opset=21)

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X": X})[0]
        expected = enc.transform(X).toarray()
        self.assertEqualArray(expected, result, atol=1e-5)

        sess = self.check_ort(onx)
        ort_result = sess.run(None, {"X": X})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_one_hot_encoder_unknown_categories_ignored(self):
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        X_train = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        X_test = np.array([[5.0, 2.0], [1.0, 6.0]], dtype=np.float32)

        enc = OneHotEncoder(handle_unknown="ignore")
        enc.fit(X_train)

        onx = to_onnx(enc, (X_train,), target_opset=21)

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X": X_test})[0]
        expected = enc.transform(X_test).toarray()
        self.assertEqualArray(expected, result, atol=1e-5)

        sess = self.check_ort(onx)
        ort_result = sess.run(None, {"X": X_test})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_one_hot_encoder_in_pipeline(self):
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression
        from yobx.sklearn import to_onnx

        X = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        y = np.array([0, 1, 0, 1])
        pipe = Pipeline(
            [("enc", OneHotEncoder(handle_unknown="ignore")), ("clf", LogisticRegression())]
        )
        pipe.fit(X, y)

        onx = to_onnx(pipe, (X,), target_opset=21)

        op_types = [n.op_type for n in onx.proto.graph.node]
        self.assertIn("Equal", op_types)
        self.assertIn("Cast", op_types)

        ref = ExtendedReferenceEvaluator(onx)
        results = ref.run(None, {"X": X})
        label, proba = results[0], results[1]

        expected_label = pipe.predict(X)
        expected_proba = pipe.predict_proba(X)
        self.assertEqualArray(expected_label, label)
        self.assertEqualArray(expected_proba, proba, atol=1e-5)

        sess = self.check_ort(onx)
        ort_results = sess.run(None, {"X": X})
        self.assertEqualArray(expected_label, ort_results[0])
        self.assertEqualArray(expected_proba, ort_results[1], atol=1e-5)

    @requires_onnxruntime()
    def test_one_hot_encoder_string_input(self):
        """OneHotEncoder with string categorical input (dtype=object)."""
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        X = np.array([["a", "x"], ["b", "y"], ["c", "x"], ["a", "z"], ["b", "y"]], dtype=object)
        enc = OneHotEncoder(sparse_output=False)
        enc.fit(X)

        onx = to_onnx(enc, (X,), target_opset=21)
        expected = enc.transform(X)

        sess = self.check_ort(onx)
        ort_result = sess.run(None, {"X": X})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    @requires_onnxruntime()
    def test_one_hot_encoder_string_input_float32(self):
        """OneHotEncoder with string input and explicit float32 output dtype."""
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        X = np.array([["a", "x"], ["b", "y"], ["c", "x"], ["a", "z"], ["b", "y"]], dtype=object)
        enc = OneHotEncoder(sparse_output=False, dtype=np.float32)
        enc.fit(X)

        onx = to_onnx(enc, (X,), target_opset=21)
        expected = enc.transform(X)

        sess = self.check_ort(onx)
        ort_result = sess.run(None, {"X": X})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    @requires_onnxruntime()
    def test_one_hot_encoder_string_single_feature(self):
        """OneHotEncoder with a single string feature column."""
        from sklearn.preprocessing import OneHotEncoder
        from yobx.sklearn import to_onnx

        X = np.array([["apple"], ["banana"], ["cherry"], ["apple"], ["banana"]], dtype=object)
        enc = OneHotEncoder(sparse_output=False)
        enc.fit(X)

        onx = to_onnx(enc, (X,), target_opset=21)
        expected = enc.transform(X)

        sess = self.check_ort(onx)
        ort_result = sess.run(None, {"X": X})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
