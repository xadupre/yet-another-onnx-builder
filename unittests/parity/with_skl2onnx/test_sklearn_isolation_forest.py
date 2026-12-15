"""Checks IsolationForest regressions from onnx/sklearn-onnx commit 2e266379."""

import unittest

import numpy as np
from sklearn.ensemble import IsolationForest

from yobx.ext_test_case import ExtTestCase
from yobx.reference import ExtendedReferenceEvaluator
from yobx.sklearn import ConvertOptions, to_onnx
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestIsolationForestParity(ExtTestCase):
    def _check(self, model, example, query, ml_opset=3, reference=False, boundary=False):
        onx = to_onnx(model, (example,), target_opset={"": TARGET_OPSET, "ai.onnx.ml": ml_opset})
        self.assertEqual(len(onx.proto.graph.output), 2)
        tree_type = "TreeEnsemble" if ml_opset == 5 else "TreeEnsembleRegressor"
        self.assertEqual(
            [n.op_type for n in onx.proto.graph.node if n.domain == "ai.onnx.ml"], [tree_type]
        )
        from yobx._onnx_shim import onnx

        onnx.checker.check_model(onx.proto)
        feed = {onx.proto.graph.input[0].name: query}
        results = [("onnxruntime", self.check_ort(onx).run(None, feed))]
        if reference:
            results.append(("reference", ExtendedReferenceEvaluator(onx).run(None, feed)))
        for backend, (label, decision) in results:
            with self.subTest(backend=backend, ml_opset=ml_opset):
                expected_label = model.predict(query)
                if boundary:
                    # Float32 tree weights and score arithmetic do not preserve
                    # the sign of decisions within rounding distance of zero.
                    safe = np.abs(model.decision_function(query)) > 1e-5
                    np.testing.assert_array_equal(label.ravel()[safe], expected_label[safe])
                else:
                    np.testing.assert_array_equal(label.ravel(), expected_label)
                np.testing.assert_allclose(
                    decision.ravel(), model.decision_function(query), rtol=0, atol=1e-5
                )
                self.assertEqual(
                    decision.dtype,
                    np.dtype(np.float32 if example.dtype.kind in "iu" else example.dtype),
                )
        return onx

    def test_single_training_sample(self):
        train = np.array([[1.0, 2.0]], dtype=np.float32)
        query = np.array([[1, 2], [100, -50], [-4, 10]], dtype=np.float32)
        model = IsolationForest(n_estimators=3, random_state=0).fit(train)
        for ml_opset in (1, 5):
            self._check(model, train, query, ml_opset, reference=True)

    def test_warm_start_changed_sample_count(self):
        train = np.array([[0.0], [1.0]], dtype=np.float32)
        query = np.array([[0], [1], [0.5], [10]], dtype=np.float32)
        for first, second in ((2, 1), (1, 2)):
            model = IsolationForest(
                n_estimators=1, max_samples=first, warm_start=True, random_state=0
            ).fit(train)
            model.set_params(n_estimators=2, max_samples=second).fit(train)
            self.assertEqual(model.estimators_[0].tree_.node_count == 1, first == 1)
            for ml_opset in (1, 5):
                with self.subTest(first=first, second=second, ml_opset=ml_opset):
                    self._check(model, train, query, ml_opset, reference=True)

    def test_negative_decision_near_zero(self):
        for train, n_estimators, seed in (
            (np.array([[0], [1], [2]], dtype=np.float32), 1, 0),
            (np.array([[0], [1], [1]], dtype=np.float32), 10, 0),
            (np.array([[0.4], [-0.3], [2.4], [-0.3], [0.1], [1.6]], dtype=np.float32), 3, 5),
        ):
            model = IsolationForest(
                n_estimators=n_estimators, contamination=1e-15, random_state=seed
            ).fit(train)
            self.assertTrue(np.any((model.decision_function(train) < 0)))
            for ml_opset in (1, 5):
                with self.subTest(n_estimators=n_estimators, ml_opset=ml_opset):
                    self._check(model, train[:1], train, ml_opset, boundary=True)

    def test_constant_data(self):
        for n_estimators, train in (
            (1, np.ones((3, 1))),
            (41, np.ones((2, 1))),
            (100, np.ones((2, 1))),
            (3, np.zeros((84, 1))),
            (41, np.zeros((84, 1))),
            (100, np.zeros((300, 2))),
        ):
            for dtype in (np.float32, np.float64):
                data = train.astype(dtype)
                model = IsolationForest(n_estimators=n_estimators, random_state=0).fit(data)
                for ml_opset in (1, 5):
                    with self.subTest(n=n_estimators, shape=data.shape, dtype=dtype, ml=ml_opset):
                        self._check(model, data[:1], data, ml_opset, boundary=True)

    def test_contamination_ties(self):
        for dtype in (np.float32, np.float64):
            for n_estimators, seed in ((1, 0), (3, 0), (10, 26), (41, 0)):
                data = (
                    np.array([[0], [1], [2]], dtype=dtype)
                    if n_estimators == 1
                    else np.random.RandomState(seed).randn(21, 2).astype(dtype)
                )
                model = IsolationForest(
                    n_estimators=n_estimators, contamination=0.5, random_state=seed
                ).fit(data)
                self.assertIn(0.0, model.decision_function(data))
                for ml_opset in (1, 5):
                    with self.subTest(dtype=dtype, trees=n_estimators, ml=ml_opset):
                        self._check(model, data[:1], data, ml_opset, boundary=True)

    @unittest.expectedFailure
    def test_unsupported_exact_boundary_label(self):
        """Documents that float32 tree accumulation cannot preserve near-zero labels."""
        train = np.array([[0], [1], [2]], dtype=np.float32)
        model = IsolationForest(n_estimators=1, contamination=1e-15, random_state=0).fit(train)
        self._check(model, train[:1], train, ml_opset=5)

    @unittest.expectedFailure
    def test_unsupported_constant_data_boundary_label(self):
        """Documents rounding-sensitive labels on constant training data."""
        train = np.zeros((84, 1), dtype=np.float32)
        model = IsolationForest(n_estimators=41, random_state=0).fit(train)
        self._check(model, train[:1], train, ml_opset=5)

    @unittest.expectedFailure
    def test_unsupported_contamination_tie_label(self):
        """Documents an exact-zero decision lost to rounded tree weights."""
        train = np.array([[0], [1], [2]], dtype=np.float64)
        model = IsolationForest(n_estimators=1, contamination=0.5, random_state=0).fit(train)
        self._check(model, train[:1], train, ml_opset=5)

    def test_tree_counts_features_and_types(self):
        rng = np.random.RandomState(0)
        for dtype in (np.float32, np.float64, np.int64):
            train = (
                rng.randint(0, 10, size=(100, 4)).astype(dtype)
                if dtype == np.int64
                else rng.randn(100, 6).astype(dtype)
            )
            query = np.vstack([train[:15], np.full((2, train.shape[1]), 20, dtype=dtype)])
            for n_estimators in (3, 50):
                for max_features in (0.5, 2):
                    model = IsolationForest(
                        n_estimators=n_estimators, max_features=max_features, random_state=0
                    ).fit(train)
                    for ml_opset in (1, 5):
                        with self.subTest(
                            dtype=dtype, trees=n_estimators, features=max_features, ml=ml_opset
                        ):
                            self._check(model, train[:1], query, ml_opset)

    def test_graph_size_does_not_scale_with_trees(self):
        train = np.random.RandomState(0).randn(100, 6).astype(np.float32)
        counts = []
        for n_estimators in (10, 300):
            model = IsolationForest(n_estimators=n_estimators, random_state=0).fit(train)
            onx = self._check(model, train[:1], train[:10], ml_opset=1)
            counts.append(len(onx.proto.graph.node))
        self.assertEqual(counts[0], counts[1])

    def test_default_and_explicit_ml_opsets(self):
        train = np.array([[-1.1, -1.2], [0.3, 0.2], [0.5, 0.4], [100, 99]], np.float32)
        model = IsolationForest(n_estimators=3, random_state=0).fit(train)
        for opset in (TARGET_OPSET, {"": TARGET_OPSET}, {"": TARGET_OPSET, "ai.onnx.ml": 1}):
            with self.subTest(opset=opset):
                onx = to_onnx(model, (train[:1],), target_opset=opset)
                self.assertEqual(len(onx.proto.graph.output), 2)
                self.assertEqual(
                    [n.op_type for n in onx.proto.graph.node if n.domain == "ai.onnx.ml"],
                    [
                        (
                            "TreeEnsemble"
                            if opset != {"": TARGET_OPSET, "ai.onnx.ml": 1}
                            else "TreeEnsembleRegressor"
                        )
                    ],
                )
                got = self.check_ort(onx).run(None, {onx.proto.graph.input[0].name: train})
                np.testing.assert_array_equal(got[0].ravel(), model.predict(train))

    def test_minimum_main_opset(self):
        """Records the current ONNX opset 12 minimum (upstream supports 7)."""
        train = np.array([[-1], [0], [1], [10]], dtype=np.float32)
        model = IsolationForest(n_estimators=3, random_state=0).fit(train)
        with self.assertRaisesRegex(ValueError, "GreaterOrEqual"):
            to_onnx(model, (train[:1],), target_opset={"": 7, "ai.onnx.ml": 1})
        onx = to_onnx(model, (train[:1],), target_opset={"": 12, "ai.onnx.ml": 1})
        got = self.check_ort(onx).run(None, {onx.proto.graph.input[0].name: train})
        np.testing.assert_array_equal(got[0].ravel(), model.predict(train))

    def test_score_samples_option_not_supported(self):
        train = np.array([[0], [1], [2]], dtype=np.float32)
        model = IsolationForest(n_estimators=3, random_state=0).fit(train)
        self.assertFalse(ConvertOptions(score_samples=True).has("score_samples", model))
        onx = to_onnx(model, (train,), convert_options=ConvertOptions(score_samples=True))
        self.assertEqual(len(onx.proto.graph.output), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
