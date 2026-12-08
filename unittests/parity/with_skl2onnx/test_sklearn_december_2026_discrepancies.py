import unittest

import numpy as np
from sklearn.preprocessing import KBinsDiscretizer, Normalizer
from sklearn.tree import DecisionTreeClassifier

from yobx.ext_test_case import ExtTestCase
from yobx.reference import ExtendedReferenceEvaluator
from yobx.sklearn import to_onnx
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnDecember2026Discrepancies(ExtTestCase):
    """Checks sklearn parity with the native evaluator, without ONNX Runtime."""

    def _run_model(self, estimator, example, query, target_opset=TARGET_OPSET):
        graph = to_onnx(estimator, (example,), target_opset=target_opset)
        outputs = ExtendedReferenceEvaluator(graph).run(
            None, {graph.graph.input[0].name: query}
        )
        return outputs

    def test_kbins_values_next_to_double_edge(self):
        train = np.array([[0], [1], [2]], dtype=np.float64)
        query = np.array([[np.nextafter(1.0, 0.0)], [1.0]], dtype=np.float64)
        model = KBinsDiscretizer(n_bins=2, strategy="uniform", encode="ordinal").fit(train)

        actual = self._run_model(model, train[:1], query)[0]

        self.assertEqual(actual.dtype, model.transform(query).dtype)
        np.testing.assert_array_equal(actual, model.transform(query))

    def test_multioutput_tree_predictions_at_float32_boundary(self):
        upper = np.float32(4)
        lower = np.nextafter(upper, np.float32(0))
        train = np.array([[lower], [upper]], dtype=np.float32)
        labels = np.array([[0, 1], [1, 0]])
        query = np.array([[lower], [upper]], dtype=np.float32)
        model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(train, labels)

        actual = self._run_model(model, train[:1], query)

        np.testing.assert_array_equal(actual[0], model.predict(query))
        np.testing.assert_allclose(actual[1], np.stack(model.predict_proba(query)), atol=1e-6)

    def test_normalizer_preserves_tiny_and_zero_rows(self):
        query = np.array([[1e-9, 0], [3, 4], [0, 0]], dtype=np.float32)
        model = Normalizer(norm="l2").fit(query)

        actual = self._run_model(model, query[:1], query, target_opset=8)[0]

        np.testing.assert_allclose(actual, model.transform(query), rtol=1e-6, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
