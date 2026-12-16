import unittest
import warnings
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from yobx.ext_test_case import ExtTestCase, has_onnxruntime
from yobx.reference import ExtendedReferenceEvaluator
from yobx.sklearn import to_onnx


class TestSklearnOneHotEncoderConverter(ExtTestCase):
    """Checks the OneHotEncoder cases added upstream on December 15."""

    def _check_encoder(self, train, query, opset=18, native=True, ort=True, **kwargs):
        model = OneHotEncoder(sparse_output=False, **kwargs).fit(train)
        graph = to_onnx(model, (train,), target_opset=opset)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            expected = model.transform(query)
        feeds = {graph.graph.input[0].name: query}
        if native:
            actual = ExtendedReferenceEvaluator(graph).run(None, feeds)[0]
            self.assertEqualArray(expected, actual)
        if ort and has_onnxruntime():
            actual = self.check_ort(graph).run(None, feeds)[0]
            self.assertEqualArray(expected, actual)

    def test_fractional_unknowns(self):
        train = np.array([[-1], [0], [1]], dtype=np.float32)
        query = np.array([[-1.75], [0], [0.5], [5]], dtype=np.float32)
        for policy in ("ignore", "infrequent_if_exist"):
            for opset in (7, 8, 11, 18):
                with self.subTest(policy=policy, opset=opset):
                    self._check_encoder(train, query, opset=opset, handle_unknown=policy)

    def test_default_error_known_categories(self):
        train = np.array([[0], [1]], dtype=np.float32)
        with self.assertRaises(ValueError):
            OneHotEncoder(sparse_output=False).fit(train).transform(
                np.array([[0.5]], dtype=np.float32)
            )
        for opset in (8, 11, 18):
            with self.subTest(opset=opset):
                self._check_encoder(train, train, opset=opset)

    def test_opset_six_fractional_unknown(self):
        train = np.array([[1], [2], [3]], dtype=np.float32)
        query = np.array([[2], [0.5], [1], [3]], dtype=np.float32)
        # ORT 1.32 has no implementation of the legacy Sub(6) operator.
        self._check_encoder(train, query, opset=6, ort=False, handle_unknown="ignore")

    def test_float_category_boundaries(self):
        for dtype in (np.float32, np.float64):
            train = np.array([[0], [1], [-(2**63)]], dtype=dtype)
            query = np.array([[1], [0.5], [1e20], [-1e20], [-(2**63)], [2**63]], dtype=dtype)
            for opset in (7, 8, 11, 18):
                with self.subTest(dtype=dtype, opset=opset):
                    self._check_encoder(train, query, opset=opset, handle_unknown="ignore")

    def test_infrequent_categories(self):
        base = [[1, 4, 1], [1, 4, 2], [2, 4, 3], [3, 4, 4]]
        query = [[1, 4, 1], [2, 4, 2], [9, 9, 9]]
        for dtype in (np.int32, np.int64, str):
            train_array = np.array(base, dtype=dtype)
            query_array = np.array(query, dtype=dtype)
            for policy in ("ignore", "infrequent_if_exist", "error"):
                for opset in ((19, 26) if dtype is str else (11, 18)):
                    with self.subTest(dtype=dtype, policy=policy, opset=opset):
                        valid_query = query_array[:2] if policy == "error" else query_array
                        # The native evaluator lacks string tensor comparison.
                        self._check_encoder(
                            train_array,
                            valid_query,
                            opset=opset,
                            native=dtype is not str,
                            min_frequency=2,
                            handle_unknown=policy,
                        )

    def test_max_categories(self):
        train = np.array([[i, 0] for i in range(40)] + [[1, 0]] * 4, dtype=np.float32)
        query = np.array([[1, 0], [0, 0], [39, 0], [41, 1]], dtype=np.float32)
        for policy in ("ignore", "infrequent_if_exist"):
            with self.subTest(policy=policy):
                self._check_encoder(train, query, max_categories=2, handle_unknown=policy)

    def test_numeric_infrequent_unknowns(self):
        train = np.array([[0, 2], [1, 2], [1, 2]], dtype=np.float32)
        query = np.array([[0.5, 2.5], [4, 2], [0, 2], [1, 2], [1e20, 2]], dtype=np.float32)
        for policy in ("ignore", "infrequent_if_exist", "warn", "error"):
            with self.subTest(policy=policy):
                valid_query = query[2:4] if policy == "error" else query
                self._check_encoder(train, valid_query, min_frequency=2, handle_unknown=policy)


if __name__ == "__main__":
    unittest.main(verbosity=2)
