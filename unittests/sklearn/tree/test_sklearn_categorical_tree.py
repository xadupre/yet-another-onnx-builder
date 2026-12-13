import unittest

import numpy as np
from sklearn.base import is_classifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    ExtraTreeClassifier,
    ExtraTreeRegressor,
)

from yobx.ext_test_case import ExtTestCase, requires_sklearn
from yobx.reference import ExtendedReferenceEvaluator
from yobx.sklearn import ConvertOptions, to_onnx


@requires_sklearn("1.10")
class TestSklearnCategoricalTree(ExtTestCase):
    def assert_prediction_parity(self, estimator, sample, X, feeds):
        onx = to_onnx(estimator, (sample,), target_opset=21)
        ensemble = [node for node in onx.proto.graph.node if node.op_type == "TreeEnsemble"]
        self.assertTrue(
            any(attr.name == "membership_values" for node in ensemble for attr in node.attribute)
        )
        expected = (
            (estimator.predict(X), estimator.predict_proba(X).astype(np.float32))
            if is_classifier(estimator)
            else (estimator.predict(X).astype(np.float32).reshape(-1, 1),)
        )
        for evaluator in (ExtendedReferenceEvaluator(onx), self.check_ort(onx)):
            results = evaluator.run(None, feeds)
            self.assertEqual(len(expected), len(results))
            for got, want in zip(results, expected):
                self.assertEqualArray(want, got, atol=1e-6)
        return onx.proto

    def test_numeric_matrix(self):
        # Alternating category groups span more than one sklearn bitset word.
        categories = np.arange(40, dtype=np.float64) * 11 - 60
        x = np.array([(n, c) for n in (0, 1) for c in categories])
        y = np.tile(np.arange(len(categories)) % 2, 2) + np.repeat([0, 2], len(categories))
        x = np.vstack([np.tile(x, (4, 1)), [[0, np.nan], [1, np.nan]] * 10])
        y = np.r_[np.tile(y, 4), [0, 2] * 10]
        holdout = np.vstack([x[:80], [[0, 42], [1, 42], [0, np.nan], [1, np.nan], [np.nan, 6]]])
        for cls in (
            DecisionTreeClassifier,
            DecisionTreeRegressor,
            ExtraTreeClassifier,
            ExtraTreeRegressor,
            RandomForestClassifier,
            RandomForestRegressor,
            ExtraTreesClassifier,
            ExtraTreesRegressor,
        ):
            with self.subTest(estimator=cls.__name__):
                kwargs = (
                    {"n_estimators": 3} if cls.__module__.startswith("sklearn.ensemble") else {}
                )
                estimator = cls(categorical_features=[1], random_state=0, max_depth=5, **kwargs)
                estimator.fit(x, (y % 3 == 0).astype(np.int64) if is_classifier(estimator) else y)
                self.assert_prediction_parity(estimator, x, holdout, {"X": holdout})

    def test_numeric_lookup_uses_batch_sized_intermediates(self):
        for dtype, start in ((np.float64, 2**40), (np.uint64, 2**63)):
            with self.subTest(dtype=dtype):
                # The fitted keys must stay distinct even though float32 rounds them together.
                x = (dtype(start) + np.arange(0, 512, 2, dtype=dtype)).reshape(-1, 1)
                estimator = DecisionTreeRegressor(
                    categorical_features=[0], max_depth=1, random_state=0
                ).fit(x, np.arange(len(x)) % 2)
                unknown = [start - 1, start + 1, start + 512]
                if dtype is np.float64:
                    unknown.append(np.nan)
                holdout = np.vstack((x, np.array(unknown, dtype=dtype).reshape(-1, 1)))
                model = self.assert_prediction_parity(estimator, x, holdout, {"X": holdout})
                widths = set()
                for value in model.graph.value_info:
                    dims = list(value.type.tensor_type.shape.dim)
                    if dims and dims[0].dim_param == "batch":
                        widths.add(tuple(dim.dim_value for dim in dims[1:]))
                self.assertEqual({(1,)}, widths)

    def test_boolean_categories(self):
        x = np.array([[False], [True], [False], [True]])
        estimator = DecisionTreeRegressor(categorical_features=[0], random_state=0).fit(
            x, [0, 1, 0, 1]
        )
        self.assert_prediction_parity(estimator, x, x, {"X": x})

    def test_from_dtype(self):
        import pandas as pd

        X = pd.DataFrame(
            {
                "number": np.tile([0, 1], 60).astype(np.float32),
                "color": pd.Categorical(
                    ["red", "red", "blue", "blue", "green", "green", None, None] * 15,
                    categories=["red", "green", "blue"],
                ),
            }
        )
        test = pd.DataFrame(
            {
                "number": np.tile([0, 1], 5).astype(np.float32),
                "color": pd.Categorical(
                    [
                        "red",
                        "red",
                        "blue",
                        "blue",
                        "green",
                        "green",
                        "unseen",
                        "unseen",
                        None,
                        None,
                    ]
                ),
            }
        )
        y = np.tile([0, 2, 1, 3, 0, 2, 1, 3], 15)
        feeds = {
            "number": test["number"].to_numpy().reshape(-1, 1),
            # ONNX string tensors lack nulls: an out-of-vocabulary string maps to missing.
            "color": test["color"].astype(object).fillna("missing").to_numpy().reshape(-1, 1),
        }
        for cls in (DecisionTreeClassifier, RandomForestRegressor):
            with self.subTest(estimator=cls.__name__):
                kwargs = {"n_estimators": 3} if cls is RandomForestRegressor else {}
                estimator = cls(categorical_features="from_dtype", random_state=0, **kwargs).fit(
                    X, (y % 3 == 0).astype(np.int64) if cls is DecisionTreeClassifier else y
                )
                model = self.assert_prediction_parity(estimator, X, test, feeds)
                for node in model.graph.node:
                    if node.op_type == "TreeEnsemble":
                        metadata = {prop.key: prop.value for prop in node.metadata_props}
                        self.assertEqual(cls.__name__, metadata.get("estimator"))

    def test_from_dtype_numeric_categories(self):
        import pandas as pd

        X = pd.DataFrame({"codes": pd.Categorical([10, 20, 10, 20, None, None])})
        test = pd.DataFrame({"codes": pd.Categorical([20, 10, 99, None])})
        estimator = DecisionTreeRegressor(categorical_features="from_dtype", random_state=0).fit(
            X, [1, 0, 1, 0, 1, 1]
        )
        feeds = {"codes": test["codes"].to_numpy(dtype=np.float64).reshape(-1, 1)}
        self.assert_prediction_parity(estimator, X, test, feeds)

    def test_leaf_ids_and_unsupported_legacy_opset(self):
        X = np.array([[10], [50], [100], [200], [np.nan]], dtype=np.float32)
        estimator = DecisionTreeClassifier(categorical_features=[0], random_state=0).fit(
            X, [0, 1, 0, 1, 0]
        )
        with self.assertRaisesRegex(NotImplementedError, "ai.onnx.ml opset 5"):
            to_onnx(estimator, (X,), target_opset=18)
        onx = to_onnx(
            estimator, (X,), target_opset=21, convert_options=ConvertOptions(decision_leaf=True)
        )
        test = np.vstack([X, [[99]]]).astype(np.float32)
        leaf_ids = self.check_ort(onx).run(None, {"X": test})[-1]
        self.assertEqualArray(estimator.apply(test).reshape(-1, 1), leaf_ids)


if __name__ == "__main__":
    unittest.main()
