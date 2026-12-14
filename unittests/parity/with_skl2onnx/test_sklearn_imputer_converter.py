import unittest
import numpy as np
from sklearn.impute import SimpleImputer
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnImputerConverters(ExtTestCase):
    def test_empty_training_columns(self):
        # skl2onnx#1329
        X = np.array([[0, np.nan, 1], [2, np.nan, 3]], dtype=np.float32)
        query = np.array([[np.nan, 7, np.nan], [4, np.nan, 8]], dtype=np.float32)
        for train, keep, strategy in [
            (X, False, "mean"),
            (X, True, "mean"),
            (np.full_like(X, np.nan), False, "mean"),
            (X, False, "constant"),
        ]:
            with self.subTest(keep=keep, strategy=strategy, train=train.tolist()):
                model = SimpleImputer(strategy=strategy, keep_empty_features=keep).fit(train)
                model_onnx = to_onnx(model, (train,), target_opset=TARGET_OPSET)
                dump_data_and_model(
                    query, model, model_onnx, basename="SklearnImputerEmptyColumns", atol=0
                )
                width = model_onnx.graph.output[0].type.tensor_type.shape.dim[1]
                self.assertTrue(width.HasField("dim_value"))
                self.assertEqual(width.dim_value, model.transform(query).shape[1])

    def test_empty_string_training_column(self):
        # skl2onnx#1329
        train = np.array([["a", "?", "b"], ["c", "?", "b"]], dtype=object)
        query = np.array([["?", "present", "?"], ["c", "?", "a"]], dtype=object)
        model = SimpleImputer(strategy="most_frequent", missing_values="?").fit(train)
        model_onnx = to_onnx(model, (train,), target_opset=TARGET_OPSET)
        dump_data_and_model(query, model, model_onnx, basename="SklearnImputerEmptyString")

    def test_numeric_missing_values_float32(self):
        # onnx/sklearn-onnx#1332
        all_strategies = ("mean", "most_frequent", "constant")
        for missing_values, strategies in [
            (0, all_strategies),
            (-1, ("most_frequent", "constant")),
            (np.float32(0), all_strategies),
            (np.int64(-1), all_strategies),
        ]:
            train = np.array(
                [[missing_values, 3], [2, missing_values], [6, 9], [6, 3]], dtype=np.float32
            )
            observed = -1 if missing_values == 0 else 0
            query = np.array(
                [[missing_values, observed], [observed, missing_values]], dtype=np.float32
            )
            for strategy in strategies:
                with self.subTest(missing_values=missing_values, strategy=strategy):
                    model = SimpleImputer(
                        missing_values=missing_values, strategy=strategy, fill_value=13
                    ).fit(train)
                    model_onnx = to_onnx(model, (train,), target_opset=TARGET_OPSET)
                    dump_data_and_model(
                        query, model, model_onnx, basename="SklearnImputerNumericFloat32", atol=0
                    )

    def test_integer_missing_values_int64(self):
        # onnx/sklearn-onnx#1332
        train = np.array([[0, 3], [2, 0], [2, 3]], dtype=np.int64)
        query = np.array([[0, -1], [1, 0]], dtype=np.int64)
        model = SimpleImputer(missing_values=0, strategy="most_frequent").fit(train)
        model_onnx = to_onnx(model, (train,), target_opset=TARGET_OPSET)
        dump_data_and_model(
            query, model, model_onnx, basename="SklearnImputerNumericInt64", atol=0
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
