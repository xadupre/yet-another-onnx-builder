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

    @unittest.skip("onnx-light does not support Slice on strings")
    def test_empty_string_training_column(self):
        # skl2onnx#1329
        train = np.array([["a", "?", "b"], ["c", "?", "b"]], dtype=object)
        query = np.array([["?", "present", "?"], ["c", "?", "a"]], dtype=object)
        model = SimpleImputer(strategy="most_frequent", missing_values="?").fit(train)
        model_onnx = to_onnx(model, (train,), target_opset=TARGET_OPSET)
        dump_data_and_model(query, model, model_onnx, basename="SklearnImputerEmptyString")


if __name__ == "__main__":
    unittest.main(verbosity=2)
