import unittest
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnColumnTransformerConverters(ExtTestCase):
    def test_column_transformer_selected_column_order(self):
        for dtype in [np.float32, np.float64]:
            train = np.array([[0, 10, -8], [2, 20, 8]], dtype=dtype)
            data = np.array([[0.5, 15, 4], [1.5, 12, -4]], dtype=dtype)
            for columns in [[0, 1, 2], [2, 0, 1], [1, 1, 0], [2, 0]]:
                for transformer in ["passthrough", MinMaxScaler()]:
                    with self.subTest(dtype=dtype, columns=columns, transformer=transformer):
                        model = ColumnTransformer([("selected", transformer, columns)]).fit(train)
                        model_onnx = to_onnx(model, (train,), target_opset=TARGET_OPSET)
                        dump_data_and_model(
                            data, model, model_onnx, basename="SklearnColumnTransformerOrder"
                        )

    def test_column_transformer_boolean_mask(self):
        # skl2onnx#1293
        train = np.array([[0, 10], [2, 20]], dtype=np.float32)
        data = np.array([[1, 15]], dtype=np.float32)
        for columns in [[True, False], np.array([True, False])]:
            for remainder in ["drop", "passthrough"]:
                with self.subTest(columns=columns, remainder=remainder):
                    model = ColumnTransformer(
                        [("scale", MinMaxScaler(), columns)], remainder=remainder
                    ).fit(train)
                    model_onnx = to_onnx(model, (train[:1],), target_opset=TARGET_OPSET)
                    dump_data_and_model(
                        data, model, model_onnx, basename="SklearnColumnTransformerBoolMask"
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
