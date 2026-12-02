import unittest
import numpy as np
from sklearn.impute import KNNImputer
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnKNNImputerConverters(ExtTestCase):
    def test_sklearn_knn_imputer_all_nan_row(self):
        # a row with only missing values has no distance to any donor,
        # scikit-learn imputes it with the column means
        x_train = np.array(
            [[1, 2, np.nan, 12], [3, np.nan, 3, 13], [1, 4, np.nan, 1], [np.nan, 4, 3, 12]],
            dtype=np.float32,
        )
        all_nan = [np.nan] * 4
        x_tests = [
            np.array([all_nan], dtype=np.float32),
            np.array([all_nan, [1.3, 2.4, np.nan, 1]], dtype=np.float32),
            np.array([[1.3, np.nan, 3.1, np.nan], all_nan], dtype=np.float32),
        ]
        for n_neighbors in [1, 3]:
            model = KNNImputer(n_neighbors=n_neighbors).fit(x_train)
            model_onnx = to_onnx(model, (x_train[:1],), target_opset=TARGET_OPSET)
            for i, x_test in enumerate(x_tests):
                with self.subTest(n_neighbors=n_neighbors, i=i):
                    dump_data_and_model(
                        x_test, model, model_onnx, basename=f"SklearnKNNImputerAllNan{i}"
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
