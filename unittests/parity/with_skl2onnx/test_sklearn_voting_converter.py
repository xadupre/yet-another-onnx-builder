import unittest
from sklearn.datasets import load_iris, make_regression
from sklearn.ensemble import VotingClassifier, VotingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnVotingConverters(ExtTestCase):
    def test_voting_soft_multi_weights_list_with_drop(self):
        # weights given as a list, and a dropped estimator before a kept one
        X, y = load_iris(return_X_y=True)
        model = VotingClassifier(
            voting="soft",
            flatten_transform=False,
            weights=[1, 5, 3],
            estimators=[
                ("lr", LogisticRegression(max_iter=1000)),
                ("dropped", "drop"),
                ("dt", DecisionTreeClassifier(max_depth=2)),
            ],
        ).fit(X, y)
        model_onnx = to_onnx(model, (X,), target_opset=TARGET_OPSET)
        dump_data_and_model(X, model, model_onnx, basename="SklearnVotingClassifierDrop")

    def test_model_voting_regression_weights_list_with_drop(self):
        X, y = make_regression(n_samples=100, n_features=4, random_state=0)
        model = VotingRegressor(
            [
                ("lr", LinearRegression()),
                ("dropped", "drop"),
                ("dt", DecisionTreeRegressor(max_depth=3)),
            ],
            weights=[1, 5, 3],
        ).fit(X, y)
        model_onnx = to_onnx(model, (X,), target_opset=TARGET_OPSET)
        dump_data_and_model(
            X, model, model_onnx, basename="SklearnVotingRegressorDrop", atol=1e-4
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
