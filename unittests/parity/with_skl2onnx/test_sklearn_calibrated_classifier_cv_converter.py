import unittest
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.tree import DecisionTreeClassifier
from yobx.ext_test_case import ExtTestCase, requires_sklearn
from yobx.sklearn import to_onnx
from yobx.sklearn.tests_helper import dump_data_and_model
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnCalibratedClassifierCVConverters(ExtTestCase):
    def test_model_calibrated_classifier_cv_isotonic_interpolation(self):
        # The isotonic calibrator must be interpolated linearly between its
        # thresholds, not rounded to the nearest one (skl2onnx issue #1151).
        X, y = make_classification(
            n_samples=2000, n_features=10, n_informative=10, n_redundant=0, random_state=30
        )
        X_train, X_test, y_train = X[:1500], X[1500:], y[:1500]
        for method in ["isotonic", "sigmoid"]:
            with self.subTest(method=method):
                clf = RandomForestClassifier(n_estimators=20, max_depth=10, random_state=1234)
                model = CalibratedClassifierCV(clf, cv=3, method=method).fit(X_train, y_train)
                model_onnx = to_onnx(model, (X_test,), target_opset=TARGET_OPSET)
                dump_data_and_model(
                    X_test, model, model_onnx, basename=f"SklearnCalibrated{method}", atol=1e-4
                )


@requires_sklearn("1.8")
class TestSklearnCalibratedClassifierCVTemperatureConverters(ExtTestCase):
    @staticmethod
    def _data(n_classes, dtype=np.float64):
        X, y = make_classification(
            n_samples=240,
            n_features=6,
            n_informative=4,
            n_redundant=0,
            n_classes=n_classes,
            n_clusters_per_class=1,
            random_state=42,
        )
        X = np.abs(X).astype(dtype)
        return train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    def _check_model(self, model, X, opset=TARGET_OPSET):
        model_onnx = to_onnx(model, (X,), target_opset=opset)
        dump_data_and_model(X, model, model_onnx, basename="SklearnTemperature", atol=2e-4)

    def test_temperature_estimators(self):
        for n_classes in [2, 3]:
            X_train, X_test, y_train, _ = self._data(n_classes)
            for ensemble in [True, False]:
                for estimator in [
                    LogisticRegression(max_iter=1000),
                    LinearSVC(random_state=42, max_iter=1000),
                    SVC(probability=False, random_state=42),
                    SVC(probability=True, random_state=42),
                    NuSVC(nu=0.1, probability=True, random_state=42),
                    RandomForestClassifier(n_estimators=5, random_state=42),
                    ExtraTreesClassifier(n_estimators=5, random_state=42),
                    GradientBoostingClassifier(n_estimators=5, random_state=42),
                    HistGradientBoostingClassifier(max_iter=5, random_state=42),
                    DecisionTreeClassifier(max_depth=4, random_state=42),
                    GaussianNB(),
                    MultinomialNB(),
                    KNeighborsClassifier(n_neighbors=3),
                ]:
                    with self.subTest(
                        n_classes=n_classes, ensemble=ensemble, estimator=estimator
                    ):
                        model = CalibratedClassifierCV(
                            estimator, method="temperature", cv=2, ensemble=ensemble
                        ).fit(X_train, y_train)
                        self._check_model(model, X_test)

    def test_temperature_frozen_estimator(self):
        for n_classes in [2, 3]:
            X_train, X_test, y_train, y_test = self._data(n_classes)
            for estimator in [
                LogisticRegression(max_iter=1000),
                RandomForestClassifier(n_estimators=5, random_state=42),
            ]:
                with self.subTest(n_classes=n_classes, estimator=estimator):
                    estimator.fit(X_train, y_train)
                    model = CalibratedClassifierCV(
                        FrozenEstimator(estimator), method="temperature"
                    ).fit(X_test, y_test)
                    X_eval = X_test + 0.01
                    np.testing.assert_array_equal(
                        estimator.predict(X_eval), model.predict(X_eval)
                    )
                    self._check_model(model, X_eval)

    def test_temperature_pipeline(self):
        X_train, X_test, y_train, y_test = self._data(3)
        for estimator in [
            LogisticRegression(max_iter=1000),
            RandomForestClassifier(n_estimators=5, random_state=42),
            SVC(probability=True, random_state=42),
        ]:
            for frozen in [True, False]:
                with self.subTest(estimator=estimator, frozen=frozen):
                    pipeline = make_pipeline(StandardScaler(), estimator)
                    if frozen:
                        pipeline.fit(X_train, y_train)
                        model = CalibratedClassifierCV(
                            FrozenEstimator(pipeline), method="temperature"
                        ).fit(X_test, y_test)
                    else:
                        model = CalibratedClassifierCV(pipeline, method="temperature", cv=2).fit(
                            X_train, y_train
                        )
                    self._check_model(model, X_test + 0.01)

    def test_temperature_types(self):
        for n_classes in [2, 3]:
            for dtype in [np.float64, np.int64]:
                X_train, X_test, y_train, _ = self._data(n_classes, dtype=dtype)
                model = CalibratedClassifierCV(
                    LogisticRegression(max_iter=1000), method="temperature", cv=2
                ).fit(X_train, y_train)
                with self.subTest(n_classes=n_classes, dtype=dtype):
                    self._check_model(model, X_test)

    def test_temperature_string_labels(self):
        X_train, X_test, y_train, _ = self._data(3)
        y_train = np.array(["five", "eleven", "forty-two"])[y_train]
        model = CalibratedClassifierCV(
            LogisticRegression(max_iter=1000), method="temperature", cv=2
        ).fit(X_train, y_train)
        self._check_model(model, X_test)

    def test_temperature_non_contiguous_labels(self):
        X_train, X_test, y_train, _ = self._data(3)
        model = CalibratedClassifierCV(
            LogisticRegression(max_iter=1000), method="temperature", cv=2
        ).fit(X_train, y_train)
        # Relabel the fitted classifiers to test the converter independently of fitting.
        model.classes_ = np.array([5, 11, 42])
        for calibrated in model.calibrated_classifiers_:
            calibrated.classes = model.classes_
            calibrated.estimator.classes_ = model.classes_
        self._check_model(model, X_test)

    def test_temperature_probability_like_decision_scores(self):
        X_train, X_test, y_train, y_test = self._data(3)
        estimator = LogisticRegression(max_iter=1000).fit(X_train, y_train)
        # A multiclass decision function may look like probabilities. sklearn
        # detects this per batch, even though the response is decision_function.
        estimator.coef_[:] = 0.0
        estimator.intercept_[:] = [0.2, 0.3, 0.5]
        model = CalibratedClassifierCV(FrozenEstimator(estimator), method="temperature").fit(
            X_test, y_test
        )
        model.calibrated_classifiers_[0].calibrators[0].beta_ = 1.0
        self._check_model(model, X_test)

        # Now only some rows look like probabilities: the entire batch must
        # remain raw scores, rather than converting individual rows to logs.
        estimator.coef_[:, 0] = [1.0, 0.0, 0.0]
        X_eval = np.zeros((2, X_test.shape[1]), dtype=np.float64)
        X_eval[1, 0] = 0.25
        self._check_model(model, X_eval)
        self._check_model(model, X_eval[:1])

    def test_temperature_extreme_scores_and_zero_probabilities(self):
        X_train, X_test, y_train, y_test = self._data(3)
        estimator = LogisticRegression(max_iter=1000).fit(X_train, y_train)
        model = CalibratedClassifierCV(FrozenEstimator(estimator), method="temperature").fit(
            X_test, y_test
        )
        model.calibrated_classifiers_[0].calibrators[0].beta_ = 1.0
        self._check_model(model, X_test * 1000)

        estimator = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
        model = CalibratedClassifierCV(FrozenEstimator(estimator), method="temperature").fit(
            X_test, y_test
        )
        self.assertTrue((estimator.predict_proba(X_test) == 0).any())
        for beta in [0.1, 1.0, 10.0]:
            with self.subTest(beta=beta):
                model.calibrated_classifiers_[0].calibrators[0].beta_ = beta
                self._check_model(model, X_test)

    def test_temperature_almost_uniform_probabilities(self):
        X_train, X_test, y_train, y_test = self._data(3, dtype=np.float64)
        X_eval = X_test
        for dtype in [np.float32, np.float64]:
            with self.subTest(dtype=dtype):
                estimator = LogisticRegression(max_iter=1000).fit(X_train, y_train)
                estimator.coef_ = np.zeros_like(estimator.coef_, dtype=dtype)
                estimator.intercept_ = np.array([-0.0001, 0.0001, 0.0], dtype=dtype)
                model = CalibratedClassifierCV(
                    FrozenEstimator(estimator), method="temperature"
                ).fit(X_eval, y_test)
                model.calibrated_classifiers_[0].calibrators[0].beta_ = dtype(4.54e-5)
                self._check_model(model, X_eval)

    def test_frozen_existing_calibration_methods(self):
        X_train, X_test, y_train, y_test = self._data(3, dtype=np.float64)
        estimator = LogisticRegression(max_iter=1000).fit(X_train, y_train)
        for method in ["sigmoid", "isotonic"]:
            with self.subTest(method=method):
                model = CalibratedClassifierCV(FrozenEstimator(estimator), method=method).fit(
                    X_test, y_test
                )
                self._check_model(model, X_test)


if __name__ == "__main__":
    unittest.main(verbosity=2)
