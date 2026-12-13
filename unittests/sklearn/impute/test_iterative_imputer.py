import unittest
import numpy as np
from yobx.ext_test_case import ExtTestCase, requires_sklearn
from yobx.reference import ExtendedReferenceEvaluator


@requires_sklearn("1.9.1")
class TestIterativeImputer(ExtTestCase):
    @classmethod
    def setUpClass(cls):
        from yobx.sklearn import register_sklearn_converters

        super().setUpClass()
        register_sklearn_converters()

    def check_parity(self, model, train, *batches):
        """Compares sklearn transform with both ONNX evaluators."""
        from yobx.sklearn import to_onnx

        model.fit(train)
        onx = to_onnx(model, (train,), target_opset=21)
        for evaluator in (ExtendedReferenceEvaluator(onx), self.check_ort(onx)):
            for batch in batches:
                expected = model.transform(batch)
                result = evaluator.run(None, {"X": batch})[0]
                # Float32 rounding differences scale with the imputed values.
                rtol = 1e-6 if expected.dtype == np.float32 else 0
                self.assertEqualArray(expected, result, atol=1e-5, rtol=rtol)

    def test_bayesian_ridge(self):
        from sklearn.impute import IterativeImputer

        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                train = np.array(
                    [[1, 2, 3], [2, 4, 6], [3, np.nan, 9], [4, 8, np.nan], [5, 10, 15]],
                    dtype=dtype,
                )
                test = np.array([[np.nan, np.nan, 12], [2, 4, np.nan]], dtype=dtype)
                self.check_parity(
                    IterativeImputer(missing_values=dtype(np.nan), random_state=0),
                    train,
                    test,
                    np.full((1, 3), np.nan, dtype=dtype),
                )

    def test_pipeline_with_sentinel_and_bounds(self):
        from sklearn.impute import IterativeImputer
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        train = np.array(
            [[1, 2, 3], [2, 4, 6], [3, -99, 9], [4, 8, -99], [5, 10, 15]], dtype=float
        )
        test = np.array([[6, -99, -99], [0, -99, -99], [-99, 4, 6]], dtype=float)
        model = make_pipeline(
            IterativeImputer(
                estimator=LinearRegression(),
                missing_values=-99,
                min_value=[-np.inf, 2, 3],
                max_value=[np.inf, 10, 15],
                skip_complete=True,
                random_state=0,
            ),
            StandardScaler(),
        )
        self.check_parity(model, train, test)

    def test_initial_imputation_only(self):
        from sklearn.impute import IterativeImputer

        train = np.array([[1, np.nan], [3, 6], [np.nan, 9]], dtype=np.float32)
        self.check_parity(IterativeImputer(max_iter=0), train, train)

    def test_batch_dependent_inner_estimator(self):
        from sklearn.impute import IterativeImputer
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import FunctionTransformer

        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                train = np.array(
                    [[1, 2, 3], [2, 4, 6], [3, np.nan, 9], [4, 8, np.nan], [5, 10, 15]],
                    dtype=dtype,
                )
                mixed = np.array([[6, np.nan, 18], [2, 4, 6], [8, np.nan, 24]], dtype=dtype)
                single_missing = np.array([[6, np.nan, 18], [2, 4, 6]], dtype=dtype)
                complete = np.array([[2, 4, 6], [8, 16, 24]], dtype=dtype)
                for transform in (lambda X: X - X.mean(axis=0), lambda X: X - X.max(axis=0)):
                    self.check_parity(
                        IterativeImputer(
                            estimator=make_pipeline(
                                FunctionTransformer(transform), LinearRegression()
                            ),
                            max_iter=2,
                            random_state=0,
                        ),
                        train,
                        mixed,
                        single_missing,
                        complete,
                    )

    def test_unsupported_configurations(self):
        from sklearn.impute import IterativeImputer
        from sklearn.linear_model import LinearRegression
        from yobx.sklearn import to_onnx

        class UnregisteredRegressor(LinearRegression):
            pass

        train = np.array([[1, np.nan], [3, 6], [4, 9]], dtype=np.float32)
        for options, message in (
            ({"sample_posterior": True}, "sample_posterior=True"),
            ({"add_indicator": True}, "add_indicator=True"),
            ({"estimator": UnregisteredRegressor()}, "no converter for .*UnregisteredRegressor"),
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(NotImplementedError, message),
            ):
                to_onnx(IterativeImputer(random_state=0, **options).fit(train), (train,))

        train[:, 1] = np.nan
        with self.assertRaisesRegex(NotImplementedError, "entirely missing"):
            to_onnx(IterativeImputer(keep_empty_features=True).fit(train), (train,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
