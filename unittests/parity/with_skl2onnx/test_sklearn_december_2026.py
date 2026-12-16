import unittest
import numpy as np
from onnx_light.onnx import TensorProto, helper, shape_inference
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.decomposition import KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    Binarizer,
    KBinsDiscretizer,
    LabelBinarizer,
    Normalizer,
    OrdinalEncoder,
    PolynomialFeatures,
    PowerTransformer,
    SplineTransformer,
    StandardScaler,
)
from sklearn.svm import LinearSVC, NuSVC, OneClassSVM, SVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from yobx.ext_test_case import ExtTestCase, has_onnxruntime
from yobx.reference import ExtendedReferenceEvaluator
from yobx.sklearn import (
    ConvertOptions,
    SklearnOnnxLightGraphBuilder,
    register_sklearn_converters,
    to_onnx,
)
from yobx.sklearn.register import get_sklearn_converter
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnDecember2026(ExtTestCase):
    """Checks the sklearn-onnx regressions merged from December 1 to 14, 2026."""

    def _run_model(self, estimator, example, query, target_opset=TARGET_OPSET, options=None):
        graph = to_onnx(estimator, (example,), target_opset=target_opset, convert_options=options)
        feeds = {graph.graph.input[0].name: query}
        return graph, self._run_graph(graph, feeds)

    def _run_graph(self, graph, feeds):
        reference_outputs = ExtendedReferenceEvaluator(graph).run(None, feeds)
        results = [("onnx-light", reference_outputs)]
        if has_onnxruntime():
            import onnxruntime

            session_options = onnxruntime.SessionOptions()
            session_options.intra_op_num_threads = 1
            session_options.inter_op_num_threads = 1
            session = onnxruntime.InferenceSession(
                graph.SerializeToString(),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
            runtime_outputs = session.run(None, feeds)
            self.assertEqual(len(reference_outputs), len(runtime_outputs))
            for reference, runtime in zip(reference_outputs, runtime_outputs):
                self.assertEqual(reference.shape, runtime.shape)
                if np.issubdtype(reference.dtype, np.number):
                    np.testing.assert_allclose(
                        reference, runtime, rtol=1e-5, atol=1e-6, equal_nan=True
                    )
                else:
                    np.testing.assert_array_equal(reference, runtime)
            results.append(("onnxruntime", runtime_outputs))
        return results

    def _check_transform(self, estimator, example, query, **kwargs):
        graph, results = self._run_model(estimator, example, query, **kwargs)
        expected = estimator.transform(query)
        for backend, actual in results:
            with self.subTest(backend=backend):
                np.testing.assert_allclose(actual[0], expected, rtol=1e-5, atol=1e-6)
        return graph

    def test_if_captures_aliases_and_converted_estimator(self):
        # onnx/sklearn-onnx#1306
        x1 = np.array([[0, 3], [7, 0]], dtype=np.float32)
        x2 = np.array([[1, 0], [2, 0]], dtype=np.float32)
        scaler = StandardScaler().fit(x1 * x2)
        register_sklearn_converters()
        builder = SklearnOnnxLightGraphBuilder(TARGET_OPSET)
        builder.make_tensor_input("x1", TensorProto.FLOAT, ("N", 2))
        builder.make_tensor_input("x2", TensorProto.FLOAT, ("N", 2))
        product = builder.op.Mul("x1", "x2", outputs=["Ad_C0"])
        cast = builder.op.Cast("x2", to=TensorProto.FLOAT, outputs=["cast-x2"])
        other = builder.op.Add("x1", cast, name="Ad")
        scaled = get_sklearn_converter(StandardScaler)(
            builder, {}, ["xy-product"], scaler, product, name="scale"
        )
        condition = builder.op.Greater(
            builder.op.ReduceSumAnyOpset("x1", keepdims=0),
            builder.op.ReduceSumAnyOpset("x2", keepdims=0),
        )
        then_branch = helper.make_graph(
            [
                helper.make_node("Add", [product, scaled], ["then_sum"]),
                helper.make_node("Sub", ["then_sum", other], ["then_result"]),
            ],
            "then",
            [],
            [helper.make_tensor_value_info("then_result", TensorProto.FLOAT, ["N", 2])],
        )
        else_branch = helper.make_graph(
            [helper.make_node("Sub", ["x1", scaled], ["else_result"])],
            "else",
            [],
            [helper.make_tensor_value_info("else_result", TensorProto.FLOAT, ["N", 2])],
        )
        output = builder.op.If(
            condition, then_branch=then_branch, else_branch=else_branch, outputs=["y"]
        )
        builder.make_tensor_output(output, TensorProto.FLOAT, ("N", 2))

        for optimize in (False, True):
            graph = builder.to_onnx(optimize=optimize)
            for query2 in (x2, 10 * x2):
                product = x1 * query2
                expected = (
                    product + scaler.transform(product) - (x1 + query2)
                    if x1.sum() > query2.sum()
                    else x1 - scaler.transform(product)
                )
                results = self._run_graph(graph, {"x1": x1, "x2": query2})
                for backend, actual in results:
                    with self.subTest(optimize=optimize, backend=backend, query2=query2.tolist()):
                        np.testing.assert_allclose(actual[0], expected, rtol=1e-6, atol=1e-6)

    def test_binarizer_double_threshold(self):
        # onnx/sklearn-onnx#1307
        x = np.array([[0.5], [1.0], [1.5]], dtype=np.float64)
        self._check_transform(Binarizer(threshold=1.0).fit(x), x[:1], x)

    def test_label_binarizer_integer_indicators(self):
        # onnx/sklearn-onnx#1311
        cases = (
            (np.array([3, 5, 8], dtype=np.int64), 16777217, -16777217),
            (np.array([[0, 1], [1, 0], [1, 1]], dtype=np.int64), 1, -2),
            (np.array([[0, 2], [2, 0]], dtype=np.int64), 1, -2),
        )
        for x, positive, negative in cases:
            with self.subTest(shape=x.shape, positive=positive):
                model = LabelBinarizer(pos_label=positive, neg_label=negative).fit(x)
                _, results = self._run_model(model, x[:1], x)
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        np.testing.assert_array_equal(actual[0], model.transform(x))

    def test_label_binarizer_binary_strings_and_unknown(self):
        train = np.array(["a", "b"], dtype=object)
        model = LabelBinarizer(pos_label=0, neg_label=-3).fit(train)
        for x in (
            train,
            np.array(["a", "missing", "a"], dtype=object),
            np.array(["a", "missing", "other", "b"], dtype=object),
        ):
            _, results = self._run_model(model, train[:1], x)
            for backend, actual in results:
                with self.subTest(backend=backend, values=x.tolist()):
                    np.testing.assert_array_equal(actual[0], model.transform(x))

    def test_label_binarizer_single_class_and_integer_dtypes(self):
        for train in (np.array([3, 3]), np.array([3, 5])):
            for dtype in (np.int8, np.int16, np.int32, np.int64):
                train = train.astype(dtype)
                large_labels = dtype in (np.int32, np.int64) or len(np.unique(train)) > 1
                positive, negative = (16777217, -16777217) if large_labels else (1, -2)
                model = LabelBinarizer(pos_label=positive, neg_label=negative).fit(train)
                for query in (np.array([3, 5], dtype=dtype), np.array([3, 5, 8], dtype=dtype)):
                    with self.subTest(train=train.tolist(), dtype=dtype, query=query.tolist()):
                        _, results = self._run_model(model, train[:1], query)
                        expected = model.transform(query)
                        for backend, actual in results:
                            with self.subTest(backend=backend):
                                self.assertEqual(actual[0].dtype, expected.dtype)
                                np.testing.assert_array_equal(actual[0], expected)

    def test_label_binarizer_single_class_indicator_values(self):
        # onnx/sklearn-onnx#1355
        x = np.array([7, 7, 7], dtype=np.int64)
        query = np.array([7, 8, 7], dtype=np.int64)
        for positive, negative in ((1, 0), (5, -2)):
            with self.subTest(positive=positive, negative=negative):
                model = LabelBinarizer(pos_label=positive, neg_label=negative).fit(x)
                _, results = self._run_model(model, x[:1], query)
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        np.testing.assert_array_equal(actual[0], model.transform(query))

    def test_label_binarizer_unsigned_integer_extremes(self):
        for dtype, values in (
            (np.uint32, [0, 2**31, 2**32 - 1]),
            (np.uint64, [0, 2**63, 2**64 - 1]),
        ):
            x = np.array(values, dtype=dtype)
            for train in (x[:1], x[:2]):
                model = LabelBinarizer().fit(train)
                for query in (x[:1], x[:2], x, x[::-1]):
                    with self.subTest(dtype=dtype, train=train.tolist(), query=query.tolist()):
                        _, results = self._run_model(model, train, query)
                        expected = model.transform(query)
                        for backend, actual in results:
                            with self.subTest(backend=backend):
                                np.testing.assert_array_equal(actual[0], expected)

    def test_label_binarizer_different_fitted_and_input_dtypes(self):
        cases = (
            (np.array([2**24, 2**24 + 1]), np.array([2**24, 2**24 + 2, 2**24 + 4], np.float32)),
            (np.array([0, 2**32]), np.array([0, 1, 2], np.int32)),
            (np.array([0, 1, 2**32]), np.array([0, 1, 2], np.int32)),
            (np.array([1, 2]), np.array(["1", "2", "3"])),
            (np.array(["1", "2"]), np.array([1, 2, 3], np.float32)),
            (np.array(["1", "2"]), np.array([1, 2, 3], np.int64)),
        )
        for train, query in cases:
            with self.subTest(train=train.tolist(), query=query.tolist(), dtype=query.dtype):
                model = LabelBinarizer().fit(train)
                _, results = self._run_model(model, query[:1], query)
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        np.testing.assert_array_equal(actual[0], model.transform(query))

    def test_label_binarizer_conversion_errors(self):
        binary = LabelBinarizer().fit(np.array([0, 1], dtype=np.int64))
        with self.assertRaisesRegex(NotImplementedError, "requires ONNX opset 11"):
            to_onnx(binary, (np.array([0], dtype=np.int64),), target_opset=10)

        single = LabelBinarizer(neg_label=-300).fit(np.array([3, 3], dtype=np.int8))
        with self.assertRaisesRegex(NotImplementedError, "cannot represent neg_label"):
            to_onnx(single, (np.array([3], dtype=np.int8),), target_opset=TARGET_OPSET)

    def test_ordinal_encoder_boolean_categories(self):
        # onnx/sklearn-onnx#1352
        data = np.array([[True, False], [True, True], [False, False], [False, True]])
        for columns in (1, 2):
            with self.subTest(columns=columns):
                query = data[:, :columns]
                train = query[:1]
                model = OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int64
                ).fit(train)
                expected = model.transform(query)
                _, results = self._run_model(model, train, query)
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        self.assertEqualArray(expected, actual[0])

    def test_ordinal_encoder_double_categories_and_missing(self):
        # onnx/sklearn-onnx#1313
        query = np.array([[1], [1 + 2**-30], [1 + 2**-31], [np.nan]], dtype=np.float64)
        for train in (query[[0, 1, 3]], query[[0, 1]]):
            for opset in (11, TARGET_OPSET):
                with self.subTest(fitted_missing=np.isnan(train).any(), opset=opset):
                    model = OrdinalEncoder(
                        handle_unknown="use_encoded_value", unknown_value=-1
                    ).fit(train)
                    self._check_transform(model, train[:1], query, target_opset=opset)

    def test_ordinal_encoder_large_double_categories(self):
        # onnx/sklearn-onnx#1313
        keys = 1 + np.arange(257, dtype=np.float64) * 2**-40
        train = keys.reshape(-1, 1)
        query = np.array([keys[-1], keys[0], keys[17], 0, 2, 1 + 2**-41, np.nan]).reshape(-1, 1)
        model = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(train)
        self._check_transform(model, ("X", np.float64, query.shape), query, target_opset=11)

    def test_ordinal_encoder_bounded_double_lookup(self):
        keys = 1 + np.arange(257, dtype=np.float64) * 2**-40
        train = keys.reshape(-1, 1)
        query = np.array([keys[-1], keys[0], keys[17], 0, 2, 1 + 2**-41, np.nan]).reshape(-1, 1)
        model = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(train)
        graph = to_onnx(model, (("X", np.float64, query.shape),), target_opset=11)
        inferred = shape_inference.infer_shapes(graph.proto)
        per_row = []
        for value in inferred.graph.value_info:
            dims = [dim.dim_value for dim in value.type.tensor_type.shape.dim]
            if dims and dims[0] == len(query):
                per_row.append(dims)
                self.assertLessEqual(np.prod(dims[1:]), 1, (value.name, dims))
        self.assertTrue(per_row)

    def test_kernel_pca_cosine_zero_and_near_zero_rows(self):
        # onnx/sklearn-onnx#1358
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                train = np.array([[2, 0], [0, 2], [-1, 0], [1, 2], [0, -1]], dtype=dtype)
                query = np.array([[0, 0], [np.finfo(dtype).eps, 0], [2, -3]], dtype=dtype)
                model = KernelPCA(kernel="cosine", n_components=2).fit(train)
                expected = model.transform(query)
                _, results = self._run_model(model, train[:1], query)
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        self.assertEqualArray(expected, actual[0], atol=1e-6)

    def test_polynomial_features_wide_inputs(self):
        # onnx/sklearn-onnx#1316
        for dtype in (np.float64, np.int64):
            with self.subTest(dtype=dtype):
                x = np.array([[16777217, 1], [2, 3]], dtype=dtype)
                model = PolynomialFeatures().fit(x)
                _, results = self._run_model(model, x[:1], x)
                expected = model.transform(x)
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        self.assertEqual(actual[0].dtype, expected.dtype)
                        np.testing.assert_array_equal(actual[0], expected)

    def test_kbins_double_boundaries_and_dtype(self):
        # onnx/sklearn-onnx#1314
        train = np.array([[0], [1], [2]], dtype=np.float64)
        for encode in ("ordinal", "onehot-dense"):
            for input_type, output_type in (
                (np.float64, None),
                (np.float64, np.float32),
                (np.float32, np.float64),
            ):
                below = np.nextafter(input_type(1), input_type(0))
                query = np.array([[below], [1]], dtype=input_type)
                model = KBinsDiscretizer(
                    n_bins=2, strategy="uniform", encode=encode, dtype=output_type
                ).fit(train)
                with self.subTest(encode=encode, input_type=input_type, output_type=output_type):
                    _, results = self._run_model(model, query[:1], query)
                    expected = model.transform(query)
                    for backend, actual in results:
                        with self.subTest(backend=backend):
                            self.assertEqual(actual[0].dtype, expected.dtype)
                            np.testing.assert_array_equal(actual[0], expected)

    def test_kbins_pipeline_preserves_dtype(self):
        # onnx/sklearn-onnx#1314
        for input_type, output_type in ((np.float32, np.float64), (np.float64, np.float32)):
            query = np.array([[0], [1], [2]], dtype=input_type)
            model = make_pipeline(
                KBinsDiscretizer(
                    n_bins=2, strategy="uniform", encode="ordinal", dtype=output_type
                ),
                StandardScaler(with_mean=False, with_std=False),
            ).fit(query)
            with self.subTest(input_type=input_type, output_type=output_type):
                _, results = self._run_model(model, query[:1], query)
                expected = model.transform(query)
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        self.assertEqual(actual[0].dtype, expected.dtype)
                        np.testing.assert_array_equal(actual[0], expected)

    def test_kbins_float32_input_preserves_double_edges(self):
        train = np.array([[0], [2 + 2**-24]], dtype=np.float64)
        query = np.array([[1], [np.nextafter(np.float32(1), np.float32(2))]], dtype=np.float32)
        model = KBinsDiscretizer(n_bins=2, strategy="uniform", encode="ordinal").fit(train)
        _, results = self._run_model(model, query[:1], query)
        for backend, actual in results:
            with self.subTest(backend=backend):
                np.testing.assert_array_equal(actual[0], model.transform(query))

    def test_power_transformer_missing_values(self):
        # onnx/sklearn-onnx#1317
        train = np.array([[1], [2], [3], [5], [9]], dtype=np.float32)
        query = np.array([[np.nan], [1], [2]], dtype=np.float32)
        for method in ("box-cox", "yeo-johnson"):
            for standardize in (False, True):
                with self.subTest(method=method, standardize=standardize):
                    model = PowerTransformer(method=method, standardize=standardize).fit(train)
                    self._check_transform(model, train[:1], query)

    def test_spline_degree_zero_right_endpoint(self):
        # onnx/sklearn-onnx#1336
        for dtype in (np.float32, np.float64):
            train = np.arange(5, dtype=dtype).reshape(-1, 1)
            query = np.array(
                [0, 0.5, 1, 3, np.nextafter(dtype(4), dtype(0)), 4], dtype=dtype
            ).reshape(-1, 1)
            for extrapolation in ("constant", "continue", "error", "periodic"):
                with self.subTest(dtype=dtype, extrapolation=extrapolation):
                    model = SplineTransformer(
                        n_knots=5, degree=0, extrapolation=extrapolation
                    ).fit(train)
                    self._check_transform(model, train[:1], query)

    def test_spline_periodic_outside_knots(self):
        for degree in (0, 1, 3):
            train = np.arange(5, dtype=np.float64).reshape(-1, 1)
            query = np.array([-8, -3.5, 0, 3.5, 4, 5, 8]).reshape(-1, 1)
            model = SplineTransformer(
                n_knots=5, degree=degree, extrapolation="periodic", include_bias=False
            ).fit(train)
            with self.subTest(degree=degree):
                self._check_transform(model, train[:1], query)

    def test_spline_error_outside_knots(self):
        train = np.arange(5, dtype=np.float32).reshape(-1, 1)
        model = SplineTransformer(n_knots=5, degree=0, extrapolation="error").fit(train)
        graph, _ = self._run_model(model, train[:1], train)
        query = np.array([[-0.5], [2]], dtype=np.float32)
        with self.assertRaises(ValueError):
            model.transform(query)
        with self.assertRaises(ValueError):
            ExtendedReferenceEvaluator(graph).run(None, {graph.graph.input[0].name: query})
        if has_onnxruntime():
            import onnxruntime

            session = onnxruntime.InferenceSession(
                graph.SerializeToString(), providers=["CPUExecutionProvider"]
            )
            with self.assertRaises(onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument):
                session.run(None, {graph.graph.input[0].name: query})

    def test_mlp_regressor_poisson(self):
        # onnx/sklearn-onnx#1335
        x = np.linspace(-1, 1, 20, dtype=np.float32).reshape(-1, 1)
        model = MLPRegressor(
            loss="poisson", solver="lbfgs", hidden_layer_sizes=(4,), random_state=0
        ).fit(x, np.exp(x[:, 0]))
        query = np.array([[-0.75], [0], [0.75]], dtype=np.float32)
        _, results = self._run_model(model, x[:1], query)
        for backend, actual in results:
            with self.subTest(backend=backend):
                np.testing.assert_allclose(actual[0].ravel(), model.predict(query), rtol=1e-5)

    def test_linear_discriminant_analysis_probabilities(self):
        # onnx/sklearn-onnx#1341
        rng = np.random.default_rng(7)
        train = rng.standard_normal((1000, 4))
        query = rng.standard_normal((30, 4))
        for n_classes in (2, 3):
            model = LinearDiscriminantAnalysis().fit(
                train, rng.integers(0, n_classes, size=len(train))
            )
            for dtype in (np.float32, np.float64):
                with self.subTest(n_classes=n_classes, dtype=dtype):
                    inputs = query.astype(dtype)
                    _, results = self._run_model(model, inputs[:1], inputs)
                    for backend, actual in results:
                        with self.subTest(backend=backend):
                            np.testing.assert_array_equal(actual[0], model.predict(inputs))
                            np.testing.assert_allclose(
                                actual[1], model.predict_proba(inputs), rtol=1e-5, atol=1e-6
                            )

    def test_multioutput_tree_float32_split_boundary(self):
        # onnx/sklearn-onnx#1340
        upper = np.float32(4)
        lower = np.nextafter(upper, np.float32(0))
        x = np.array([[lower], [upper]], dtype=np.float32)
        y = np.array([[0, 1], [1, 0]])
        models = (
            DecisionTreeClassifier(max_depth=1, random_state=0),
            RandomForestClassifier(n_estimators=2, bootstrap=False, max_depth=1, random_state=0),
        )
        for model in models:
            with self.subTest(model=type(model).__name__):
                model.fit(x, y)
                _, results = self._run_model(model, x[:1], x)
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        np.testing.assert_array_equal(actual[0], model.predict(x))
                        np.testing.assert_allclose(actual[1], np.stack(model.predict_proba(x)))

    def test_multioutput_tree_fractional_probabilities(self):
        # onnx/sklearn-onnx#1334
        x = np.arange(6, dtype=np.float32).reshape(-1, 1)
        y = np.array([[0, 0], [0, 1], [1, 1], [1, 1], [1, 1], [1, 0]])
        model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(
            x, y, sample_weight=[1, 2, 1, 3, 1, 2]
        )
        expected = np.stack(model.predict_proba(x))
        self.assertTrue(np.any((expected > 0) & (expected < 1)))
        _, results = self._run_model(model, x[:1], x)
        for backend, actual in results:
            with self.subTest(backend=backend):
                np.testing.assert_array_equal(actual[0], model.predict(x))
                np.testing.assert_allclose(actual[1], expected)

    def test_multioutput_trees_with_different_class_counts(self):
        x = np.arange(9, dtype=np.int64).reshape(-1, 1)
        labels = np.column_stack((x[:, 0] % 2, x[:, 0] % 3))
        models = (
            DecisionTreeClassifier(max_depth=3, random_state=0),
            ExtraTreeClassifier(max_depth=3, random_state=0),
            RandomForestClassifier(n_estimators=3, max_depth=3, random_state=0),
            ExtraTreesClassifier(n_estimators=3, max_depth=3, random_state=0),
        )
        for as_strings in (False, True):
            y = labels.astype(str) if as_strings else labels
            for model in models:
                model.fit(x, y)
                probabilities = model.predict_proba(x)
                expected = np.stack(
                    [np.pad(p, ((0, 0), (0, 3 - p.shape[1]))) for p in probabilities]
                )
                trees = getattr(model, "estimators_", [model])
                expected_paths = np.column_stack(
                    [
                        ["".join(map(str, row)) for row in tree.decision_path(x).toarray()]
                        for tree in trees
                    ]
                )
                expected_leaves = model.apply(x).reshape(len(x), -1)
                for opset in (TARGET_OPSET, {"": 20, "ai.onnx.ml": 5}):
                    with self.subTest(
                        model=type(model).__name__, strings=as_strings, opset=opset
                    ):
                        graph, results = self._run_model(
                            model,
                            x[:1],
                            x,
                            target_opset=opset,
                            options=ConvertOptions(decision_path=True, decision_leaf=True),
                        )
                        self.assertEqual(
                            [output.name for output in graph.graph.output][-2:],
                            ["decision_path", "decision_leaf"],
                        )
                        for backend, actual in results:
                            with self.subTest(backend=backend):
                                np.testing.assert_array_equal(actual[0], model.predict(x))
                                np.testing.assert_allclose(actual[1], expected, atol=1e-6)
                                np.testing.assert_array_equal(actual[2], expected_paths)
                                np.testing.assert_array_equal(actual[3], expected_leaves)

    def test_multioutput_tree_double_inputs_at_float32_boundary(self):
        upper = np.float32(4)
        lower = np.nextafter(upper, np.float32(0))
        midpoint = (np.float64(lower) + np.float64(upper)) / 2
        train = np.array([[lower], [upper]], dtype=np.float64)
        query = np.array(
            [lower, np.nextafter(midpoint, -np.inf), midpoint, upper], dtype=np.float64
        ).reshape(-1, 1)
        y = np.array([[0, 1], [1, 0]])
        for opset in (TARGET_OPSET, {"": 20, "ai.onnx.ml": 5}):
            model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(train, y)
            with self.subTest(opset=opset):
                _, results = self._run_model(model, train[:1], query, target_opset=opset)
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        np.testing.assert_array_equal(actual[0], model.predict(query))
                        np.testing.assert_allclose(
                            actual[1], np.stack(model.predict_proba(query))
                        )

    def test_multioutput_tree_missing_values(self):
        x = np.array([[0], [1], [2], [3], [np.nan]], dtype=np.float32)
        for missing in (0, 1):
            y = np.array([[0, 0], [0, 1], [1, 1], [1, 0], [missing, missing]])
            model = DecisionTreeClassifier(max_depth=2, random_state=0).fit(x, y)
            for opset in ({"": 18, "ai.onnx.ml": 3}, {"": 20, "ai.onnx.ml": 5}):
                with self.subTest(missing=missing, opset=opset):
                    _, results = self._run_model(model, x[:1], x, target_opset=opset)
                    for backend, actual in results:
                        with self.subTest(backend=backend):
                            np.testing.assert_array_equal(actual[0], model.predict(x))
                            np.testing.assert_allclose(
                                actual[1], np.stack(model.predict_proba(x))
                            )

    def test_stacking_binary_decision_functions(self):
        # onnx/sklearn-onnx#1339
        x, y = load_breast_cancer(return_X_y=True)
        x = StandardScaler().fit_transform(x).astype(np.float32)
        cases = (
            ("decision_function", LogisticRegression(), False),
            ("auto", LinearSVC(random_state=0), True),
        )
        for method, second, passthrough in cases:
            with self.subTest(method=method, passthrough=passthrough):
                model = StackingClassifier(
                    estimators=[("first", LogisticRegression(C=0.3)), ("second", second)],
                    stack_method=method,
                    passthrough=passthrough,
                    cv=3,
                ).fit(x, y)
                _, results = self._run_model(model, x[:1], x)
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        np.testing.assert_array_equal(actual[0], model.predict(x))
                        np.testing.assert_allclose(
                            actual[1], model.predict_proba(x), rtol=1e-5, atol=1e-6
                        )

    def test_svc_multiclass_break_ties(self):
        # onnx/sklearn-onnx#1338
        x, y = load_digits(return_X_y=True)
        train, query, labels, _ = train_test_split(
            x, y, test_size=0.4, random_state=0, stratify=y
        )
        scaler = StandardScaler().fit(train)
        train = scaler.transform(train).astype(np.float32)
        query = scaler.transform(query).astype(np.float32)
        for probability in (False, True):
            with self.subTest(probability=probability):
                target = (
                    np.array([f"digit-{label}" for label in labels])
                    if probability
                    else 3 * labels + 10
                )
                model = SVC(kernel="linear", C=0.2, probability=probability, random_state=0).fit(
                    train, target
                )
                by_vote = model.predict(query)
                model.set_params(break_ties=True)
                self.assertTrue(np.any(model.predict(query) != by_vote))
                _, results = self._run_model(
                    model,
                    train[:1],
                    query,
                    options=ConvertOptions(decision_function=not probability),
                )
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        np.testing.assert_array_equal(actual[0], model.predict(query))
                        if probability:
                            np.testing.assert_allclose(
                                actual[1], model.predict_proba(query), rtol=1e-4, atol=1e-5
                            )
                        else:
                            np.testing.assert_allclose(
                                actual[1], model.decision_function(query), rtol=1e-4, atol=1e-5
                            )

    def test_svc_multiclass_break_ties_kernels_and_old_opset(self):
        x, y = load_iris(return_X_y=True)
        x = StandardScaler().fit_transform(x)
        for kernel in ("rbf", "poly", "sigmoid"):
            model = SVC(kernel=kernel, probability=True, break_ties=True, random_state=0).fit(
                x, y
            )
            for dtype in (np.float32, np.float64):
                query = x[::5].astype(dtype)
                for opset in (11, TARGET_OPSET):
                    with self.subTest(kernel=kernel, dtype=dtype, opset=opset):
                        _, results = self._run_model(model, query[:1], query, target_opset=opset)
                        for backend, actual in results:
                            with self.subTest(backend=backend):
                                np.testing.assert_array_equal(actual[0], model.predict(query))
                                np.testing.assert_allclose(
                                    actual[1], model.predict_proba(query), rtol=1e-4, atol=1e-5
                                )

    def test_svc_binary_decision_output(self):
        x, y = load_iris(return_X_y=True)
        x, y = x[y < 2].astype(np.float32), y[y < 2]
        for probability in (False, True):
            model = SVC(probability=probability, random_state=0).fit(x, y)
            with self.subTest(probability=probability):
                _, results = self._run_model(
                    model, x[:1], x, options=ConvertOptions(decision_function=True)
                )
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        np.testing.assert_array_equal(actual[0], model.predict(x))
                        np.testing.assert_allclose(
                            actual[-1], model.decision_function(x), rtol=1e-4, atol=1e-5
                        )
                        if probability:
                            np.testing.assert_allclose(
                                actual[1], model.predict_proba(x), rtol=1e-4, atol=1e-5
                            )

    def test_svc_multiclass_decision_output_without_break_ties(self):
        x, y = load_iris(return_X_y=True)
        x = StandardScaler().fit_transform(x).astype(np.float32)
        for classifier in (SVC, NuSVC):
            for shape in ("ovr", "ovo"):
                for probability in (False, True):
                    model = classifier(
                        decision_function_shape=shape, probability=probability, random_state=0
                    ).fit(x, y)
                    with self.subTest(
                        classifier=classifier.__name__, shape=shape, probability=probability
                    ):
                        _, results = self._run_model(
                            model, x[:1], x, options=ConvertOptions(decision_function=True)
                        )
                        for backend, actual in results:
                            with self.subTest(backend=backend):
                                np.testing.assert_array_equal(actual[0], model.predict(x))
                                np.testing.assert_allclose(
                                    actual[-1], model.decision_function(x), rtol=1e-4, atol=1e-5
                                )
                                if probability:
                                    np.testing.assert_allclose(
                                        actual[1], model.predict_proba(x), rtol=1e-4, atol=1e-5
                                    )

    def test_svc_multiclass_zero_votes(self):
        x = np.zeros((6, 1), dtype=np.float32)
        y = np.array([0, 1, 2, 0, 1, 2])
        for break_ties in (False, True):
            model = SVC(kernel="linear", break_ties=break_ties).fit(x, y)
            with self.subTest(break_ties=break_ties):
                _, results = self._run_model(
                    model, x[:1], x, options=ConvertOptions(decision_function=True)
                )
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        np.testing.assert_array_equal(actual[0], model.predict(x))
                        np.testing.assert_allclose(actual[1], model.decision_function(x))

    def test_voting_default_flatten_transform(self):
        # onnx/sklearn-onnx#1287
        rng = np.random.RandomState(0)
        x = rng.randn(200, 4).astype(np.float32)
        for n_classes in (2, 3):
            y = np.digitize(x[:, 0], np.linspace(-1, 1, n_classes - 1))
            for voting in ("hard", "soft"):
                with self.subTest(n_classes=n_classes, voting=voting):
                    model = VotingClassifier(
                        voting=voting,
                        estimators=[
                            ("lr", LogisticRegression()),
                            ("tree", DecisionTreeClassifier(max_depth=3)),
                        ],
                    ).fit(x, y)
                    self.assertTrue(model.flatten_transform)
                    _, results = self._run_model(model, x[:1], x)
                    for backend, actual in results:
                        with self.subTest(backend=backend):
                            np.testing.assert_array_equal(actual[0], model.predict(x))
                            if voting == "soft":
                                np.testing.assert_allclose(
                                    actual[1], model.predict_proba(x), atol=1e-5
                                )

    def test_oneclass_svm_score_samples(self):
        # onnx/sklearn-onnx#1323
        x = np.array([[-3, 0], [-1, 1], [0, 0], [1, 1], [3, 0]], dtype=np.float32)
        model = OneClassSVM().fit(x)
        graph, results = self._run_model(
            model, x[:1], x, options=ConvertOptions(score_samples=True)
        )
        self.assertEqual(
            [output.name for output in graph.graph.output], ["label", "scores", "score_samples"]
        )
        for backend, actual in results:
            with self.subTest(backend=backend):
                self.assertEqual(len(actual), 3)
                self.assertEqual(actual[2].shape, (len(x), 1))
                np.testing.assert_array_equal(actual[0].ravel(), model.predict(x))
                np.testing.assert_allclose(
                    actual[1].ravel(), model.decision_function(x), atol=1e-4
                )
                np.testing.assert_allclose(actual[2].ravel(), model.score_samples(x), atol=1e-4)

    def test_oneclass_svm_score_samples_pipeline(self):
        x = np.array([[-3, 0], [-1, 1], [0, 0], [1, 1], [3, 0]], dtype=np.float32)
        model = make_pipeline(StandardScaler(), OneClassSVM()).fit(x)
        for option in (True, {OneClassSVM}, {"main__oneclasssvm"}):
            with self.subTest(option=option):
                _, results = self._run_model(
                    model, x[:1], x, options=ConvertOptions(score_samples=option)
                )
                for backend, actual in results:
                    with self.subTest(backend=backend):
                        self.assertEqual(len(actual), 3)
                        np.testing.assert_array_equal(actual[0], model.predict(x))
                        np.testing.assert_allclose(
                            actual[1], model.decision_function(x), atol=1e-4
                        )
                        self.assertEqual(actual[2].shape, (len(x), 1))
                        np.testing.assert_allclose(
                            actual[2].ravel(), model.score_samples(x), atol=1e-4
                        )

    def test_normalizer_zero_rows_old_opsets(self):
        # onnx/sklearn-onnx#1310
        x = np.array([[0, 0], [3, 4]], dtype=np.float32)
        for opset in (7, 8):
            for norm in ("l1", "l2"):
                with self.subTest(opset=opset, norm=norm):
                    self._check_transform(
                        Normalizer(norm=norm).fit(x), x[:1], x, target_opset=opset
                    )

    def test_polynomial_features_bias_only(self):
        # onnx/sklearn-onnx#1284
        for dtype in (np.float32, np.float64, np.int64):
            x = np.array([[0, 2], [3, -4], [5, 6]], dtype=dtype)
            for degree, interaction_only in ((0, False), ((0, 0), False), ((3, 3), True)):
                model = PolynomialFeatures(degree=degree, interaction_only=interaction_only).fit(
                    x
                )
                for opset in (9, 18, TARGET_OPSET):
                    with self.subTest(dtype=dtype, degree=degree, opset=opset):
                        _, results = self._run_model(model, x, x, target_opset=opset)
                        expected = model.transform(x)
                        for backend, actual in results:
                            with self.subTest(backend=backend):
                                self.assertEqual(actual[0].dtype, expected.dtype)
                                self.assertEqual(actual[0].shape, (x.shape[0], 1))
                                np.testing.assert_array_equal(actual[0], expected)

    def test_decision_tree_multioutput_nan(self):
        # onnx/sklearn-onnx#1333
        x = np.array([[0], [1], [2], [3], [np.nan], [np.nan]], dtype=np.float32)
        y = np.array([[0, 1], [0, 1], [1, 0], [1, 0], [0, 1], [0, 1]])
        model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(x, y)
        self.assertEqual(model.tree_.missing_go_to_left[0], 1)
        query = np.array([[np.nan], [0], [3]], dtype=np.float32)
        _, results = self._run_model(model, x, query)
        for backend, actual in results:
            with self.subTest(backend=backend):
                np.testing.assert_array_equal(actual[0], model.predict(query))
                np.testing.assert_allclose(
                    actual[1], np.stack(model.predict_proba(query)), atol=1e-6
                )

    def test_stacking_classifier_predict_features(self):
        # onnx/sklearn-onnx#1337
        x, y = load_wine(return_X_y=True)
        x = x.astype(np.float32)
        y = 10 + 5 * y
        for passthrough in (False, True):
            model = StackingClassifier(
                estimators=[
                    ("shallow", DecisionTreeClassifier(max_depth=2, random_state=0)),
                    ("deep", DecisionTreeClassifier(max_depth=4, random_state=0)),
                ],
                final_estimator=DecisionTreeClassifier(max_depth=3, random_state=0),
                stack_method="predict",
                passthrough=passthrough,
            ).fit(x, y)
            _, results = self._run_model(model, x[:1], x)
            for backend, actual in results:
                with self.subTest(passthrough=passthrough, backend=backend):
                    np.testing.assert_array_equal(actual[0], model.predict(x))
                    np.testing.assert_allclose(actual[1], model.predict_proba(x), atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
