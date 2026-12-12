"""
Unit tests for yobx.tensorflow converters.
"""

import unittest
import numpy as np
import tensorflow as tf
from yobx.ext_test_case import requires_tensorflow, has_onnxruntime
from yobx.reference.reference_inference_session import ReferenceInferenceSession
from yobx.reference import ExtendedReferenceEvaluator
from unittests.tensorflow._common import TensorFlowExportTestCase


def _ort_run(onx, feeds):
    """Run an ONNX model with onnxruntime (or onnx-light if missing); returns the first output."""
    if has_onnxruntime():
        from onnxruntime import InferenceSession

        sess = InferenceSession(onx.SerializeToString(), providers=["CPUExecutionProvider"])
    else:
        sess = ReferenceInferenceSession(onx.SerializeToString())
    return sess.run(None, feeds)[0]


@requires_tensorflow("2.18")
class TestTensorflowBaseConverters(TensorFlowExportTestCase):
    def test_dense_linear(self):
        """Converts a linear Dense layer to MatMul+Add or fused Gemm."""
        model = tf.keras.Sequential([tf.keras.layers.Dense(4, input_shape=(3,))])
        X = np.random.rand(5, 3).astype(np.float32)
        onx = self.export(model, (X,), target_opset=21)

        op_types = [n.op_type for n in onx.graph.node]
        self.assertTrue({"MatMul", "Gemm"}.intersection(op_types), op_types)

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, feeds)[0]
        expected = model(X).numpy()
        self.assertEqualArray(expected, result, atol=1e-5)

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_dense_relu(self):
        """Dense layer with relu activation."""
        model = tf.keras.Sequential(
            [tf.keras.layers.Dense(8, activation="relu", input_shape=(4,))]
        )
        X = np.random.rand(6, 4).astype(np.float32)

        onx = self.export(model, (X,), target_opset=21)

        op_types = [n.op_type for n in onx.graph.node]
        self.assertTrue({"MatMul", "Gemm"}.intersection(op_types), op_types)
        self.assertIn("Relu", op_types)

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, feeds)[0]
        expected = model(X).numpy()
        self.assertEqualArray(expected, result, atol=1e-3)

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-3)

    def test_dense_sigmoid(self):
        """Dense layer with sigmoid activation."""
        model = tf.keras.Sequential(
            [tf.keras.layers.Dense(2, activation="sigmoid", input_shape=(3,))]
        )
        X = np.random.rand(4, 3).astype(np.float32)

        onx = self.export(model, (X,), target_opset=21)

        op_types = [n.op_type for n in onx.graph.node]
        self.assertIn("Sigmoid", op_types)

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, feeds)[0]
        expected = model(X).numpy()
        self.assertEqualArray(expected, result, atol=1e-5)

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_elu(self):
        """TF Elu → ONNX Elu."""
        x = np.array([[-1.0, 0.0, 1.0, 2.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.nn.elu(t)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Elu", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_selu(self):
        """TF Selu → ONNX Selu."""
        x = np.array([[-1.0, 0.0, 1.0, 2.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.nn.selu(t)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Selu", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_leaky_relu(self):
        """TF LeakyRelu → ONNX LeakyRelu."""
        x = np.array([[-2.0, -1.0, 0.0, 1.0, 2.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.nn.leaky_relu(t, alpha=0.2)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("LeakyRelu", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_sequential_multi_layer(self):
        """Sequential model with multiple Dense layers."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(8, activation="relu", input_shape=(4,)),
                tf.keras.layers.Dense(4, activation="relu"),
                tf.keras.layers.Dense(2),
            ]
        )
        X = np.random.rand(5, 4).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)

        op_types = [n.op_type for n in onx.graph.node]
        self.assertTrue({"MatMul", "Gemm"}.intersection(op_types), op_types)
        self.assertIn("Relu", op_types)

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, result, atol=1e-3)

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-3)

    def test_sequential_dynamic_shape(self):
        """Sequential model with an explicit dynamic batch dimension."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(4, activation="relu", input_shape=(3,)),
                tf.keras.layers.Dense(2),
            ]
        )
        X = np.random.rand(7, 3).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(
            model,
            (X,),
            target_opset=21,
            dynamic_shapes=({0: "batch"},),
            test_inputs=((X,), (X[:2],)),
        )

        input_shape = onx.graph.input[0].type.tensor_type.shape
        # The first dimension should be dynamic (a dim_param, not a fixed dim_value).
        self.assertNotEqual(input_shape.dim[0].dim_value, 7)

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, result, atol=1e-5)

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_sequential_initializer_confusion_regression(self):
        """Regression: multi-layer Sequential models must produce numerically correct outputs.

        Verifies that conversion does not raise and that the ONNX model matches
        TF predictions, covering the previously broken code path where variable
        handles were paired with the wrong tf.Variable values.
        """
        model = tf.keras.Sequential(
            [tf.keras.layers.Dense(4, input_shape=(3,)), tf.keras.layers.Dense(2)]
        )
        X = np.random.rand(5, 3).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, result, atol=1e-5)

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_plain_tf_function_no_keras(self):
        """A model defined as a plain @tf.function with no Keras layers.

        The function captures ``W`` and ``b`` as tf.Variable closures so that
        the converter can pick them up as graph initializers.  This exercises
        the ``hasattr(model, "get_concrete_function")`` branch in
        :func:`yobx.tensorflow.to_onnx`.
        """
        W = tf.Variable(np.random.rand(3, 4).astype(np.float32))
        b = tf.Variable(np.random.rand(4).astype(np.float32))

        @tf.function
        def model(x):
            return tf.nn.relu(tf.matmul(x, W) + b)

        X = np.random.rand(5, 3).astype(np.float32)
        onx = self.export(model, (X,), target_opset=21)

        op_types = [n.op_type for n in onx.graph.node]
        self.assertIn("Gemm", op_types)
        self.assertIn("Relu", op_types)

        expected = model(X).numpy()

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X:0": X})[0]
        self.assertEqualArray(expected, result, atol=1e-5)

        ort_session = self.check_ort(onx)
        ort_result = ort_session.run(None, {"X:0": X})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_tf_module_no_keras(self):
        """A model defined as a tf.Module subclass with no Keras dependency.

        ``tf.Module`` holds trainable variables but does not inherit from any
        Keras class.  Because ``__call__`` is a plain Python method without a
        ``get_concrete_function`` attribute, :func:`yobx.tensorflow.to_onnx`
        wraps it in ``tf.function`` internally (the ``else`` branch).
        """

        class LinearRelu(tf.Module):
            def __init__(self):
                super().__init__()
                self.W = tf.Variable(np.random.rand(3, 4).astype(np.float32))
                self.b = tf.Variable(np.random.rand(4).astype(np.float32))

            def __call__(self, x):
                return tf.nn.relu(tf.matmul(x, self.W) + self.b)

        model = LinearRelu()
        X = np.random.rand(5, 3).astype(np.float32)
        onx = self.export(model, (X,), target_opset=21)

        op_types = [n.op_type for n in onx.graph.node]
        self.assertIn("Gemm", op_types)
        self.assertIn("Relu", op_types)

        expected = model(X).numpy()

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X:0": X})[0]
        self.assertEqualArray(expected, result, atol=1e-5)

        ort_session = self.check_ort(onx)
        ort_result = ort_session.run(None, {"X:0": X})[0]
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_custom_op_converter_with_extra_converters(self):
        """extra_converters can override how a specific TF op type is converted."""
        model = tf.keras.Sequential(
            [tf.keras.layers.Dense(4, activation="relu", input_shape=(3,))]
        )
        X = np.random.rand(5, 3).astype(np.float32)

        called = []

        def custom_relu_converter(g, sts, outputs, op):
            """Override: apply Relu but also track the call."""
            called.append(True)
            return g.op.Relu(op.inputs[0].name, outputs=outputs, name="custom_relu")

        onx = self.export(
            model, (X,), target_opset=21, extra_converters={"Relu": custom_relu_converter}
        )

        self.assertTrue(called, "custom Relu converter was not called")
        op_types = [n.op_type for n in onx.graph.node]
        self.assertIn("Relu", op_types)

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, feeds)[0]
        expected = model(X).numpy()
        self.assertEqualArray(expected, result, atol=1e-5)

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)


@requires_tensorflow("2.18")
class TestTensorflowBinaryOpConverters(TensorFlowExportTestCase):
    """Tests for the binary-op converters added in binary_ops.py."""

    def _run_binary_op(self, tf_fn, a, b, disable_ort=False):
        """Trace tf_fn(a, b) to ONNX and compare TF vs ONNX vs ORT results."""

        @tf.function
        def model(x, y):
            return tf_fn(x, y)

        onx = self.export(model, (a, b), target_opset=21, input_names=["X", "Y"])
        expected = model(a, b).numpy()

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X:0": a, "Y:0": b})[0]
        self.assertEqualArray(expected, result, atol=1e-5)

        if disable_ort:
            # Some operator is not implemented in onnxruntime.
            return onx
        ort_result = _ort_run(onx, {"X:0": a, "Y:0": b})
        self.assertEqualArray(expected, ort_result, atol=1e-5)
        return onx

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    def test_sub(self):
        """TF Sub → ONNX Sub."""
        a = np.random.rand(3, 4).astype(np.float32)
        b = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_binary_op(tf.subtract, a, b)
        self.assertIn("Sub", [n.op_type for n in onx.graph.node])

    def test_mul(self):
        """TF Mul → ONNX Mul."""
        a = np.random.rand(3, 4).astype(np.float32)
        b = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_binary_op(tf.multiply, a, b)
        self.assertIn("Mul", [n.op_type for n in onx.graph.node])

    def test_real_div(self):
        """TF RealDiv → ONNX Div."""
        a = np.random.rand(3, 4).astype(np.float32) + 0.5
        b = np.random.rand(3, 4).astype(np.float32) + 0.5
        onx = self._run_binary_op(tf.divide, a, b)
        self.assertIn("Div", [n.op_type for n in onx.graph.node])

    def test_minimum(self):
        """TF Minimum → ONNX Min."""
        a = np.random.rand(3, 4).astype(np.float32)
        b = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_binary_op(tf.minimum, a, b)
        self.assertIn("Min", [n.op_type for n in onx.graph.node])

    def test_maximum(self):
        """TF Maximum → ONNX Max."""
        a = np.random.rand(3, 4).astype(np.float32)
        b = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_binary_op(tf.maximum, a, b)
        self.assertIn("Max", [n.op_type for n in onx.graph.node])

    def test_pow(self):
        """TF Pow → ONNX Pow."""
        a = np.random.rand(3, 4).astype(np.float32) + 0.1
        b = np.random.rand(3, 4).astype(np.float32) + 0.1
        onx = self._run_binary_op(tf.pow, a, b)
        self.assertIn("Pow", [n.op_type for n in onx.graph.node])

    def test_squared_difference(self):
        """TF SquaredDifference → ONNX Sub + Mul."""
        a = np.random.rand(3, 4).astype(np.float32)
        b = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_binary_op(tf.math.squared_difference, a, b)
        op_types = [n.op_type for n in onx.graph.node]
        self.assertIn("Sub", op_types)
        self.assertIn("Mul", op_types)

    def test_floor_mod(self):
        """Exports floating-point FloorMod as valid ONNX for both runtimes."""
        a = (np.random.rand(3, 4).astype(np.float32) * 10 + 1).astype(np.float32)
        b = (np.random.rand(3, 4).astype(np.float32) * 3 + 1).astype(np.float32)
        onx = self._run_binary_op(tf.math.floormod, a, b)
        self.assertIn("Mod", [n.op_type for n in onx.graph.node])

    def test_floor_mod_signs_and_dtypes(self):
        """Preserves divisor-sign remainders and dividend-sign exact zeros."""
        from onnx_light.onnx import checker

        for dtype in (np.float32, np.float64, np.int32, np.int64):
            with self.subTest(dtype=dtype):
                a = np.array([-7, 7, -7, 7, -4, 4, -0.0, 0.0], dtype=dtype)
                b = np.array([3, -3, -3, 3, 2, -2, 2, -2], dtype=dtype)
                artifact = self._run_binary_op(tf.math.floormod, a, b)
                checker.check_model(artifact.proto)
                expected = tf.math.floormod(a, b).numpy()
                feeds = {"X:0": a, "Y:0": b}
                for result in (
                    ExtendedReferenceEvaluator(artifact).run(None, feeds)[0],
                    _ort_run(artifact, feeds),
                ):
                    self.assertEqualArray(expected, result, atol=0, rtol=0)
                    if np.issubdtype(dtype, np.floating):
                        self.assertEqualArray(np.signbit(expected), np.signbit(result))

    def test_truncate_mod(self):
        """TF TruncateMod → ONNX Mod(fmod=1)."""
        a = (np.random.rand(3, 4).astype(np.float32) * 10 + 1).astype(np.float32)
        b = (np.random.rand(3, 4).astype(np.float32) * 3 + 1).astype(np.float32)
        onx = self._run_binary_op(tf.truncatemod, a, b)
        self.assertIn("Mod", [n.op_type for n in onx.graph.node])

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------

    def test_equal(self):
        """TF Equal → ONNX Equal."""
        a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        b = np.array([[1.0, 0.0, 3.0], [4.0, 9.0, 6.0]], dtype=np.float32)
        onx = self._run_binary_op(tf.equal, a, b)
        self.assertIn("Equal", [n.op_type for n in onx.graph.node])

    def test_not_equal(self):
        """TF NotEqual → ONNX Not(Equal)."""
        a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        b = np.array([[1.0, 0.0, 3.0], [4.0, 9.0, 6.0]], dtype=np.float32)
        onx = self._run_binary_op(tf.not_equal, a, b)
        op_types = [n.op_type for n in onx.graph.node]
        self.assertIn("Equal", op_types)
        self.assertIn("Not", op_types)

    def test_greater(self):
        """TF Greater → ONNX Greater."""
        a = np.random.rand(3, 4).astype(np.float32)
        b = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_binary_op(tf.greater, a, b)
        self.assertIn("Greater", [n.op_type for n in onx.graph.node])

    def test_greater_equal(self):
        """TF GreaterEqual → ONNX GreaterOrEqual."""
        a = np.random.rand(3, 4).astype(np.float32)
        b = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_binary_op(tf.greater_equal, a, b)
        self.assertIn("GreaterOrEqual", [n.op_type for n in onx.graph.node])

    def test_less(self):
        """TF Less → ONNX Less."""
        a = np.random.rand(3, 4).astype(np.float32)
        b = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_binary_op(tf.less, a, b)
        self.assertIn("Less", [n.op_type for n in onx.graph.node])

    def test_less_equal(self):
        """TF LessEqual → ONNX LessOrEqual."""
        a = np.random.rand(3, 4).astype(np.float32)
        b = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_binary_op(tf.less_equal, a, b)
        self.assertIn("LessOrEqual", [n.op_type for n in onx.graph.node])

    # ------------------------------------------------------------------
    # Logical
    # ------------------------------------------------------------------

    def test_logical_and(self):
        """TF LogicalAnd → ONNX And."""
        a = np.array([[True, False, True], [False, True, False]])
        b = np.array([[True, True, False], [False, False, True]])
        onx = self._run_binary_op(tf.logical_and, a, b)
        self.assertIn("And", [n.op_type for n in onx.graph.node])

    def test_logical_not(self):
        """TF LogicalNot → ONNX Not."""
        a = np.array([[True, False, True], [False, True, False]])

        @tf.function
        def model(x):
            return tf.logical_not(x)

        onx = self.export(model, (a,), target_opset=21, input_names=["X"])
        expected = model(a).numpy()

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X:0": a})[0]
        self.assertEqualArray(expected, result)

        ort_result = _ort_run(onx, {"X:0": a})
        self.assertEqualArray(expected, ort_result)
        self.assertIn("Not", [n.op_type for n in onx.graph.node])

    def test_logical_or(self):
        """TF LogicalOr → ONNX Or."""
        a = np.array([[True, False, True], [False, True, False]])
        b = np.array([[True, True, False], [False, False, True]])
        onx = self._run_binary_op(tf.logical_or, a, b)
        self.assertIn("Or", [n.op_type for n in onx.graph.node])

    def test_logical_xor(self):
        """TF LogicalXor → ONNX Xor."""
        a = np.array([[True, False, True], [False, True, False]])
        b = np.array([[True, True, False], [False, False, True]])
        self._run_binary_op(tf.math.logical_xor, a, b)
        # Xor may be not used...

    def test_dense_linear_large_model(self):
        """to_onnx with large_model=True returns an ExportArtifact with container set."""
        from yobx.container import ExportArtifact, ExtendedModelContainer

        model = tf.keras.Sequential([tf.keras.layers.Dense(4, input_shape=(3,))])
        X = np.random.rand(5, 3).astype(np.float32)
        artifact = self.export(model, (X,), target_opset=21, large_model=True)
        self.assertIsInstance(artifact, ExportArtifact)
        self.assertIsInstance(artifact.container, ExtendedModelContainer)


@requires_tensorflow("2.18")
class TestTensorflowUnaryOpConverters(TensorFlowExportTestCase):
    """Tests for the unary element-wise op converters in unary_ops.py."""

    def _run_unary_op(self, tf_fn, x, disable_ort=False):
        """Trace tf_fn(x) to ONNX and compare TF vs ONNX vs ORT results."""

        @tf.function
        def model(inp):
            return tf_fn(inp)

        onx = self.export(model, (x,), target_opset=21, input_names=["X"])
        expected = model(x).numpy()

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X:0": x})[0]
        self.assertEqualArray(expected, result, atol=1e-5)

        if disable_ort:
            return onx
        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-5)
        return onx

    # ------------------------------------------------------------------
    # Exponential / Logarithm
    # ------------------------------------------------------------------

    def test_exp(self):
        """TF Exp → ONNX Exp."""
        x = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_unary_op(tf.exp, x)
        self.assertIn("Exp", [n.op_type for n in onx.graph.node])

    def test_log(self):
        """TF Log → ONNX Log."""
        x = np.random.rand(3, 4).astype(np.float32) + 0.1
        onx = self._run_unary_op(tf.math.log, x)
        self.assertIn("Log", [n.op_type for n in onx.graph.node])

    # ------------------------------------------------------------------
    # Trigonometric
    # ------------------------------------------------------------------

    def test_cos(self):
        """TF Cos → ONNX Cos."""
        x = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_unary_op(tf.math.cos, x)
        self.assertIn("Cos", [n.op_type for n in onx.graph.node])

    def test_sin(self):
        """TF Sin → ONNX Sin."""
        x = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_unary_op(tf.math.sin, x)
        self.assertIn("Sin", [n.op_type for n in onx.graph.node])

    def test_tan(self):
        """TF Tan → ONNX Tan."""
        x = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_unary_op(tf.math.tan, x)
        self.assertIn("Tan", [n.op_type for n in onx.graph.node])

    def test_acos(self):
        """TF Acos → ONNX Acos."""
        x = np.random.rand(3, 4).astype(np.float32) * 2 - 1
        onx = self._run_unary_op(tf.math.acos, x)
        self.assertIn("Acos", [n.op_type for n in onx.graph.node])

    def test_asin(self):
        """TF Asin → ONNX Asin."""
        x = np.random.rand(3, 4).astype(np.float32) * 2 - 1
        onx = self._run_unary_op(tf.math.asin, x)
        self.assertIn("Asin", [n.op_type for n in onx.graph.node])

    def test_atan(self):
        """TF Atan → ONNX Atan."""
        x = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_unary_op(tf.math.atan, x)
        self.assertIn("Atan", [n.op_type for n in onx.graph.node])

    # ------------------------------------------------------------------
    # Hyperbolic
    # ------------------------------------------------------------------

    def test_cosh(self):
        """TF Cosh → ONNX Cosh."""
        x = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_unary_op(tf.math.cosh, x)
        self.assertIn("Cosh", [n.op_type for n in onx.graph.node])

    def test_sinh(self):
        """TF Sinh → ONNX Sinh."""
        x = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_unary_op(tf.math.sinh, x)
        self.assertIn("Sinh", [n.op_type for n in onx.graph.node])

    # ------------------------------------------------------------------
    # Rounding / Magnitude
    # ------------------------------------------------------------------

    def test_abs(self):
        """TF Abs → ONNX Abs."""
        x = np.random.rand(3, 4).astype(np.float32) - 0.5
        onx = self._run_unary_op(tf.math.abs, x)
        self.assertIn("Abs", [n.op_type for n in onx.graph.node])

    def test_neg(self):
        """TF Neg → ONNX Neg."""
        x = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_unary_op(tf.math.negative, x)
        self.assertIn("Neg", [n.op_type for n in onx.graph.node])

    def test_sign(self):
        """TF Sign → ONNX Sign."""
        x = np.random.rand(3, 4).astype(np.float32) - 0.5
        onx = self._run_unary_op(tf.math.sign, x)
        self.assertIn("Sign", [n.op_type for n in onx.graph.node])

    def test_floor(self):
        """TF Floor → ONNX Floor."""
        x = np.random.rand(3, 4).astype(np.float32) * 10 - 5
        onx = self._run_unary_op(tf.math.floor, x)
        self.assertIn("Floor", [n.op_type for n in onx.graph.node])

    def test_ceil(self):
        """TF Ceil → ONNX Ceil."""
        x = np.random.rand(3, 4).astype(np.float32) * 10 - 5
        onx = self._run_unary_op(tf.math.ceil, x)
        self.assertIn("Ceil", [n.op_type for n in onx.graph.node])

    def test_round(self):
        """TF Round → ONNX Round."""
        x = np.random.rand(3, 4).astype(np.float32) * 10 - 5
        onx = self._run_unary_op(tf.math.round, x)
        self.assertIn("Round", [n.op_type for n in onx.graph.node])

    # ------------------------------------------------------------------
    # Square-root family
    # ------------------------------------------------------------------

    def test_sqrt(self):
        """TF Sqrt → ONNX Sqrt."""
        x = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_unary_op(tf.math.sqrt, x)
        self.assertIn("Sqrt", [n.op_type for n in onx.graph.node])

    def test_rsqrt(self):
        """TF Rsqrt → ONNX Reciprocal(Sqrt(x))."""
        x = np.random.rand(3, 4).astype(np.float32) + 0.1
        onx = self._run_unary_op(tf.math.rsqrt, x)
        op_types = [n.op_type for n in onx.graph.node]
        self.assertIn("Sqrt", op_types)
        self.assertIn("Reciprocal", op_types)

    def test_square(self):
        """TF Square → ONNX Mul(x, x)."""
        x = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_unary_op(tf.math.square, x)
        self.assertIn("Mul", [n.op_type for n in onx.graph.node])

    def test_reciprocal(self):
        """TF Reciprocal → ONNX Reciprocal."""
        x = np.random.rand(3, 4).astype(np.float32) + 0.1
        onx = self._run_unary_op(tf.math.reciprocal, x)
        self.assertIn("Reciprocal", [n.op_type for n in onx.graph.node])


@requires_tensorflow("2.18")
class TestTensorflowConvPoolPadConverters(TensorFlowExportTestCase):
    """Tests for Conv2D, MaxPool, AvgPool, Pad, PadV2, and MirrorPad converters."""

    # ------------------------------------------------------------------
    # Pad / PadV2 / MirrorPad
    # ------------------------------------------------------------------

    def test_pad_constant(self):
        """TF Pad (zero padding) → ONNX Pad."""
        x = np.random.rand(2, 4, 4, 3).astype(np.float32)

        @tf.function
        def fn(t):
            return tf.pad(t, [[0, 0], [1, 1], [1, 1], [0, 0]])

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Pad", [n.op_type for n in onx.graph.node])

        expected = fn(x).numpy()
        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X:0": x})[0]
        self.assertEqualArray(expected, result, atol=1e-6)

        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    def test_pad_v2_constant_value(self):
        """TF PadV2 (constant value padding) → ONNX Pad."""
        x = np.random.rand(2, 4, 4, 3).astype(np.float32)

        @tf.function
        def fn(t):
            return tf.pad(t, [[0, 0], [1, 1], [1, 1], [0, 0]], constant_values=-1.0)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Pad", [n.op_type for n in onx.graph.node])

        expected = fn(x).numpy()
        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X:0": x})[0]
        self.assertEqualArray(expected, result, atol=1e-6)

        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    def test_mirror_pad_reflect(self):
        """TF MirrorPad REFLECT → ONNX Pad(mode='reflect')."""
        x = np.random.rand(2, 6, 6, 3).astype(np.float32)

        @tf.function
        def fn(t):
            return tf.pad(t, [[0, 0], [1, 1], [1, 1], [0, 0]], mode="REFLECT")

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Pad", [n.op_type for n in onx.graph.node])

        expected = fn(x).numpy()
        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X:0": x})[0]
        self.assertEqualArray(expected, result, atol=1e-6)

        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    def test_keras_zero_padding2d(self):
        """Keras ZeroPadding2D → ONNX Pad."""
        model = tf.keras.Sequential(
            [tf.keras.layers.ZeroPadding2D(padding=(1, 1), input_shape=(8, 8, 3))]
        )
        X = np.random.rand(2, 8, 8, 3).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)
        self.assertIn("Pad", [n.op_type for n in onx.graph.node])

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    # ------------------------------------------------------------------
    # MaxPool
    # ------------------------------------------------------------------

    def test_maxpool_valid(self):
        """TF MaxPool with VALID padding → ONNX MaxPool."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.MaxPooling2D(
                    pool_size=(2, 2), padding="valid", input_shape=(8, 8, 4)
                )
            ]
        )
        X = np.random.rand(2, 8, 8, 4).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)
        self.assertIn("MaxPool", [n.op_type for n in onx.graph.node])

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    def test_maxpool_same(self):
        """TF MaxPool with SAME padding → ONNX MaxPool with explicit pads."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.MaxPooling2D(
                    pool_size=(2, 2), padding="same", input_shape=(8, 8, 4)
                )
            ]
        )
        X = np.random.rand(2, 8, 8, 4).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)
        self.assertIn("MaxPool", [n.op_type for n in onx.graph.node])

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    def test_maxpool_strides(self):
        """TF MaxPool with custom strides → ONNX MaxPool."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.MaxPooling2D(
                    pool_size=(3, 3), strides=(2, 2), padding="valid", input_shape=(8, 8, 4)
                )
            ]
        )
        X = np.random.rand(2, 8, 8, 4).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)
        self.assertIn("MaxPool", [n.op_type for n in onx.graph.node])

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    # ------------------------------------------------------------------
    # AvgPool
    # ------------------------------------------------------------------

    def test_avgpool_valid(self):
        """TF AvgPool with VALID padding → ONNX AveragePool."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.AveragePooling2D(
                    pool_size=(2, 2), padding="valid", input_shape=(8, 8, 4)
                )
            ]
        )
        X = np.random.rand(2, 8, 8, 4).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)
        self.assertIn("AveragePool", [n.op_type for n in onx.graph.node])

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_avgpool_same(self):
        """TF AvgPool with SAME padding → ONNX AveragePool with explicit pads."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.AveragePooling2D(
                    pool_size=(3, 3), padding="same", strides=(1, 1), input_shape=(8, 8, 4)
                )
            ]
        )
        X = np.random.rand(2, 8, 8, 4).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)
        self.assertIn("AveragePool", [n.op_type for n in onx.graph.node])

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    # ------------------------------------------------------------------
    # Conv2D
    # ------------------------------------------------------------------

    def test_conv2d_valid(self):
        """TF Conv2D with VALID padding → ONNX Conv."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Conv2D(
                    8, (3, 3), padding="valid", use_bias=False, input_shape=(8, 8, 3)
                )
            ]
        )
        X = np.random.rand(2, 8, 8, 3).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)
        self.assertIn("Conv", [n.op_type for n in onx.graph.node])

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-3)

    def test_conv2d_same(self):
        """TF Conv2D with SAME padding → ONNX Conv with explicit pads."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Conv2D(
                    8, (3, 3), padding="same", use_bias=False, input_shape=(8, 8, 3)
                )
            ]
        )
        X = np.random.rand(2, 8, 8, 3).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)
        self.assertIn("Conv", [n.op_type for n in onx.graph.node])

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_conv2d_with_bias(self):
        """TF Conv2D with bias → ONNX Conv + BiasAdd (Add)."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Conv2D(
                    8, (3, 3), padding="valid", use_bias=True, input_shape=(8, 8, 3)
                )
            ]
        )
        X = np.random.rand(2, 8, 8, 3).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)
        self.assertIn("Conv", [n.op_type for n in onx.graph.node])

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_conv2d_strides(self):
        """TF Conv2D with custom strides → ONNX Conv."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Conv2D(
                    4,
                    (3, 3),
                    strides=(2, 2),
                    padding="valid",
                    use_bias=False,
                    input_shape=(8, 8, 3),
                )
            ]
        )
        X = np.random.rand(2, 8, 8, 3).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)
        self.assertIn("Conv", [n.op_type for n in onx.graph.node])

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_conv2d_relu(self):
        """TF Conv2D followed by ReLU activation → ONNX Conv + Relu."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Conv2D(
                    8,
                    (3, 3),
                    activation="relu",
                    padding="valid",
                    use_bias=False,
                    input_shape=(8, 8, 3),
                )
            ]
        )
        X = np.random.rand(2, 8, 8, 3).astype(np.float32)
        expected = model(X).numpy()

        onx = self.export(model, (X,), target_opset=21)
        op_types = [n.op_type for n in onx.graph.node]
        self.assertIn("Conv", op_types)
        self.assertIn("Relu", op_types)

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=5e-4)


@requires_tensorflow("2.18")
class TestTensorflowMathConverters(TensorFlowExportTestCase):
    """Tests for tf.math function converters."""

    # ------------------------------------------------------------------
    # Hyperbolic
    # ------------------------------------------------------------------

    def test_acosh(self):
        """TF Acosh → ONNX Acosh."""
        x = np.array([[1.5, 2.0, 3.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.acosh(t)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Acosh", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_asinh(self):
        """TF Asinh → ONNX Asinh."""
        x = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.asinh(t)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Asinh", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_atanh(self):
        """TF Atanh → ONNX Atanh."""
        x = np.array([[0.1, 0.5, -0.3]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.atanh(t)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Atanh", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    # ------------------------------------------------------------------
    # Special functions
    # ------------------------------------------------------------------

    def test_erf(self):
        """TF Erf → ONNX Erf."""
        x = np.array([[0.5, -0.5, 1.0, 0.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.erf(t)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Erf", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_erfc(self):
        """TF Erfc → ONNX Sub(1, Erf(x))."""
        x = np.array([[0.5, -0.5, 1.0, 0.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.erfc(t)

        onx = self.export(fn, (x,), target_opset=21)
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_log1p(self):
        """TF Log1p → ONNX Log(Add(x, 1))."""
        x = np.array([[0.5, 1.0, 2.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.log1p(t)

        onx = self.export(fn, (x,), target_opset=21)
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_expm1(self):
        """TF Expm1 → ONNX Sub(Exp(x), 1)."""
        x = np.array([[0.5, 1.0, -0.5]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.expm1(t)

        onx = self.export(fn, (x,), target_opset=21)
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_softplus(self):
        """TF Softplus → ONNX Softplus."""
        x = np.array([[0.5, -1.0, 2.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.softplus(t)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Softplus", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_softsign(self):
        """TF Softsign → ONNX Softsign."""
        x = np.array([[0.5, -1.0, 2.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.softsign(t)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Softsign", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_rint(self):
        """TF Rint → ONNX Round (both use half-to-even rounding)."""
        x = np.array([[1.5, 2.5, -0.5, 3.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.rint(t)

        onx = self.export(fn, (x,), target_opset=21)
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-6)

    # ------------------------------------------------------------------
    # Reduction
    # ------------------------------------------------------------------

    def test_reduce_sum(self):
        """TF reduce_sum → ONNX ReduceSum."""
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.reduce_sum(t, axis=1)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("ReduceSum", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_reduce_sum_keepdims(self):
        """TF reduce_sum with keepdims=True → ONNX ReduceSum(keepdims=1)."""
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.reduce_sum(t, axis=1, keepdims=True)

        onx = self.export(fn, (x,), target_opset=21)
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_reduce_max(self):
        """TF reduce_max → ONNX ReduceMax."""
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.reduce_max(t, axis=1)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("ReduceMax", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_reduce_min(self):
        """TF reduce_min → ONNX ReduceMin."""
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.reduce_min(t, axis=1)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("ReduceMin", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_reduce_mean(self):
        """TF reduce_mean → ONNX ReduceMean."""
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.reduce_mean(t, axis=1)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("ReduceMean", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_reduce_prod(self):
        """TF reduce_prod → ONNX ReduceProd."""
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.reduce_prod(t, axis=1)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("ReduceProd", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_reduce_variance(self):
        """TF reduce_variance decomposes into Mean/SquaredDifference/Mean → ONNX."""
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.reduce_variance(t, axis=1)

        onx = self.export(fn, (x,), target_opset=21)
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_reduce_variance_keepdims(self):
        """TF reduce_variance with keepdims=True."""
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.reduce_variance(t, axis=1, keepdims=True)

        onx = self.export(fn, (x,), target_opset=21)
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_reduce_std(self):
        """TF reduce_std decomposes into Mean/SquaredDifference/Mean/Sqrt → ONNX."""
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.reduce_std(t, axis=1)

        onx = self.export(fn, (x,), target_opset=21)
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_reduce_std_keepdims(self):
        """TF reduce_std with keepdims=True."""
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.reduce_std(t, axis=1, keepdims=True)

        onx = self.export(fn, (x,), target_opset=21)
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_cumsum(self):
        """TF cumsum → ONNX CumSum."""
        x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.cumsum(t, axis=1)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("CumSum", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    def test_cumsum_exclusive(self):
        """TF cumsum with exclusive=True → ONNX CumSum(exclusive=1)."""
        x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.cumsum(t, axis=1, exclusive=True)

        onx = self.export(fn, (x,), target_opset=21)
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-5)

    # ------------------------------------------------------------------
    # ArgMax / ArgMin
    # ------------------------------------------------------------------

    def test_argmax(self):
        """TF argmax → ONNX ArgMax."""
        x = np.array([[1.0, 3.0, 2.0], [4.0, 2.0, 6.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.argmax(t, axis=1)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("ArgMax", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result)

    def test_argmin(self):
        """TF argmin → ONNX ArgMin."""
        x = np.array([[3.0, 1.0, 2.0], [6.0, 4.0, 2.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.argmin(t, axis=1)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("ArgMin", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result)

    # ------------------------------------------------------------------
    # TopK
    # ------------------------------------------------------------------

    def test_topk(self):
        """TF top_k → ONNX TopK (values output)."""
        x = np.array([[5.0, 1.0, 3.0, 2.0, 4.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.top_k(t, k=3).values

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("TopK", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result, atol=1e-6)

    # ------------------------------------------------------------------
    # Predicate
    # ------------------------------------------------------------------

    def test_is_nan(self):
        """TF is_nan → ONNX IsNaN."""
        x = np.array([[1.0, float("nan"), 3.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.is_nan(t)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("IsNaN", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result)

    def test_is_inf(self):
        """TF is_inf → ONNX IsInf."""
        x = np.array([[1.0, float("inf"), float("-inf"), 0.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.is_inf(t)

        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("IsInf", [n.op_type for n in onx.graph.node])
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result)

    def test_is_finite(self):
        """TF is_finite → ONNX Not(Or(IsNaN, IsInf))."""
        x = np.array([[1.0, float("nan"), float("inf"), 0.0]], dtype=np.float32)

        @tf.function
        def fn(t):
            return tf.math.is_finite(t)

        onx = self.export(fn, (x,), target_opset=21)
        expected = fn(x).numpy()
        result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, result)


@requires_tensorflow("2.18")
class TestTensorflowNnOpConverters(TensorFlowExportTestCase):
    """Tests for the tf.nn op converters in nn_ops.py."""

    def _run_unary_op(self, tf_fn, x, disable_ort=False):
        """Trace tf_fn(x) to ONNX and compare TF vs ONNX vs ORT results."""

        @tf.function
        def model(inp):
            return tf_fn(inp)

        onx = self.export(model, (x,), target_opset=21, input_names=["X"])
        expected = model(x).numpy()

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X:0": x})[0]
        self.assertEqualArray(expected, result, atol=1e-5)

        if disable_ort:
            return onx
        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-5)
        return onx

    def test_elu(self):
        """TF Elu (tf.nn.elu) → ONNX Elu."""
        x = np.random.rand(3, 4).astype(np.float32) * 4 - 2
        onx = self._run_unary_op(tf.nn.elu, x)
        self.assertIn("Elu", [n.op_type for n in onx.graph.node])

    def test_selu(self):
        """TF Selu (tf.nn.selu) → ONNX Selu."""
        x = np.random.rand(3, 4).astype(np.float32) * 4 - 2
        onx = self._run_unary_op(tf.nn.selu, x)
        self.assertIn("Selu", [n.op_type for n in onx.graph.node])

    def test_leaky_relu(self):
        """TF LeakyRelu (tf.nn.leaky_relu) → ONNX LeakyRelu."""
        x = np.random.rand(3, 4).astype(np.float32) * 4 - 2

        @tf.function
        def model(inp):
            return tf.nn.leaky_relu(inp, alpha=0.2)

        onx = self.export(model, (x,), target_opset=21, input_names=["X"])
        expected = model(x).numpy()

        ref = ExtendedReferenceEvaluator(onx)
        result = ref.run(None, {"X:0": x})[0]
        self.assertEqualArray(expected, result, atol=1e-5)

        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-5)

        self.assertIn("LeakyRelu", [n.op_type for n in onx.graph.node])

    def test_log_softmax(self):
        """TF LogSoftmax (tf.nn.log_softmax) → ONNX LogSoftmax."""
        x = np.random.rand(3, 4).astype(np.float32)
        onx = self._run_unary_op(tf.nn.log_softmax, x)
        self.assertIn("LogSoftmax", [n.op_type for n in onx.graph.node])


@requires_tensorflow("2.18")
class TestTensorflowKerasLayersFromTFOnnx(TensorFlowExportTestCase):
    """Tests for Keras layer converters, inspired by tensorflow-onnx test_layers.py.

    Reference:
    https://github.com/onnx/tensorflow-onnx/blob/main/tests/keras2onnx_unit_tests/test_layers.py
    """

    # ------------------------------------------------------------------
    # BatchNormalization
    # ------------------------------------------------------------------

    def test_keras_batch_normalization(self):
        """Keras BatchNormalization (inference) → ONNX Mul + Add pattern."""
        model = tf.keras.Sequential(
            [tf.keras.layers.Dense(8), tf.keras.layers.BatchNormalization()]
        )
        X = np.random.rand(4, 3).astype(np.float32)
        model(X, training=False)  # build the model

        onx = self.export(model, (X,), target_opset=21)
        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        expected = model(X, training=False).numpy()
        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_keras_batch_normalization_conv(self):
        """BatchNormalization after Conv2D — typical CNN pattern."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Conv2D(
                    4, (3, 3), padding="same", use_bias=False, input_shape=(8, 8, 3)
                ),
                tf.keras.layers.BatchNormalization(),
            ]
        )
        X = np.random.rand(2, 8, 8, 3).astype(np.float32)
        model(X, training=False)

        onx = self.export(model, (X,), target_opset=21)
        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        expected = model(X, training=False).numpy()
        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-4)

    # ------------------------------------------------------------------
    # Dropout (inference = identity)
    # ------------------------------------------------------------------

    def test_keras_dropout_inference(self):
        """Dropout is a no-op at inference time → output equals input."""
        model = tf.keras.Sequential([tf.keras.layers.Dense(8), tf.keras.layers.Dropout(0.5)])
        X = np.random.rand(4, 4).astype(np.float32)
        model(X, training=False)

        onx = self.export(model, (X,), target_opset=21)
        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        expected = model(X, training=False).numpy()
        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-2)

    # ------------------------------------------------------------------
    # Flatten
    # ------------------------------------------------------------------

    def test_keras_flatten(self):
        """Keras Flatten layer → ONNX Reshape (dynamic batch, static product)."""
        model = tf.keras.Sequential([tf.keras.layers.Flatten(input_shape=(4, 4))])
        X = np.random.rand(3, 4, 4).astype(np.float32)
        model(X)

        onx = self.export(model, (X,), target_opset=21)
        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        expected = model(X).numpy()
        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-6)
        self.assertEqual(ort_result.shape, (3, 16))

    def test_keras_conv2d_flatten_dense(self):
        """Classic CNN pattern: Conv2D → Flatten → Dense."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Conv2D(
                    4, (3, 3), activation="relu", padding="valid", input_shape=(8, 8, 3)
                ),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(2),
            ]
        )
        X = np.random.rand(2, 8, 8, 3).astype(np.float32)
        model(X)

        onx = self.export(model, (X,), target_opset=21)
        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        expected = model(X).numpy()
        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_keras_dense_flatten_dense(self):
        """Dense → Flatten → Dense: verifies Flatten on 3-D output."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(8, activation="relu", input_shape=(4, 4)),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(2),
            ]
        )
        X = np.random.rand(3, 4, 4).astype(np.float32)
        model(X)

        onx = self.export(model, (X,), target_opset=21)
        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        expected = model(X).numpy()
        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    # ------------------------------------------------------------------
    # GlobalAveragePooling2D
    # ------------------------------------------------------------------

    def test_keras_global_average_pooling_2d(self):
        """GlobalAveragePooling2D → ONNX ReduceMean."""
        model = tf.keras.Sequential([tf.keras.layers.GlobalAveragePooling2D()])
        X = np.random.rand(3, 8, 8, 4).astype(np.float32)
        model(X)

        onx = self.export(model, (X,), target_opset=21)
        self.assertIn("ReduceMean", [n.op_type for n in onx.graph.node])

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        expected = model(X).numpy()
        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    def test_keras_conv2d_global_avg_pool_dense(self):
        """Conv2D → GlobalAveragePooling2D → Dense (common feature-extractor head)."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Conv2D(
                    4, (3, 3), activation="relu", padding="same", input_shape=(8, 8, 3)
                ),
                tf.keras.layers.GlobalAveragePooling2D(),
                tf.keras.layers.Dense(2),
            ]
        )
        X = np.random.rand(2, 8, 8, 3).astype(np.float32)
        model(X)

        onx = self.export(model, (X,), target_opset=21)
        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        expected = model(X).numpy()
        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    # ------------------------------------------------------------------
    # ConcatV2 (tf.concat)
    # ------------------------------------------------------------------

    def test_tf_concat_axis_last(self):
        """tf.concat along the last axis → ONNX Concat."""

        @tf.function
        def fn(x, y):
            return tf.concat([x, y], axis=-1)

        a = np.random.rand(3, 4).astype(np.float32)
        b = np.random.rand(3, 8).astype(np.float32)
        onx = self.export(fn, (a, b), target_opset=21, input_names=["X", "Y"])
        self.assertIn("Concat", [n.op_type for n in onx.graph.node])

        expected = fn(a, b).numpy()
        ort_result = _ort_run(onx, {"X:0": a, "Y:0": b})
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    def test_tf_concat_axis_0(self):
        """tf.concat along axis 0 (batch axis) → ONNX Concat."""

        @tf.function
        def fn(x, y):
            return tf.concat([x, y], axis=0)

        a = np.random.rand(2, 4).astype(np.float32)
        b = np.random.rand(3, 4).astype(np.float32)
        onx = self.export(fn, (a, b), target_opset=21, input_names=["X", "Y"])
        self.assertIn("Concat", [n.op_type for n in onx.graph.node])

        expected = fn(a, b).numpy()
        ort_result = _ort_run(onx, {"X:0": a, "Y:0": b})
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    def test_tf_concat_three_inputs(self):
        """tf.concat with three inputs → ONNX Concat."""

        @tf.function
        def fn(x, y, z):
            return tf.concat([x, y, z], axis=1)

        a = np.random.rand(3, 2).astype(np.float32)
        b = np.random.rand(3, 3).astype(np.float32)
        c = np.random.rand(3, 4).astype(np.float32)
        onx = self.export(fn, (a, b, c), target_opset=21, input_names=["X", "Y", "Z"])
        self.assertIn("Concat", [n.op_type for n in onx.graph.node])

        expected = fn(a, b, c).numpy()
        ort_result = _ort_run(onx, {"X:0": a, "Y:0": b, "Z:0": c})
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    # ------------------------------------------------------------------
    # GatherV2 (tf.gather)
    # ------------------------------------------------------------------

    def test_tf_gather_axis0(self):
        """tf.gather along axis 0 → ONNX Gather."""

        @tf.function
        def fn(params, indices):
            return tf.gather(params, indices, axis=0)

        params = np.random.rand(5, 4).astype(np.float32)
        indices = np.array([1, 3, 2, 0], dtype=np.int32)
        onx = self.export(
            fn, (params, indices), target_opset=21, input_names=["params", "indices"]
        )
        self.assertIn("Gather", [n.op_type for n in onx.graph.node])

        inp_names = [i.name for i in onx.graph.input]
        expected = fn(params, indices).numpy()
        ort_result = _ort_run(onx, {inp_names[0]: params, inp_names[1]: indices})
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    def test_tf_gather_axis1(self):
        """tf.gather along axis 1 → ONNX Gather(axis=1)."""

        @tf.function
        def fn(params, indices):
            return tf.gather(params, indices, axis=1)

        params = np.random.rand(3, 5).astype(np.float32)
        indices = np.array([0, 2, 4], dtype=np.int32)
        onx = self.export(
            fn, (params, indices), target_opset=21, input_names=["params", "indices"]
        )
        self.assertIn("Gather", [n.op_type for n in onx.graph.node])

        inp_names = [i.name for i in onx.graph.input]
        expected = fn(params, indices).numpy()
        ort_result = _ort_run(onx, {inp_names[0]: params, inp_names[1]: indices})
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    # ------------------------------------------------------------------
    # ExpandDims (tf.expand_dims)
    # ------------------------------------------------------------------

    def test_tf_expand_dims_axis1(self):
        """tf.expand_dims along axis 1 → ONNX Unsqueeze."""

        @tf.function
        def fn(x):
            return tf.expand_dims(x, axis=1)

        x = np.random.rand(3, 4).astype(np.float32)
        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Unsqueeze", [n.op_type for n in onx.graph.node])

        expected = fn(x).numpy()
        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-6)
        self.assertEqual(ort_result.shape, (3, 1, 4))

    def test_tf_expand_dims_axis0(self):
        """tf.expand_dims along axis 0 → ONNX Unsqueeze."""

        @tf.function
        def fn(x):
            return tf.expand_dims(x, axis=0)

        x = np.random.rand(3, 4).astype(np.float32)
        onx = self.export(fn, (x,), target_opset=21)

        expected = fn(x).numpy()
        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    def test_tf_expand_dims_negative_axis(self):
        """tf.expand_dims with a negative axis → ONNX Unsqueeze."""

        @tf.function
        def fn(x):
            return tf.expand_dims(x, axis=-1)

        x = np.random.rand(3, 4).astype(np.float32)
        onx = self.export(fn, (x,), target_opset=21)

        expected = fn(x).numpy()
        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-6)
        self.assertEqual(ort_result.shape, (3, 4, 1))

    # ------------------------------------------------------------------
    # Cast (tf.cast)
    # ------------------------------------------------------------------

    def test_tf_cast_float_to_double(self):
        """tf.cast float32 → float64 → ONNX Cast."""

        @tf.function
        def fn(x):
            return tf.cast(x, tf.float64)

        x = np.random.rand(3, 4).astype(np.float32)
        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Cast", [n.op_type for n in onx.graph.node])

        expected = fn(x).numpy()
        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-6)
        self.assertEqual(ort_result.dtype, np.float64)

    def test_tf_cast_float_to_int32(self):
        """tf.cast float32 → int32 → ONNX Cast."""

        @tf.function
        def fn(x):
            return tf.cast(x, tf.int32)

        x = np.array([[1.7, 2.3, 3.9], [4.0, 5.1, 6.8]], dtype=np.float32)
        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Cast", [n.op_type for n in onx.graph.node])

        expected = fn(x).numpy()
        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result)

    # ------------------------------------------------------------------
    # Dense with additional activations
    # ------------------------------------------------------------------

    def test_keras_dense_tanh(self):
        """Converts a tanh Dense layer to MatMul+Add or fused Gemm, then Tanh."""
        model = tf.keras.Sequential(
            [tf.keras.layers.Dense(4, activation="tanh", input_shape=(3,))]
        )
        X = np.random.rand(5, 3).astype(np.float32)
        model(X)

        onx = self.export(model, (X,), target_opset=21)
        op_types = [n.op_type for n in onx.graph.node]
        self.assertTrue({"MatMul", "Gemm"}.intersection(op_types), op_types)
        self.assertIn("Tanh", op_types)

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        expected = model(X).numpy()
        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    def test_keras_dense_softmax(self):
        """Dense layer with softmax activation → ONNX MatMul + Softmax."""
        model = tf.keras.Sequential(
            [tf.keras.layers.Dense(4, activation="softmax", input_shape=(3,))]
        )
        X = np.random.rand(5, 3).astype(np.float32)
        model(X)

        onx = self.export(model, (X,), target_opset=21)
        op_types = [n.op_type for n in onx.graph.node]
        self.assertIn("Softmax", op_types)

        input_name = onx.graph.input[0].name
        feeds = {input_name: X}

        expected = model(X).numpy()
        ort_result = _ort_run(onx, feeds)
        self.assertEqualArray(expected, ort_result, atol=1e-5)

    # ------------------------------------------------------------------
    # tf.nn.bias_add
    # ------------------------------------------------------------------

    def test_tf_bias_add(self):
        """tf.nn.bias_add → ONNX Add (via BiasAdd converter)."""

        @tf.function
        def fn(x, b):
            return tf.nn.bias_add(x, b)

        x = np.random.rand(3, 4).astype(np.float32)
        b = np.random.rand(4).astype(np.float32)
        onx = self.export(fn, (x, b), target_opset=21, input_names=["X", "B"])
        self.assertIn("Add", [n.op_type for n in onx.graph.node])

        expected = fn(x, b).numpy()
        ort_result = _ort_run(onx, {"X:0": x, "B:0": b})
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    # ------------------------------------------------------------------
    # tf.clip_by_value (Relu6-like)
    # ------------------------------------------------------------------

    def test_tf_clip_by_value(self):
        """tf.clip_by_value → ONNX Clip."""

        @tf.function
        def fn(x):
            return tf.clip_by_value(x, 0.0, 1.0)

        x = np.random.rand(3, 4).astype(np.float32) * 2 - 0.5
        onx = self.export(fn, (x,), target_opset=21)

        expected = fn(x).numpy()
        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-6)

    # ------------------------------------------------------------------
    # tf.math.reduce_std / reduce_variance
    # ------------------------------------------------------------------

    def test_tf_reduce_std(self):
        """tf.math.reduce_std → combination of ReduceMean and Sqrt ops."""

        @tf.function
        def fn(x):
            return tf.math.reduce_std(x, axis=1)

        x = np.random.rand(3, 8).astype(np.float32)
        onx = self.export(fn, (x,), target_opset=21)

        expected = fn(x).numpy()
        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-5)


@requires_tensorflow("2.18")
class TestTensorflowDtypeSupport(TensorFlowExportTestCase):
    """Tests for float16, float64, and bfloat16 input dtype support.

    These tests verify that the TF-to-ONNX converter correctly handles
    non-float32 floating-point dtypes as graph inputs.
    """

    # ------------------------------------------------------------------
    # float16
    # ------------------------------------------------------------------

    def test_add_float16(self):
        """tf.add with float16 inputs → ONNX Add with FLOAT16 input type."""

        @tf.function
        def fn(x, y):
            return tf.add(x, y)

        a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float16)
        b = np.array([[0.5, 1.5], [2.5, 3.5]], dtype=np.float16)
        onx = self.export(fn, (a, b), target_opset=21, input_names=["X", "Y"])

        from onnx_light.onnx import TensorProto

        elem_type = onx.graph.input[0].type.tensor_type.elem_type
        self.assertEqual(elem_type, TensorProto.FLOAT16)

        expected = fn(a, b).numpy()
        ort_result = _ort_run(onx, {"X:0": a, "Y:0": b})
        self.assertEqualArray(expected, ort_result, atol=1e-3)
        self.assertEqual(ort_result.dtype, np.float16)

    def test_matmul_float16(self):
        """tf.matmul with float16 inputs → ONNX MatMul with FLOAT16 type."""

        @tf.function
        def fn(x, y):
            return tf.matmul(x, y)

        a = np.random.rand(3, 4).astype(np.float16)
        b = np.random.rand(4, 2).astype(np.float16)
        onx = self.export(fn, (a, b), target_opset=21, input_names=["X", "Y"])

        from onnx_light.onnx import TensorProto

        elem_type = onx.graph.input[0].type.tensor_type.elem_type
        self.assertEqual(elem_type, TensorProto.FLOAT16)

        expected = fn(a, b).numpy()
        ort_result = _ort_run(onx, {"X:0": a, "Y:0": b})
        self.assertEqualArray(expected, ort_result, atol=1e-2)
        self.assertEqual(ort_result.dtype, np.float16)

    def test_cast_to_float16(self):
        """tf.cast float32 → float16 → ONNX Cast to FLOAT16."""

        @tf.function
        def fn(x):
            return tf.cast(x, tf.float16)

        x = np.random.rand(3, 4).astype(np.float32)
        onx = self.export(fn, (x,), target_opset=21)
        self.assertIn("Cast", [n.op_type for n in onx.graph.node])

        expected = fn(x).numpy()
        ort_result = _ort_run(onx, {"X:0": x})
        self.assertEqualArray(expected, ort_result, atol=1e-3)
        self.assertEqual(ort_result.dtype, np.float16)

    # ------------------------------------------------------------------
    # float64
    # ------------------------------------------------------------------

    def test_add_float64(self):
        """tf.add with float64 inputs → ONNX Add with DOUBLE input type."""

        @tf.function
        def fn(x, y):
            return tf.add(x, y)

        a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        b = np.array([[0.5, 1.5], [2.5, 3.5]], dtype=np.float64)
        onx = self.export(fn, (a, b), target_opset=21, input_names=["X", "Y"])

        from onnx_light.onnx import TensorProto

        elem_type = onx.graph.input[0].type.tensor_type.elem_type
        self.assertEqual(elem_type, TensorProto.DOUBLE)

        expected = fn(a, b).numpy()
        ort_result = _ort_run(onx, {"X:0": a, "Y:0": b})
        self.assertEqualArray(expected, ort_result, atol=1e-10)
        self.assertEqual(ort_result.dtype, np.float64)

    def test_matmul_float64(self):
        """tf.matmul with float64 inputs → ONNX MatMul with DOUBLE type."""

        @tf.function
        def fn(x, y):
            return tf.matmul(x, y)

        a = np.random.rand(3, 4).astype(np.float64)
        b = np.random.rand(4, 2).astype(np.float64)
        onx = self.export(fn, (a, b), target_opset=21, input_names=["X", "Y"])

        from onnx_light.onnx import TensorProto

        elem_type = onx.graph.input[0].type.tensor_type.elem_type
        self.assertEqual(elem_type, TensorProto.DOUBLE)

        expected = fn(a, b).numpy()
        ort_result = _ort_run(onx, {"X:0": a, "Y:0": b})
        self.assertEqualArray(expected, ort_result, atol=1e-10)
        self.assertEqual(ort_result.dtype, np.float64)

    # ------------------------------------------------------------------
    # bfloat16
    # ------------------------------------------------------------------

    def test_add_bfloat16(self):
        """tf.add with bfloat16 inputs → ONNX Add with BFLOAT16 input type.

        OnnxRuntime does not implement Add for bfloat16, so only the ONNX
        model structure (input element type) is validated here.
        """
        import ml_dtypes

        @tf.function
        def fn(x, y):
            return tf.add(x, y)

        a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=ml_dtypes.bfloat16)
        b = np.array([[0.5, 1.5], [2.5, 3.5]], dtype=ml_dtypes.bfloat16)
        onx = self.export(fn, (a, b), target_opset=21, input_names=["X", "Y"], parity="types")

        from onnx_light.onnx import TensorProto

        elem_type = onx.graph.input[0].type.tensor_type.elem_type
        self.assertEqual(elem_type, TensorProto.BFLOAT16)

    def test_cast_to_bfloat16(self):
        """tf.cast float32 → bfloat16 → ONNX Cast to BFLOAT16.

        Verifies the Cast converter maps tf.bfloat16 to TensorProto.BFLOAT16.
        OnnxRuntime does not support bfloat16 inputs without a torch-based
        session, so only the ONNX model structure is validated here.
        """

        @tf.function
        def fn(x):
            return tf.cast(x, tf.bfloat16)

        x = np.random.rand(3, 4).astype(np.float32)
        onx = self.export(fn, (x,), target_opset=21, parity="types")

        cast_nodes = [n for n in onx.graph.node if n.op_type == "Cast"]
        self.assertTrue(len(cast_nodes) > 0)

        from onnx_light.onnx import TensorProto

        to_attr = next(a for a in cast_nodes[-1].attribute if a.name == "to")
        self.assertEqual(to_attr.i, TensorProto.BFLOAT16)


if __name__ == "__main__":
    unittest.main(verbosity=2)
