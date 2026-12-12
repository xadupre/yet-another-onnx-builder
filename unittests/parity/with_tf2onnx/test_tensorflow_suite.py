"""Runs the existing TensorFlow conversion cases against tf2onnx."""

import numpy as np
import pytest
import tensorflow as tf
from packaging.version import Version
from onnx_light.onnx import TensorProto, helper

from yobx.ext_test_case import requires_onnxruntime, requires_tensorflow, requires_tf2onnx
from yobx.tensorflow.convert import _build_input_specs
from unittests.tensorflow import (
    test_keras3,
    test_subclassing,
    test_tensorflow_converters,
    test_tensorflow_to_onnx_value_info_proto,
)
from unittests.tensorflow._common import ParityMode, TensorFlowExportTestCase

# tf2onnx releases up to this version leave these TensorFlow ops unconverted.
TF2ONNX_LAST_RELEASE = "1.17.0"
UNSUPPORTED_TF2ONNX_OPS = {"Erfc", "Expm1", "Log1p", "TruncateMod"}


@requires_tensorflow("2.18")
@requires_onnxruntime()
@requires_tf2onnx()
class Tf2OnnxParityTestCase(TensorFlowExportTestCase):
    """Compares both exporters on the inputs of the native conversion test."""

    def setUp(self):
        super().setUp()
        self.enterContext(tf.device("/CPU:0"))

    def export(self, model, args, *, test_inputs=None, parity: ParityMode = "values", **kwargs):
        """Compares ONNX signatures and outputs before running native assertions."""
        import tf2onnx
        from onnxruntime import InferenceSession, SessionOptions

        artifact = super().export(model, args, **kwargs)
        input_infos = list(artifact.graph.input)
        self.assertEqual(len(args), len(input_infos))
        reference_names = [f"parity_input_{i}" for i in range(len(args))]
        specs = _build_input_specs(reference_names, args, kwargs.get("dynamic_shapes"))

        @tf.function(autograph=False)
        def forward(*inputs):
            return model(*inputs)

        reference, _ = tf2onnx.convert.from_function(forward, input_signature=specs, opset=18)
        unsupported = UNSUPPORTED_TF2ONNX_OPS.intersection(
            node.op_type for node in reference.graph.node if not node.domain
        )
        if unsupported and Version(tf2onnx.__version__) <= Version(TF2ONNX_LAST_RELEASE):
            pytest.skip(
                f"tf2onnx {tf2onnx.__version__} leaves unconverted TensorFlow ops: "
                f"{', '.join(sorted(unsupported))}"
            )

        reference_infos = {info.name: info for info in reference.graph.input}
        self.assertEqual(set(reference_names), set(reference_infos))
        self.check_types(
            (input_infos, artifact.graph.output),
            ([reference_infos[name] for name in reference_names], reference.graph.output),
        )
        if parity == "types":
            return artifact

        options = SessionOptions()
        options.intra_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        native_session = InferenceSession(
            artifact.SerializeToString(), options, providers=providers
        )
        reference_session = InferenceSession(
            reference.SerializeToString(), options, providers=providers
        )
        for inputs in ((args,) if test_inputs is None else test_inputs):
            native_feeds = {
                info.name: value for info, value in zip(input_infos, inputs, strict=True)
            }
            reference_feeds = dict(zip(reference_names, inputs, strict=True))
            got = native_session.run(None, native_feeds)
            want = reference_session.run(None, reference_feeds)
            for index, (actual, expected) in enumerate(zip(got, want, strict=True)):
                self.assertEqual(actual.shape, expected.shape, f"output {index}")
                self.assertEqual(actual.dtype, expected.dtype, f"output {index}")
                if parity == "values":
                    self.check_values(actual, expected, inputs, index)
        return artifact

    def check_types(self, native_groups, reference_groups):
        """Compares the declared input and output element types."""
        native_types, reference_types = (
            [[int(info.type.tensor_type.elem_type) for info in group] for group in groups]
            for groups in (native_groups, reference_groups)
        )
        if (
            self._testMethodName in {"test_add_bfloat16", "test_cast_to_bfloat16"}
            and native_types != reference_types
            and reference_types
            == [
                [
                    int(TensorProto.FLOAT16) if dtype == TensorProto.BFLOAT16 else dtype
                    for dtype in group
                ]
                for group in native_types
            ]
        ):
            pytest.xfail(
                "tf2onnx lowers BFLOAT16 to FLOAT16 "
                "(https://github.com/onnx/tensorflow-onnx/issues/2337)"
            )
        self.assertEqual(native_types, reference_types, "input and output element types")

    def check_values(self, actual, expected, inputs, index):
        """Compares values, using a tolerance only for inexact dtypes."""
        if np.issubdtype(expected.dtype, np.inexact):
            np.testing.assert_allclose(
                actual, expected, atol=1e-5, rtol=1e-4, err_msg=f"output {index}"
            )
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=f"output {index}")


class TestBaseParity(
    Tf2OnnxParityTestCase, test_tensorflow_converters.TestTensorflowBaseConverters
):
    """Compares dense models, callable exports, and dynamic batching."""


class TestBinaryParity(
    Tf2OnnxParityTestCase, test_tensorflow_converters.TestTensorflowBinaryOpConverters
):
    """Compares binary operations."""

    def check_values(self, actual, expected, inputs, index):
        """Checks exact remainders and the signs of floating-point zeros."""
        if self._testMethodName != "test_floor_mod_signs_and_dtypes":
            return super().check_values(actual, expected, inputs, index)

        # The parity xfails below must not mask a YOBX regression.
        tensorflow_result = tf.math.floormod(*inputs).numpy()
        np.testing.assert_array_equal(actual, tensorflow_result)
        if np.issubdtype(actual.dtype, np.floating):
            np.testing.assert_array_equal(np.signbit(actual), np.signbit(tensorflow_result))

        # See the FloorMod parity reproduction in docs/comparison.rst.
        if (
            np.issubdtype(expected.dtype, np.signedinteger)
            and not np.array_equal(actual, expected)
            and np.array_equal(expected, np.fmod(*inputs))
        ):
            pytest.xfail("tf2onnx FloorMod uses truncated remainders (onnx/tensorflow-onnx#2505)")
        np.testing.assert_array_equal(actual, expected)
        if np.issubdtype(expected.dtype, np.floating):
            zero = actual == 0
            actual_signs = np.signbit(actual[zero])
            expected_signs = np.signbit(expected[zero])
            if (
                actual_signs.any()
                and not expected_signs.any()
                and np.array_equal(actual_signs, np.signbit(inputs[0][zero]))
            ):
                pytest.xfail("tf2onnx FloorMod drops the sign of negative zero remainders")
            np.testing.assert_array_equal(actual_signs, expected_signs)


class TestUnaryParity(
    Tf2OnnxParityTestCase, test_tensorflow_converters.TestTensorflowUnaryOpConverters
):
    """Compares unary operations."""


class TestConvPoolPadParity(
    Tf2OnnxParityTestCase, test_tensorflow_converters.TestTensorflowConvPoolPadConverters
):
    """Compares convolution, pooling, and padding."""


class TestMathParity(
    Tf2OnnxParityTestCase, test_tensorflow_converters.TestTensorflowMathConverters
):
    """Compares math operations and reductions."""


class TestNnParity(
    Tf2OnnxParityTestCase, test_tensorflow_converters.TestTensorflowNnOpConverters
):
    """Compares neural-network operations."""


class TestLayersParity(
    Tf2OnnxParityTestCase, test_tensorflow_converters.TestTensorflowKerasLayersFromTFOnnx
):
    """Compares Keras layers and tensor operations."""


class TestDtypeParity(
    Tf2OnnxParityTestCase, test_tensorflow_converters.TestTensorflowDtypeSupport
):
    """Compares floating-point dtype handling."""


def test_check_types_bfloat16_xfail_scope():
    """Keeps the known signature mismatch separate from other type failures."""
    inputs = [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])]
    bfloat16 = [helper.make_tensor_value_info("Y", TensorProto.BFLOAT16, [1])]
    float16 = [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [1])]
    case = TestDtypeParity("test_cast_to_bfloat16")

    case.check_types((inputs, bfloat16), (inputs, bfloat16))
    with pytest.raises(pytest.xfail.Exception, match="lowers BFLOAT16 to FLOAT16"):
        case.check_types((inputs, bfloat16), (inputs, float16))
    with pytest.raises(AssertionError, match="input and output element types"):
        case.check_types((inputs, bfloat16), (float16, float16))
    with pytest.raises(AssertionError, match="input and output element types"):
        TestDtypeParity("test_add_float64").check_types((inputs, bfloat16), (inputs, float16))


class TestKeras3Parity(Tf2OnnxParityTestCase, test_keras3.TestTensorFlowKeras3):
    """Compares Keras 3 models and TensorFlow operations."""


class TestSubclassingParity(Tf2OnnxParityTestCase, test_subclassing.TestSubclassingModels):
    """Compares subclassed Keras models."""


class TestValueInfoParity(
    Tf2OnnxParityTestCase,
    test_tensorflow_to_onnx_value_info_proto.TestTensorflowToOnnxValueInfoProto,
):
    """Compares exports with input descriptors and captured weights."""
