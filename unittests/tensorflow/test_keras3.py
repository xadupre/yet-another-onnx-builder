import inspect
import unittest

import keras
import numpy as np
import tensorflow as tf

from yobx.ext_test_case import requires_onnxruntime
from unittests.tensorflow._common import TensorFlowExportTestCase


@requires_onnxruntime()
class TestTensorFlowKeras3(TensorFlowExportTestCase):
    def check_export(self, model, args, test_args, **kwargs):
        from onnxruntime import InferenceSession, SessionOptions

        artifact = self.export(model, args, test_inputs=(args, test_args), **kwargs)
        options = SessionOptions()
        options.intra_op_num_threads = 1
        session = InferenceSession(
            artifact.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        for inputs in (args, test_args):
            feeds = {info.name: value for info, value in zip(session.get_inputs(), inputs)}
            (actual,) = session.run(None, feeds)
            self.assertEqualArray(model(*inputs).numpy(), actual, atol=1e-5)
        return artifact.proto

    def test_fill(self):
        for dtype in (np.int32, np.int64):
            for dims in ([], [2, 0, 3], [2, 3]):
                with self.subTest(dtype=dtype, dims=dims):
                    shape = np.array(dims, dtype=dtype)
                    value = np.array(3, dtype=np.int32)
                    proto = self.check_export(
                        tf.function(tf.fill),
                        (shape, value),
                        (shape * 2, np.array(7, dtype=np.int32)),
                        target_opset=21,
                        dynamic_shapes=({}, {}),
                    )
                    self.assertIn("Expand", [node.op_type for node in proto.graph.node])
                    self.assertEqual(
                        len(proto.graph.output[0].type.tensor_type.shape.dim), len(dims)
                    )

    def test_stop_gradient(self):
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        self.check_export(tf.function(tf.stop_gradient), (x,), (x[:1],), target_opset=21)

    def test_depthwise_explicit_padding(self):
        @tf.function
        def model(x, w):
            return tf.nn.depthwise_conv2d(
                x, w, strides=[1, 2, 2, 1], padding=[[0, 0], [1, 0], [2, 1], [0, 0]]
            )

        rng = np.random.default_rng(42)
        x = rng.random((2, 7, 8, 3), dtype=np.float32)
        w = rng.random((2, 3, 3, 2), dtype=np.float32)
        self.check_export(model, (x, w), (x[:1], w), target_opset=21)

    @unittest.skipUnless(keras.backend.backend() == "tensorflow", "Requires TensorFlow backend.")
    def test_standalone_keras(self):
        inputs = keras.Input((7, 5))
        outputs = keras.layers.LayerNormalization()(inputs)
        outputs = keras.layers.MultiHeadAttention(2, 4)(outputs, outputs)
        model = keras.Model(inputs, outputs)
        x = np.random.default_rng(42).random((5, 7, 5), dtype=np.float32)
        proto = self.check_export(model, (x[:2],), (x,), target_opset=21)
        self.assertIn("Einsum", [node.op_type for node in proto.graph.node])

    @unittest.skipUnless(keras.backend.backend() == "tensorflow", "Requires TensorFlow backend.")
    def test_sliding_window_attention(self):
        rng = np.random.default_rng(42)
        query = rng.random((2, 6, 8), dtype=np.float32)
        value = rng.random((2, 8, 8), dtype=np.float32)
        for layer_type, config, causal in (
            (keras.layers.MultiHeadAttention, {"num_heads": 4, "key_dim": 2}, False),
            (
                getattr(keras.layers, "GroupQueryAttention", None),
                {"num_query_heads": 4, "num_key_value_heads": 2, "head_dim": 2},
                True,
            ),
        ):
            with self.subTest(layer=layer_type):
                if (
                    layer_type is None
                    or "sliding_window" not in inspect.signature(layer_type).parameters
                ):
                    self.skipTest("Requires Keras attention with sliding_window.")
                layer = layer_type(**config, sliding_window=2)

                @tf.function
                def model(q, v):
                    return layer(q, v, use_causal_mask=causal)

                self.check_export(
                    model,
                    (query[:, :4], value[:, :6]),
                    (query, value),
                    target_opset=21,
                    dynamic_shapes=({1: "query_length"}, {1: "value_length"}),
                )

    @unittest.skipUnless(keras.backend.backend() == "tensorflow", "Requires TensorFlow backend.")
    @requires_onnxruntime("1.32")
    def test_default_opset(self):
        model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(2)])
        x = np.random.default_rng(42).random((5, 4), dtype=np.float32)
        proto = self.check_export(model, (x[:2],), (x,))
        self.assertEqual({entry.domain: entry.version for entry in proto.opset_import}[""], 28)

    @unittest.skipUnless(keras.backend.backend() == "tensorflow", "Requires TensorFlow backend.")
    def test_keras_depthwise_and_separable(self):
        inputs = keras.Input((9, 8, 3))
        outputs = keras.layers.DepthwiseConv2D(3, depth_multiplier=2, padding="same")(inputs)
        outputs = keras.layers.SeparableConv2D(4, 2, strides=2, padding="same")(outputs)
        model = keras.Model(inputs, outputs)
        x = np.random.default_rng(42).random((5, 9, 8, 3), dtype=np.float32)
        self.check_export(model, (x[:2],), (x,), target_opset=21)


if __name__ == "__main__":
    unittest.main(verbosity=2)
