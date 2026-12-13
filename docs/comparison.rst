Comparison with Existing Tools
==============================

Design choices `yobx`
+++++++++++++++++++++

* **Single entry point** — `yobx.to_onnx` dispatches to the right backend automatically; no need to learn a different API for every framework.
* **Pluggable graph-builder** — the intermediate ONNX graph uses the native :epkg:`onnx-light` builder through a common converter API. Custom implementations must satisfy the protocol and return native onnx-light protobufs; the former Spox and onnxscript bridges are no longer supported.
* **Transparent names** — node names, initializer names and result names are preserved as-is (unless they are not unique); what the builder writes is what ends up in the ONNX file.
* **Built-in optimizer** — pattern-based graph rewrites (constant folding, fused ops, …) can be run before serialization.
* **ORT-specific targets** — passing `target_opset={"": 22, "com.microsoft": 1}` enables `com.microsoft` domain operators consumed directly by [onnxruntime](https://onnxruntime.ai/).

Comparison with existing tools
++++++++++++++++++++++++++++++

The main new features is the possibility to trace functions written with NumPy, functions operating on DataFrames, and SQL queries.
User can now convert `FunctionTransformer` from scikit-learn or preprocessing through SQL queries or DataFrames.

The implementation was simplified to only handle recent versions of scikit-learn, TensorFlow/Keras, LiteRT.
It was extended to other famous packages such `category_encoders`.

One single package for one single repository, one possible source of issues, making it easier for contributors to answer.

:func:`torch.onnx.export` is the official PyTorch exporter.
``yobx`` instead lowers :func:`torch.export.export` graphs through onnx-light's
native builder, optimizer, and shape inference engine, without delegating to
onnxscript or requiring the reference ``onnx`` package.

TensorFlow FloorMod parity
+++++++++++++++++++++++++

With TensorFlow 2.22.0 and tf2onnx 1.17.0 at opset 18, tf2onnx lowers
``FloorMod(x, y)`` to ``x - q * y``. For signed integers, ``q`` is a
truncating ONNX ``Div``, so ``-7 mod 3`` returns ``-1`` instead of ``2``
and ``7 mod -3`` returns ``1`` instead of ``-2``.
`tf2onnx PR #2505 <https://github.com/onnx/tensorflow-onnx/pull/2505>`_
tracks the integer fix. For floats, tf2onnx floors the quotient, but the
final subtraction loses the negative sign of exact zeros, such as
``-4.0 mod 2.0`` and ``-0.0 mod 2.0``. The integer fix does not change
that floating-point path.

This CPU reproduction needs only NumPy, TensorFlow, tf2onnx, and ONNX Runtime:

.. code-block:: python

    import numpy as np
    import onnxruntime
    import tensorflow as tf
    import tf2onnx


    @tf.function(autograph=False)
    def floor_mod(x, y):
        return tf.math.floormod(x, y)


    with tf.device("/CPU:0"):
        for dtype in (np.int32, np.int64, np.float32, np.float64):
            x = np.array([-7, 7, -4, -0.0], dtype=dtype)
            y = np.array([3, -3, 2, 2], dtype=dtype)
            specs = [tf.TensorSpec(x.shape, dtype, name) for name in ("x", "y")]
            model, _ = tf2onnx.convert.from_function(floor_mod, input_signature=specs, opset=18)
            session = onnxruntime.InferenceSession(
                model.SerializeToString(), providers=["CPUExecutionProvider"]
            )
            actual = session.run(None, {"x": x, "y": y})[0]
            expected = floor_mod(x, y).numpy()
            print(dtype.__name__, "TensorFlow:", expected, "tf2onnx:", actual)
            if np.issubdtype(dtype, np.floating):
                zeros = expected == 0
                print("Zero sign bits:", np.signbit(expected[zeros]), np.signbit(actual[zeros]))

Remove the matching conditional xfails in
``TestBinaryParity.test_floor_mod_signs_and_dtypes`` once the corresponding
dtype subtests pass with a fixed tf2onnx. Keep the exact-value and zero-sign
checks.
