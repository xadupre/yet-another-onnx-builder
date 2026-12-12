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

TensorFlow parity with tf2onnx
++++++++++++++++++++++++++++++

With TensorFlow 2.22.0 and `tf2onnx 1.17.0
<https://github.com/onnx/tensorflow-onnx/releases/tag/v1.17.0>`_, tf2onnx leaves
``Erfc``, ``Expm1``, ``Log1p``, and ``TruncateMod`` in the default ONNX domain at
opset 18. ONNX Runtime rejects these graphs because it has no registered ONNX
operator with those names. These are tf2onnx limitations, not differences in YOBX's
results (see `the parity tracking issue
<https://github.com/xadupre/yet-another-onnx-builder/issues/2538>`_).

`Upstream PR #2524 <https://github.com/onnx/tensorflow-onnx/pull/2524>`_ adds
``Log1p`` support starting at opset 11. The parity case passes with
`commit 7a9b2c5
<https://github.com/onnx/tensorflow-onnx/commit/7a9b2c52430707fbbf4fae10bd84f6c781045b17>`_,
but the fix is not in 1.17.0. ``Erfc``, ``Expm1``, and ``TruncateMod`` still
xfail with that commit and are absent from the
`upstream support table
<https://github.com/onnx/tensorflow-onnx/blob/main/support_status.md>`_.

To reproduce without YOBX, save the following as ``repro_tf2onnx.py`` and run
it once per operator, for example ``CUDA_VISIBLE_DEVICES=-1 python repro_tf2onnx.py Log1p``.
Use a separate environment with TensorFlow, tf2onnx, and ONNX Runtime installed.

.. code-block:: python

    import sys

    import numpy as np
    import onnxruntime
    import tensorflow as tf
    import tf2onnx

    op_name = sys.argv[1]
    op = getattr(tf.raw_ops, op_name)
    inputs = {"x": np.array([[-0.5, 0.0, 0.5, 2.0]], dtype=np.float32)}
    if op_name == "TruncateMod":
        inputs["y"] = np.array([[0.25, -1.0, -0.3, 1.5]], dtype=np.float32)
    signature = [tf.TensorSpec(x.shape, tf.float32, name) for name, x in inputs.items()]

    @tf.function(autograph=False)
    def forward(*args):
        return op(**dict(zip(inputs, args, strict=True)))

    model, _ = tf2onnx.convert.from_function(forward, input_signature=signature, opset=18)
    print([(node.domain, node.op_type) for node in model.graph.node])
    session = onnxruntime.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, inputs)
    expected = forward(*inputs.values()).numpy()
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)

When testing a fixed tf2onnx version, also run the cross-exporter parity cases
from `YOBX PR #2537 <https://github.com/xadupre/yet-another-onnx-builder/pull/2537>`_:

.. code-block:: bash

    CUDA_VISIBLE_DEVICES=-1 python -m pytest -q -ra \
      unittests/parity/with_tf2onnx/test_tensorflow_suite.py \
      -k 'erfc or expm1 or log1p or truncate_mod'

The parity suite checks for unconverted nodes, so a fixed build can run the
shape, dtype, and value checks without changing the expected-failure list.
Remove an entry from ``UNSUPPORTED_TF2ONNX_OPS`` once the case passes and the
tf2onnx versions used for parity no longer require that expected failure.
