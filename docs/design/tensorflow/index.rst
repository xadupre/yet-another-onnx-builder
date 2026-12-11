.. _l-design-tensorflow-converter:

================================
TensorFlow / JAX Export to ONNX
================================

.. toctree::
   :maxdepth: 1

:func:`yobx.tensorflow.to_onnx` converts a :epkg:`TensorFlow`/:epkg:`Keras`
model into an ONNX model. The implementation is a
**proof-of-concept** that traces the model with
:func:`tensorflow.function` / ``get_concrete_function`` and then
converts each TF operation in the resulting computation graph to its
ONNX equivalent via a registry of op-level converters.

High-level workflow
===================

.. code-block:: text

    Keras model / layer
          │
          ▼
      to_onnx()           ← builds TensorSpecs, calls get_concrete_function
          │
          ▼
    ConcreteFunction        (TF computation graph)
          │
          ▼
    _convert_concrete_function()
          │  for every op in the graph …
          ▼
    op converter            ← emits ONNX node(s) via GraphBuilder.op.*
          │
          ▼
    GraphBuilder.to_onnx()  ← validates and returns ModelProto

The steps in detail:

1. :func:`to_onnx <yobx.tensorflow.to_onnx>` accepts the Keras model,
   a tuple of representative *numpy* inputs (used to infer dtypes
   and shapes), and optional ``input_names`` / ``dynamic_shapes``.
2. A :class:`tensorflow.TensorSpec` is built for every input.  By
   default, the batch axis (axis 0) is made dynamic; pass
   ``dynamic_shapes`` to customise which axes are dynamic.
3. :func:`get_concrete_function` traces the model with those specs,
   yielding a :class:`tensorflow.ConcreteFunction` whose ``graph``
   exposes every individual TF operation in execution order.
4. A fresh :class:`~yobx.builder.onnxlight.OnnxLightGraphBuilder` is created and
   :func:`_convert_concrete_function` walks the op list:

   a. **Captured variables** (model weights) are seeded as ONNX
      initializers.
   b. **Placeholder ops** that correspond to real inputs are registered
      via :meth:`make_tensor_input
      <yobx.builder.onnxlight.OnnxLightGraphBuilder.make_tensor_input>`.
   c. Every other op is dispatched to a registered converter (or to an
      entry in ``extra_converters``).
5. The ONNX outputs are declared with :meth:`make_tensor_output
   <yobx.builder.onnxlight.OnnxLightGraphBuilder.make_tensor_output>`.
6. :meth:`GraphBuilder.to_onnx <yobx.builder.onnxlight.OnnxLightGraphBuilder.to_onnx>`
   finalises and returns the :class:`onnx.ModelProto`.

Quick example (Keras)
=====================

Standalone Keras 3 models work with the TensorFlow backend. Set
``KERAS_BACKEND=tensorflow`` before importing ``keras``. See :ref:`l-install`
for installation instructions.

.. code-block:: python

    import keras
    import numpy as np
    from yobx.tensorflow import to_onnx

    model = keras.Sequential([
        keras.Input((4,)),
        keras.layers.Dense(8, activation="relu"),
        keras.layers.Dense(2),
    ])

    X = np.random.rand(5, 4).astype(np.float32)
    onx = to_onnx(model, (X,))

The default ONNX opset is 28, supported by ONNX Runtime 1.32. For an older
runtime, pass an explicit ``target_opset`` it supports.

Coverage depends on the traced TensorFlow operations. For example,
layer normalization, attention, depthwise convolution, and separable
convolution are supported, but default LSTM and GRU traces require additional
slicing, TensorList, and loop support. This exporter does not trace Keras
models configured with the JAX or PyTorch backend. The separate
:func:`yobx.jax.to_onnx` and :func:`yobx.torch.to_onnx` entry points accept
their respective native inputs, not Keras models directly.


JAX support
===========

Use :func:`yobx.jax.to_onnx` for plain :epkg:`JAX` functions. It traces
JAX primitives directly into an onnx-light graph; TensorFlow and its
StableHLO deserializer are not involved.

.. code-block:: python

    import jax.numpy as jnp
    import numpy as np
    from yobx.jax import to_onnx

    def jax_fn(x):
        return jnp.sin(x)

    X = np.random.rand(5, 4).astype(np.float32)
    onx = to_onnx(jax_fn, (X,))

See :ref:`l-plot-jax-to-onnx` for a complete gallery example.


Converter registry
==================

The registry is a module-level dictionary
``TF_OP_CONVERTERS: Dict[str, Callable]`` defined in
:mod:`yobx.tensorflow.register`.  Keys are TF op-type strings
(e.g. ``"MatMul"``, ``"Relu"``); values are converter callables.

Registering a converter
-----------------------

Use the :func:`register_tf_op_converter
<yobx.tensorflow.register.register_tf_op_converter>` decorator.  Pass a
single op-type string or a tuple of strings:

.. code-block:: python

    from yobx.tensorflow.register import register_tf_op_converter
    from yobx.builder.onnxlight import OnnxLightGraphBuilder as GraphBuilder


    @register_tf_op_converter(("MyOp", "MyOpV2"))
    def convert_my_op(g: GraphBuilder, sts: dict, outputs: list, op) -> str:
        return g.op.SomeOnnxOp(op.inputs[0].name, outputs=outputs, name=op.name)

The decorator raises :class:`TypeError` if any of the given op-type
strings is already present in the global registry (including duplicates
within the same tuple, since each string is registered before the next
one is checked).

Looking up a converter
----------------------

:func:`get_tf_op_converter <yobx.tensorflow.register.get_tf_op_converter>`
accepts an op-type string and returns the registered callable, or
``None`` if none is found.

:func:`get_tf_op_converters <yobx.tensorflow.register.get_tf_op_converters>`
returns a copy of the full registry dictionary.

Converter function signature
============================

Every op converter follows the same contract:

``(g, sts, outputs, op[, verbose]) → output_name``

=============  =====================================================
Parameter      Description
=============  =====================================================
``g``          :class:`GraphBuilder <yobx.builder.onnxlight.OnnxLightGraphBuilder>`
               — call ``g.op.<OpType>(…)`` to emit ONNX nodes.
``sts``        ``Dict`` of metadata (currently always ``{}``).
``outputs``    ``List[str]`` of pre-allocated output tensor names
               that the converter **must** write to.
``op``         A :class:`tensorflow.Operation` whose ``inputs``,
               ``outputs``, and attributes describe the TF op.
``verbose``    Optional verbosity level (default ``0``).
=============  =====================================================

The function should return the name of the primary output tensor.
Input tensor names are obtained via ``op.inputs[i].name`` and attribute
values via ``op.get_attr("attr_name")``.

Supported ops
=============

See :ref:`l-design-tensorflow-supported-ops` for the full list of
built-in TF op converters, generated automatically from the live registry.

Dynamic shapes
==============

By default :func:`to_onnx <yobx.tensorflow.to_onnx>` marks axis 0 of
every input as dynamic (unnamed batch dimension).  To control which axes
are dynamic, pass ``dynamic_shapes`` — a tuple of one ``Dict[int, str]``
per input where keys are axis indices and values are symbolic dimension
names:

.. code-block:: python

    # axis 0 named "batch", axis 1 fixed
    onx = to_onnx(model, (X,), dynamic_shapes=({0: "batch"},))

Custom op converters
====================

The ``extra_converters`` parameter of :func:`to_onnx
<yobx.tensorflow.to_onnx>` accepts a mapping from TF op-type string to
converter function.  Entries here take **priority** over the built-in
registry, making it easy to override or extend coverage without
modifying the package.

.. code-block:: python

    import numpy as np
    import tensorflow as tf
    from yobx.tensorflow import to_onnx

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(4, activation="relu", input_shape=(3,))
    ])
    X = np.random.rand(5, 3).astype(np.float32)

    def custom_relu(g, sts, outputs, op):
        """Replace Relu with a Clip(0, 1) to saturate outputs at 1."""
        import numpy as np
        return g.op.Clip(
            op.inputs[0].name,
            np.array(0.0, dtype=np.float32),
            np.array(1.0, dtype=np.float32),
            outputs=outputs[:1],
            name=op.name,
        )

    onx = to_onnx(model, (X,), extra_converters={"Relu": custom_relu})

Adding a new built-in converter
================================

To extend the built-in op coverage:

1. Create a new file under ``yobx/tensorflow/ops/`` (e.g.
   ``yobx/tensorflow/ops/reduce.py``).
2. Implement a converter function following the signature above.
3. Decorate it with ``@register_tf_op_converter("ReduceSum")``
   (or a tuple for multiple op types).
4. Import the new module inside the ``register()`` function in
   ``yobx/tensorflow/ops/__init__.py``.

.. code-block:: python

    # yobx/tensorflow/ops/reduce.py
    import numpy as np
    from onnx_light.onnx import TensorProto
    from ..register import register_tf_op_converter
    from ...builder.onnxlight import OnnxLightGraphBuilder as GraphBuilder


    @register_tf_op_converter("Sum")
    def convert_reduce_sum(g: GraphBuilder, sts: dict, outputs: list, op) -> str:
        """TF ``Sum`` → ONNX ``ReduceSum``."""
        keepdims = int(op.get_attr("keep_dims"))
        # TF may pass a 0-D scalar for single-axis reductions; ONNX requires 1-D.
        axes_i64 = g.op.Cast(op.inputs[1].name, to=TensorProto.INT64, name=f"{op.name}_cast")
        axes = g.op.Reshape(axes_i64, np.array([-1], dtype=np.int64), name=f"{op.name}_axes")
        return g.op.ReduceSum(
            op.inputs[0].name, axes, keepdims=keepdims, outputs=outputs, name=op.name
        )
