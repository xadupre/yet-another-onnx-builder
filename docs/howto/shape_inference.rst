.. _l-howto-shape-inference:

Native shape inference
======================

Use ``onnx-light`` directly to infer shapes and types. There is no separate
``yobx`` shape engine or compatibility adapter.

Symbolic shapes and descriptors
------------------------------

``ShapesContext`` retains inferred descriptors, shape-tensor values,
constraints, and optional inference events without modifying the input model.

.. code-block:: python

    from onnx_light.onnx import TensorProto, helper
    from onnx_light.onnx_core.expressions import evaluate_expression
    from onnx_light.onnx_core.shape_inference import ShapesContext

    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Add", ["X", "Y"], ["Z"])],
            "symbolic_add",
            [
                helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", 3]),
                helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3]),
            ],
            [helper.make_tensor_value_info("Z", TensorProto.FLOAT, None)],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    context = ShapesContext()
    context.compute_shape_model(model)
    tensor = context.get("Z")
    assert tensor.shape.dims() == ["N", 3]
    assert tensor.dtype == TensorProto.FLOAT
    concrete = tuple(
        evaluate_expression(dim, {"N": 5}) if isinstance(dim, str) else dim
        for dim in tensor.shape.dims()
    )
    assert concrete == (5, 3)

Anonymous dimensions are represented by empty strings in native descriptors.
``context.has(name)`` checks descriptor availability;
``tensor.has_value_as_shape()`` checks whether shape-tensor values are known.
Native inference errors propagate directly.

The current native tensor descriptor represents both an unknown rank and a
scalar with an empty dimension list. Model inspection helpers reject tensor
inputs without a declared rank rather than reporting them as scalars.

Serialization
-------------

To annotate a model with the descriptors already computed:

.. code-block:: python

    context.apply_inferred_shapes_to_model(model)
    data = model.SerializeToString()

If only model annotations are needed, use the whole-model convenience API:

.. code-block:: python

    from onnx_light.onnx_core.shape_inference import infer_shapes_model

    infer_shapes_model(model)

Both annotation APIs modify the model in place. Copy the model first with
``ModelProto.CopyFrom`` when the original must remain unchanged.

Incremental and custom inference
-------------------------------

.. code-block:: python

    from onnx_light.onnx_core.shape_inference import SymTensor

    context = ShapesContext()
    context.set_opset_version("", 18)
    context.set("X", SymTensor(TensorProto.FLOAT, ["N", 3]))
    context.compute_shape_node(helper.make_node("Identity", ["X"], ["Y"]))
    assert context.get("Y").shape.dims() == ["N", 3]

    def infer_custom(context, node):
        context.set(str(node.output[0]), context.get(str(node.input[0])))

    context.set_custom_shape_inference_function(
        "custom", "IdentityLike", infer_custom
    )

Use a new context for an independent model. For diagnostics, enable
``context.events_enabled`` before inference and inspect ``context.events()``
and ``context.constraints()`` afterwards.
