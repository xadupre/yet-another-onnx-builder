.. _l-design-shape:

Native symbolic shape inference
===============================

Shape and type information comes directly from ``onnx-light``.
``OnnxLightGraphBuilder`` exposes its native context through
``shapes_context``; callers with an existing model use
``onnx_light.onnx_core.shape_inference.ShapesContext`` or
``infer_shapes_model``. There is no additional ``yobx`` inference class,
descriptor cache, or Python fallback.

``compute_shape_model`` and ``compute_shape_node`` populate native ``SymTensor``
descriptors containing element types, dimensions, and optional shape-tensor
values. Reading a descriptor does not modify the model.
``apply_inferred_shapes_to_model`` writes existing descriptors into model
annotations; ``infer_shapes_model`` performs inference and annotation in place.

Known symbolic dimensions can be expressions. Concatenating
``["batch", "seq1"]`` and ``["batch", "seq2"]`` along axis 1 yields
``["batch", "seq1+seq2"]``. The native engine simplifies these expressions.
``onnx_light.onnx_core.expressions.evaluate_expression`` resolves them when
concrete dimension sizes are available. Anonymous dimensions are empty strings
in native descriptors.

Constraints, shape-tensor arithmetic, and custom operator callbacks remain in
the native context. Unsupported operators and invalid constraints raise native
exceptions rather than selecting a second engine.

For usage and migration examples, see :ref:`l-howto-shape-inference`.

.. _l-design-xshape-debugging:

Diagnostics
-----------

``context.names()`` and ``context.get(name)`` expose the inferred descriptors.
Enable ``context.events_enabled = True`` before inference to retain detailed
events, then inspect ``context.events()``. Equality and inequality constraints
are available through ``context.constraints()`` and
``context.less_equal_constraints()``.
