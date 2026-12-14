.. _l-howto-torch:

torch
=====

This page answers common *"how do I…"* questions for converting
:epkg:`torch` models to ONNX with :func:`yobx.torch.interpreter.to_onnx`.

----

How to choose how the FX graph is produced
------------------------------------------

:class:`~yobx.torch.export_options.ExportOptions` exposes several ways to
obtain the FX graph before ONNX conversion.

**1) torch.export.export path (default)**

Use ``strategy="nostrict"`` (default) or ``strategy="strict"``:

.. code-block:: python

    from yobx.torch.export_options import ExportOptions
    from yobx.torch.interpreter import to_onnx

    artifact = to_onnx(model, (x,), export_options=ExportOptions(strategy="nostrict"))

**2) Symbolic FX tracing (CustomTracer)**

Use ``strategy="tracing"``:

.. code-block:: python

    artifact = to_onnx(model, (x,), export_options=ExportOptions(strategy="tracing"))

**3) Dispatch-based tracing (new-tracing)**

Use ``strategy="new-tracing"``:

.. code-block:: python

    artifact = to_onnx(model, (x,), export_options=ExportOptions(strategy="new-tracing"))

**4) Full-graph compilation**

Use ``strategy="compile"`` to execute one sample through ``torch.compile``
and convert the captured graph:

.. code-block:: python

    artifact = to_onnx(model.eval(), (x,), export_options=ExportOptions(strategy="compile"))

To run the sample yourself, use :func:`~yobx.torch.compile_for_onnx`:

.. code-block:: python

    from yobx.torch import compile_for_onnx, to_onnx

    compiled = compile_for_onnx(model.eval())
    compiled(x)
    artifact = to_onnx(compiled)

Both entry points use a capture backend, not Inductor, and support static
inference with flat, real tensor inputs, outside any autocast context. Graph
breaks fail during the sample run. Export fails if there is no captured graph,
if multiple specializations were captured, if the graph mutates inputs, or
if the sample changes registered parameters or buffers. The exporter does not
run the original module again or inspect the cache of a standard
``torch.compile`` wrapper. Automatic validation via ``validate_ep`` or
``validate_onnx`` is not supported in this mode.

Quick summary
^^^^^^^^^^^^^

The table below summarizes not only capture/backend routing, but also how
decomposition is handled and when each option is usually the most practical.

.. list-table::
    :header-rows: 1

    * - Option
      - FX graph capture
      - ONNX conversion backend
      - Decomposition behavior
      - Typical use
    * - ``strategy="nostrict"`` / ``"strict"``
      - :func:`torch.export.export`
      - yobx converter
      - no explicit decomposition table by default; may still decompose only if
        inplace nodes cannot be removed directly
      - preferred default when you want yobx ATen-level conversion coverage
    * - ``strategy="tracing"``
      - symbolic :class:`~yobx.torch.tracing.CustomTracer`
      - yobx converter
      - no explicit decomposition table by default; tracing normalizes many
        inplace patterns up front
      - useful when ``torch.export.export`` fails on a model but FX tracing works
    * - ``strategy="new-tracing"``
      - dispatch-based tracing
      - yobx converter
      - no explicit decomposition table by default; relies on new-tracing
        rewrites/patches for operator coverage
      - useful for models/operators better captured through dispatch-level tracing
    * - ``strategy="compile"``
      - one full-graph specialization from :func:`torch.compile`
      - yobx converter
      - normalizes the captured FX graph to functional ATen before conversion
      - useful when exporting the graph produced by a static inference sample
    * - ``strategy="transformers"``
      - :func:`torch.export.export` via the transformers dynamo preprocessing pipeline
      - yobx converter (via :class:`~yobx.torch.in_transformers.YobxOnnxExporter`)
      - same preprocessing as ``DynamoExporter`` (label stripping, dynamic-shape
        inference, cache pytree registration, model patches)
      - use for :class:`~transformers.PreTrainedModel` instances when you want the
        full transformers exporter preprocessing with yobx as the ONNX backend

----

How to export a transformers model via YobxOnnxExporter
-------------------------------------------------------

When exporting a :class:`~transformers.PreTrainedModel`, you can use the
``"transformers"`` strategy to route through
:class:`~yobx.torch.in_transformers.YobxOnnxExporter`. This applies the full
transformers dynamo preprocessing pipeline before converting with yobx:

.. code-block:: python

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from yobx.torch.export_options import ExportOptions
    from yobx.torch.interpreter import to_onnx

    model = AutoModelForCausalLM.from_pretrained("arnir0/Tiny-LLM").eval()
    tokenizer = AutoTokenizer.from_pretrained("arnir0/Tiny-LLM")
    inputs = tokenizer("Hello, world!", return_tensors="pt")

    artifact = to_onnx(
        model,
        kwargs=dict(inputs),
        export_options=ExportOptions(strategy="transformers"),
    )
    artifact.save("model.onnx")

You can also use :class:`~yobx.torch.in_transformers.YobxOnnxExporter` directly:

.. code-block:: python

    from transformers.exporters.configs import OnnxConfig
    from yobx.torch.in_transformers import YobxOnnxExporter

    exporter = YobxOnnxExporter(target_opset=18)
    artifact = exporter.export(model, dict(inputs), config=OnnxConfig(dynamic=True))
    artifact.save("model.onnx")

----

How to trigger the official exporter
------------------------------------

The official exporter is :func:`torch.onnx.export` and can be called directly
outside ``yobx``. The former ``ExportOptions(strategy="onnxscript")`` route
is no longer supported: it requires the removed reference ``onnx`` dependency
and raises ``NotImplementedError``.

Use the native onnx-light conversion path instead:

.. code-block:: python

    from yobx.torch.export_options import ExportOptions
    from yobx.torch.interpreter import to_onnx

    artifact = to_onnx(model, (x,), export_options=ExportOptions(strategy="nostrict"))

----

How to read export and optimization statistics
----------------------------------------------

The returned :class:`~yobx.container.ExportArtifact` carries an
:class:`~yobx.container.ExportReport` in ``artifact.report``.

.. runpython::
    :showcode:
    :process:

    import torch
    from yobx.torch.interpreter import to_onnx

    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 2),
    ).eval()
    x = torch.randn(3, 4)

    artifact = to_onnx(model, (x,), return_optimize_report=True)
    print(artifact.report)
    print(artifact.report.stats[:2])      # per-pattern optimization rows
    print(artifact.report.extra.keys())   # timings, selected export options, counters

    artifact.compute_node_stats()
    print(artifact.report.node_stats[:2])  # per-op-type counts

The ``extra`` dictionary typically includes timing keys such as
``time_export_graph_module`` and flags describing which export options won
the strategy fallback (for example ``onnx_export_options_strict`` or
``onnx_export_options_decomp``).

If ``filename="model.onnx"`` is passed, the converter also writes
``model.xlsx`` with sheets such as ``extra``, ``stats``, ``stats_agg``
and ``node_stats``.

----

How this differs from torch.onnx.export
---------------------------------------

By default, :func:`yobx.torch.interpreter.to_onnx` does **not** apply an
explicit decomposition table, so ATen operators stay close to the original
graph and are translated directly by yobx converters. A decomposition pass may
still run if needed to eliminate inplace operations that could not be removed
directly.
