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
    * - ``strategy="block"``
      - none: builds the model from its layers and weights
      - native onnx-light builder
      - none
      - use for a supported Llama causal model such as ``arnir0/Tiny-LLM``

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

How to build an ONNX decoder without tracing
--------------------------------------------

``strategy="block"`` reads weights from an evaluation-mode model and constructs
its ONNX graph block by block. It takes no example inputs or ``dynamic_shapes``.
See :ref:`l-block-builder-coverage` for registered architectures, graph
components, and model IDs covered by tests. Llama and Qwen decoders require
full attention, default RoPE and SiLU.

.. code-block:: python

    artifact = to_onnx(model.eval(), export_options=ExportOptions(strategy="block"))
    artifact.save("decoder.pipeline")

.. _l-block-pipeline-config:

The onnx-light ``PipelineProto`` (``.pipeline`` or ``.pipe-onnx``) stores
``config.json`` and, if available, ``generation_config.json`` in
``metadata_props``. The latter supplies the EOS and padding token IDs.
Export writes missing copies beside the pipeline and raises ``ValueError``
on conflicting JSON (ignoring ``transformers_version``), without overwriting
existing files.

Pass ``large_model=True`` to write weights to temporary disk storage as the
graph is built and stream them into ``decoder.pipeline.data`` when saving. This
avoids keeping a second copy of the large weights in memory during export;
the source PyTorch model remains loaded. ``external_threshold`` sets the
minimum number of elements in an external tensor (default: 1024).

If you are starting from a checkpoint rather than a loaded PyTorch model, use
:func:`~yobx.torch.in_transformers.builders.build_block_checkpoint` directly.
Without quantization, it builds the graph from model and Safetensors metadata
without loading the weight tensors into memory. The graph references the
original shards rather than writing a companion data file. Local shards must
be in the directory containing the ONNX file or in a subdirectory. For a Hub
model ID, shards are downloaded into ``.yobx-checkpoints`` beneath the output
directory if the usual Hub cache is outside it. This is also the path used by
``yobx export --format transformers``.

The decoder takes INT64 ``input_ids``, ``attention_mask`` and ``position_ids``
plus ``past_key_values.<layer>.key`` and ``past_key_values.<layer>.value``.
Use zero-length past tensors for prefill. The graph returns ``logits`` and
``present.<layer>.key`` / ``present.<layer>.value``; onnx-light's native
``ReferenceEvaluator.generate`` uses the saved persistent bindings to feed
each present tensor back in on the next step.

The model dtype (float32, float16 or bfloat16) gives the activation type.
Without ``com.microsoft`` operators and with opset 23 or newer, every attention is a single ``Attention`` node
consuming the grouped key/value heads directly, its softmax computed in float32;
older opsets decompose it into ``MatMul``, ``Softmax`` and ``Tile``.
The architecture-specific builders in
:mod:`yobx.torch.in_transformers.builders`, derived from
:class:`~yobx.torch.in_transformers.builders.base.BlockBuilder`, append
the model to an existing :class:`~yobx.builder.onnxlight.OnnxLightGraphBuilder`.
To quantize the linear weights to int2, int4, int8 (``MatMulNBits``), fp8 or fp4
(``DequantizeLinear``, opset 21 or 23 or newer), set ``block_quantization`` in
the export options. The quantization is symmetric and data-free: onnx-light's
:func:`onnx_light.onnx_core.quantization.quantize_weight` computes one scale per
block of ``block_quantization_block_size`` weights (32 by default) with the
method ``block_quantization_method`` (``"absmax"`` by default, or
``"least_squares"``, ``"alternating"``, ``"grid"``, ``"exact"``...).
The token embedding, activations and key/value cache keep the model's
floating-point dtype:

.. code-block:: python

    artifact = to_onnx(
        model.eval(),
        export_options=ExportOptions(
            strategy="block", block_quantization="int4", block_contrib_ops=False
        ),
    )

By default (``block_contrib_ops=True``) the export uses operators from domain
``com.microsoft`` run by onnxruntime: ``MatMulNBits`` for quantized weights and,
for Llama and Qwen decoders, ``GroupQueryAttention``, ``RotaryEmbedding`` and
``SkipSimplifiedLayerNormalization``. The key/value cache must not be left-padded,
like onnxruntime-genai assumes. ``block_contrib_ops=False`` emits standard
operators only, a local function replaces ``MatMulNBits`` and keeps
dequantization scales in float32 to preserve small weights.
``block_contrib_ops="both"`` keeps the standard model and stores the changes
producing the ``com.microsoft`` model as a rewriting in the pipeline's
``prefill`` stage. The rewriting is named ``"com.microsoft"``
(:data:`~yobx.torch.in_transformers.builders.CONTRIB_REWRITING`) and can be
applied with :func:`onnx_light.onnx_core.optimization.apply_rewritings_to_model`.
:func:`yobx.container.make_generation_evaluator` selects a variant
for cached generation. See :ref:`l-block-rewritings` for the two-pass
algorithm and an end-to-end generation example.
For direct calls to
:func:`~yobx.torch.in_transformers.builders.build_block_model`, the corresponding
arguments are ``quantization``, ``block_size``, ``quantization_method`` and
``contrib_ops``. ``build_block_model(..., quantization="int4",
quantization_rewriting=True)`` keeps the float model and stores the
quantization as the rewriting named ``"int4"``: the scales are added
initializers and every quantized weight is computed from the float weight
and its scales by an initializer call, so applying the rewriting with
:func:`onnx_light.onnx_core.optimization.apply_rewritings_to_model` gives
the weights of the directly quantized model.

Whisper (:class:`transformers.WhisperForConditionalGeneration`) is exported as
a pipeline with encoder and decoder stages. The encoder takes
``input_features`` with any number of frames up to 30 seconds, so streaming
transcription can encode only the buffered audio, and returns ``encoder_hidden_states`` and the
cross-attention keys and values ``cross_key_values.<layer>.key`` /
``cross_key_values.<layer>.value``. The decoder takes the same inputs as the
Llama decoder plus these cross-attention tensors, which stay unchanged during
generation.

Gemma3 (:class:`transformers.Gemma3ForConditionalGeneration`) is also exported as
a pipeline. The encoder stage is the vision graph: it takes
``pixel_values`` and returns ``image_features``, the SigLIP image embeddings
projected into the text embedding space. The decoder takes the same inputs as
the Llama decoder plus ``image_features``: the embeddings of the image tokens are
replaced by these rows and the tokens of the same image attend to each other
bidirectionally. ``image_features`` stays unchanged during generation, every
image of the prompt must be in the first call. For either model, export the
whole pipeline with:

.. code-block:: python

    artifact = to_onnx(
        model.eval(),
        filename="model.pipeline",
        export_options=ExportOptions(strategy="block", block_contrib_ops=False),
    )

Use ``block_component`` to export just one stage: ``"encoder"`` or ``"decoder"``
for Whisper, and ``"vision"`` or ``"decoder"`` for Gemma3.

From a shell, export Tiny-LLM in float16 without quantization:

.. code-block:: bash

    hf download arnir0/Tiny-LLM --local-dir ./checkpoint
    python -m yobx export ./checkpoint --format transformers --dtype float16 -o decoder-fp16.pipeline

Or quantize the linear weights to int4 with standard ONNX operators and keep
float32 activations and cache tensors:

.. code-block:: bash

    python -m yobx export ./checkpoint --format transformers --block-quantization int4 --block-contrib-ops no -o decoder-int4.pipeline

The CLI also accepts ``int2`` and ``int8`` for ``--block-quantization``.
See :doc:`../cmds/export` for all options.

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
