.. _l-block-rewritings:

Block exporter rewritings and pipelines
========================================

With ``--block-contrib-ops both`` (``block_contrib_ops="both"`` in Python), the
block exporter builds a standard ONNX decoder and stores a named rewriting
that turns it into a decoder using ONNX Runtime's ``com.microsoft`` operators.
It builds the rewriting call by call, rather than exporting and diffing two
complete models.

Recording and replay
--------------------

1. **Build the standard graph.** A method decorated with
   :func:`~yobx.torch.in_transformers.builders.versions.versioned` emits the
   standard subgraph. ``@method.version("com.microsoft")`` registers an
   alternative with the same argument and output contract. The
   :class:`~yobx.torch.in_transformers.builders.versions.VersionRecorder`
   records each outermost decorated call for which an alternative is available:
   its arguments, the tensor names that already exist when it is called, and
   the tensor names it returns. Nested decorated calls are part of the outer
   call, not separate edits.
2. **Replay the recorded calls.** The recorder checks that the recorded
   boundaries are still present in the standard model, imports the graph
   into a scratch builder, and runs each alternative with the original
   arguments. It collects the new nodes and initializers and maps the returned
   tensors back to their original names so existing consumers need no changes.

For each replayed call, ``_GraphState.replace`` walks backward from the
recorded outputs to the inputs, stopping also at graph inputs and
initializers. It keeps any original nodes still needed by the replacement,
other parts of the graph, or graph outputs. It then interleaves the new nodes
in dependency order without changing the order of the surviving nodes: when a
surviving node is blocked, the merge emits ready replacement nodes until that
node can run. Replacement nodes not needed by a surviving node can go at the
end. The edit stores the removed node indices, the new nodes and their
positions, and any added initializers. The next edit works from this updated
order. After replay, the recorder removes dead nodes and newly unused
initializers, records any required opset imports, and captures the plan as a
``RewritingProto``.

Where the rewriting is stored
-----------------------------

The ``PipelineProto`` wraps the decoder in its ``prefill`` stage. The rewriting
named ``com.microsoft`` belongs to that stage's ``ModelProto.rewritings``,
not to the pipeline itself or to a separate ``decode`` stage. Block decoders
reuse ``prefill`` for subsequent tokens, feeding each step's present key/value
tensors back as the next step's past key/value inputs using persistent
bindings. The pipeline also records the tensor interface and generation
settings. See :ref:`the pipeline configuration files <l-block-pipeline-config>`
for how those settings are saved.

Limitations and follow-ups
--------------------------

* **Selecting a variant.** ``LoadedRuntimePipeline.generate`` runs the
  prepared pipeline and does not take a rewriting name.
  `onnx-light #6238 <https://github.com/xadupre/onnx-light/issues/6238>`_
  added variant selection to ``ReferenceEvaluator`` for a model, but that
  does not add kernels for ``com.microsoft``. To generate with that variant,
  load the ``prefill`` model and use
  :func:`yobx.container.make_generation_evaluator` with
  ``rewriting="com.microsoft"``; it runs the decoder steps with ONNX Runtime.
* **Optimization in ``both`` mode.** Originally the standard model was not
  optimized because optimization could remove or rename the recorded
  boundaries. When optimization is enabled, the exporter now passes those
  names to the optimizer before replay. See
  `onnx-light #6241 <https://github.com/xadupre/onnx-light/issues/6241>`_
  and `yobx #2628 <https://github.com/xadupre/yet-another-onnx-builder/issues/2628>`_.
* **Encoders.** Whisper encoders and Gemma3 vision towers originally had to
  be exported as separate ``.onnx`` files and run manually. The Python block
  exporter now embeds them as an ``encoder`` stage, which runs once per
  request and supplies fixed inputs to the decoder. See
  `onnx-light #6243 <https://github.com/xadupre/onnx-light/issues/6243>`_.
* **Loading an individual stage.** The old ``load_pipeline_stage``
  workaround wrote the extracted stage as a temporary ``ModelProto`` in the
  pipeline directory and reloaded it from there so relative external weight
  paths resolved. With the fix for
  `onnx-light #6244 <https://github.com/xadupre/onnx-light/issues/6244>`_,
  use ``onnx.load("decoder.pipeline", load_external_data=True).prefill`` to
  load a standalone decoder with its weights.

Export and generate tokens
--------------------------

Run this in a fresh output directory. The standard graph in ``both`` mode
runs with the native onnx-light kernels; the saved ``com.microsoft`` rewriting
is not applied in this example.

.. code-block:: bash

    python -m yobx export Qwen/Qwen3-0.6B --format transformers --dtype float32 --block-contrib-ops both -o decoder.pipeline

Load the pipeline from its path so the runtime can resolve the external
weights. Read its metadata without loading those weights a second time.
The first request starts with an empty KV cache:

.. code-block:: python

    import numpy as np
    from onnx_light import onnx
    from onnx_light.onnx_py._onnxpykernels import runtime
    from transformers import AutoConfig, AutoTokenizer

    path = "decoder.pipeline"
    proto = onnx.load(path, load_external_data=False)
    opset = next(imp.version for imp in proto.prefill.opset_import if imp.domain == "")
    context = runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(opset)))
    pipeline = runtime.LoadedRuntimePipeline(path, context)

    config = AutoConfig.from_pretrained(".")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    prompt = tokenizer("The capital of France is", return_tensors="np")
    input_ids = prompt["input_ids"]
    feeds = {"input_ids": input_ids, "attention_mask": prompt["attention_mask"]}
    cache_shape = (input_ids.shape[0], config.num_key_value_heads, 0, config.head_dim)
    for layer in range(config.num_hidden_layers):
        for kind in ("key", "value"):
            feeds[f"past_key_values.{layer}.{kind}"] = np.empty(cache_shape, dtype=np.float32)

    options = runtime.GenerationOptions()
    options.max_new_tokens = 8
    tokens = np.from_dlpack(pipeline.generate(context, feeds, options))
    print(tokens[0, input_ids.shape[1]:].tolist())
