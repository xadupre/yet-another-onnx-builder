.. _l-block-rewritings:

Block exporter rewritings and pipelines
========================================

``--block-contrib-ops both`` stores a standard decoder and its ``com.microsoft``
rewriting in the ``prefill`` stage's ``ModelProto.rewritings`` inside the
``PipelineProto``. The pipeline reuses ``prefill`` for decoding, passing the
KV cache between steps via persistent bindings. See
:ref:`configuration files <l-block-pipeline-config>` for the saved settings.

Recording and replay
--------------------

1. **Record.** ``@versioned`` marks standard implementations; alternatives
   register with ``@method.version("com.microsoft")``.
   :class:`~yobx.torch.in_transformers.builders.versions.VersionRecorder`
   saves the arguments and boundary tensor names of outermost calls with an
   available alternative.
2. **Replay.** After checking the boundaries, the recorder runs each
   alternative in a scratch builder with the original arguments and maps
   its results back to the original output names.

For each call, ``_GraphState.replace`` walks backward from outputs to input
boundaries, keeping shared nodes. It keeps survivors in order and inserts
ready replacement nodes when a survivor is blocked on a dependency, or at
the end. Each edit records removed indices, added nodes and positions, and
new initializers. This builds the ``RewritingProto`` without diffing two models.

Limitations and follow-ups
--------------------------

* ``LoadedRuntimePipeline.generate`` cannot select a rewriting.
  `onnx-light #6238 <https://github.com/xadupre/onnx-light/issues/6238>`_
  added selection to ``ReferenceEvaluator``. For ``com.microsoft``, pass the
  loaded ``prefill`` model and ``rewriting="com.microsoft"`` to
  :func:`yobx.container.make_generation_evaluator` to use ONNX Runtime.
* ``both`` originally skipped optimization; it now preserves the recorded
  boundaries when optimization is enabled
  (`onnx-light #6241 <https://github.com/xadupre/onnx-light/issues/6241>`_,
  `yobx #2628 <https://github.com/xadupre/yet-another-onnx-builder/issues/2628>`_).
* Python block exports now embed Whisper and Gemma3 encoders instead of
  writing separate ``.onnx`` files
  (`onnx-light #6243 <https://github.com/xadupre/onnx-light/issues/6243>`_).
* Load a stage with its weights using
  ``onnx.load(path, load_external_data=True).prefill`` instead of the old
  ``load_pipeline_stage`` temporary-file workaround
  (`onnx-light #6244 <https://github.com/xadupre/onnx-light/issues/6244>`_).

Export and generate tokens
--------------------------

Run in a fresh output directory. This example runs the standard graph.

.. code-block:: bash

    python -m yobx export Qwen/Qwen3-0.6B --format transformers --dtype float32 --block-contrib-ops both -o decoder.pipeline

The same export in Python calls
:func:`~yobx.torch.in_transformers.builders.build_block_checkpoint`;
``target_opset=28`` matches the command-line default. To keep the example
fast and offline, it exports a randomly initialized two-layer Qwen3
checkpoint instead of downloading ``Qwen/Qwen3-0.6B``, then generates a
few tokens from token ids:

.. runpython::
    :showcode:

    import tempfile
    from pathlib import Path
    import numpy as np
    import torch
    from onnx_light import onnx
    from onnx_light.onnx_py._onnxpykernels import runtime
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from yobx.torch.in_transformers.builders import build_block_checkpoint

    # A tiny random Qwen3 with two layers, nothing is downloaded.
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config).eval()

    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "checkpoint"
        model.save_pretrained(checkpoint)
        path = Path(directory) / "decoder.pipeline"
        build_block_checkpoint(
            checkpoint, path, dtype=torch.float32, target_opset=28, contrib_ops="both"
        )

        proto = onnx.load(str(path), load_external_data=False)
        print("rewritings:", list(proto.prefill.rewritings))
        opset = next(imp.version for imp in proto.prefill.opset_import if imp.domain == "")
        context = runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(opset)))
        pipeline = runtime.LoadedRuntimePipeline(str(path), context)

        input_ids = np.array([[1, 2, 3, 4]], dtype=np.int64)
        feeds = {"input_ids": input_ids, "attention_mask": np.ones_like(input_ids)}
        cache_shape = (1, config.num_key_value_heads, 0, config.head_dim)
        for layer in range(config.num_hidden_layers):
            for kind in ("key", "value"):
                feeds[f"past_key_values.{layer}.{kind}"] = np.empty(cache_shape, dtype=np.float32)

        options = runtime.GenerationOptions()
        options.max_new_tokens = 4
        tokens = np.from_dlpack(pipeline.generate(context, feeds, options))
        print("new tokens:", tokens[0, input_ids.shape[1] :].tolist())

With the real checkpoint exported by the command line above, load it by path
and use its tokenizer:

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
