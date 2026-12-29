yobx.torch.to\_arch\_onnx
=========================

.. automodule:: yobx.torch.architecture
    :members: to_arch_onnx

Command line
++++++++++++

Use ``python -m yobx architecture`` to describe a Transformers decoder-only
causal language model. ``--model`` accepts a Hugging Face model ID or a local
directory containing its configuration. The command creates a randomly
initialized model, so it does not need a tokenizer or checkpoint weights.
It saves a descriptive, non-executable ONNX graph for the sampled inputs.

.. code-block:: bash

    # Trace without a cache.
    python -m yobx architecture -m ./llama-config -o architecture.onnx

    # Trace prefill, with cache outputs but no cache inputs.
    python -m yobx architecture -m ./llama-config -o prefill.onnx --use-cache

    # Trace one decode token after prefilling three tokens.
    python -m yobx architecture -m ./llama-config -o decode.onnx \
        --sequence-length 1 --past-length 3

``--past-length`` produces KV-cache inputs and outputs by feeding a cache
from a preliminary forward pass back into the model. ``--tracing execution``
observes one eager forward instead of running ``torch.export``; it is much
faster on large models, for example to trace a single decode token. Add ``-v`` to print the
steps and a summary of the saved model; a failure raises an error and returns
a nonzero exit code. Run ``python -m yobx architecture --help`` for all options.

vLLM and actual GPU kernels
+++++++++++++++++++++++++++

.. automodule:: yobx.torch.vllm_architecture
    :members: export_vllm_architecture

Select ``--backend vllm`` to observe the model **inside the vLLM worker**,
including vLLM replacements of Transformers layers. The command initializes
dummy weights from the configuration, skips tokenizer loading, and runs an
actual single-request generation. No checkpoint is downloaded. vLLM and a
supported GPU must already be installed.

.. code-block:: bash

    # Observe prefill with the attention backend selected by vLLM.
    python -m yobx architecture --backend vllm \
        -m Qwen/Qwen3-0.6B -o vllm-prefill.onnx --dtype float16

    # Request Triton attention explicitly and observe the first decode step.
    python -m yobx architecture --backend vllm \
        -m Qwen/Qwen3-0.6B -o vllm-decode.onnx --dtype float16 \
        --attention-backend TRITON_ATTN --past-length 3 --sequence-length 1

The decode example first prefills three tokens, then generates two tokens so
that a one-token decode forward actually runs. Generation uses synthetic
token IDs and dummy weights: the generated text is not meaningful.
vLLM always uses its KV cache; ``--use-cache`` is unnecessary.
``--kv-cache-memory-mb`` controls its allocation (64 MiB by default), and
``--gpu-memory-utilization`` controls the GPU budget (0.5 by default).
Longer prompts or larger models may require increasing these budgets.

Open the file in an ONNX viewer and inspect module calls and custom operation
attributes:

* ``implementation`` identifies the selected Python forward, for example
  ``RMSNorm.forward_cuda`` rather than ``forward_native``.
* ``backend`` identifies an attention implementation, for example
  ``TritonAttentionImpl``. Named vLLM attention operations retain this
  information even when vLLM calls the attention module's ``forward`` directly,
  bypassing Torch module hooks.
* ``kernels_json`` lists the GPU kernel names actually observed by the Torch
  profiler in that scope. ``operators_json`` lists its observed Torch operators.
* ``triton_kernels_json`` identifies observed Triton launches, including their
  originating file, line and qualified Python function when available.

Each such node also has an ONNX ``metadata_props`` entry named
``yobx.triton.kernels``. Its JSON list contains the same information and
``source``, the launched Triton function's JIT source:

.. code-block:: python

    import json
    from onnx_light import onnx

    model = onnx.load("vllm-prefill.onnx")
    for scope in (model.graph, *model.functions):
        for node in scope.node:
            metadata = {str(item.key): str(item.value) for item in node.metadata_props}
            for kernel in json.loads(metadata.get("yobx.triton.kernels", "[]")):
                print(node.name, kernel["name"], kernel["file"], kernel["line"])
                print(kernel["source"])

The source is the launched JIT function, not a standalone program: decorators,
called helper functions, specialization values and generated GPU code are not
included. A missing source or filename is recorded as ``null``; kernels
launched outside Triton's Python launch hook, including precompiled native
kernels, may only appear in ``kernels_json``. The
``execution.triton_source_capture`` field in ``yobx.architecture`` reports
whether a compatible launch hook was installed. Source capture uses the
executing thread and keeps other Triton hooks in place.

The ONNX file can therefore contain repeated source code and local file paths
from vLLM or other libraries, increasing its size. Check their licenses and any
confidentiality requirements before sharing it.

These are observed kernel names, not a heuristic that labels every custom
operation as Triton. CUDA/C++ kernels, Triton attention and other backends
remain distinguishable. Metadata under ``yobx.architecture`` also contains
``execution_calls`` (module paths, implementations, operators and kernels),
``execution`` (the selected phase and engine settings), and the backend types
in the module inventory. Kernels are attributed to the innermost observed
module and, when available, the individual dispatcher operation.

This mode deliberately disables ``torch.compile`` and CUDA graphs:
``enforce_eager=True``, compilation mode 0, one GPU and no chunked prefill.
It preserves vLLM's eager custom kernels, including direct Triton launches,
but does **not** describe Inductor-generated fusions, CUDA graph replay,
distributed execution, scheduling, sampling or kernels outside the selected
model forward. Backend availability and kernel choices depend on vLLM,
the GPU and model configuration. GPU kernel capture requires a CUDA-enabled
Torch profiler.

Leaf modules are represented as opaque calls with observed tensor inputs and
outputs; they are executed normally, not retraced. Dispatcher operations in
parent modules preserve the intervening data flow. Since opaque kernels can
mutate inputs even under inference mode, calls expose conservative post-call
input values in ``post_call_inputs_json``. Other potentially affected tensor
views become explicit ``OpaqueValue`` sources rather than retaining stale
connections. KV-cache tensors accessed through vLLM's forward context are
implicit state of the custom attention operations, not invented graph inputs.
The ONNX file remains descriptive and non-executable.

Triton launches made directly by a non-leaf module appear as ``TritonKernel``
nodes. Their tensor arguments are conservatively treated as potentially
mutated; launches inside an opaque leaf or dispatcher operation are instead
attached to that existing node.

Example
+++++++

This example builds a small Transformers model from a configuration, without
downloading a checkpoint. The resulting ONNX file describes the observed
module hierarchy and data flow; it is **not** an executable model.

.. code-block:: python

    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from yobx.torch import to_arch_onnx

    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        use_cache=False,
    )
    model = LlamaForCausalLM(config).eval()
    artifact = to_arch_onnx(
        model,
        kwargs={"input_ids": torch.tensor([[1, 2, 3]]), "use_cache": False},
        weights="metadata",
    )
    artifact.save("architecture.onnx")

``weights="metadata"`` records parameter and buffer names, shapes, types and
aliases without their values. ``weights="inputs"`` exposes those tensors as
graph inputs. ``weights="inline"`` includes the values; add
``large_model=True`` to save large tensors in a companion external-data file.
Multiple names for the same tensor object share one graph value. Distinct
tensor views remain separate graph values, with shared storage, strides and
offsets recorded in metadata. Unused modules and their state are included in
the inspected metadata even when the sample does not execute them.

The graph preserves the observed module calls as ONNX local functions and uses
custom nodes for FX operations. Their argument metadata distinguishes tensor
edges from specialized Python values. The model metadata key
``yobx.architecture`` contains JSON with the module inventory, configuration,
state, input/output positions, symbolic shape constraints and any opaque FX
subgraphs. Configuration and module attributes include JSON-compatible public
values. Constant scalar or ``None`` outputs are recorded there rather than
exposed as tensor outputs. A trace describes the selected inputs and
configuration, not unobserved branches; dynamic control-flow subgraphs are
recorded as opaque references. An effect-only operation with neither tensor
inputs nor outputs has a synthetic, unconnected output marked by
``yobx_synthetic_output`` because ONNX does not permit a node without either.

.. code-block:: python

    import json

    properties = {str(item.key): str(item.value) for item in artifact.proto.metadata_props}
    architecture = json.loads(properties["yobx.architecture"])
    print([module["path"] for module in architecture["modules"]])

When a particular module cannot be symbolically traced, pass its qualified
path in ``opaque_modules``. This alternative traces the surrounding code with
FX and runs the graph once on the example inputs, so the opaque module's
output shapes are observed without claiming to know its internal data flow.
Selecting a shared module makes all its aliases opaque. Its owned state is
identified in metadata but is not asserted to be used by the call.
This mode can execute model side effects, supports only flat tensor inputs and
forwards without ``*args``/``**kwargs``, and does not support dynamic shapes.
Errors outside the opaque module are reported rather than silently replaced
with guessed connections.

To capture the FX graphs used by ``torch.compile`` instead, select
``tracing="compile"``. This also accepts a module returned by
``torch.compile``:

.. code-block:: python

    compiled_model = torch.compile(model)
    compiled_architecture = to_arch_onnx(
        compiled_model,
        kwargs={"input_ids": torch.tensor([[1, 2, 3]]), "use_cache": False},
        tracing="compile",
    )

The original module is retraced with a recording backend, not the original
compiler backend or settings. The model executes once on the sample inputs,
including any side effects; weights included in the export reflect the state
after that execution. Shapes are specialized to the sample. ``dynamic_shapes``,
``strict`` and ``opaque_modules`` cannot be combined with this mode.
Graph breaks can produce multiple compiled segments, listed in metadata.
Python between segments is not traced: values whose origin cannot be observed
are explicitly marked opaque without invented data-flow edges. Scalar outputs
are sampled values, not traced tensor outputs. Tensors created in
``torch.inference_mode()`` have no mutation counter; their connections across
graph breaks are therefore marked opaque, and metadata records that their
mutations cannot be fully checked. In-place mutations within a segment update
subsequent edges; other aliases affected through views are marked opaque.

For an ordinary eager Torch model, the same execution observer is available
without vLLM:

.. code-block:: python

    artifact = to_arch_onnx(model, args=(sample_input,), tracing="execution")

It executes one forward, profiles kernels on the model's existing device, and
uses sample-specialized shapes. It cannot be combined with ``dynamic_shapes``,
``strict``, ``opaque_modules`` or ``large_model``. It requires an eager model
and does not replace an existing compiler backend. Hooks and profiler state
are removed when capture finishes or execution raises.

For models that consume or return a Transformers KV cache, register the
repository's cache flattening functions around the export:

.. code-block:: python

    from yobx.torch import register_flattening_functions

    model.config.use_cache = True
    with register_flattening_functions(patch_transformers=True):
        cached = to_arch_onnx(
            model,
            kwargs={"input_ids": torch.tensor([[1, 2, 3]]), "use_cache": True},
        )

Cache tensors then appear as graph inputs or outputs according to the traced
call. Exporting with and without a cache produces different sampled graphs.
