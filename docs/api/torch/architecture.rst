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
from a preliminary forward pass back into the model. Run
``python -m yobx architecture --help`` for all options.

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
