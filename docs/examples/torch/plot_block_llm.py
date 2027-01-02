"""
.. _l-plot-block-llm:

Exporting a classic LLM with the block strategy
===============================================

``ExportOptions(strategy="block")`` builds the ONNX graph of a supported
Transformers model block by block from its weights, without tracing it.
This example exports a tiny random :class:`transformers.LlamaForCausalLM`,
checks the logits against PyTorch with onnx-light's ``ReferenceEvaluator``
and lists the operators of the graph.
See :ref:`l-block-builder-coverage` for the supported architectures.
"""

from collections import Counter

import torch
from onnx_light.onnx.reference import ReferenceEvaluator
from transformers import LlamaConfig, LlamaForCausalLM
from yobx.torch import ExportOptions, to_onnx

# %%
# A tiny random Llama model
# -------------------------

config = LlamaConfig(
    vocab_size=96,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=64,
    hidden_act="silu",
    tie_word_embeddings=False,
)
torch.manual_seed(0)
model = LlamaForCausalLM(config).eval()

# %%
# Export
# ------
#
# ``block_contrib_ops=False`` keeps standard ONNX operators only.
# The same export from the command line, after
# ``model.save_pretrained("tiny-llama")``::
#
#     python -m yobx export tiny-llama --format transformers \
#         --block-contrib-ops no -o tiny-llama/model.pipeline

artifact = to_onnx(model, export_options=ExportOptions(strategy="block", block_contrib_ops=False))
proto = artifact.get_proto()
print("inputs :", [i.name for i in proto.graph.input])
print("outputs:", [o.name for o in proto.graph.output])

# %%
# Operators used by the graph
# ---------------------------

counts = Counter(node.op_type for node in proto.graph.node)
for op_type, count in sorted(counts.items()):
    print(f"{op_type:30s} {count}")

# %%
# Comparison with PyTorch
# -----------------------
#
# The cache starts empty, one ``past_key_values.<i>.key/value`` input per layer.

input_ids = torch.tensor([[1, 5, 9, 12, 3]])
heads = config.num_key_value_heads
head_dim = config.hidden_size // config.num_attention_heads
feeds = {
    "input_ids": input_ids,
    "attention_mask": torch.ones_like(input_ids),
    "position_ids": torch.arange(input_ids.shape[1])[None, :],
}
for i in range(config.num_hidden_layers):
    for kind in ("key", "value"):
        feeds[f"past_key_values.{i}.{kind}"] = torch.zeros((1, heads, 0, head_dim))
sess = ReferenceEvaluator(proto)
logits = torch.from_numpy(sess.run(None, {k: v.numpy() for k, v in feeds.items()})[0])
with torch.no_grad():
    expected = model(input_ids).logits
print("max abs diff:", (logits - expected).abs().max().item())
torch.testing.assert_close(logits, expected, atol=1e-4, rtol=1e-4)
