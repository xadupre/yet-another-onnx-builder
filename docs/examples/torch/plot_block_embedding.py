"""
.. _l-plot-block-embedding:

Token embeddings and quantization with the block strategy
=========================================================

The token embedding of a language model is a table read with ``Gather``.
With ``block_quantization="int4"`` the block strategy quantizes the linear
layers of a :class:`transformers.LlamaForCausalLM` but keeps the embedding
table in float. When ``lm_head`` is tied to the embedding, the float
model shares one table between the input ``Gather`` and the output
projection. This example exports a tiny random model both ways and compares
the initializers.
"""

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from yobx.torch import ExportOptions, to_onnx

config = LlamaConfig(
    vocab_size=96,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=64,
    hidden_act="silu",
    tie_word_embeddings=True,
)
torch.manual_seed(0)
model = LlamaForCausalLM(config).eval()
assert model.lm_head.weight is model.model.embed_tokens.weight

# %%
# Float and int4 exports
# ----------------------
#
# The same exports from the command line, after
# ``model.save_pretrained("tiny-llama")``::
#
#     python -m yobx export tiny-llama --format transformers \
#         --block-contrib-ops no -o tiny-llama/model.pipeline
#     python -m yobx export tiny-llama --format transformers \
#         --block-contrib-ops no --block-quantization int4 -o tiny-llama-int4.pipeline

for quantization in (None, "int4"):
    proto = to_onnx(
        model,
        export_options=ExportOptions(
            strategy="block", block_quantization=quantization, block_contrib_ops=False
        ),
    ).get_proto()
    print(f"--- quantization={quantization}")
    for init in proto.graph.initializer:
        if init.name.startswith("embed_tokens") or len(init.dims) == 2:
            print(f"{init.name:50s} type={init.data_type:3d} {list(init.dims)}")
