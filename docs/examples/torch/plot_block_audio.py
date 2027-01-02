"""
.. _l-plot-block-audio:

Exporting an audio model with the block strategy
================================================

A :class:`transformers.WhisperForConditionalGeneration` is exported as two
graphs, selected with ``block_component``: the ``"encoder"`` turns log-mel
features into hidden states and cross-attention caches, the ``"decoder"``
generates text tokens from them. This example exports the encoder of a tiny
random model and compares it with PyTorch using onnx-light's
``ReferenceEvaluator``.
"""

import torch
from onnx_light.onnx.reference import ReferenceEvaluator
from transformers import WhisperConfig, WhisperForConditionalGeneration
from yobx.torch import ExportOptions, to_onnx

# %%
# A tiny random Whisper model
# ---------------------------

config = WhisperConfig(
    vocab_size=96,
    d_model=32,
    encoder_layers=2,
    decoder_layers=2,
    encoder_attention_heads=2,
    decoder_attention_heads=2,
    encoder_ffn_dim=64,
    decoder_ffn_dim=64,
    num_mel_bins=8,
    max_source_positions=16,
    max_target_positions=24,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    decoder_start_token_id=3,
    suppress_tokens=None,
    begin_suppress_tokens=None,
)
torch.manual_seed(0)
model = WhisperForConditionalGeneration(config).eval()

# %%
# Export the encoder
# ------------------
#
# The command line has no option to select a component, it exports the whole
# model, encoder and decoder stages, into a pipeline, after
# ``torch.save(model, "tiny-whisper.pt")``::
#
#     python -m yobx export tiny-whisper.pt --strategy block -o tiny-whisper.pipeline

artifact = to_onnx(
    model,
    export_options=ExportOptions(
        strategy="block", block_component="encoder", block_contrib_ops=False
    ),
)
proto = artifact.get_proto()
print("inputs :", [i.name for i in proto.graph.input])
print("outputs:", [o.name for o in proto.graph.output])

# %%
# Comparison with PyTorch
# -----------------------

features = torch.randn(
    (1, config.num_mel_bins, 2 * config.max_source_positions),
    generator=torch.Generator().manual_seed(0),
)
sess = ReferenceEvaluator(proto)
results = dict(zip(sess.output_names, sess.run(None, {"input_features": features.numpy()})))
got = torch.from_numpy(results["encoder_hidden_states"])
with torch.no_grad():
    expected = model.model.encoder(features).last_hidden_state
print("max abs diff:", (got - expected).abs().max().item())
torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)
