"""
Builds a :class:`transformers.WhisperForConditionalGeneration` (such as
``openai/whisper-tiny``) as two graphs: the audio encoder and the text decoder.

The encoder takes ``input_features`` with any number of frames up to the
30 seconds Whisper was trained on (``2 * max_source_positions`` frames), which
reduces the latency of streaming transcription. It returns
``encoder_hidden_states`` and the cross-attention keys and values ``cross_key_values.<i>.key`` /
``cross_key_values.<i>.value`` of every decoder layer. The decoder takes INT64
``input_ids``, ``attention_mask`` and ``position_ids``, the self-attention
cache ``past_key_values.<i>.key`` / ``past_key_values.<i>.value`` and the
cross-attention tensors produced by the encoder under the same names; it
returns ``logits`` and ``present.<i>.key`` / ``present.<i>.value``.
"""

from typing import Callable, List, Optional, Tuple, Union, cast

import numpy as np
import torch
from onnx_light.onnx import TensorProto
from onnx_light.onnx_core.quantization import BlockQuantizationScaleMethod
from transformers.models.whisper.modeling_whisper import (
    WhisperAttention,
    WhisperForConditionalGeneration,
)

from ....builder.onnxlight import OnnxLightGraphBuilder
from ....container import ExtendedModelContainer
from .base import BlockBuilder


class _WhisperBlockBuilder(BlockBuilder):
    """Shares the checks and the attention layers of both Whisper graphs."""

    def __init__(
        self,
        builder: OnnxLightGraphBuilder,
        model: WhisperForConditionalGeneration,
        quantization: Optional[str] = None,
        block_size: int = 32,
        contrib_ops: Union[bool, str] = True,
        *,
        weight_container: Optional[ExtendedModelContainer] = None,
        external_threshold: int = 1024,
        weight_loader: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        weight_initializer: Optional[Callable[[str, torch.Tensor], TensorProto]] = None,
        quantization_method: Union[str, BlockQuantizationScaleMethod] = "absmax",
        quantization_rewriting: bool = False,
    ):
        super().__init__(
            builder,
            model,
            quantization=quantization,
            block_size=block_size,
            contrib_ops=contrib_ops,
            weight_container=weight_container,
            external_threshold=external_threshold,
            weight_loader=weight_loader,
            weight_initializer=weight_initializer,
            quantization_method=quantization_method,
            quantization_rewriting=quantization_rewriting,
        )
        config = model.config
        if config.activation_function != "gelu":
            raise NotImplementedError("Whisper block export requires the GELU activation.")
        if not config.encoder_layers or not config.decoder_layers:
            raise ValueError("Whisper block export requires encoder and decoder layers.")
        if config.encoder_attention_heads != config.decoder_attention_heads:
            raise NotImplementedError(
                "Whisper block export requires the same number of encoder and decoder heads."
            )
        self.heads = int(config.decoder_attention_heads)
        self.head_dim = int(config.d_model) // self.heads

    def project_heads(self, x: str, layer: torch.nn.Linear, name: str) -> str:
        """Projects ``(batch, seq, hidden)`` into ``(batch, heads, seq, head_dim)``."""
        return self.split_heads(self.linear(x, layer, name), self.heads, self.head_dim)

    def attention(
        self, x: str, attn: WhisperAttention, key: str, value: str, mask: Optional[str], name: str
    ) -> str:
        """
        Appends the query projection, the attention with *key* and *value*
        (``(batch, heads, seq, head_dim)``) and the output projection.
        Like transformers, the query is scaled before the product.
        """
        g = self.builder
        query = g.op.Mul(
            self.linear(x, attn.q_proj, f"{name}.q_proj"), self.constant(attn.scaling)
        )
        query = self.split_heads(cast(str, query), self.heads, self.head_dim)
        output = self.scaled_dot_product_attention(query, key, value, mask, 1.0, name)
        output = cast(
            str,
            g.op.Reshape(
                g.op.Transpose(output, perm=[0, 2, 1, 3]),
                np.array([0, 0, self.heads * self.head_dim], dtype=np.int64),
            ),
        )
        return self.linear(output, attn.out_proj, f"{name}.out_proj")


class WhisperEncoderBlockBuilder(_WhisperBlockBuilder):
    """
    Appends the encoder of a :class:`transformers.WhisperForConditionalGeneration`
    to an existing builder, see :mod:`yobx.torch.in_transformers.builders.whisper`.
    The encoder also computes the cross-attention keys and values of every
    decoder layer so that the decoder never recomputes them.
    """

    def build(self) -> None:
        """Appends the convolutions, every encoder layer and the cross-attention projections."""
        g = self.builder
        if self.torch_dtype == torch.bfloat16 and g.main_opset < 22:
            raise NotImplementedError(
                "Whisper bfloat16 encoder block export requires ONNX opset 22 or newer."
            )
        model = cast(WhisperForConditionalGeneration, self.model)
        config = model.config
        encoder = model.model.encoder
        g.make_tensor_input(
            "input_features", self.dtype, ("batch", config.num_mel_bins, "frames")
        )
        x = "input_features"
        for conv_name in ("conv1", "conv2"):
            conv = getattr(encoder, conv_name)
            x = self.gelu(
                cast(
                    str,
                    g.op.Conv(
                        x,
                        self.initializer(f"encoder.{conv_name}.weight", conv.weight),
                        self.initializer(f"encoder.{conv_name}.bias", conv.bias),
                        kernel_shape=list(conv.kernel_size),
                        pads=[conv.padding[0], conv.padding[0]],
                        strides=list(conv.stride),
                    ),
                )
            )
        x = cast(str, g.op.Transpose(x, perm=[0, 2, 1]))
        # Transformers requires 30 seconds, the positions are truncated to support shorter audio.
        positions = g.op.Slice(
            self.initializer("encoder.embed_positions.weight", encoder.embed_positions.weight),
            np.array([0], dtype=np.int64),
            g.op.Slice(
                g.op.Shape(x), np.array([1], dtype=np.int64), np.array([2], dtype=np.int64)
            ),
            np.array([0], dtype=np.int64),
        )
        x = cast(str, g.op.Add(x, positions))
        for i, layer in enumerate(encoder.layers):
            name = f"encoder.layers.{i}"
            h = self.layer_norm(x, layer.self_attn_layer_norm, f"{name}.self_attn_layer_norm")
            attn = layer.self_attn
            h = self.attention(
                h,
                attn,
                self.project_heads(h, attn.k_proj, f"{name}.attn.k_proj"),
                self.project_heads(h, attn.v_proj, f"{name}.attn.v_proj"),
                None,
                f"{name}.attn",
            )
            x = cast(str, g.op.Add(x, h))
            h = self.layer_norm(x, layer.final_layer_norm, f"{name}.final_layer_norm")
            x = cast(str, g.op.Add(x, self.gelu_mlp(h, layer.fc1, layer.fc2, f"{name}.mlp")))
            if self.torch_dtype == torch.float16:
                bound = torch.finfo(torch.float16).max - 1000
                x = cast(
                    str,
                    g.op.Min(
                        g.op.Max(x, np.array(-bound, dtype=np.float16)),
                        np.array(bound, dtype=np.float16),
                    ),
                )
        x = self.layer_norm(x, encoder.layer_norm, "encoder.layer_norm")
        g.op.Identity(x, outputs=["encoder_hidden_states"])
        g.make_tensor_output(
            "encoder_hidden_states", self.dtype, ("batch", "encoder_sequence", config.d_model)
        )
        shape = ("batch", self.heads, "encoder_sequence", self.head_dim)
        for i, layer in enumerate(model.model.decoder.layers):
            attn = layer.encoder_attn
            for kind, projection in (("key", attn.k_proj), ("value", attn.v_proj)):
                output = f"cross_key_values.{i}.{kind}"
                tensor = self.project_heads(
                    x, projection, f"decoder.layers.{i}.encoder_attn.{kind[0]}_proj"
                )
                g.op.Identity(tensor, outputs=[output])
                g.make_tensor_output(output, self.dtype, shape)


class WhisperDecoderBlockBuilder(_WhisperBlockBuilder):
    """
    Appends the decoder of a :class:`transformers.WhisperForConditionalGeneration`
    to an existing builder, see :mod:`yobx.torch.in_transformers.builders.whisper`.
    The cross-attention inputs are not bound to any output: onnx-light's native
    ``ReferenceEvaluator.generate`` keeps them unchanged between steps.
    A tied ``proj_out`` reuses the token embedding only without quantization.
    """

    def make_cross_inputs(self, num_layers: int) -> List[Tuple[str, str]]:
        """Declares the cross-attention keys and values computed by the encoder."""
        g = self.builder
        shape = ("batch", self.heads, "encoder_sequence", self.head_dim)
        cross = []
        for i in range(num_layers):
            names = (f"cross_key_values.{i}.key", f"cross_key_values.{i}.value")
            for name in names:
                g.make_tensor_input(name, self.dtype, shape)
            cross.append(names)
        return cross

    def build(self) -> None:
        """Appends the embeddings, every decoder layer, the final norm and the head."""
        g = self.builder
        model = cast(WhisperForConditionalGeneration, self.model)
        config = model.config
        decoder = model.model.decoder
        past = self.make_inputs(len(decoder.layers), self.heads, self.head_dim)
        cross = self.make_cross_inputs(len(decoder.layers))
        embedding = self.initializer("decoder.embed_tokens.weight", decoder.embed_tokens.weight)
        positions = self.initializer(
            "decoder.embed_positions.weight", decoder.embed_positions.weight
        )
        x = cast(
            str,
            g.op.Add(g.op.Gather(embedding, "input_ids"), g.op.Gather(positions, "position_ids")),
        )
        mask = self.causal_mask(past[0][0], "attention_mask")
        present = []
        for i, (layer, layer_past, layer_cross) in enumerate(zip(decoder.layers, past, cross)):
            name = f"decoder.layers.{i}"
            h = self.layer_norm(x, layer.self_attn_layer_norm, f"{name}.self_attn_layer_norm")
            attn = layer.self_attn
            key = cast(
                str,
                g.op.Concat(
                    layer_past[0],
                    self.project_heads(h, attn.k_proj, f"{name}.self_attn.k_proj"),
                    axis=2,
                ),
            )
            value = cast(
                str,
                g.op.Concat(
                    layer_past[1],
                    self.project_heads(h, attn.v_proj, f"{name}.self_attn.v_proj"),
                    axis=2,
                ),
            )
            x = cast(
                str, g.op.Add(x, self.attention(h, attn, key, value, mask, f"{name}.self_attn"))
            )
            h = self.layer_norm(
                x, layer.encoder_attn_layer_norm, f"{name}.encoder_attn_layer_norm"
            )
            h = self.attention(
                h,
                layer.encoder_attn,
                layer_cross[0],
                layer_cross[1],
                None,
                f"{name}.encoder_attn",
            )
            x = cast(str, g.op.Add(x, h))
            h = self.layer_norm(x, layer.final_layer_norm, f"{name}.final_layer_norm")
            x = cast(str, g.op.Add(x, self.gelu_mlp(h, layer.fc1, layer.fc2, f"{name}.mlp")))
            present.append((key, value))
        x = self.layer_norm(x, decoder.layer_norm, "decoder.layer_norm")
        if self.quantization is None and model.proj_out.weight is decoder.embed_tokens.weight:
            logits = cast(str, g.op.MatMul(x, g.op.Transpose(embedding, perm=[1, 0])))
        else:
            logits = self.linear(x, model.proj_out, "proj_out")
        self.make_outputs(logits, config.vocab_size, past, present, self.heads, self.head_dim)
