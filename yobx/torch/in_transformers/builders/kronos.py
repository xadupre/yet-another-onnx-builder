"""
Builds the two models of `Kronos <https://github.com/shiyu-coder/Kronos>`_, a
foundation model for financial candlesticks, as four graphs. Kronos is not part of
``transformers``, the builders only rely on the attributes of
``model.kronos.Kronos`` and ``model.kronos.KronosTokenizer``, the classes are
selected by name and the package is not imported.

``Kronos`` is exported one component at a time, like the forecasting loop
(:meth:`Kronos.decode_s1`, sampling of ``s1``, :meth:`Kronos.decode_s2`)
calls it:

* ``"decode_s1"`` takes INT64 ``s1_ids`` and ``s2_ids`` ``(batch, sequence)`` and
  ``stamp`` ``(batch, sequence, 5)`` (minute, hour, weekday, day, month) and returns
  ``s1_logits`` ``(batch, sequence, 2 ** s1_bits)`` and ``context``
  ``(batch, sequence, d_model)``.
* ``"decode_s2"`` takes ``context`` and the INT64 ``s1_ids``
  ``(batch, s1_sequence)`` and returns ``s2_logits`` ``(batch, sequence, 2 ** s2_bits)``.
  ``s1_sequence`` is either ``sequence`` or 1, the forecasting loop only gives the
  sampled token of the last position. Like the PyTorch model, the rotary embedding of
  the cross attention uses the positions of ``s1_ids``: with a single token, every key
  gets the position 0.

``KronosTokenizer`` is exported with its half quantization (``half=True``):

* ``"encode"`` takes ``x`` ``(batch, sequence, d_in)`` and returns INT64
  ``s1_ids`` and ``s2_ids`` ``(batch, sequence)``.
* ``"decode"`` takes ``s1_ids`` and ``s2_ids`` and returns ``reconstruction``
  ``(batch, sequence, d_in)``. Like ``KronosTokenizer.indices_to_bits``, every id is
  expanded into ``codebook_dim // 2`` bits.

Kronos has no key/value cache, every call processes the whole sequence.
The padding mask is not supported, the PyTorch model cannot use it with its causal
attention. Randomness (the sampling of ``s1`` of :meth:`Kronos.forward`) and the
training losses of the quantizer are not exported. The forecasting loop of
``KronosPredictor`` (normalization, sliding window, sampling) is not exported either,
it calls the graphs one after another.
"""

from typing import Any, Tuple, cast

import numpy as np
import torch
from onnx_light.onnx import TensorProto

from ..classes.llama_attention import _apply_rope
from .base import BlockBuilder


class _KronosBlockBuilder(BlockBuilder):
    """Shares the rotary attention and the transformer blocks of the Kronos graphs."""

    def sequence_length(self, x: str) -> str:
        """Returns the scalar length of the second axis of *x*."""
        g = self.builder
        return cast(str, g.op.Gather(g.op.Shape(x), np.array(1, dtype=np.int64)))

    def rotary_cache(self, x: str, inv_freq: torch.Tensor) -> Tuple[str, str]:
        """Computes the cosine and sine of the positions ``0 .. sequence - 1`` of *x*."""
        g = self.builder
        positions = g.op.Unsqueeze(
            g.op.Range(
                np.array(0, dtype=np.int64), self.sequence_length(x), np.array(1, dtype=np.int64)
            ),
            np.array([0], dtype=np.int64),
        )
        frequency_dtype = {
            torch.float32: TensorProto.FLOAT,
            torch.float16: TensorProto.FLOAT16,
            torch.bfloat16: TensorProto.BFLOAT16,
        }[inv_freq.dtype]
        frequencies = g.op.Mul(
            g.op.Cast(
                g.op.Unsqueeze(positions, np.array([-1], dtype=np.int64)), to=frequency_dtype
            ),
            self.initializer("rotary.inv_freq", inv_freq),
        )
        embedding = g.op.Concat(frequencies, frequencies, axis=-1)
        embedding = g.op.Cast(embedding, to=TensorProto.FLOAT)
        axes = np.array([1], dtype=np.int64)
        return (
            cast(str, g.op.Unsqueeze(g.op.Cast(g.op.Cos(embedding), to=self.dtype), axes)),
            cast(str, g.op.Unsqueeze(g.op.Cast(g.op.Sin(embedding), to=self.dtype), axes)),
        )

    def causal_mask_of(self, x: str) -> str:
        """Returns the additive causal mask ``(sequence, sequence)`` for *x*."""
        g = self.builder
        length = self.sequence_length(x)
        positions = g.op.Range(np.array(0, dtype=np.int64), length, np.array(1, dtype=np.int64))
        visible = g.op.LessOrEqual(
            g.op.Unsqueeze(positions, np.array([0], dtype=np.int64)),
            g.op.Unsqueeze(positions, np.array([1], dtype=np.int64)),
        )
        mask = g.op.Where(
            visible,
            np.array(0, dtype=np.float32),
            np.array(torch.finfo(self.torch_dtype).min, dtype=np.float32),
        )
        return cast(
            str, g.op.Cast(mask, to=self.dtype) if self.dtype != TensorProto.FLOAT else mask
        )

    def rotary_attention(
        self,
        query: str,
        key: str,
        value: str,
        attn: Any,
        cos: str,
        sin: str,
        mask: Any,
        name: str,
    ) -> str:
        """
        Appends the rotary multi-head attention of *attn* (``MultiHeadAttentionWithRoPE`` or
        ``MultiHeadCrossAttentionWithRoPE``) for the inputs of its three projections.
        """
        g = self.builder
        heads, head_dim = int(attn.n_heads), int(attn.head_dim)
        q = self.split_heads(self.linear(query, attn.q_proj, f"{name}.q_proj"), heads, head_dim)
        k = self.split_heads(self.linear(key, attn.k_proj, f"{name}.k_proj"), heads, head_dim)
        v = self.split_heads(self.linear(value, attn.v_proj, f"{name}.v_proj"), heads, head_dim)
        q = cast(str, _apply_rope(g, q, cos, sin, head_dim, name))
        k = cast(str, _apply_rope(g, k, cos, sin, head_dim, name))
        output = self.scaled_dot_product_attention(q, k, v, mask, head_dim**-0.5, name)
        output = cast(
            str,
            g.op.Reshape(
                g.op.Transpose(output, perm=[0, 2, 1, 3]),
                np.array([0, 0, heads * head_dim], dtype=np.int64),
            ),
        )
        return self.linear(output, attn.out_proj, f"{name}.out_proj")

    def transformer_block(
        self, x: str, block: Any, cos: str, sin: str, mask: str, name: str
    ) -> str:
        """Appends a pre-norm ``TransformerBlock``: RoPE causal attention, then SwiGLU."""
        g = self.builder
        h = self.rms_norm(x, block.norm1.weight, block.norm1.eps, f"{name}.norm1")
        h = self.rotary_attention(h, h, h, block.self_attn, cos, sin, mask, f"{name}.self_attn")
        x = cast(str, g.op.Add(x, h))
        h = self.rms_norm(x, block.norm2.weight, block.norm2.eps, f"{name}.norm2")
        ffn = block.ffn
        h = self.swiglu_mlp(h, ffn.w1, ffn.w3, ffn.w2, f"{name}.ffn")
        return cast(str, g.op.Add(x, h))

    def transformer(self, x: str, blocks: Any, name: str) -> str:
        """Appends the ``TransformerBlock`` list *blocks* applied to ``(batch, sequence, d)``."""
        if not len(blocks):
            return x
        cos, sin = self.rotary_cache(x, blocks[0].self_attn.rotary.inv_freq)
        mask = self.causal_mask_of(x)
        for i, block in enumerate(blocks):
            x = self.transformer_block(x, block, cos, sin, mask, f"{name}.{i}")
        return x

    def output(self, tensor: str, name: str, elem_type: int, shape: Tuple[Any, ...]) -> None:
        """Declares *tensor* as the graph output *name*."""
        g = self.builder
        g.op.Identity(tensor, outputs=[name])
        g.make_tensor_output(name, elem_type, shape)


class KronosDecodeS1BlockBuilder(_KronosBlockBuilder):
    """
    Appends ``Kronos.decode_s1`` to an existing builder,
    see :mod:`yobx.torch.in_transformers.builders.kronos`.
    """

    def build(self) -> None:
        """Appends the embeddings, the transformer, the final norm and the ``s1`` head."""
        g = self.builder
        model: Any = self.model
        g.make_tensor_input("s1_ids", TensorProto.INT64, ("batch", "sequence"))
        g.make_tensor_input("s2_ids", TensorProto.INT64, ("batch", "sequence"))
        g.make_tensor_input("stamp", TensorProto.INT64, ("batch", "sequence", 5))
        embedding = model.embedding
        scale = self.constant(float(embedding.d_model) ** 0.5)
        s1_emb = g.op.Mul(
            g.op.Gather(
                self.initializer("embedding.emb_s1.weight", embedding.emb_s1.weight), "s1_ids"
            ),
            scale,
        )
        s2_emb = g.op.Mul(
            g.op.Gather(
                self.initializer("embedding.emb_s2.weight", embedding.emb_s2.weight), "s2_ids"
            ),
            scale,
        )
        x = self.linear(
            cast(str, g.op.Concat(s1_emb, s2_emb, axis=-1)),
            embedding.fusion_proj,
            "embedding.fusion_proj",
        )
        time_emb = model.time_emb
        temporal = None
        for index, field in enumerate(("minute", "hour", "weekday", "day", "month")):
            layer = getattr(time_emb, f"{field}_embed")
            weight = layer.emb.weight if hasattr(layer, "emb") else layer.weight
            rows = g.op.Gather(
                self.initializer(f"time_emb.{field}_embed.weight", weight),
                g.op.Gather("stamp", np.array(index, dtype=np.int64), axis=2),
            )
            temporal = rows if temporal is None else g.op.Add(temporal, rows)
        x = cast(str, g.op.Add(x, temporal))
        x = self.transformer(x, model.transformer, "transformer")
        x = self.rms_norm(x, model.norm.weight, model.norm.eps, "norm")
        logits = self.linear(x, model.head.proj_s1, "head.proj_s1")
        self.output(logits, "s1_logits", self.dtype, ("batch", "sequence", model.head.vocab_s1))
        self.output(x, "context", self.dtype, ("batch", "sequence", model.d_model))


class KronosDecodeS2BlockBuilder(_KronosBlockBuilder):
    """
    Appends ``Kronos.decode_s2`` to an existing builder,
    see :mod:`yobx.torch.in_transformers.builders.kronos`.
    """

    def build(self) -> None:
        """Appends the dependency-aware layer and the ``s2`` head."""
        g = self.builder
        model: Any = self.model
        g.make_tensor_input("context", self.dtype, ("batch", "sequence", model.d_model))
        g.make_tensor_input("s1_ids", TensorProto.INT64, ("batch", "s1_sequence"))
        sibling = cast(
            str,
            g.op.Gather(
                self.initializer("embedding.emb_s1.weight", model.embedding.emb_s1.weight),
                "s1_ids",
            ),
        )
        layer = model.dep_layer
        # PyTorch computes the rotary cache from the query length and applies it to the keys.
        cos, sin = self.rotary_cache(sibling, layer.cross_attn.rotary.inv_freq)
        attn = self.rotary_attention(
            sibling, "context", "context", layer.cross_attn, cos, sin, None, "dep_layer"
        )
        x = self.rms_norm(
            cast(str, g.op.Add("context", attn)),
            layer.norm.weight,
            layer.norm.eps,
            "dep_layer.norm",
        )
        logits = self.linear(x, model.head.proj_s2, "head.proj_s2")
        self.output(logits, "s2_logits", self.dtype, ("batch", "sequence", model.head.vocab_s2))


class KronosTokenizerEncodeBlockBuilder(_KronosBlockBuilder):
    """
    Appends ``KronosTokenizer.encode(x, half=True)`` to an existing builder,
    see :mod:`yobx.torch.in_transformers.builders.kronos`. A bit is set if the
    projection is positive, the normalization of the quantizer does not change its sign.
    """

    def build(self) -> None:
        """Appends the embedding, the encoder, the projection and the binary quantization."""
        g = self.builder
        model: Any = self.model
        g.make_tensor_input("x", self.dtype, ("batch", "sequence", model.d_in))
        z = self.linear("x", model.embed, "embed")
        z = self.transformer(z, model.encoder, "encoder")
        z = self.linear(z, model.quant_embed, "quant_embed")
        bits = g.op.Cast(g.op.Greater(z, self.constant(0.0)), to=TensorProto.INT64)
        s1_bits = int(model.s1_bits)
        weights = 2 ** np.arange(int(model.codebook_dim), dtype=np.int64)
        for output, begin, end in (
            ("s1_ids", 0, s1_bits),
            ("s2_ids", s1_bits, int(model.codebook_dim)),
        ):
            half = g.op.Slice(
                bits,
                np.array([begin], dtype=np.int64),
                np.array([end], dtype=np.int64),
                np.array([2], dtype=np.int64),
            )
            indices = g.op.ReduceSum(
                g.op.Mul(half, weights[: end - begin]), np.array([-1], dtype=np.int64), keepdims=0
            )
            self.output(cast(str, indices), output, TensorProto.INT64, ("batch", "sequence"))


class KronosTokenizerDecodeBlockBuilder(_KronosBlockBuilder):
    """
    Appends ``KronosTokenizer.decode(x, half=True)`` to an existing builder,
    see :mod:`yobx.torch.in_transformers.builders.kronos`.
    """

    def bits(self, ids: str, count: int) -> str:
        """Converts INT64 indices into ``count`` bits scaled to ``±1 / sqrt(codebook_dim)``."""
        g = self.builder
        model: Any = self.model
        powers = 2 ** np.arange(count, dtype=np.int64)
        bit = g.op.Mod(
            g.op.Div(g.op.Unsqueeze(ids, np.array([-1], dtype=np.int64)), powers),
            np.array(2, dtype=np.int64),
        )
        signed = g.op.Sub(
            g.op.Mul(g.op.Cast(bit, to=self.dtype), self.constant(2.0)), self.constant(1.0)
        )
        return cast(str, g.op.Mul(signed, self.constant(float(model.codebook_dim) ** -0.5)))

    def build(self) -> None:
        """Appends the bit expansion, the projection, the decoder and the head."""
        g = self.builder
        model: Any = self.model
        g.make_tensor_input("s1_ids", TensorProto.INT64, ("batch", "sequence"))
        g.make_tensor_input("s2_ids", TensorProto.INT64, ("batch", "sequence"))
        half = int(model.codebook_dim) // 2
        quantized = g.op.Concat(self.bits("s1_ids", half), self.bits("s2_ids", half), axis=-1)
        z = self.linear(cast(str, quantized), model.post_quant_embed, "post_quant_embed")
        z = self.transformer(z, model.decoder, "decoder")
        z = self.linear(z, model.head, "head")
        self.output(z, "reconstruction", self.dtype, ("batch", "sequence", model.d_in))
