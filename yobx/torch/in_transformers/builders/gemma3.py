"""
Builds a :class:`transformers.Gemma3ForConditionalGeneration` (such as
``google/gemma-3-4b-it``) as two graphs: the image encoder and the text decoder.

The vision graph takes ``pixel_values`` ``(batch, channels, image_size, image_size)``
and returns ``image_features`` ``(batch, mm_tokens_per_image, hidden_size)``,
the output of the SigLIP encoder projected into the text embedding space.
The decoder takes INT64 ``input_ids``, ``attention_mask`` and ``position_ids``,
the cache ``past_key_values.<i>.key`` / ``past_key_values.<i>.value`` and
``image_features``; it returns ``logits`` and ``present.<i>.key`` /
``present.<i>.value``. The embeddings of the image tokens
(``config.image_token_id``) are replaced by the rows of ``image_features`` in
order, image tokens attend bidirectionally to the other tokens of the same image
as transformers does with ``token_type_ids``. ``image_features`` is not bound to
any output: onnx-light's native ``ReferenceEvaluator.generate`` keeps it
unchanged between steps and the decoder only consumes as many rows as there are
image tokens in ``input_ids``, none after the prompt. Every image of a prompt must
therefore be processed in the same call. The cache of the sliding-window layers
keeps every past token, the window is enforced by the attention mask.
"""

from typing import Callable, Dict, Optional, Tuple, Union, cast

import numpy as np
import torch
from onnx_light.onnx import TensorProto
from onnx_light.onnx_core.quantization import BlockQuantizationScaleMethod
from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig
from transformers.models.gemma3.modeling_gemma3 import Gemma3ForConditionalGeneration, Gemma3MLP
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig

from ....builder.onnxlight import OnnxLightGraphBuilder
from ....container import ExtendedModelContainer
from .base import BlockBuilder

_GELU_APPROXIMATIONS = {"gelu": "none", "gelu_pytorch_tanh": "tanh"}


class _Gemma3BlockBuilder(BlockBuilder):
    """Shares the checks and the Gemma RMS normalization of both Gemma3 graphs."""

    def __init__(
        self,
        builder: OnnxLightGraphBuilder,
        model: Gemma3ForConditionalGeneration,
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
        text = cast(Gemma3TextConfig, model.config.text_config)
        vision = cast(SiglipVisionConfig, model.config.vision_config)
        if text.hidden_activation not in _GELU_APPROXIMATIONS:
            raise NotImplementedError(
                f"Gemma3 block export does not support activation {text.hidden_activation!r}."
            )
        if vision.hidden_act not in _GELU_APPROXIMATIONS:
            raise NotImplementedError(
                f"Gemma3 block export does not support activation {vision.hidden_act!r}."
            )
        if text.attn_logit_softcapping is not None or text.use_bidirectional_attention:
            raise NotImplementedError(
                "Gemma3 block export requires causal attention without logit softcapping."
            )
        if any(
            params.get("rope_type", "default") not in ("default", "linear")
            for params in (text.rope_parameters or {}).values()
        ):
            raise NotImplementedError("Gemma3 block export requires default or linear RoPE.")
        if not len(model.model.language_model.layers):
            raise ValueError("Gemma3 block export requires at least one decoder layer.")
        if not len(model.model.vision_tower.encoder.layers):
            raise ValueError("Gemma3 block export requires at least one vision layer.")

    def rms_norm(self, x: str, weight: torch.Tensor, eps: float, name: str) -> str:
        """
        Appends Gemma's RMS normalization ``norm(x) * (1 + weight)`` computed in
        float32 and rounded once.
        """
        g = self.builder
        x32 = g.op.Cast(x, to=TensorProto.FLOAT) if self.dtype != TensorProto.FLOAT else x
        variance = g.op.ReduceMean(g.op.Mul(x32, x32), np.array([-1], dtype=np.int64))
        denom = g.op.Sqrt(g.op.Add(variance, np.array(eps, dtype=np.float32)))
        stored = self.initializer(f"{name}.weight", weight)
        if self.dtype != TensorProto.FLOAT:
            stored = g.op.Cast(stored, to=TensorProto.FLOAT)
        scale = g.op.Add(stored, np.array(1, dtype=np.float32))
        norm = g.op.Mul(g.op.Div(x32, denom), scale)
        return cast(
            str, g.op.Cast(norm, to=self.dtype) if self.dtype != TensorProto.FLOAT else norm
        )


class Gemma3VisionBlockBuilder(_Gemma3BlockBuilder):
    """
    Appends the SigLIP image encoder and the multimodal projector of a
    :class:`transformers.Gemma3ForConditionalGeneration` to an existing builder,
    see :mod:`yobx.torch.in_transformers.builders.gemma3`.
    """

    def build(self) -> None:
        """Appends the patch embedding, every encoder layer and the projector."""
        g = self.builder
        if self.torch_dtype == torch.bfloat16 and g.main_opset < 22:
            raise NotImplementedError(
                "Gemma3 bfloat16 vision block export requires ONNX opset 22 or newer."
            )
        model = cast(Gemma3ForConditionalGeneration, self.model)
        config = cast(SiglipVisionConfig, model.config.vision_config)
        tower = model.model.vision_tower
        hidden = config.hidden_size
        heads = config.num_attention_heads
        head_dim = hidden // heads
        approximate = _GELU_APPROXIMATIONS[config.hidden_act]
        g.make_tensor_input(
            "pixel_values",
            self.dtype,
            ("batch", config.num_channels, config.image_size, config.image_size),
        )
        conv = tower.embeddings.patch_embedding
        x = g.op.Conv(
            "pixel_values",
            self.initializer("vision.patch_embedding.weight", conv.weight),
            self.initializer("vision.patch_embedding.bias", conv.bias),
            kernel_shape=list(conv.kernel_size),
            strides=list(conv.stride),
        )
        x = g.op.Transpose(g.op.Reshape(x, np.array([0, 0, -1], dtype=np.int64)), perm=[0, 2, 1])
        positions = self.initializer(
            "vision.position_embedding.weight", tower.embeddings.position_embedding.weight
        )
        x = cast(str, g.op.Add(x, positions))
        for i, layer in enumerate(tower.encoder.layers):
            name = f"vision.layers.{i}"
            h = self.layer_norm(x, layer.layer_norm1, f"{name}.layer_norm1")
            attn = layer.self_attn
            query, key, value = (
                self.split_heads(
                    self.linear(h, proj, f"{name}.attn.{kind}_proj"), heads, head_dim
                )
                for kind, proj in (("q", attn.q_proj), ("k", attn.k_proj), ("v", attn.v_proj))
            )
            h = self.scaled_dot_product_attention(
                query, key, value, None, attn.scale, f"{name}.attn"
            )
            h = cast(
                str,
                g.op.Reshape(
                    g.op.Transpose(h, perm=[0, 2, 1, 3]), np.array([0, 0, hidden], dtype=np.int64)
                ),
            )
            x = cast(str, g.op.Add(x, self.linear(h, attn.out_proj, f"{name}.attn.out_proj")))
            h = self.layer_norm(x, layer.layer_norm2, f"{name}.layer_norm2")
            h = self.gelu_mlp(h, layer.mlp.fc1, layer.mlp.fc2, f"{name}.mlp", approximate)
            x = cast(str, g.op.Add(x, h))
        x = self.layer_norm(x, tower.post_layernorm, "vision.post_layernorm")

        projector = model.model.multi_modal_projector
        side = projector.patches_per_image
        kernel = projector.kernel_size
        x = g.op.Reshape(
            g.op.Transpose(x, perm=[0, 2, 1]), np.array([0, hidden, side, side], dtype=np.int64)
        )
        # Torch accumulates half-precision pooling in float32 and rounds once.
        if self.dtype != TensorProto.FLOAT:
            x = g.op.Cast(x, to=TensorProto.FLOAT)
        x = g.op.AveragePool(x, kernel_shape=[kernel, kernel], strides=[kernel, kernel])
        if self.dtype != TensorProto.FLOAT:
            x = g.op.Cast(x, to=self.dtype)
        x = cast(
            str,
            g.op.Transpose(
                g.op.Reshape(x, np.array([0, hidden, -1], dtype=np.int64)), perm=[0, 2, 1]
            ),
        )
        norm = projector.mm_soft_emb_norm
        x = self.rms_norm(x, norm.weight, norm.eps, "multi_modal_projector.mm_soft_emb_norm")
        weight = self.initializer(
            "multi_modal_projector.mm_input_projection_weight",
            projector.mm_input_projection_weight,
        )
        g.op.MatMul(x, weight, outputs=["image_features"])
        text_hidden = cast(Gemma3TextConfig, model.config.text_config).hidden_size
        g.make_tensor_output(
            "image_features", self.dtype, ("batch", model.config.mm_tokens_per_image, text_hidden)
        )


class Gemma3DecoderBlockBuilder(_Gemma3BlockBuilder):
    """
    Appends the text decoder of a :class:`transformers.Gemma3ForConditionalGeneration`
    to an existing builder, see :mod:`yobx.torch.in_transformers.builders.gemma3`.
    A tied ``lm_head`` reuses the token embedding only without quantization.
    Like transformers, ``final_logit_softcapping`` is ignored, only
    :class:`transformers.Gemma3ForCausalLM` applies it.
    """

    def embed(self, embedding: str, is_image: str, scale: float) -> str:
        """
        Returns the scaled token embeddings where the image tokens are replaced
        by the first rows of ``image_features``.
        """
        g = self.builder
        hidden = g.get_shape(embedding)[1]
        ids = g.op.Where(is_image, np.array(0, dtype=np.int64), "input_ids")
        x = g.op.Mul(g.op.Gather(embedding, ids), self.constant(scale))
        flat_shape = np.array([-1, hidden], dtype=np.int64)
        indices = g.op.Transpose(
            g.op.NonZero(g.op.Reshape(is_image, np.array([-1], dtype=np.int64))), perm=[1, 0]
        )
        count = g.op.Slice(
            g.op.Shape(indices), np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
        )
        features = g.op.Slice(
            g.op.Reshape("image_features", flat_shape),
            np.array([0], dtype=np.int64),
            count,
            np.array([0], dtype=np.int64),
        )
        merged = g.op.ScatterND(g.op.Reshape(x, flat_shape), indices, features)
        return cast(str, g.op.Reshape(merged, g.op.Shape(x)))

    def attention_masks(
        self, past: str, attention_mask: str, is_image: str, sliding_window: Optional[int]
    ) -> Tuple[str, Optional[str]]:
        """
        Returns the additive masks of the full and sliding-window attention layers.
        Image tokens of the same image attend to each other bidirectionally.
        """
        g = self.builder
        i64 = np.int64
        past_len = g.op.Gather(g.op.Shape(past), np.array(2, dtype=i64))
        total_len = g.op.Gather(g.op.Shape(attention_mask), np.array(1, dtype=i64))
        one = np.array(1, dtype=i64)
        query = g.op.Unsqueeze(g.op.Range(past_len, total_len, one), np.array([1], dtype=i64))
        key = g.op.Range(np.array(0, dtype=i64), total_len, one)
        causal = g.op.LessOrEqual(key, query)

        image = g.op.Cast(is_image, to=TensorProto.INT64)
        sequence = g.op.Slice(
            g.op.Shape(image), np.array([1], dtype=i64), np.array([2], dtype=i64)
        )
        previous = g.op.Slice(
            g.op.Pad(image, np.array([0, 1, 0, 0], dtype=i64)),
            np.array([0], dtype=i64),
            sequence,
            np.array([1], dtype=i64),
        )
        starts = g.op.Mul(image, g.op.Sub(one, previous))
        query_block = g.op.Mul(image, g.op.CumSum(starts, np.array(1, dtype=i64)))
        past_blocks = g.op.ConstantOfShape(
            g.op.Concat(
                g.op.Slice(g.op.Shape(image), np.array([0], dtype=i64), np.array([1], dtype=i64)),
                g.op.Reshape(past_len, np.array([1], dtype=i64)),
                axis=0,
            ),
            value=np.array([0], dtype=i64),
        )
        key_block = g.op.Concat(past_blocks, query_block, axis=1)
        query_block = g.op.Unsqueeze(query_block, np.array([2], dtype=i64))
        same_image = g.op.And(
            g.op.Equal(query_block, g.op.Unsqueeze(key_block, np.array([1], dtype=i64))),
            g.op.Greater(query_block, np.array(0, dtype=i64)),
        )
        visible = g.op.Unsqueeze(
            g.op.Cast(attention_mask, to=TensorProto.BOOL), np.array([1], dtype=i64)
        )
        allowed = g.op.Or(causal, same_image)
        full = g.op.And(allowed, visible)
        sliding = None
        if sliding_window is not None:
            window = g.op.Greater(key, g.op.Sub(query, np.array(sliding_window, dtype=i64)))
            sliding = g.op.And(g.op.And(allowed, window), visible)

        def additive(mask):
            mask = g.op.Where(
                g.op.Unsqueeze(mask, np.array([1], dtype=i64)),
                np.array(0, dtype=np.float32),
                np.array(torch.finfo(self.torch_dtype).min, dtype=np.float32),
            )
            return cast(
                str, g.op.Cast(mask, to=self.dtype) if self.dtype != TensorProto.FLOAT else mask
            )

        return additive(full), None if sliding is None else additive(sliding)

    def gelu_gated_mlp(self, x: str, mlp: Gemma3MLP, approximate: str, name: str) -> str:
        """Appends ``down_proj(gelu(gate_proj(x)) * up_proj(x))``."""
        g = self.builder
        gate = self.gelu(self.linear(x, mlp.gate_proj, f"{name}.gate_proj"), approximate)
        up = self.linear(x, mlp.up_proj, f"{name}.up_proj")
        return self.linear(cast(str, g.op.Mul(gate, up)), mlp.down_proj, f"{name}.down_proj")

    def build(self) -> None:
        """Appends the merged embeddings, every decoder layer, the final norm and the head."""
        g = self.builder
        model = cast(Gemma3ForConditionalGeneration, self.model)
        config = cast(Gemma3TextConfig, model.config.text_config)
        language_model = model.model.language_model
        kv_heads = config.num_key_value_heads
        head_dim = config.head_dim
        past = self.make_inputs(len(language_model.layers), kv_heads, head_dim)
        g.make_tensor_input(
            "image_features",
            self.dtype,
            ("num_images", model.config.mm_tokens_per_image, config.hidden_size),
        )
        is_image = cast(
            str, g.op.Equal("input_ids", np.array(model.config.image_token_id, dtype=np.int64))
        )
        embed_tokens = language_model.embed_tokens
        embedding = self.initializer("embed_tokens.weight", embed_tokens.weight)
        x = self.embed(embedding, is_image, embed_tokens.scalar_embed_scale)

        layer_types = list(config.layer_types or ())
        sliding_window = config.sliding_window if "sliding_attention" in layer_types else None
        full_mask, sliding_mask = self.attention_masks(
            past[0][0], "attention_mask", is_image, sliding_window
        )
        masks = {"full_attention": full_mask, "sliding_attention": sliding_mask}
        rotary = language_model.rotary_emb
        positions: Dict[str, Tuple[str, str]] = {
            kind: self.rotary_embeddings(
                "position_ids",
                getattr(rotary, f"{kind}_inv_freq"),
                getattr(rotary, f"{kind}_attention_scaling"),
            )
            for kind in sorted(set(layer_types))
        }
        approximate = _GELU_APPROXIMATIONS[config.hidden_activation]
        present = []
        for i, (layer, layer_past) in enumerate(zip(language_model.layers, past)):
            name = f"layers.{i}"
            kind = layer_types[i]
            attn = layer.self_attn
            norm = layer.input_layernorm
            h, layer_present = self.grouped_query_attention(
                self.rms_norm(x, norm.weight, norm.eps, f"{name}.input_layernorm"),
                (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj),
                config.num_attention_heads,
                kv_heads,
                head_dim,
                attn.scaling,
                *positions[kind],
                cast(str, masks[kind]),
                layer_past,
                f"{name}.attn",
                qk_norm=(
                    (attn.q_norm.weight, attn.q_norm.eps),
                    (attn.k_norm.weight, attn.k_norm.eps),
                ),
            )
            norm = layer.post_attention_layernorm
            x = cast(
                str,
                g.op.Add(
                    x, self.rms_norm(h, norm.weight, norm.eps, f"{name}.post_attention_layernorm")
                ),
            )
            norm = layer.pre_feedforward_layernorm
            h = self.gelu_gated_mlp(
                self.rms_norm(x, norm.weight, norm.eps, f"{name}.pre_feedforward_layernorm"),
                layer.mlp,
                approximate,
                f"{name}.mlp",
            )
            norm = layer.post_feedforward_layernorm
            x = cast(
                str,
                g.op.Add(
                    x,
                    self.rms_norm(h, norm.weight, norm.eps, f"{name}.post_feedforward_layernorm"),
                ),
            )
            present.append(layer_present)
        norm = language_model.norm
        x = self.rms_norm(x, norm.weight, norm.eps, "norm")
        if self.quantization is None and model.lm_head.weight is embed_tokens.weight:
            logits = cast(str, g.op.MatMul(x, g.op.Transpose(embedding, perm=[1, 0])))
        else:
            logits = self.linear(x, model.lm_head, "lm_head")
        self.make_outputs(logits, config.vocab_size, past, present, kv_heads, head_dim)
