"""Builds a :class:`transformers.LlamaForCausalLM` (such as ``arnir0/Tiny-LLM``)."""

from typing import Callable, Optional, cast

import torch
from onnx_light.onnx import TensorProto
from transformers.models.llama.modeling_llama import LlamaForCausalLM

from ....builder.onnxlight import OnnxLightGraphBuilder
from ....container import ExtendedModelContainer
from .base import BlockBuilder


class LlamaBlockBuilder(BlockBuilder):
    """
    Appends a :class:`transformers.LlamaForCausalLM` with SiLU activations and
    default RoPE to an existing builder, see :class:`BlockBuilder`.
    The token embedding remains in float even when the model is quantized,
    a tied ``lm_head`` reuses it only without quantization.
    """

    def __init__(
        self,
        builder: OnnxLightGraphBuilder,
        model: LlamaForCausalLM,
        quantization: Optional[str] = None,
        block_size: int = 32,
        contrib_ops: bool = True,
        *,
        weight_container: Optional[ExtendedModelContainer] = None,
        external_threshold: int = 1024,
        weight_loader: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        weight_initializer: Optional[Callable[[str, torch.Tensor], TensorProto]] = None,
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
        )
        if model.config.hidden_act != "silu" or model.model.rotary_emb.rope_type != "default":
            raise NotImplementedError("Llama block export requires SiLU and default RoPE.")
        if not len(model.model.layers):
            raise ValueError("Llama block export requires at least one decoder layer.")

    def build(self) -> None:
        """Appends the embedding, every decoder layer, the final norm and the head."""
        g = self.builder
        model = cast(LlamaForCausalLM, self.model)
        config = model.config
        kv_heads = int(config.num_key_value_heads or config.num_attention_heads)
        head_dim = int(config.head_dim or config.hidden_size // config.num_attention_heads)
        past = self.make_inputs(len(model.model.layers), kv_heads, head_dim)
        embedding = self.initializer("embed_tokens.weight", model.model.embed_tokens.weight)
        x = cast(str, g.op.Gather(embedding, "input_ids"))
        rotary = model.model.rotary_emb
        cos, sin = self.rotary_embeddings(
            "position_ids", rotary.inv_freq, rotary.attention_scaling
        )
        mask = self.causal_mask(past[0][0], "attention_mask")
        present = []
        for i, (layer, layer_past) in enumerate(zip(model.model.layers, past)):
            name = f"layers.{i}"
            norm = layer.input_layernorm
            attn = layer.self_attn
            h, layer_present = self.grouped_query_attention(
                self.rms_norm(x, norm.weight, norm.variance_epsilon, f"{name}.input_layernorm"),
                (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj),
                config.num_attention_heads,
                kv_heads,
                head_dim,
                attn.scaling,
                cos,
                sin,
                mask,
                layer_past,
                f"{name}.attn",
            )
            x = cast(str, g.op.Add(x, h))
            norm = layer.post_attention_layernorm
            mlp = layer.mlp
            h = self.swiglu_mlp(
                self.rms_norm(
                    x, norm.weight, norm.variance_epsilon, f"{name}.post_attention_layernorm"
                ),
                mlp.gate_proj,
                mlp.up_proj,
                mlp.down_proj,
                f"{name}.mlp",
            )
            x = cast(str, g.op.Add(x, h))
            present.append(layer_present)
        norm = model.model.norm
        x = self.rms_norm(x, norm.weight, norm.variance_epsilon, "norm")
        if self.quantization is None and model.lm_head.weight is model.model.embed_tokens.weight:
            logits = cast(str, g.op.MatMul(x, g.op.Transpose(embedding, perm=[1, 0])))
        else:
            logits = self.linear(x, model.lm_head, "lm_head")
        self.make_outputs(logits, config.vocab_size, past, present, kv_heads, head_dim)
