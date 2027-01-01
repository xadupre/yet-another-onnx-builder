"""Builds dense Llama, Qwen2 and Qwen3 causal language models."""

from typing import Callable, Optional, Union, cast

import torch
from onnx_light.onnx import TensorProto
from onnx_light.onnx_core.quantization import BlockQuantizationScaleMethod
from transformers.models.llama.modeling_llama import LlamaForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3ForCausalLM

from ....builder.onnxlight import OnnxLightGraphBuilder
from ....container import ExtendedModelContainer
from .base import BlockBuilder, RotaryContext


class LlamaBlockBuilder(BlockBuilder):
    """
    Appends a :class:`transformers.LlamaForCausalLM`,
    :class:`transformers.Qwen2ForCausalLM` or
    :class:`transformers.Qwen3ForCausalLM` with SiLU activations, default RoPE
    and full attention to an existing builder, see :class:`BlockBuilder`.
    Its attention and normalizations have a ``"com.microsoft"`` version.
    The token embedding remains in float even when the model is quantized,
    a tied ``lm_head`` reuses it only without quantization.
    """

    supports_contrib_fusions = True

    def __init__(
        self,
        builder: OnnxLightGraphBuilder,
        model: Union[LlamaForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM],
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
        if model.config.hidden_act != "silu" or model.model.rotary_emb.rope_type != "default":
            raise NotImplementedError("Block export requires SiLU and default RoPE.")
        if isinstance(model, (Qwen2ForCausalLM, Qwen3ForCausalLM)) and any(
            kind != "full_attention" for kind in (model.config.layer_types or ())
        ):
            raise NotImplementedError(
                f"{type(model).__name__} block export requires full attention in every layer."
            )
        if not len(model.model.layers):
            raise ValueError("Block export requires at least one decoder layer.")

    def build(self) -> None:
        """Appends the embedding, every decoder layer, the final norm and the head."""
        g = self.builder
        model = cast(Union[LlamaForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM], self.model)
        config = model.config
        kv_heads = int(config.num_key_value_heads or config.num_attention_heads)
        head_dim = int(
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        )
        past = self.make_inputs(len(model.model.layers), kv_heads, head_dim)
        embedding = self.initializer("embed_tokens.weight", model.model.embed_tokens.weight)
        x = cast(str, g.op.Gather(embedding, "input_ids"))
        rotary = model.model.rotary_emb
        cos, sin = self.rotary_embeddings(
            "position_ids", rotary.inv_freq, rotary.attention_scaling
        )
        mask = self.causal_mask(past[0][0], "attention_mask")
        context = RotaryContext(
            "position_ids",
            "attention_mask",
            rotary.inv_freq,
            rotary.attention_scaling,
            config.max_position_embeddings,
        )
        layers = model.model.layers
        norm = layers[0].input_layernorm
        h = self.rms_norm(x, norm.weight, norm.variance_epsilon, "layers.0.input_layernorm")
        present = []
        for i, (layer, layer_past) in enumerate(zip(layers, past)):
            name = f"layers.{i}"
            attn = layer.self_attn
            qk_norm = None
            if isinstance(attn, Qwen3Attention):
                qk_norm = (
                    (attn.q_norm.weight, attn.q_norm.variance_epsilon),
                    (attn.k_norm.weight, attn.k_norm.variance_epsilon),
                )
            h, layer_present = self.grouped_query_attention(
                h,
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
                qk_norm=qk_norm,
                rotary=context,
            )
            norm = layer.post_attention_layernorm
            x, h = self.residual_rms_norm(
                x, h, norm.weight, norm.variance_epsilon, f"{name}.post_attention_layernorm"
            )
            mlp = layer.mlp
            h = self.swiglu_mlp(h, mlp.gate_proj, mlp.up_proj, mlp.down_proj, f"{name}.mlp")
            if i + 1 < len(layers):
                norm, norm_name = layers[i + 1].input_layernorm, f"layers.{i + 1}.input_layernorm"
            else:
                norm, norm_name = model.model.norm, "norm"
            x, h = self.residual_rms_norm(x, h, norm.weight, norm.variance_epsilon, norm_name)
            present.append(layer_present)
        x = h
        if self.quantization is None and model.lm_head.weight is model.model.embed_tokens.weight:
            logits = cast(str, g.op.MatMul(x, g.op.Transpose(embedding, perm=[1, 0])))
        else:
            logits = self.linear(x, model.lm_head, "lm_head")
        self.make_outputs(logits, config.vocab_size, past, present, kv_heads, head_dim)
