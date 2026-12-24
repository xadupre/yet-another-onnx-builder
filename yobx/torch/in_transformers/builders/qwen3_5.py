"""
Builds the text decoder of Qwen3.5 models (Qwen3.5, Qwen3.6, Qwen3.8),
a hybrid of Gated DeltaNet linear-attention layers and gated full-attention layers.
"""

from typing import Any, Callable, List, Optional, Tuple, Union, cast

import numpy as np
import torch
from onnx_light.onnx import TensorProto
from onnx_light.onnx.helper import make_graph, make_node, make_tensor_value_info
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5GatedDeltaNet,
)

from ....builder.onnxlight import OnnxLightGraphBuilder
from ....container import ExtendedModelContainer
from ..classes.llama_attention import _apply_rope, _repeat_kv
from .base import BlockBuilder

_INT64_MAX = np.iinfo(np.int64).max


class Qwen3_5BlockBuilder(BlockBuilder):
    """
    Appends the text decoder of a :class:`transformers.Qwen3_5ForCausalLM` or a
    :class:`transformers.Qwen3_5ForConditionalGeneration` (vision tower ignored,
    text-only prompts) to an existing builder, see :class:`BlockBuilder`.
    It supports Qwen3.5, Qwen3.6 and Qwen3.8 dense checkpoints.

    Full-attention layers use partial rotary embeddings (mrope reduces to the
    default RoPE for text positions), per-head query/key RMS normalizations and an
    output gate, ``sigmoid(gate)`` or ``gate * sigmoid(gate)`` if the configuration
    sets ``output_gate_type="swish"`` (Qwen3.8), Transformers always applies the
    sigmoid. Linear-attention layers are Gated DeltaNet blocks, a causal depthwise
    convolution followed by the gated delta rule recurrence. From opset 27, they use
    the ``CausalConvWithState`` and ``LinearAttention`` operators (``v_num_heads``
    from opset 29), before, a ``Conv`` and a ``Scan`` over the tokens in float32.

    The cache keeps the ``past_key_values.<i>.key`` / ``past_key_values.<i>.value``
    names of :class:`BlockBuilder`. For a linear-attention layer, ``key`` holds the
    convolution state ``(batch, conv_dim, conv_kernel - 1, 1)`` in the model dtype
    and ``value`` the float32 recurrent state
    ``(batch, linear_num_value_heads, linear_key_head_dim, linear_value_head_dim)``.
    Both may be empty along axis 2 before the first step, the model starts from zero
    states then. Only quantized linear projections have a ``"com.microsoft"`` version.
    """

    def __init__(
        self,
        builder: OnnxLightGraphBuilder,
        model: Union[Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration],
        quantization: Optional[str] = None,
        block_size: int = 32,
        contrib_ops: Union[bool, str] = True,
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
        text = self.text_model
        config = text.config
        if config.hidden_act != "silu" or text.rotary_emb.rope_type != "default":
            raise NotImplementedError("Block export requires SiLU and default RoPE.")
        if not len(text.layers):
            raise ValueError("Block export requires at least one decoder layer.")
        for layer in text.layers:
            if layer.block_type not in ("linear_attention", "full_attention"):
                raise NotImplementedError(f"Unsupported layer type {layer.block_type!r}.")
        #: activation of the attention output gate, ``"sigmoid"`` or ``"swish"``
        self.output_gate_type = getattr(config, "output_gate_type", None) or "sigmoid"
        if self.output_gate_type not in ("sigmoid", "swish"):
            raise NotImplementedError(f"Unsupported output_gate_type={self.output_gate_type!r}.")

    @property
    def text_model(self) -> Any:
        """Returns the text decoder (``Qwen3_5TextModel``)."""
        if isinstance(self.model, Qwen3_5ForConditionalGeneration):
            return self.model.model.language_model
        return self.model.model

    def zero_centered_rms_norm(self, x: str, weight: torch.Tensor, eps: float, name: str) -> str:
        """
        Appends the RMS normalization of Qwen3.5, ``x / rms(x) * (1 + weight)``,
        computed in float32 and rounded once.
        """
        g = self.builder
        x32 = g.op.Cast(x, to=TensorProto.FLOAT) if self.dtype != TensorProto.FLOAT else x
        variance = g.op.ReduceMean(g.op.Mul(x32, x32), np.array([-1], dtype=np.int64))
        norm = g.op.Div(x32, g.op.Sqrt(g.op.Add(variance, np.array(eps, dtype=np.float32))))
        scale = self.initializer(f"{name}.weight", weight)
        if self.dtype != TensorProto.FLOAT:
            scale = g.op.Cast(scale, to=TensorProto.FLOAT)
        norm = g.op.Mul(norm, g.op.Add(scale, np.array(1, dtype=np.float32)))
        return cast(
            str, g.op.Cast(norm, to=self.dtype) if self.dtype != TensorProto.FLOAT else norm
        )

    def _slice(self, x: str, start: int, end: int, axis: int) -> str:
        return cast(
            str,
            self.builder.op.Slice(
                x,
                np.array([start], dtype=np.int64),
                np.array([end], dtype=np.int64),
                np.array([axis], dtype=np.int64),
            ),
        )

    def _to_float(self, x: str) -> str:
        if self.dtype == TensorProto.FLOAT:
            return x
        return cast(str, self.builder.op.Cast(x, to=TensorProto.FLOAT))

    def _from_float(self, x: str) -> str:
        if self.dtype == TensorProto.FLOAT:
            return x
        return cast(str, self.builder.op.Cast(x, to=self.dtype))

    def _partial_rope(self, x: str, cos: str, sin: str, rotary_dim: int, name: str) -> str:
        """Rotates the first *rotary_dim* channels of ``(batch, heads, seq, head_dim)``."""
        g = self.builder
        rotated = _apply_rope(
            g, self._slice(x, 0, rotary_dim, -1), cos, sin, rotary_dim, f"{name}.rope"
        )
        return cast(
            str, g.op.Concat(rotated, self._slice(x, rotary_dim, _INT64_MAX, -1), axis=-1)
        )

    def gated_attention(
        self,
        x: str,
        attn: Qwen3_5Attention,
        heads: int,
        kv_heads: int,
        head_dim: int,
        rotary_dim: int,
        cos: str,
        sin: str,
        mask: str,
        past: Tuple[str, str],
        name: str,
    ) -> Tuple[str, Tuple[str, str]]:
        """
        Appends a full-attention layer: the query projection also returns the
        output gate, queries and keys are normalized per head before the partial
        rotary embedding, the attention output is multiplied by ``sigmoid(gate)``,
        or ``gate * sigmoid(gate)`` if :attr:`output_gate_type` is ``"swish"``.

        Returns:
            The projected output and the present key and value.
        """
        g = self.builder
        query_gate = self.linear(x, attn.q_proj, f"{name}.q_proj")
        query_gate = g.op.Reshape(query_gate, np.array([0, 0, heads, 2 * head_dim], np.int64))
        query = self._slice(query_gate, 0, head_dim, -1)
        gate = g.op.Reshape(
            self._slice(query_gate, head_dim, 2 * head_dim, -1),
            np.array([0, 0, heads * head_dim], dtype=np.int64),
        )
        key = g.op.Reshape(
            self.linear(x, attn.k_proj, f"{name}.k_proj"),
            np.array([0, 0, kv_heads, head_dim], dtype=np.int64),
        )
        query = self.zero_centered_rms_norm(
            query, attn.q_norm.weight, attn.q_norm.eps, f"{name}.q_norm"
        )
        key = self.zero_centered_rms_norm(
            key, attn.k_norm.weight, attn.k_norm.eps, f"{name}.k_norm"
        )
        query = g.op.Transpose(query, perm=[0, 2, 1, 3])
        key = g.op.Transpose(key, perm=[0, 2, 1, 3])
        value = self.split_heads(
            self.linear(x, attn.v_proj, f"{name}.v_proj"), kv_heads, head_dim
        )
        query = self._partial_rope(query, cos, sin, rotary_dim, f"{name}.q")
        key = self._partial_rope(key, cos, sin, rotary_dim, f"{name}.k")
        key = cast(str, g.op.Concat(past[0], key, axis=2))
        value = cast(str, g.op.Concat(past[1], value, axis=2))
        if g.main_opset >= 23:
            output = self.scaled_dot_product_attention(
                query, key, value, mask, attn.scaling, name
            )
        else:
            groups = heads // kv_heads
            output = self.scaled_dot_product_attention(
                query,
                _repeat_kv(g, key, groups, kv_heads, head_dim, name),
                _repeat_kv(g, value, groups, kv_heads, head_dim, name),
                mask,
                attn.scaling,
                name,
            )
        output = g.op.Reshape(
            g.op.Transpose(output, perm=[0, 2, 1, 3]),
            np.array([0, 0, heads * head_dim], dtype=np.int64),
        )
        activation = g.op.Sigmoid(gate)
        if self.output_gate_type == "swish":
            activation = g.op.Mul(gate, activation)
        output = g.op.Mul(output, activation)
        return self.linear(output, attn.o_proj, f"{name}.o_proj"), (key, value)

    def _causal_conv(
        self, x: str, past: str, weight: torch.Tensor, kernel: int, channels: int, name: str
    ) -> Tuple[str, str]:
        """
        Appends the causal depthwise convolution followed by SiLU on
        ``(batch, seq, channels)``, *past* is the ``(batch, channels, kernel - 1 or 0, 1)``
        state. It is a ``CausalConvWithState`` node from opset 27, a ``Conv`` computed
        in float32 before.

        Returns:
            The activations and the present state.
        """
        g = self.builder
        state = g.op.Squeeze(past, np.array([3], dtype=np.int64))
        missing = g.op.Sub(
            np.array([kernel - 1], dtype=np.int64), g.op.Shape(state, start=2, end=3)
        )
        zero = np.array([0], dtype=np.int64)
        state = g.op.Pad(state, g.op.Concat(zero, zero, zero, zero, zero, missing, axis=0))
        sequence = g.op.Transpose(x, perm=[0, 2, 1])
        conv_weight = self.initializer(f"{name}.conv1d.weight", weight)
        if g.main_opset >= 27:
            conv, present = g.op.CausalConvWithState(
                sequence, conv_weight, "", state, activation="silu", outputs=2
            )
        else:
            full = g.op.Concat(state, sequence, axis=2)
            present = self._slice(full, -(kernel - 1), _INT64_MAX, 2)
            if self.dtype != TensorProto.FLOAT:
                conv_weight = g.op.Cast(conv_weight, to=TensorProto.FLOAT)
            conv = g.op.Conv(
                self._to_float(full), conv_weight, group=channels, kernel_shape=[kernel]
            )
            conv = self._from_float(g.op.Mul(conv, g.op.Sigmoid(conv)))
        return (
            cast(str, g.op.Transpose(conv, perm=[0, 2, 1])),
            cast(str, g.op.Unsqueeze(present, np.array([3], dtype=np.int64))),
        )

    def _delta_rule_body(self, name: str) -> object:
        """
        Returns the ``Scan`` body updating the float32 recurrent state for one token::

            state = state * decay
            delta = (v - k @ state) * beta
            state = state + k^T @ delta
            output = q @ state
        """
        p = f"{name}.scan"
        nodes = [
            make_node("Mul", [f"{p}.state_in", f"{p}.decay"], [f"{p}.decayed"]),
            make_node("MatMul", [f"{p}.k", f"{p}.decayed"], [f"{p}.kv_mem"]),
            make_node("Sub", [f"{p}.v", f"{p}.kv_mem"], [f"{p}.diff"]),
            make_node("Mul", [f"{p}.diff", f"{p}.beta"], [f"{p}.delta"]),
            make_node("Transpose", [f"{p}.k"], [f"{p}.k_t"], perm=[0, 1, 3, 2]),
            make_node("MatMul", [f"{p}.k_t", f"{p}.delta"], [f"{p}.update"]),
            make_node("Add", [f"{p}.decayed", f"{p}.update"], [f"{p}.state_out"]),
            make_node("MatMul", [f"{p}.q", f"{p}.state_out"], [f"{p}.output"]),
        ]
        f32 = TensorProto.FLOAT
        return make_graph(
            nodes,
            f"{p}.body",
            [
                make_tensor_value_info(f"{p}.state_in", f32, None),
                make_tensor_value_info(f"{p}.q", f32, None),
                make_tensor_value_info(f"{p}.k", f32, None),
                make_tensor_value_info(f"{p}.v", f32, None),
                make_tensor_value_info(f"{p}.decay", f32, None),
                make_tensor_value_info(f"{p}.beta", f32, None),
            ],
            [
                make_tensor_value_info(f"{p}.state_out", f32, None),
                make_tensor_value_info(f"{p}.output", f32, None),
            ],
        )

    def _l2norm_heads(self, states: str, n_heads: int, head_dim: int) -> str:
        """
        Returns the float32 ``(batch, seq, n_heads, dim)`` heads of the packed *states*
        divided by their L2 norm.
        """
        g = self.builder
        states = g.op.Reshape(
            self._to_float(states), np.array([0, 0, n_heads, head_dim], dtype=np.int64)
        )
        square = g.op.ReduceSum(
            g.op.Mul(states, states), np.array([-1], dtype=np.int64), keepdims=1
        )
        return cast(
            str, g.op.Div(states, g.op.Sqrt(g.op.Add(square, np.array(1e-6, dtype=np.float32))))
        )

    def _repeat_heads(
        self, states: str, heads: int, head_dim: int, repeat: int, packed: bool = False
    ) -> str:
        """
        Repeats every head of ``(batch, seq, heads, dim)`` *repeat* times, adjacently.
        The result is ``(batch, seq, heads * repeat * dim)`` if *packed* is true.
        """
        g = self.builder
        if repeat > 1:
            states = g.op.Expand(
                g.op.Unsqueeze(states, np.array([3], dtype=np.int64)),
                np.array([1, 1, 1, repeat, 1], dtype=np.int64),
            )
        if packed:
            shape = np.array([0, 0, heads * repeat * head_dim], dtype=np.int64)
        elif repeat > 1:
            shape = np.array([0, 0, heads * repeat, head_dim], dtype=np.int64)
        else:
            return states
        return cast(str, g.op.Reshape(states, shape))

    def _scan_delta_rule(
        self,
        query: str,
        key: str,
        value: str,
        decay: str,
        beta: str,
        state: str,
        dims: Tuple[int, int, int],
        name: str,
    ) -> Tuple[str, str]:
        """
        Appends the gated delta rule as a ``Scan`` over the tokens, used before opset 27.
        Query, key and value are float32 ``(batch, seq, heads, dim)``, decay and beta
        ``(batch, seq, heads)``, the state ``(batch, heads, key_dim, value_dim)``.

        Returns:
            The float32 ``(batch, seq, heads, value_dim)`` output and the present state.
        """
        g = self.builder
        value_heads, key_dim, value_dim = dims

        # Scan iterates over the first axis: (seq, batch, heads, 1, dim).
        def scanned(states: str) -> str:
            return cast(
                str,
                g.op.Unsqueeze(
                    g.op.Transpose(states, perm=[1, 0, 2, 3]), np.array([3], dtype=np.int64)
                ),
            )

        def scanned_gate(gate: str) -> str:
            return cast(
                str,
                g.op.Unsqueeze(
                    g.op.Transpose(gate, perm=[1, 0, 2]), np.array([3, 4], dtype=np.int64)
                ),
            )

        recurrent_present = g.unique_name(f"{name}.recurrent_state")
        outputs = g.unique_name(f"{name}.delta_rule")
        g.make_node(
            "Scan",
            [
                state,
                scanned(query),
                scanned(key),
                scanned(value),
                scanned_gate(decay),
                scanned_gate(beta),
            ],
            [recurrent_present, outputs],
            body=self._delta_rule_body(name),
            num_scan_inputs=5,
            name=f"{name}.scan",
        )
        g.set_type(recurrent_present, TensorProto.FLOAT)
        g.set_shape(recurrent_present, ("batch", value_heads, key_dim, value_dim))
        g.set_type(outputs, TensorProto.FLOAT)
        g.set_shape(outputs, ("sequence", "batch", value_heads, 1, value_dim))
        core = g.op.Transpose(
            g.op.Squeeze(outputs, np.array([3], dtype=np.int64)), perm=[1, 0, 2, 3]
        )
        return cast(str, core), recurrent_present

    def gated_delta_net(
        self, x: str, attn: Qwen3_5GatedDeltaNet, past: Tuple[str, str], name: str
    ) -> Tuple[str, Tuple[str, str]]:
        """
        Appends a Gated DeltaNet linear-attention layer.

        :param x: normalized hidden states ``(batch, seq, hidden)``
        :param past: convolution and recurrent states

        Returns:
            The projected output and the present convolution and recurrent states.
        """
        g = self.builder
        key_heads, value_heads = attn.num_k_heads, attn.num_v_heads
        key_dim, value_dim = attn.head_k_dim, attn.head_v_dim
        # Padded tokens must not reach the recurrent state.
        mask = g.op.Slice(
            "attention_mask",
            g.op.Neg(g.op.Shape(x, start=1, end=2)),
            np.array([_INT64_MAX], dtype=np.int64),
            np.array([1], dtype=np.int64),
        )
        x = g.op.Mul(x, g.op.Unsqueeze(g.op.Cast(mask, to=self.dtype), np.array([2], np.int64)))
        mixed, conv_present = self._causal_conv(
            self.linear(x, attn.in_proj_qkv, f"{name}.in_proj_qkv"),
            past[0],
            attn.conv1d.weight,
            attn.conv_kernel_size,
            attn.conv_dim,
            name,
        )
        z = self.linear(x, attn.in_proj_z, f"{name}.in_proj_z")
        beta = g.op.Sigmoid(self.linear(x, attn.in_proj_b, f"{name}.in_proj_b"))
        a = self._to_float(self.linear(x, attn.in_proj_a, f"{name}.in_proj_a"))
        dt_bias = self.initializer(f"{name}.dt_bias", attn.dt_bias)
        a_log = self.initializer(f"{name}.A_log", attn.A_log)
        if self.dtype != TensorProto.FLOAT:
            dt_bias = g.op.Cast(dt_bias, to=TensorProto.FLOAT)
            a_log = g.op.Cast(a_log, to=TensorProto.FLOAT)
        # Log-space decay -exp(A_log) * softplus(a + dt_bias), float32 (batch, seq, value_heads).
        log_decay = g.op.Mul(g.op.Neg(g.op.Exp(a_log)), g.op.Softplus(g.op.Add(a, dt_bias)))
        query = self._l2norm_heads(
            self._slice(mixed, 0, key_heads * key_dim, -1), key_heads, key_dim
        )
        key = self._l2norm_heads(
            self._slice(mixed, key_heads * key_dim, 2 * key_heads * key_dim, -1),
            key_heads,
            key_dim,
        )
        # Packed float32 values (batch, seq, value_heads * value_dim).
        value = self._to_float(self._slice(mixed, 2 * key_heads * key_dim, _INT64_MAX, -1))
        state = past[1]
        missing = g.op.Sub(np.array([key_dim], dtype=np.int64), g.op.Shape(state, start=2, end=3))
        zeros = np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)
        state = g.op.Pad(
            state, g.op.Concat(zeros, missing, np.array([0], dtype=np.int64), axis=0)
        )
        # LinearAttention shares query/key heads between value heads from opset 29.
        repeat = 1 if g.main_opset >= 29 else value_heads // key_heads
        fused = g.main_opset >= 27
        query = self._repeat_heads(query, key_heads, key_dim, repeat, packed=fused)
        key = self._repeat_heads(key, key_heads, key_dim, repeat, packed=fused)
        if fused:
            kwargs = {"v_num_heads": value_heads} if g.main_opset >= 29 else {}
            heads = key_heads * repeat
            core, recurrent_present = g.op.LinearAttention(
                query,
                key,
                value,
                state,
                log_decay,
                self._to_float(beta),
                update_rule="gated_delta",
                scale=float(key_dim**-0.5),
                q_num_heads=heads,
                kv_num_heads=heads,
                outputs=2,
                **kwargs,
            )
            core = g.op.Reshape(core, np.array([0, 0, value_heads, value_dim], dtype=np.int64))
        else:
            core, recurrent_present = self._scan_delta_rule(
                g.op.Mul(query, np.array(key_dim**-0.5, dtype=np.float32)),
                key,
                g.op.Reshape(value, np.array([0, 0, value_heads, value_dim], dtype=np.int64)),
                g.op.Exp(log_decay),
                self._to_float(beta),
                state,
                (value_heads, key_dim, value_dim),
                name,
            )
        core = self._from_float(core)

        # Gated RMS normalization: weight * norm(core) * silu(z) per value head.
        z = self._to_float(g.op.Reshape(z, np.array([0, 0, value_heads, value_dim], np.int64)))
        core32 = self._to_float(core)
        variance = g.op.ReduceMean(g.op.Mul(core32, core32), np.array([-1], dtype=np.int64))
        norm = g.op.Div(
            core32,
            g.op.Sqrt(g.op.Add(variance, np.array(attn.norm.variance_epsilon, np.float32))),
        )
        norm = g.op.Mul(
            self._from_float(norm), self.initializer(f"{name}.norm.weight", attn.norm.weight)
        )
        gated = self._from_float(g.op.Mul(self._to_float(norm), g.op.Mul(z, g.op.Sigmoid(z))))
        gated = g.op.Reshape(gated, np.array([0, 0, value_heads * value_dim], dtype=np.int64))
        output = self.linear(gated, attn.out_proj, f"{name}.out_proj")
        return output, (conv_present, recurrent_present)

    def make_hybrid_inputs(self) -> List[Tuple[str, str]]:
        """Declares the token inputs and every layer cache, returns the cache inputs."""
        g = self.builder
        g.make_tensor_input("input_ids", TensorProto.INT64, ("batch", "sequence"))
        g.make_tensor_input("attention_mask", TensorProto.INT64, ("batch", "total_sequence"))
        g.make_tensor_input("position_ids", TensorProto.INT64, ("batch", "sequence"))
        past = []
        for i, (key_shape, key_type, value_shape, value_type) in enumerate(self._cache_shapes()):
            names = (f"past_key_values.{i}.key", f"past_key_values.{i}.value")
            g.make_tensor_input(names[0], key_type, key_shape)
            g.make_tensor_input(names[1], value_type, value_shape)
            past.append(names)
        return past

    def _cache_shapes(self) -> List[Tuple[Tuple, int, Tuple, int]]:
        """Returns the shapes and types of the past key and value of every layer."""
        config = self.text_model.config
        head_dim = int(
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        )
        shapes = []
        for layer in self.text_model.layers:
            if layer.block_type == "linear_attention":
                attn = layer.linear_attn
                shapes.append(
                    (
                        ("batch", attn.conv_dim, "past_conv_state", 1),
                        self.dtype,
                        ("batch", attn.num_v_heads, "past_recurrent_state", attn.head_v_dim),
                        TensorProto.FLOAT,
                    )
                )
            else:
                shape = ("batch", config.num_key_value_heads, "past_sequence", head_dim)
                shapes.append((shape, self.dtype, shape, self.dtype))
        return shapes

    def build(self) -> None:
        """Appends the embedding, every decoder layer, the final norm and the head."""
        g = self.builder
        text = self.text_model
        config = text.config
        layers = text.layers
        heads = config.num_attention_heads
        kv_heads = int(config.num_key_value_heads or heads)
        head_dim = int(getattr(config, "head_dim", None) or config.hidden_size // heads)
        past = self.make_hybrid_inputs()
        embedding = self.initializer("embed_tokens.weight", text.embed_tokens.weight)
        x = cast(str, g.op.Gather(embedding, "input_ids"))
        rotary = text.rotary_emb
        rotary_dim = 2 * int(rotary.inv_freq.shape[0])
        full = [i for i, layer in enumerate(layers) if layer.block_type == "full_attention"]
        cos = sin = mask = None
        if full:
            cos, sin = self.rotary_embeddings(
                "position_ids", rotary.inv_freq, rotary.attention_scaling
            )
            mask = self.causal_mask(past[full[0]][0], "attention_mask")
        present = []
        for i, (layer, layer_past) in enumerate(zip(layers, past)):
            name = f"layers.{i}"
            norm = layer.input_layernorm
            h = self.zero_centered_rms_norm(x, norm.weight, norm.eps, f"{name}.input_layernorm")
            if layer.block_type == "linear_attention":
                h, layer_present = self.gated_delta_net(
                    h, layer.linear_attn, layer_past, f"{name}.linear_attn"
                )
            else:
                assert cos is not None and sin is not None and mask is not None
                h, layer_present = self.gated_attention(
                    h,
                    layer.self_attn,
                    heads,
                    kv_heads,
                    head_dim,
                    rotary_dim,
                    cos,
                    sin,
                    mask,
                    layer_past,
                    f"{name}.attn",
                )
            x = cast(str, g.op.Add(x, h))
            norm = layer.post_attention_layernorm
            h = self.zero_centered_rms_norm(
                x, norm.weight, norm.eps, f"{name}.post_attention_layernorm"
            )
            mlp = layer.mlp
            h = self.swiglu_mlp(h, mlp.gate_proj, mlp.up_proj, mlp.down_proj, f"{name}.mlp")
            x = cast(str, g.op.Add(x, h))
            present.append(layer_present)
        x = self.zero_centered_rms_norm(x, text.norm.weight, text.norm.eps, "norm")
        lm_head = cast(torch.nn.Linear, self.model.lm_head)
        if self.quantization is None and lm_head.weight is text.embed_tokens.weight:
            logits = cast(str, g.op.MatMul(x, g.op.Transpose(embedding, perm=[1, 0])))
        else:
            logits = self.linear(x, lm_head, "lm_head")
        g.op.Identity(logits, outputs=["logits"])
        g.make_tensor_output("logits", self.dtype, ("batch", "sequence", config.vocab_size))
        for i, (past_names, tensors, shapes) in enumerate(
            zip(past, present, self._cache_shapes())
        ):
            key_shape, key_type, value_shape, value_type = shapes
            if layers[i].block_type == "linear_attention":
                key_shape = (
                    *key_shape[:2],
                    layers[i].linear_attn.conv_kernel_size - 1,
                    key_shape[3],
                )
                value_shape = (*value_shape[:2], layers[i].linear_attn.head_k_dim, value_shape[3])
            else:
                key_shape = value_shape = (*key_shape[:2], "total_sequence", key_shape[3])
            for past_name, tensor, kind, shape, dtype in zip(
                past_names,
                tensors,
                ("key", "value"),
                (key_shape, value_shape),
                (key_type, value_type),
            ):
                output = f"present.{i}.{kind}"
                g.op.Identity(tensor, outputs=[output])
                g.make_tensor_output(output, dtype, shape)
                self.cache_bindings.append((past_name, output))
