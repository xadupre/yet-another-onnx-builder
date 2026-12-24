"""
Checks the block export of the Qwen3.5 text decoder (Gated DeltaNet and gated attention)
against Transformers with onnx-light.
"""

import copy
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from onnx_light import onnx

from yobx.ext_test_case import (
    ExtTestCase,
    requires_onnx_light,
    requires_onnxruntime,
    requires_transformers,
)

# Literal (Hub ID, architecture, coverage) tuple for the generated BlockBuilder docs.
BLOCK_MODEL_QWEN3_5 = (
    "Qwen/Qwen3.5-27B",
    "Qwen3_5ForConditionalGeneration",
    "Synthetic text-decoder checkpoint export",
)


def _make_text_config(**kwargs):
    """Returns a tiny configuration with three linear-attention layers and a full one."""
    from transformers import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_key_head_dim=16,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        max_position_embeddings=128,
        pad_token_id=0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        **kwargs,
    )


def _randomize(model, seed=0):
    """Moves every parameter away from its initialization (zero-centered norms included)."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn(param.shape, generator=generator) * 0.1)
    return model


@requires_transformers("5.24")
@requires_onnx_light("0.2.14")
class TestBlockQwen3_5(ExtTestCase):
    def empty_cache(self, proto, batch):
        """Returns empty past states, the model starts from zero states."""
        from yobx.helpers.onnx_helper import tensor_dtype_to_np_dtype

        feeds = {}
        for i in proto.graph.input:
            if i.name.startswith("past_key_values."):
                tensor_type = i.type.tensor_type
                shape = [
                    batch if d.dim_param == "batch" else (0 if d.dim_param else d.dim_value)
                    for d in tensor_type.shape.dim
                ]
                feeds[i.name] = np.zeros(shape, tensor_dtype_to_np_dtype(tensor_type.elem_type))
        return feeds

    def run_model(self, proto, feeds):
        from onnx_light.onnx.reference import ReferenceEvaluator

        names = [o.name for o in proto.graph.output]
        return dict(zip(names, ReferenceEvaluator(proto).run(None, feeds)))

    def test_prefill_and_decode_match_pytorch(self):
        import torch
        from transformers import Qwen3_5ForCausalLM
        from yobx.torch.in_transformers.builders import (
            Qwen3_5BlockBuilder,
            build_block_model,
            get_block_builder_class,
        )

        model = _randomize(Qwen3_5ForCausalLM(_make_text_config()).eval())
        prompt = torch.tensor([[1, 5, 9, 3, 7, 2], [0, 0, 4, 8, 6, 3]])
        mask = prompt.ne(0).to(torch.int64)
        position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        next_token = torch.tensor([[4], [11]])
        next_mask = torch.cat([mask, torch.ones((2, 1), dtype=torch.int64)], dim=1)
        with torch.no_grad():
            expected = model(
                prompt, attention_mask=mask, position_ids=position_ids, use_cache=True
            )
            expected_next = model(
                next_token,
                attention_mask=next_mask,
                position_ids=position_ids[:, -1:] + 1,
                cache=expected.cache,
                use_cache=True,
            )
        self.assertIs(get_block_builder_class(model), Qwen3_5BlockBuilder)
        for opset, fused in ((18, False), (24, False), (27, True), (29, True)):
            with self.subTest(opset=opset):
                artifact = build_block_model(model, contrib_ops=False, target_opset=opset)
                proto = artifact.get_proto()
                op_types = {node.op_type for node in proto.graph.node}
                self.assertEqual("LinearAttention" in op_types, fused)
                self.assertEqual("CausalConvWithState" in op_types, fused)
                self.assertEqual("Scan" in op_types, not fused)
                self.assertEqual(len(proto.graph.persistent_bindings), 8)
                feeds = {
                    "input_ids": prompt.numpy(),
                    "attention_mask": mask.numpy(),
                    "position_ids": position_ids.numpy(),
                    **self.empty_cache(proto, 2),
                }
                outputs = self.run_model(proto, feeds)
                # Padded rows are not compared, only the real tokens are.
                np.testing.assert_allclose(
                    outputs["logits"][mask.numpy().astype(bool)],
                    expected.logits[mask.bool()].numpy(),
                    atol=1e-4,
                    rtol=1e-4,
                )
                self.assertEqual(outputs["present.0.key"].shape, (2, 96, 3, 1))
                self.assertEqual(outputs["present.0.value"].shape, (2, 4, 16, 8))
                self.assertEqual(outputs["present.3.key"].shape, (2, 2, 6, 32))
                feeds = {
                    "input_ids": next_token.numpy(),
                    "attention_mask": next_mask.numpy(),
                    "position_ids": (position_ids[:, -1:] + 1).numpy(),
                    **{
                        binding.input_name: outputs[binding.output_name]
                        for binding in proto.graph.persistent_bindings
                    },
                }
                np.testing.assert_allclose(
                    self.run_model(proto, feeds)["logits"],
                    expected_next.logits.numpy(),
                    atol=1e-4,
                    rtol=1e-4,
                )

    def run_ort(self, proto, feeds):
        import onnxruntime

        session = onnxruntime.InferenceSession(
            proto.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        names = [o.name for o in session.get_outputs()]
        return dict(zip(names, session.run(None, feeds)))

    @requires_onnxruntime()
    def test_contrib_ops_match_pytorch(self):
        import torch
        from transformers import Qwen3_5ForCausalLM
        from yobx.torch.in_transformers.builders import build_block_model

        model = _randomize(Qwen3_5ForCausalLM(_make_text_config()).eval())
        # GroupQueryAttention does not support left padding.
        prompt = torch.tensor([[1, 5, 9, 3, 7, 2]])
        with torch.no_grad():
            expected = model(prompt, use_cache=True)
            expected_next = model(torch.tensor([[4]]), cache=expected.cache, use_cache=True)
        for dtype, atol in ((torch.float32, 1e-4), (torch.float16, 3e-2)):
            with self.subTest(dtype=dtype):
                proto = build_block_model(
                    copy.deepcopy(model).to(dtype), target_opset=23
                ).get_proto()
                self.assertEqual(
                    {n.op_type for n in proto.graph.node if n.domain == "com.microsoft"},
                    {
                        "CausalConvWithState",
                        "GatedRMSNorm",
                        "GroupQueryAttention",
                        "LinearAttention",
                        "LinearAttentionGate",
                        "RotaryEmbedding",
                        "SkipSimplifiedLayerNormalization",
                    },
                )
                feeds = {
                    "input_ids": prompt.numpy(),
                    "attention_mask": np.ones((1, 6), dtype=np.int64),
                    "position_ids": np.arange(6, dtype=np.int64)[None],
                    **self.empty_cache(proto, 1),
                }
                outputs = self.run_ort(proto, feeds)
                np.testing.assert_allclose(
                    outputs["logits"].astype(np.float32),
                    expected.logits.numpy(),
                    atol=atol,
                    rtol=1e-3,
                )
                feeds = {
                    "input_ids": np.array([[4]], dtype=np.int64),
                    "attention_mask": np.ones((1, 7), dtype=np.int64),
                    "position_ids": np.array([[6]], dtype=np.int64),
                    **{
                        binding.input_name: outputs[binding.output_name]
                        for binding in proto.graph.persistent_bindings
                    },
                }
                np.testing.assert_allclose(
                    self.run_ort(proto, feeds)["logits"].astype(np.float32),
                    expected_next.logits.numpy(),
                    atol=atol,
                    rtol=1e-3,
                )

    @requires_onnxruntime()
    def test_contrib_ops_both_rewriting(self):
        from transformers import Qwen3_5ForCausalLM
        from onnx_light.onnx_core.optimization import apply_rewritings_to_model
        from yobx.torch.in_transformers.builders import CONTRIB_REWRITING, build_block_model

        model = _randomize(Qwen3_5ForCausalLM(_make_text_config()).eval())
        standard = build_block_model(model, target_opset=23, contrib_ops="both").get_proto()
        self.assertNotIn("com.microsoft", {n.domain for n in standard.graph.node})
        contrib = apply_rewritings_to_model(standard, standard.rewritings[CONTRIB_REWRITING])
        self.assertIn("LinearAttention", {n.op_type for n in contrib.graph.node})
        feeds = {
            "input_ids": np.array([[1, 5, 9, 3, 7, 2]], dtype=np.int64),
            "attention_mask": np.ones((1, 6), dtype=np.int64),
            "position_ids": np.arange(6, dtype=np.int64)[None],
            **self.empty_cache(standard, 1),
        }
        expected = self.run_model(standard, feeds)
        got = self.run_ort(contrib, feeds)
        for name, value in expected.items():
            np.testing.assert_allclose(got[name], value, atol=1e-4, rtol=1e-3, err_msg=name)

    def test_float16_matches_pytorch(self):
        import torch
        from transformers import Qwen3_5ForCausalLM
        from yobx.torch.in_transformers.builders import build_block_model

        model = _randomize(Qwen3_5ForCausalLM(_make_text_config()).eval())
        prompt = torch.tensor([[1, 5, 9, 3, 7, 2]])
        with torch.no_grad():
            expected = model(prompt).logits.numpy()
        model16 = copy.deepcopy(model).to(torch.float16)
        for opset in (18, 29):
            with self.subTest(opset=opset):
                proto = build_block_model(
                    model16, contrib_ops=False, target_opset=opset
                ).get_proto()
                feeds = {
                    "input_ids": prompt.numpy(),
                    "attention_mask": np.ones((1, 6), dtype=np.int64),
                    "position_ids": np.arange(6, dtype=np.int64)[None],
                    **self.empty_cache(proto, 1),
                }
                logits = self.run_model(proto, feeds)["logits"]
                self.assertEqual(logits.dtype, np.float16)
                np.testing.assert_allclose(logits.astype(np.float32), expected, atol=3e-2, rtol=0)

    def test_swish_output_gate(self):
        """
        With a zero gate, swish cancels the attention output and sigmoid halves it,
        the swish model must match PyTorch once the attention projection is removed.
        """
        import torch
        from transformers import Qwen3_5ForCausalLM
        from yobx.torch.in_transformers.builders import build_block_model

        model = _randomize(Qwen3_5ForCausalLM(_make_text_config()).eval())
        attn = model.model.layers[3].self_attn
        with torch.no_grad():
            attn.q_proj.weight.view(4, 2, 32, -1)[:, 1] = 0
        without_attention = copy.deepcopy(model)
        with torch.no_grad():
            without_attention.model.layers[3].self_attn.o_proj.weight.zero_()
        prompt = torch.tensor([[1, 5, 9, 3]])
        with torch.no_grad():
            sigmoid_expected = model(prompt).logits.numpy()
            swish_expected = without_attention(prompt).logits.numpy()
        self.assertGreater(np.abs(sigmoid_expected - swish_expected).max(), 1e-2)
        swish = copy.deepcopy(model)
        swish.config.output_gate_type = "swish"
        for exported, expected in ((model, sigmoid_expected), (swish, swish_expected)):
            with self.subTest(gate=getattr(exported.config, "output_gate_type", "sigmoid")):
                proto = build_block_model(exported, contrib_ops=False).get_proto()
                feeds = {
                    "input_ids": prompt.numpy(),
                    "attention_mask": np.ones((1, 4), dtype=np.int64),
                    "position_ids": np.arange(4, dtype=np.int64)[None],
                    **self.empty_cache(proto, 1),
                }
                np.testing.assert_allclose(
                    self.run_model(proto, feeds)["logits"], expected, atol=1e-4, rtol=1e-4
                )
        swish.config.output_gate_type = "tanh"
        with self.assertRaises(NotImplementedError):
            build_block_model(swish, contrib_ops=False)

    def test_conditional_generation_checkpoint(self):
        import torch
        from transformers import (
            Qwen3_5Config,
            Qwen3_5ForConditionalGeneration,
            Qwen3_5VisionConfig,
        )
        from yobx.torch.in_transformers.builders import build_block_checkpoint, build_block_model

        config = Qwen3_5Config(
            text_config=_make_text_config().to_dict(),
            vision_config=Qwen3_5VisionConfig(
                depth=1, hidden_size=16, num_heads=2, intermediate_size=32, out_hidden_size=64
            ).to_dict(),
            architectures=[BLOCK_MODEL_QWEN3_5[1]],
        )
        model = _randomize(Qwen3_5ForConditionalGeneration(config).eval())
        prompt = torch.tensor([[1, 5, 9, 3, 7]])
        with torch.no_grad():
            expected = model(prompt).logits.numpy()
        feeds = {
            "input_ids": prompt.numpy(),
            "attention_mask": np.ones((1, 5), dtype=np.int64),
            "position_ids": np.arange(5, dtype=np.int64)[None],
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            model.save_pretrained(checkpoint)
            path = Path(directory) / "decoder.pipeline"
            build_block_checkpoint(checkpoint, path, contrib_ops=False)
            for proto in (
                build_block_model(model, contrib_ops=False).get_proto(),
                onnx.load(path, load_external_data=True).prefill,
            ):
                logits = self.run_model(proto, {**feeds, **self.empty_cache(proto, 1)})["logits"]
                np.testing.assert_allclose(logits, expected, atol=1e-4, rtol=1e-4)

    def test_greedy_generation(self):
        import torch
        from onnx_light.onnx_py._onnxpykernels import runtime
        from onnx_light.onnx.reference import ReferenceEvaluator
        from transformers import Qwen3_5ForCausalLM
        from yobx.torch import ExportOptions, to_onnx

        model = _randomize(Qwen3_5ForCausalLM(_make_text_config()).eval())
        prompt = torch.tensor([[5, 4, 5, 6], [0, 0, 7, 8]])
        mask = prompt.ne(0).to(torch.int64)
        expected = model.generate(
            prompt, attention_mask=mask, do_sample=False, max_new_tokens=5, pad_token_id=0
        )
        # The Scan path (opset < 27) cannot generate yet, xadupre/onnx-light#6356.
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.pipeline")
            to_onnx(
                model,
                export_options=ExportOptions(strategy="block", block_contrib_ops=False),
                filename=path,
                target_opset=29,
            )
            proto = onnx.load(path, load_external_data=True).prefill
            self.assertIn("LinearAttention", {node.op_type for node in proto.graph.node})
            feeds = {
                "input_ids": prompt.numpy(),
                "attention_mask": mask.numpy(),
                **self.empty_cache(proto, 2),
            }
            context = runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(29)))
            options = runtime.GenerationOptions()
            options.max_new_tokens = 5
            options.eos_token_ids = []
            pipeline_tokens = np.from_dlpack(
                runtime.LoadedRuntimePipeline(path, context).generate(context, feeds, options)
            )
        tokens = ReferenceEvaluator(proto).generate(feeds, max_new_tokens=5)
        np.testing.assert_array_equal(expected.numpy(), tokens)
        np.testing.assert_array_equal(expected.numpy(), pipeline_tokens)

    def test_int4_quantization_matches_dequantized_weights(self):
        import torch
        from transformers import Qwen3_5ForCausalLM
        from yobx.torch.in_transformers.builders import (
            build_block_model,
            dequantize_matmul_nbits,
            quantize_matmul_nbits,
        )

        model = _randomize(Qwen3_5ForCausalLM(_make_text_config()).eval())
        proto = build_block_model(model, quantization="int4", contrib_ops=False).get_proto()
        self.assertIn("MatMul4Bits", {f.name for f in proto.functions})
        reference = copy.deepcopy(model)
        prompt = torch.tensor([[1, 5, 9, 3]])
        with torch.no_grad():
            for module in reference.modules():
                if isinstance(module, torch.nn.Linear):
                    weight = module.weight.numpy()
                    packed, scales = quantize_matmul_nbits(weight, 4)
                    module.weight.copy_(
                        torch.from_numpy(
                            dequantize_matmul_nbits(packed, scales, 4, weight.shape[1])
                        )
                    )
            expected = reference(prompt).logits.numpy()
        feeds = {
            "input_ids": prompt.numpy(),
            "attention_mask": np.ones((1, 4), dtype=np.int64),
            "position_ids": np.arange(4, dtype=np.int64)[None],
            **self.empty_cache(proto, 1),
        }
        np.testing.assert_allclose(
            self.run_model(proto, feeds)["logits"], expected, atol=1e-4, rtol=1e-3
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
