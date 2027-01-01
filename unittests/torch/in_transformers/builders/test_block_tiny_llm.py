"""
Mirrors ``mbext/tests/fast/test_random_tiny_llm.py`` for the ``block`` strategy.

The standard ONNX model is evaluated with onnx-light. ``provider`` is the device holding the
PyTorch model, its weights and the reference outputs; onnx-light-cuda does not
implement the kernels the graph needs yet, so onnx-light runs it on CPU.
``onnx_light_cpu`` is never used: quantized models call the local function
replacing ``com.microsoft.MatMulNBits`` and run with onnx-light's own kernels.
"""

import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from onnx_light import onnx

from yobx.ext_test_case import (
    ExtTestCase,
    requires_cuda,
    requires_onnx_light,
    requires_onnxruntime,
    requires_transformers,
)

# Literal (Hub ID, architecture, coverage) tuples for the generated BlockBuilder docs.
BLOCK_MODEL_TINY_LLM = ("arnir0/Tiny-LLM", "LlamaForCausalLM", "Offline configuration fixture")
BLOCK_MODEL_QWEN3 = ("Qwen/Qwen3-0.6B", "Qwen3ForCausalLM", "Synthetic cached checkpoint export")

# Same tolerances as mbext; the reference is always the float32 PyTorch model.
ATOL = {"fp16": 3e-2, "bf16": 2e-2, "int8": 0.1, "int4": 0.35, "int2": 100.0}
RTOL = {"fp16": 10, "bf16": 10, "fp32": 1e-4, "int8": 10000, "int4": 10000, "int2": 10000}


def _init_llm_like_weights(model, seed=42):
    """Draws 2D weights from a truncated normal law, closer to a trained LLM."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim >= 2:
                torch.nn.init.trunc_normal_(
                    param, mean=0.0, std=0.02, a=-0.04, b=0.04, generator=generator
                )


def _make_config(num_hidden_layers=1):
    """Returns a configuration matching arnir0/Tiny-LLM (LlamaForCausalLM), offline."""
    from transformers import LlamaConfig

    return LlamaConfig(
        architectures=[BLOCK_MODEL_TINY_LLM[1]],
        bos_token_id=1,
        eos_token_id=2,
        hidden_act="silu",
        hidden_size=512,
        intermediate_size=1376,
        max_position_embeddings=2048,
        model_type="llama",
        num_attention_heads=8,
        num_hidden_layers=num_hidden_layers,
        num_key_value_heads=4,
        rms_norm_eps=1e-05,
        rope_theta=10000.0,
        vocab_size=32000,
    )


def _export_dtype(precision, provider):
    """Returns the activation dtype used by the exported model, as mbext does."""
    import torch

    if precision in ("fp16", "bf16"):
        return getattr(torch, {"fp16": "float16", "bf16": "bfloat16"}[precision])
    if precision.startswith("int") and provider == "cuda":
        return torch.float16
    return torch.float32


@requires_transformers("5.24")
@requires_onnx_light("0.2.14")
class TestBlockTinyLLM(ExtTestCase):
    report_info = dict(library="torch-block", options="contrib_ops=False")

    def test_block_builder_coverage_docs(self):
        from yobx.helpers._check_runpython import extract_runpython_blocks
        from yobx.torch.in_transformers.builders import BLOCK_BUILDERS, BLOCK_COMPONENT_BUILDERS

        root = Path(__file__).resolve().parents[4]
        page = root / "docs" / "coverage" / "torch" / "block_builder.rst"
        blocks = extract_runpython_blocks(str(page))
        self.assertEqual(len(blocks), 2)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(blocks[0]["code"], {"__WD__": str(page.parent)})
        architectures = output.getvalue().splitlines()
        self.assertEqual(
            [row.split("``")[1] for row in architectures],
            sorted(BLOCK_BUILDERS.keys() | BLOCK_COMPONENT_BUILDERS.keys()),
        )
        for row in architectures:
            name = row.split("``")[1]
            for component, cls in BLOCK_COMPONENT_BUILDERS.get(name, {}).items():
                self.assertIn(f"``{component}`` (:class:`{cls.__name__}", row)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(blocks[1]["code"], {"__WD__": str(page.parent)})
        for model_id, architecture, coverage in (BLOCK_MODEL_TINY_LLM, BLOCK_MODEL_QWEN3):
            rows = [row for row in output.getvalue().splitlines() if f"`{model_id} <" in row]
            self.assertEqual(len(rows), 1)
            self.assertIn(f"https://huggingface.co/{model_id}", rows[0])
            self.assertIn(f"(``{architecture}``): {coverage}", rows[0])

    def make_session(self, proto):
        """Returns an onnx-light evaluator."""
        from onnx_light.onnx.reference import ReferenceEvaluator

        return ReferenceEvaluator(proto)

    def export(self, model, precision, provider, filename=None, contrib_ops=False, opset=None):
        """Exports *model* with the block strategy for *precision*."""
        from yobx.torch import ExportOptions, to_onnx

        self.add_report_info(
            dtype=precision, provider=provider, options=dict(contrib_ops=contrib_ops)
        )
        exported = copy.deepcopy(model).to(_export_dtype(precision, provider))
        kwargs = {} if opset is None else {"target_opset": opset}
        return to_onnx(
            exported,
            export_options=ExportOptions(
                strategy="block",
                block_quantization=precision if precision.startswith("int") else None,
                block_contrib_ops=contrib_ops,
            ),
            filename=filename,
            **kwargs,
        )

    def empty_cache(self, config, batch, dtype):
        from yobx.torch.torch_helper import torch_dtype_to_onnx_dtype
        from yobx.helpers.onnx_helper import tensor_dtype_to_np_dtype

        np_dtype = tensor_dtype_to_np_dtype(torch_dtype_to_onnx_dtype(dtype))
        shape = (batch, config.num_key_value_heads, 0, config.head_dim)
        return {
            f"past_key_values.{i}.{kind}": np.zeros(shape, dtype=np_dtype)
            for i in range(config.num_hidden_layers)
            for kind in ("key", "value")
        }

    def test_block_checkpoint_reuses_safetensors_files(self):
        import torch
        from onnx_light.onnx import checker, numpy_helper
        from safetensors.torch import load_file
        from transformers import LlamaConfig, LlamaForCausalLM
        from yobx.torch.in_transformers.builders import build_block_checkpoint, build_block_model

        for tied, max_shard_size, dtype, quantization in (
            (True, "5GB", torch.float32, None),
            (False, "1KB", torch.float16, None),
            (False, "1KB", torch.float16, "int4"),
        ):
            with self.subTest(tied=tied, dtype=dtype), tempfile.TemporaryDirectory() as directory:
                config = LlamaConfig(
                    vocab_size=16,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    tie_word_embeddings=tied,
                )
                model = LlamaForCausalLM(config).eval()
                checkpoint = os.path.join(directory, "checkpoint")
                model.save_pretrained(checkpoint, max_shard_size=max_shard_size)
                self.assertEqual(
                    os.path.isfile(os.path.join(checkpoint, "model.safetensors.index.json")),
                    max_shard_size == "1KB",
                )
                path = os.path.join(directory, "decoder.pipeline")
                safetensors_locations = {
                    f"checkpoint/{name}"
                    for name in os.listdir(checkpoint)
                    if name.endswith(".safetensors")
                }
                build_block_checkpoint(
                    Path(checkpoint),
                    path,
                    quantization=quantization,
                    contrib_ops=False,
                    dtype=dtype,
                    external_threshold=32,
                )
                pipeline = onnx.load(path, load_external_data=False)
                self.assertIsInstance(pipeline, onnx.PipelineProto)
                self.assertEqual(
                    json.loads({p.key: p.value for p in pipeline.metadata_props}["config.json"]),
                    json.loads(model.config.to_json_string()),
                )
                self.assertEqual(sorted(os.listdir(directory))[:2], ["checkpoint", "config.json"])
                output = pipeline.prefill
                self.assertTrue(output.graph.persistent_bindings)
                external = [
                    t
                    for t in output.graph.initializer
                    if t.data_location == onnx.TensorProto.EXTERNAL
                ]
                self.assertTrue(external)
                loaded = onnx.load(path, load_external_data=True).prefill
                checker.check_model(loaded)
                if quantization is None:
                    self.assertFalse(os.path.exists(path + ".data"))
                    self.assertEqual(len(external), len(list(model.parameters())))
                    locations = {
                        entry.value
                        for t in external
                        for entry in t.external_data
                        if entry.key == "location"
                    }
                    self.assertEqual(locations, safetensors_locations)
                    external_embed = next(t for t in external if t.name == "embed_tokens.weight")
                    location = next(
                        entry.value
                        for entry in external_embed.external_data
                        if entry.key == "location"
                    )
                    original = load_file(os.path.join(directory, location))[
                        "model.embed_tokens.weight"
                    ]
                    loaded_embed = next(
                        t for t in loaded.graph.initializer if t.name == "embed_tokens.weight"
                    )
                    np.testing.assert_array_equal(
                        numpy_helper.to_array(loaded_embed), original.numpy()
                    )
                else:
                    self.assertGreater(os.path.getsize(path + ".data"), 0)
                expected = build_block_model(
                    LlamaForCausalLM.from_pretrained(checkpoint, dtype=dtype).eval(),
                    quantization=quantization,
                    contrib_ops=False,
                ).get_proto()
                feed = {
                    "input_ids": np.array([[1, 2]], dtype=np.int64),
                    "attention_mask": np.ones((1, 2), dtype=np.int64),
                    "position_ids": np.array([[0, 1]], dtype=np.int64),
                    **self.empty_cache(config, 1, dtype),
                }
                actual = self.make_session(loaded).run(None, feed)
                reference = self.make_session(expected).run(None, feed)
                for a, b in zip(actual, reference, strict=True):
                    np.testing.assert_array_equal(a, b)

    def test_qwen3_block_matches_pytorch(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from yobx.torch.in_transformers.builders import build_block_checkpoint, build_block_model

        config = Qwen3Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            tie_word_embeddings=True,
        )
        model = Qwen3ForCausalLM(config).eval()
        input_ids = torch.tensor([[1, 2, 3]])
        position_ids = torch.arange(3).unsqueeze(0)
        mask = torch.ones_like(input_ids)
        with torch.no_grad():
            expected = model(
                input_ids, attention_mask=mask, position_ids=position_ids, use_cache=True
            )
        feed = {
            "input_ids": input_ids.numpy(),
            "position_ids": position_ids.numpy(),
            "attention_mask": mask.numpy(),
            **self.empty_cache(config, 1, torch.float32),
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
                logits, key, value = self.make_session(proto).run(None, feed)
                np.testing.assert_allclose(logits, expected.logits.numpy(), atol=1e-5, rtol=1e-4)
                layer = expected.cache.layers[0]
                np.testing.assert_allclose(key, layer.keys.numpy(), atol=1e-5, rtol=1e-4)
                np.testing.assert_allclose(value, layer.values.numpy(), atol=1e-5, rtol=1e-4)

    def test_qwen2_block_matches_pytorch(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from yobx.torch.in_transformers.builders import build_block_checkpoint, build_block_model

        config = Qwen2Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        model = Qwen2ForCausalLM(config).eval()
        with torch.no_grad():
            for layer in model.model.layers:
                for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj):
                    proj.bias.copy_(torch.linspace(-0.5, 0.5, proj.bias.numel()))
                layer.self_attn.v_proj.bias.copy_(
                    torch.linspace(0.5, -0.5, layer.self_attn.v_proj.bias.numel())
                )
        input_ids = torch.tensor([[1, 2, 3]])
        position_ids = torch.arange(3).unsqueeze(0)
        mask = torch.ones_like(input_ids)
        with torch.no_grad():
            expected = model(
                input_ids, attention_mask=mask, position_ids=position_ids, use_cache=True
            )
        self.assertFalse(hasattr(config, "head_dim"))
        cache_config = copy.deepcopy(config)
        cache_config.head_dim = config.hidden_size // config.num_attention_heads
        feed = {
            "input_ids": input_ids.numpy(),
            "position_ids": position_ids.numpy(),
            "attention_mask": mask.numpy(),
            **self.empty_cache(cache_config, 1, torch.float32),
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
                logits, *present = self.make_session(proto).run(None, feed)
                np.testing.assert_allclose(logits, expected.logits.numpy(), atol=1e-5, rtol=1e-4)
                for i, layer in enumerate(expected.cache.layers):
                    np.testing.assert_allclose(
                        present[2 * i], layer.keys.numpy(), atol=1e-5, rtol=1e-4
                    )
                    np.testing.assert_allclose(
                        present[2 * i + 1], layer.values.numpy(), atol=1e-5, rtol=1e-4
                    )
            for opset, expected_ops in ((22, {"Softmax", "Tile"}), (23, {"Attention"})):
                with self.subTest(opset=opset):
                    proto = build_block_model(
                        model, target_opset=opset, contrib_ops=False
                    ).get_proto()
                    op_types = [node.op_type for node in proto.graph.node]
                    self.assertTrue(expected_ops.issubset(op_types), op_types)
                    if opset >= 23:
                        self.assertEqual(op_types.count("Attention"), config.num_hidden_layers)
                        self.assertNotIn("Softmax", op_types)
                        self.assertNotIn("Tile", op_types)
                    logits, *_ = self.make_session(proto).run(None, feed)
                    np.testing.assert_allclose(
                        logits, expected.logits.numpy(), atol=1e-5, rtol=1e-4
                    )

    def make_gqa_model(self, cls_name):
        """Returns a small Qwen2 or Qwen3 model with grouped key/value heads."""
        import torch
        import transformers

        config_cls = getattr(transformers, cls_name.replace("ForCausalLM", "Config"))
        extra = {"head_dim": 16} if cls_name == "Qwen3ForCausalLM" else {}
        config = config_cls(
            vocab_size=64,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=6,
            num_key_value_heads=2,
            max_position_embeddings=32,
            tie_word_embeddings=True,
            **extra,
        )
        torch.manual_seed(0)
        return getattr(transformers, cls_name)(config).eval()

    def test_qwen2_tiled_attention_fusion_and_diff(self):
        from onnx_light.onnx_core.optimization import (
            apply_rewritings_to_model,
            diff_models,
            optimize_model,
        )
        from yobx.torch.in_transformers.builders import build_block_model

        model = self.make_gqa_model("Qwen2ForCausalLM")
        # Build the opset-22 decomposition, then let the optimizer fuse it at
        # opset 23 rather than testing the block builder's direct Attention path.
        tiled = build_block_model(
            model, target_opset=22, contrib_ops=False, optimize=False
        ).get_proto()
        next(opset for opset in tiled.opset_import if not opset.domain).version = 23
        self.assertIn("Tile", {node.op_type for node in tiled.graph.node})
        fused = optimize_model(tiled)
        ops = [node.op_type for node in fused.graph.node]
        self.assertEqual(ops.count("Attention"), model.config.num_hidden_layers)
        self.assertNotIn("Tile", ops)
        self.assertNotIn("Softmax", ops)
        self.assertGreater(len(tiled.graph.value_info), 0)
        self.assertGreater(len(fused.graph.value_info), 0)
        replayed = apply_rewritings_to_model(tiled, diff_models(tiled, fused))
        feed = self.prefill_feed(model.config, np.float32)
        expected = self.make_session(tiled).run(None, feed)
        for proto in (fused, replayed):
            for got, want in zip(self.make_session(proto).run(None, feed), expected, strict=True):
                np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-4)

    def prefill_feed(self, config, dtype):
        """Returns the inputs of a five-token prefill with an empty cache."""
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        feed = {
            "input_ids": np.array([[1, 5, 9, 12, 7]], dtype=np.int64),
            "attention_mask": np.ones((1, 5), dtype=np.int64),
            "position_ids": np.arange(5, dtype=np.int64)[None],
        }
        for i in range(config.num_hidden_layers):
            for kind in ("key", "value"):
                feed[f"past_key_values.{i}.{kind}"] = np.zeros(
                    (1, config.num_key_value_heads, 0, head_dim), dtype=dtype
                )
        return feed

    @requires_onnxruntime()
    def test_contrib_ops_block_matches_pytorch(self):
        import onnxruntime
        import torch
        from yobx.torch.in_transformers.builders import build_block_model

        for cls_name in ("Qwen2ForCausalLM", "Qwen3ForCausalLM"):
            model = self.make_gqa_model(cls_name)
            input_ids = torch.tensor([[1, 5, 9, 12, 7]])
            with torch.no_grad():
                prefill = model(input_ids, use_cache=True)
                decode = model(torch.tensor([[3]]), cache=prefill.past_key_values)
            for dtype, atol in ((torch.float32, 1e-5), (torch.float16, 2e-3)):
                with self.subTest(model=cls_name, dtype=dtype):
                    exported = copy.deepcopy(model).to(dtype)
                    proto = build_block_model(exported, target_opset=23).get_proto()
                    self.assertEqual(
                        {n.op_type for n in proto.graph.node if n.domain == "com.microsoft"},
                        {
                            "GroupQueryAttention",
                            "RotaryEmbedding",
                            "SkipSimplifiedLayerNormalization",
                        },
                    )
                    session = onnxruntime.InferenceSession(
                        proto.SerializeToString(), providers=["CPUExecutionProvider"]
                    )
                    np_dtype = np.float32 if dtype == torch.float32 else np.float16
                    names = [o.name for o in session.get_outputs()]
                    results = dict(
                        zip(names, session.run(None, self.prefill_feed(model.config, np_dtype)))
                    )
                    feed = {
                        "input_ids": np.array([[3]], dtype=np.int64),
                        "attention_mask": np.ones((1, 6), dtype=np.int64),
                        "position_ids": np.array([[5]], dtype=np.int64),
                    }
                    for name in names[1:]:
                        feed[name.replace("present", "past_key_values")] = results[name]
                    for got, expected in (
                        (results["logits"], prefill.logits),
                        (session.run(["logits"], feed)[0], decode.logits),
                    ):
                        np.testing.assert_allclose(
                            got.astype(np.float32), expected.numpy(), atol=atol, rtol=1e-3
                        )

    @requires_onnxruntime()
    def test_contrib_ops_both_stores_rewriting(self):
        for architecture in ("Qwen2ForCausalLM", "Qwen3ForCausalLM"):
            with self.subTest(architecture=architecture):
                self.check_contrib_ops_both_rewriting(architecture)

    def check_contrib_ops_both_rewriting(self, architecture):
        import onnxruntime
        import torch
        from onnx_light.onnx_core.optimization import apply_rewritings_to_model
        from yobx._command_lines_export import _print_node_type_distribution
        from yobx.container import make_generation_evaluator
        from yobx.torch.in_transformers.builders import (
            CONTRIB_REWRITING,
            build_block_checkpoint,
            build_block_model,
        )

        model = self.make_gqa_model(architecture)
        feed = self.prefill_feed(model.config, np.float32)
        with torch.no_grad():
            prefill = model(torch.from_numpy(feed["input_ids"]), use_cache=True)
        expected = [prefill.logits.numpy()]
        for layer in prefill.past_key_values.layers:
            expected.extend([layer.keys.numpy(), layer.values.numpy()])
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            model.save_pretrained(checkpoint)
            for quantization in (None, "int4"):
                with self.subTest(quantization=quantization):
                    path = Path(directory) / f"decoder_{quantization}.pipeline"
                    build_block_checkpoint(
                        checkpoint,
                        path,
                        target_opset=23,
                        quantization=quantization,
                        contrib_ops="both",
                    )
                    standard = onnx.load(path, load_external_data=True).prefill
                    self.assertNotIn("com.microsoft", {n.domain for n in standard.graph.node})
                    contrib = apply_rewritings_to_model(
                        standard, standard.rewritings[CONTRIB_REWRITING]
                    )
                    self.assertIn("GroupQueryAttention", {n.op_type for n in contrib.graph.node})
                    # The standard model runs with onnx-light, the other one with onnxruntime.
                    standard_outputs = self.make_session(standard).run(None, feed)
                    got = onnxruntime.InferenceSession(
                        contrib.SerializeToString(), providers=["CPUExecutionProvider"]
                    ).run(None, feed)
                    np.testing.assert_allclose(got[0], standard_outputs[0], atol=1e-4, rtol=1e-3)
                    if quantization is None:
                        for outputs in (standard_outputs, got):
                            for actual, reference in zip(outputs, expected, strict=True):
                                np.testing.assert_allclose(
                                    actual, reference, atol=1e-5, rtol=1e-4
                                )
                    tokens = make_generation_evaluator(standard).generate(feed, max_new_tokens=3)
                    rewritten = make_generation_evaluator(standard, rewriting=CONTRIB_REWRITING)
                    np.testing.assert_array_equal(
                        rewritten.generate(feed, max_new_tokens=3), tokens
                    )
                    stdout = io.StringIO()
                    with contextlib.redirect_stdout(stdout):
                        _print_node_type_distribution(str(path))
                    self.assertIn("with rewriting 'com.microsoft'", stdout.getvalue())
                    self.assertIn("com.microsoft.GroupQueryAttention: 2", stdout.getvalue())
            # Every edit replaces one recorded call, the last one removes unused nodes.
            artifact = build_block_model(
                model,
                target_opset=23,
                contrib_ops="both",
                large_model=True,
                external_threshold=16,
                return_optimize_report=True,
            )
            self.assertGreater(artifact.report.extra["rewrites"], 0)
            plan = artifact.get_proto(include_weights=False).rewritings[CONTRIB_REWRITING]
            self.assertEqual(
                [str(edit.pattern_name) for edit in plan.rewrites],
                ["rms_norm"]
                + ["attention", "residual_rms_norm", "residual_rms_norm"]
                * model.config.num_hidden_layers
                + ["remove_unused"],
            )
        with self.assertRaisesRegex(ValueError, "contrib_ops must be"):
            build_block_model(model, contrib_ops="yes")

    def test_qwen2_block_rejects_sliding_window(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from yobx.torch.in_transformers.builders import build_block_model

        config = Qwen2Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            use_sliding_window=True,
            sliding_window=4,
            max_window_layers=1,
        )
        with self.assertRaisesRegex(NotImplementedError, "full attention"):
            build_block_model(Qwen2ForCausalLM(config).eval())

    def test_qwen3_06b_block_checkpoint_from_hub_cache(self):
        import subprocess
        import sys
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        config = Qwen3Config(
            architectures=[BLOCK_MODEL_QWEN3[1]],
            vocab_size=151936,
            hidden_size=1024,
            intermediate_size=3072,
            num_hidden_layers=28,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=40960,
            rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
            tie_word_embeddings=True,
        )
        with torch.device("meta"):
            model = Qwen3ForCausalLM(config)
        # A sparse Safetensors file represents the full zero-filled dummy checkpoint.
        header = {}
        end = 0
        for name, parameter in model.named_parameters():
            start, end = end, end + 2 * parameter.numel()
            header[name] = {
                "dtype": "BF16",
                "shape": list(parameter.shape),
                "data_offsets": [start, end],
            }
        header_bytes = json.dumps(header).encode("utf-8")
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model_id = BLOCK_MODEL_QWEN3[0]
            repo = base / ".yobx-checkpoints" / f"models--{model_id.replace('/', '--')}"
            revision = "a" * 40
            snapshot = repo / "snapshots" / revision
            snapshot.mkdir(parents=True)
            config.save_pretrained(snapshot)
            (repo / "refs").mkdir()
            (repo / "refs" / "main").write_text(revision, encoding="utf-8")
            weights = snapshot / "model-00001-of-00001.safetensors"
            (snapshot / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": end},
                        "weight_map": dict.fromkeys(header, weights.name),
                    }
                ),
                encoding="utf-8",
            )
            with weights.open("wb") as stream:
                stream.write(len(header_bytes).to_bytes(8, "little"))
                stream.write(header_bytes)
                stream.truncate(stream.tell() + end)
            path = base / "decoder.pipeline"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "yobx",
                    "export",
                    model_id,
                    "--format",
                    "transformers",
                    "--dtype",
                    "bfloat16",
                    "-o",
                    str(path),
                ],
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            proto = onnx.load(path, load_external_data=False).prefill
            external = [t for t in proto.graph.initializer if t.external_data]
            self.assertEqual(len(external), len(header))
            self.assertEqual(len(proto.graph.persistent_bindings), 2 * config.num_hidden_layers)
            locations = {
                e.value for t in external for e in t.external_data if e.key == "location"
            }
            self.assertEqual(locations, {weights.relative_to(base).as_posix()})
            self.assertFalse(path.with_name(path.name + ".data").exists())

    def test_block_checkpoint_rejects_references_outside_output_directory(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from yobx.torch.in_transformers.builders import build_block_checkpoint

        config = LlamaConfig(
            vocab_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = os.path.join(directory, "checkpoint")
            output = os.path.join(directory, "output")
            LlamaForCausalLM(config).save_pretrained(checkpoint)
            os.mkdir(output)
            with self.assertRaisesRegex(ValueError, "checkpoint directory or a common parent"):
                build_block_checkpoint(checkpoint, os.path.join(output, "decoder.pipeline"))
            self.assertEqual(os.listdir(output), [])

    def test_block_checkpoint_rejects_empty_safetensors_index(self):
        from transformers import LlamaConfig
        from transformers.utils import SAFE_WEIGHTS_INDEX_NAME
        from yobx.torch.in_transformers.builders import build_block_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            LlamaConfig().save_pretrained(checkpoint)
            (checkpoint / SAFE_WEIGHTS_INDEX_NAME).write_text(
                '{"metadata": {}, "weight_map": {}}', encoding="utf-8"
            )
            path = checkpoint / "decoder.pipeline"
            with self.assertRaisesRegex(
                FileNotFoundError, "No shards found for checkpoint index"
            ):
                build_block_checkpoint(checkpoint, path)
            self.assertFalse(path.exists())

    def test_block_checkpoint_rejects_outputs_overwriting_source_files(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, WEIGHTS_INDEX_NAME, WEIGHTS_NAME
        from yobx.torch.in_transformers.builders import build_block_checkpoint

        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=16,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
            )
        )
        for layout in ("safetensors", "pytorch", "sharded-pytorch"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as directory:
                checkpoint = Path(directory)
                quantization = None if layout == "safetensors" else "int4"
                if layout == "safetensors":
                    model.save_pretrained(checkpoint, max_shard_size="1KB")
                    outputs = (checkpoint / SAFE_WEIGHTS_INDEX_NAME,)
                else:
                    model.config.save_pretrained(checkpoint)
                    weights = model.state_dict()
                    if layout == "pytorch":
                        output = checkpoint / WEIGHTS_NAME
                        torch.save(weights, output)
                        outputs = (output,)
                    else:
                        output = checkpoint / "decoder.pipeline"
                        shard = output.with_name(output.name + ".data")
                        index = checkpoint / WEIGHTS_INDEX_NAME
                        torch.save(weights, shard)
                        index.write_text(
                            json.dumps(
                                {"metadata": {}, "weight_map": dict.fromkeys(weights, shard.name)}
                            ),
                            encoding="utf-8",
                        )
                        outputs = (index, shard, output)

                original = {path.name: path.read_bytes() for path in checkpoint.iterdir()}
                for output in outputs:
                    with self.subTest(output=output.name):
                        with self.assertRaisesRegex(
                            ValueError, "must not overwrite checkpoint|must end with .pipeline"
                        ):
                            build_block_checkpoint(checkpoint, output, quantization=quantization)
                        self.assertEqual(
                            {path.name: path.read_bytes() for path in checkpoint.iterdir()},
                            original,
                        )

    def test_invalid_checkpoint_keeps_previous_export(self):
        import torch
        from safetensors.torch import save_file
        from transformers import LlamaConfig, LlamaForCausalLM
        from yobx.torch.in_transformers.builders import build_block_checkpoint

        config = LlamaConfig(
            vocab_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=False,
        )
        weights = LlamaForCausalLM(config).state_dict()
        weights["model.norm.weight"] = torch.ones(3)
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            save_file(weights, os.path.join(directory, "model.safetensors"))
            path = os.path.join(directory, "decoder.pipeline")
            for name in (path, path + ".data"):
                with open(name, "wb") as stream:
                    stream.write(b"previous")
            with self.assertRaisesRegex(ValueError, "model.norm.weight.*shape"):
                build_block_checkpoint(directory, path, external_threshold=32)
            self.assertEqual(
                sorted(os.listdir(directory)),
                ["config.json", "decoder.pipeline", "decoder.pipeline.data", "model.safetensors"],
            )
            for name in (path, path + ".data"):
                with open(name, "rb") as stream:
                    self.assertEqual(stream.read(), b"previous")

    def test_external_weights_during_block_export(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from yobx.torch import ExportOptions, to_onnx

        config = LlamaConfig(
            vocab_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
        )
        model = LlamaForCausalLM(config).eval()
        feed = {
            "input_ids": np.array([[1, 2]], dtype=np.int64),
            "attention_mask": np.ones((1, 2), dtype=np.int64),
            "position_ids": np.array([[0, 1]], dtype=np.int64),
            **self.empty_cache(config, 1, torch.float32),
        }
        for quantization in (None, "int4"):
            with self.subTest(quantization=quantization), tempfile.TemporaryDirectory() as folder:
                options = ExportOptions(
                    strategy="block", block_quantization=quantization, block_contrib_ops=False
                )
                expected = self.make_session(
                    to_onnx(model, export_options=options).get_proto()
                ).run(None, feed)
                path = os.path.join(folder, "decoder.pipeline")
                artifact = to_onnx(
                    model,
                    export_options=options,
                    large_model=True,
                    external_threshold=64,
                    return_builder=True,
                    filename=path,
                )
                before_export = artifact.builder.initializers_dict
                weight = "layers.0.attn.q_proj." + (
                    "weight" if quantization is None else "weight_Q4G32"
                )
                for name in ("embed_tokens.weight", weight):
                    self.assertEqual(before_export[name].data_location, onnx.TensorProto.EXTERNAL)
                    self.assertFalse(before_export[name].raw_data)
                self.assertEqual(
                    before_export["norm.weight"].data_location, onnx.TensorProto.DEFAULT
                )
                self.assertTrue(os.path.isfile(path + ".data"))
                self.assertTrue(
                    onnx.load(path, load_external_data=False).prefill.graph.persistent_bindings
                )
                self.assertTrue(os.path.isfile(os.path.join(folder, "config.json")))
                for proto in (
                    artifact.get_proto(),
                    onnx.load(path, load_external_data=True).prefill,
                ):
                    actual = self.make_session(proto).run(None, feed)
                    self.assertEqual(len(expected), len(actual))
                    for a, b in zip(expected, actual):
                        np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)

    def common_fast_tiny_llm_random_weights(self, precision, provider):
        import torch

        config = _make_config()
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_config(config)
        torch.manual_seed(42)
        _init_llm_like_weights(model)
        model.eval().to(provider)
        atol = dict(ATOL, fp32=2e-3 if provider == "cuda" else 2e-4)[precision]
        rtol = RTOL[precision]

        artifact = self.export(model, precision, provider)
        sess = self.make_session(artifact.get_proto())
        seq_len = 5
        torch.manual_seed(0)
        input_ids = torch.randint(0, config.vocab_size, (1, seq_len)).to(provider)
        with self.subTest(step="prefill"):
            feed = {
                "input_ids": input_ids.cpu().numpy(),
                "attention_mask": np.ones((1, seq_len), dtype=np.int64),
                "position_ids": np.arange(seq_len, dtype=np.int64)[None],
                **self.empty_cache(config, 1, _export_dtype(precision, provider)),
            }
            results = dict(zip(sess.output_names, sess.run(None, feed)))
            with torch.no_grad():
                pt_prefill = model(input_ids)
            expected = pt_prefill.logits.detach().cpu().numpy()
            np.testing.assert_allclose(
                expected, results["logits"].astype(np.float32), atol=atol, rtol=1e-3
            )
        with self.subTest(step="decode"):
            next_token = int(np.argmax(results["logits"][0, -1, :]))
            feed = {
                "input_ids": np.array([[next_token]], dtype=np.int64),
                "attention_mask": np.ones((1, seq_len + 1), dtype=np.int64),
                "position_ids": np.array([[seq_len]], dtype=np.int64),
            }
            for i in range(config.num_hidden_layers):
                for kind in ("key", "value"):
                    feed[f"past_key_values.{i}.{kind}"] = results[f"present.{i}.{kind}"]
            logits = sess.run(["logits"], feed)[0]
            with torch.no_grad():
                pt_decode = model(
                    torch.tensor([[next_token]], device=provider),
                    cache=pt_prefill.past_key_values,
                )
            np.testing.assert_allclose(
                pt_decode.logits.detach().cpu().numpy(),
                logits.astype(np.float32),
                atol=atol,
                rtol=rtol,
            )

    def test_fast_discrepancy_tiny_llm_fp32_cpu(self):
        self.common_fast_tiny_llm_random_weights("fp32", "cpu")

    def test_fast_discrepancy_tiny_llm_fp16_cpu(self):
        self.common_fast_tiny_llm_random_weights("fp16", "cpu")

    def test_fast_discrepancy_tiny_llm_bf16_cpu(self):
        self.common_fast_tiny_llm_random_weights("bf16", "cpu")

    def test_fast_discrepancy_tiny_llm_int4_cpu(self):
        self.common_fast_tiny_llm_random_weights("int4", "cpu")

    def test_fast_discrepancy_tiny_llm_int8_cpu(self):
        self.common_fast_tiny_llm_random_weights("int8", "cpu")

    def test_fast_discrepancy_tiny_llm_int2_cpu(self):
        self.common_fast_tiny_llm_random_weights("int2", "cpu")

    @requires_cuda()
    def test_fast_discrepancy_tiny_llm_fp32_cuda(self):
        self.common_fast_tiny_llm_random_weights("fp32", "cuda")

    @requires_cuda()
    def test_fast_discrepancy_tiny_llm_fp16_cuda(self):
        self.common_fast_tiny_llm_random_weights("fp16", "cuda")

    @requires_cuda()
    def test_fast_discrepancy_tiny_llm_bf16_cuda(self):
        self.common_fast_tiny_llm_random_weights("bf16", "cuda")

    @requires_cuda()
    def test_fast_discrepancy_tiny_llm_int4_cuda(self):
        self.common_fast_tiny_llm_random_weights("int4", "cuda")

    @requires_cuda()
    def test_fast_discrepancy_tiny_llm_int8_cuda(self):
        self.common_fast_tiny_llm_random_weights("int8", "cuda")

    @requires_cuda()
    def test_fast_discrepancy_tiny_llm_int2_cuda(self):
        self.common_fast_tiny_llm_random_weights("int2", "cuda")

    def common_tiny_llm_greedy_generation(self, precision, provider):
        import torch
        from transformers import AutoModelForCausalLM

        config = _make_config()
        torch.manual_seed(42)
        model = AutoModelForCausalLM.from_config(config)
        model.eval().to(provider)
        max_new_tokens, prompt_len = 10, 5
        torch.manual_seed(0)
        prompt_ids = torch.randint(3, config.vocab_size, (1, prompt_len)).to(provider)
        # The reference runs in the exported dtype with eager attention, the graph
        # follows the same computation order and must produce the same tokens.
        reference = copy.deepcopy(model).to(_export_dtype(precision, provider))
        reference.config._attn_implementation = "eager"
        with torch.no_grad():
            pt_tokens = reference.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=config.eos_token_id,
            )[0].tolist()
        artifact = self.export(
            model,
            precision,
            provider,
            # Attention (opset >= 23) computes the scores in float32 and does not
            # reproduce eager bfloat16 rounding token for token.
            opset=22 if precision == "bf16" else None,
        )
        tokens = (
            self.make_session(artifact.get_proto())
            .generate(
                {
                    "input_ids": prompt_ids.cpu().numpy(),
                    **self.empty_cache(config, 1, _export_dtype(precision, provider)),
                },
                max_new_tokens=max_new_tokens,
                eos_token_ids=[config.eos_token_id],
            )[0]
            .tolist()
        )
        self.assertEqual(pt_tokens, tokens)

    def test_tiny_llm_fp32_cpu_greedy_generation(self):
        self.common_tiny_llm_greedy_generation("fp32", "cpu")

    def test_tiny_llm_fp16_cpu_greedy_generation(self):
        self.common_tiny_llm_greedy_generation("fp16", "cpu")

    @requires_cuda()
    def test_tiny_llm_fp32_cuda_greedy_generation(self):
        self.common_tiny_llm_greedy_generation("fp32", "cuda")

    @requires_cuda()
    def test_tiny_llm_fp16_cuda_greedy_generation(self):
        self.common_tiny_llm_greedy_generation("fp16", "cuda")

    @requires_cuda()
    def test_tiny_llm_bf16_cuda_greedy_generation(self):
        self.common_tiny_llm_greedy_generation("bf16", "cuda")

    def test_tiny_llm_fp32_cpu_onnx_light_generate(self):
        """Saves the model with external weights, reloads it and generates with a padded batch."""
        import torch
        from onnx_light.onnx_py._onnxpykernels import runtime
        from transformers import AutoModelForCausalLM

        config = _make_config(num_hidden_layers=2)
        torch.manual_seed(42)
        model = AutoModelForCausalLM.from_config(config).eval()
        prompt = torch.tensor([[5, 4, 5, 6], [0, 0, 7, 8]])
        mask = prompt.ne(0).to(torch.int64)
        feeds = {
            "input_ids": prompt.numpy(),
            "attention_mask": mask.numpy(),
            **self.empty_cache(config, 2, torch.float32),
        }
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.pipeline")
            self.export(model, "fp32", "cpu", filename=path)
            proto = onnx.load(path, load_external_data=True).prefill
            pipeline = onnx.load(path, load_external_data=False)
            self.assertEqual(list(pipeline.eos_token_ids), [config.eos_token_id])
            opset = {o.domain: o.version for o in pipeline.prefill.opset_import}[""]
            context = runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(opset)))
            options = runtime.GenerationOptions()
            options.max_new_tokens = 5
            options.eos_token_ids = []
            pipeline_tokens = np.from_dlpack(
                runtime.LoadedRuntimePipeline(path, context).generate(context, feeds, options)
            )
        onnx.checker.check_model(proto)
        self.assertEqual(len(proto.graph.persistent_bindings), 2 * config.num_hidden_layers)
        tokens = self.make_session(proto).generate(feeds, max_new_tokens=5)
        expected = model.generate(
            prompt, attention_mask=mask, do_sample=False, max_new_tokens=5, pad_token_id=0
        )
        np.testing.assert_array_equal(expected.numpy(), tokens)
        np.testing.assert_array_equal(expected.numpy(), pipeline_tokens)

    def test_quantized_linear_matches_dequantized_weights(self):
        """Checks quantized linears against a model using the dequantized weights."""
        import torch
        from transformers import AutoModelForCausalLM
        from yobx.torch.in_transformers.builders import (
            build_block_model,
            dequantize_weight,
            quantize_weight,
        )

        config = _make_config()
        config.vocab_size = 256
        torch.manual_seed(42)
        model = AutoModelForCausalLM.from_config(config).eval()
        _init_llm_like_weights(model)
        ids = torch.tensor([[1, 3, 5, 7]])
        for precision in ("int2", "int4", "int8", "fp8", "fp4"):
            with self.subTest(precision=precision):
                proto = build_block_model(
                    model,
                    target_opset=23,
                    quantization=precision,
                    block_size=16,
                    quantization_method="least_squares",
                    contrib_ops=False,
                ).get_proto()
                self.assertNotIn("com.microsoft", {node.domain for node in proto.graph.node})
                if precision.startswith("fp"):
                    self.assertIn("DequantizeLinear", {node.op_type for node in proto.graph.node})
                sess = self.make_session(proto)
                reference = copy.deepcopy(model)
                with torch.no_grad():
                    for module in reference.modules():
                        if isinstance(module, torch.nn.Linear):
                            weight = module.weight.numpy()
                            quantized, scales = quantize_weight(
                                weight, precision, 16, "least_squares"
                            )
                            module.weight.copy_(
                                torch.from_numpy(
                                    dequantize_weight(
                                        quantized, scales, precision, weight.shape[1], 16
                                    )
                                )
                            )
                    expected = reference(ids).logits.numpy()
                got = sess.run(
                    ["logits"],
                    {
                        "input_ids": ids.numpy(),
                        "attention_mask": np.ones((1, 4), dtype=np.int64),
                        "position_ids": np.arange(4, dtype=np.int64)[None],
                        **self.empty_cache(config, 1, torch.float32),
                    },
                )[0]
                np.testing.assert_allclose(expected, got, atol=1e-4, rtol=1e-3)

    def test_quantized_half_linear_preserves_small_weights(self):
        """Checks that packed weights are dequantized before rounding to half precision."""
        import torch
        from yobx.builder.onnxlight import OnnxLightGraphBuilder
        from yobx.torch.in_transformers.builders import BlockBuilder
        from yobx.torch.torch_helper import to_numpy, torch_dtype_to_onnx_dtype

        for dtype in (torch.float16, torch.bfloat16):
            for quantization in ("int2", "int4", "int8"):
                with self.subTest(dtype=dtype, quantization=quantization):
                    layer = torch.nn.Linear(17, 2, bias=False, dtype=dtype).eval()
                    with torch.no_grad():
                        layer.weight.fill_(2.0**-20)
                        layer.weight[1].neg_()
                    x = torch.ones((1, 17), dtype=dtype)
                    g = OnnxLightGraphBuilder(18)
                    block = BlockBuilder(g, layer, quantization=quantization, contrib_ops=False)
                    onnx_dtype = torch_dtype_to_onnx_dtype(dtype)
                    g.make_tensor_input("x", onnx_dtype, ("batch", 17))
                    y = block.linear("x", layer, "linear")
                    g.make_tensor_output(y, onnx_dtype, ("batch", 2))
                    (got,) = self.make_session(g.to_onnx().get_proto()).run(
                        None, {"x": to_numpy(x)}
                    )
                    expected = to_numpy(layer(x))
                    self.assertEqual(expected.dtype, got.dtype)
                    np.testing.assert_array_equal(expected, got)

    def test_quantized_tied_lm_head(self):
        """A tied lm_head is quantized like the other linear layers."""
        import torch
        from transformers import AutoModelForCausalLM

        config = _make_config()
        config.vocab_size = 256
        config.tie_word_embeddings = True
        torch.manual_seed(42)
        model = AutoModelForCausalLM.from_config(config).eval()
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        for contrib_ops, domain, op_type in (
            (False, "yobx.contrib", "MatMul4Bits"),
            (True, "com.microsoft", "MatMulNBits"),
        ):
            with self.subTest(contrib_ops=contrib_ops):
                proto = self.export(model, "int4", "cpu", contrib_ops=contrib_ops).get_proto()
                self.assertEqual(8, sum(node.op_type == op_type for node in proto.graph.node))
                producers = {output: node for node in proto.graph.node for output in node.output}
                node = producers["logits"]
                while node.op_type == "Identity":
                    node = producers[node.input[0]]
                self.assertEqual((domain, op_type), (node.domain, node.op_type))

    def test_quantized_build_without_cpu_kernels(self):
        """Builds a quantized model in a process where onnx_light_cpu is never imported."""
        import subprocess
        import sys

        script = (
            "import sys, torch\n"
            "from transformers import LlamaConfig, LlamaForCausalLM\n"
            "from yobx.torch.in_transformers.builders import build_block_model\n"
            "config = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=1,"
            " num_attention_heads=4, num_key_value_heads=2, vocab_size=64)\n"
            "model = LlamaForCausalLM(config).eval()\n"
            "for contrib_ops in (True, False):\n"
            "    proto = build_block_model(model, quantization='int4', contrib_ops=contrib_ops)"
            ".get_proto()\n"
            "    print(sum(n.op_type == 'MatMulNBits' for n in proto.graph.node),"
            " sum(n.op_type == 'MatMul4Bits' for n in proto.graph.node))\n"
            "assert 'onnx_light_cpu' not in sys.modules\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(result.stdout.split(), ["8", "0", "0", "8"])

    def test_quantize_weight_rejects_invalid_arguments(self):
        from yobx.torch.in_transformers.builders import quantize_weight

        weight = np.ones((2, 32), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "quantization"):
            quantize_weight(weight, "int3")
        with self.assertRaisesRegex(ValueError, "power of two"):
            quantize_weight(weight, "int4", block_size=24)
        with self.assertRaisesRegex(ValueError, "method"):
            quantize_weight(weight, "int4", method="unknown")

    def test_quantize_weight_function_rejects_low_opset(self):
        from yobx.torch.in_transformers.builders.quantization import make_quantize_weight_function

        for quantization, opset, expected in (("int4", 17, 18), ("fp8", 20, 21), ("fp4", 21, 23)):
            with (
                self.subTest(quantization=quantization),
                self.assertRaisesRegex(ValueError, f"opset >= {expected}"),
            ):
                make_quantize_weight_function(quantization, 32, opset)
        function = make_quantize_weight_function("fp4", 32, 23)
        self.assertEqual(function.opset_import[0].version, 23)

    def test_quantization_rewriting_matches_quantized_model(self):
        """Checks the float model rewritten into a quantized model."""
        import torch
        from onnx_light.onnx_core.optimization import apply_rewritings_to_model
        from onnx_light.onnx.numpy_helper import to_array
        from yobx.torch.in_transformers.builders import build_block_model

        model = self.make_gqa_model("Qwen3ForCausalLM")
        for precision in ("int4", "fp8"):
            with self.subTest(precision=precision):
                kwargs = dict(target_opset=23, quantization=precision, contrib_ops=False)
                direct = build_block_model(model, **kwargs).get_proto()
                proto = build_block_model(
                    model, quantization_rewriting=True, **kwargs
                ).get_proto()
                self.assertNotIn("MatMul4Bits", {node.op_type for node in proto.graph.node})
                rewriting = proto.rewritings[precision]
                self.assertGreater(
                    sum(len(local.added_initializers) for local in rewriting.rewrites), 0
                )
                self.assertGreater(
                    sum(len(local.initializer_calls) for local in rewriting.rewrites), 0
                )
                rewritten = apply_rewritings_to_model(proto, rewriting)
                expected = {
                    init.name: to_array(init)
                    for init in direct.graph.initializer
                    if "_Q4G" in init.name or "_FP8G" in init.name
                }
                got = {
                    init.name: to_array(init)
                    for init in rewritten.graph.initializer
                    if init.name in expected
                }
                self.assertGreater(len(expected), 0)
                self.assertEqual(set(expected), set(got))
                for name, value in expected.items():
                    np.testing.assert_array_equal(value, got[name])
                feeds = {
                    "input_ids": np.array([[1, 3, 5, 7]], dtype=np.int64),
                    "attention_mask": np.ones((1, 4), dtype=np.int64),
                    "position_ids": np.arange(4, dtype=np.int64)[None],
                    **self.empty_cache(model.config, 1, torch.float32),
                }
                np.testing.assert_allclose(
                    self.make_session(direct).run(["logits"], feeds)[0],
                    self.make_session(rewritten).run(["logits"], feeds)[0],
                    atol=1e-5,
                )

    def test_make_matmul_nbits_function_rejects_invalid_arguments(self):
        from yobx.torch.in_transformers.builders import make_matmul_nbits_function

        with self.assertRaisesRegex(ValueError, "2, 4 or 8 bits"):
            make_matmul_nbits_function(3)
        with self.assertRaisesRegex(ValueError, "opset >= 18"):
            make_matmul_nbits_function(4, opset=17)

    def _graph_state(self, nodes, outputs):
        from onnx_light.onnx import TensorProto, helper
        from yobx.torch.in_transformers.builders.versions import _GraphState

        graph = helper.make_graph(
            nodes,
            "g",
            [helper.make_tensor_value_info(n, TensorProto.FLOAT, [2]) for n in ("x", "r")],
            [helper.make_tensor_value_info(n, TensorProto.FLOAT, [2]) for n in outputs],
        )
        return _GraphState(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)]))

    def test_version_replacement_consumes_its_own_outputs(self):
        from onnx_light.onnx import RewritingProto, helper
        from yobx.torch.in_transformers.builders.versions import VersionedCall

        state = self._graph_state(
            [
                helper.make_node("Add", ["x", "r"], ["total"]),
                helper.make_node("Relu", ["total"], ["norm"]),
            ],
            ["total", "norm"],
        )
        state.replace(
            RewritingProto(),
            VersionedCall(None, (), {}, ["x", "r"], ["total", "norm"]),
            [
                helper.make_node("Add", ["x", "r"], ["total"]),
                helper.make_node("Sigmoid", ["total"], ["norm"]),
            ],
            [],
            "residual",
        )
        self.assertEqual([n.op_type for n in state.nodes], ["Add", "Sigmoid"])

    def test_version_replacement_keeps_graph_output_producers(self):
        from onnx_light.onnx import RewritingProto, helper
        from yobx.torch.in_transformers.builders.versions import VersionedCall

        state = self._graph_state(
            [helper.make_node("Relu", ["x"], ["a"]), helper.make_node("Neg", ["a"], ["y"])],
            ["a", "y"],
        )
        state.replace(
            RewritingProto(),
            VersionedCall(None, (), {}, ["x"], ["y"]),
            [helper.make_node("Abs", ["x"], ["y"])],
            [],
            "method",
        )
        self.assertEqual([n.op_type for n in state.nodes], ["Relu", "Abs"])

    def test_version_replacement_precedes_retained_consumers(self):
        from onnx_light.onnx import RewritingProto, helper
        from yobx.torch.in_transformers.builders.versions import VersionedCall

        state = self._graph_state(
            [
                helper.make_node("Add", ["x", "r"], ["total"]),
                helper.make_node("Neg", ["total"], ["aux"]),
                helper.make_node("Relu", ["total"], ["norm"]),
            ],
            ["aux", "norm"],
        )
        plan = RewritingProto()
        state.replace(
            plan,
            VersionedCall(None, (), {}, ["x", "r"], ["total", "norm"]),
            [
                helper.make_node("Sub", ["x", "r"], ["total"]),
                helper.make_node("Sigmoid", ["total"], ["norm"]),
            ],
            [],
            "residual",
        )
        self.assertEqual([n.op_type for n in state.nodes], ["Sub", "Neg", "Sigmoid"])
        self.assertEqual(list(plan.rewrites[0].added_nodes_positions), [0, 2])

    def test_version_replacement_recreates_output_used_by_retained_node(self):
        from onnx_light.onnx import RewritingProto, helper
        from yobx.torch.in_transformers.builders.versions import VersionedCall

        state = self._graph_state(
            [
                helper.make_node("Add", ["x", "r"], ["total"]),
                helper.make_node("Neg", ["total"], ["mid"]),
                helper.make_node("Relu", ["mid"], ["norm"]),
            ],
            ["mid", "norm"],
        )
        state.replace(
            RewritingProto(),
            VersionedCall(None, (), {}, ["x", "r"], ["total", "norm"]),
            [
                helper.make_node("Sub", ["x", "r"], ["total"]),
                helper.make_node("Sigmoid", ["total"], ["norm"]),
            ],
            [],
            "residual",
        )
        self.assertEqual([n.op_type for n in state.nodes], ["Sub", "Neg", "Sigmoid"])

    def test_remove_unused_keeps_initializer_graph_outputs(self):
        from onnx_light.onnx import RewritingProto, TensorProto, helper
        from yobx.torch.in_transformers.builders.versions import _GraphState

        graph = helper.make_graph(
            [helper.make_node("Relu", ["w"], ["y"])],
            "g",
            [],
            [helper.make_tensor_value_info(n, TensorProto.FLOAT, [2]) for n in ("w", "y")],
            [helper.make_tensor("w", TensorProto.FLOAT, [2], [1.0, 2.0])],
        )
        state = _GraphState(helper.make_model(graph))
        state.nodes = []
        state.graph_outputs = {"w"}
        plan = RewritingProto()
        state.remove_unused(plan)
        self.assertEqual(state.initializers, ["w"])
        self.assertEqual(len(plan.rewrites), 0)

    def test_versioned_call_inputs_exclude_created_outputs(self):
        from yobx.torch.in_transformers.builders.versions import VersionRecorder, versioned

        class Names:
            def __init__(self, names):
                self.names = set(names)

            def has_name(self, name):
                return name in self.names

        class Builder:
            target_version = None
            version_recorder = VersionRecorder(["v"])
            builder = Names({"x"})

            @versioned
            def method(self, x, name):
                self.builder.names.add(name)
                return name

            @method.version("v")
            def _method_v(self, x, name):
                return name

        Builder().method("x", name="y")
        call = Builder.version_recorder.calls[0]
        self.assertEqual(call.inputs, ["x"])
        self.assertEqual(call.outputs, ["y"])

    def test_unoptimized_block_stores_rewriting(self):
        from onnx_light.onnx_core.optimization import apply_rewritings_to_model
        from yobx.torch.in_transformers.builders import CONTRIB_REWRITING, build_block_model

        model = self.make_gqa_model("Qwen2ForCausalLM")
        artifact = build_block_model(model, target_opset=23, contrib_ops="both", optimize=False)
        standard = artifact.get_proto()
        contrib = apply_rewritings_to_model(standard, standard.rewritings[CONTRIB_REWRITING])
        self.assertIn("GroupQueryAttention", {node.op_type for node in contrib.graph.node})

    @requires_cuda()
    def test_contrib_ops_block_cuda_model(self):
        from yobx.torch.in_transformers.builders import build_block_model

        model = self.make_gqa_model("Qwen2ForCausalLM").to("cuda")
        proto = build_block_model(model, target_opset=23, contrib_ops="both").get_proto()
        self.assertIn("com.microsoft", proto.rewritings)

    def test_block_export_rejects_unsupported_model(self):
        import torch
        from yobx.torch import ExportOptions, to_onnx
        from yobx.torch.in_transformers.builders import build_block_model

        with self.assertRaisesRegex(NotImplementedError, "does not support Linear"):
            to_onnx(torch.nn.Linear(2, 2), export_options=ExportOptions(strategy="block"))
        from transformers import AutoModelForCausalLM

        config = _make_config()
        config.vocab_size = 64
        model = AutoModelForCausalLM.from_config(config).eval()
        with self.assertRaisesRegex(ValueError, "Unexpected quantization"):
            build_block_model(model, quantization="int3")


if __name__ == "__main__":
    unittest.main(verbosity=2)
