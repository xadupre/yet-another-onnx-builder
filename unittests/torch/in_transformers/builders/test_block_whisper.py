"""
Checks the ``block`` strategy on a tiny random
:class:`transformers.WhisperForConditionalGeneration`, evaluated with onnx-light.
"""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from onnx_light import onnx

from yobx.ext_test_case import ExtTestCase, requires_onnx_light, requires_transformers


def _make_model(dtype=None, tie_word_embeddings=True):
    import torch
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    config = WhisperConfig(
        architectures=["WhisperForConditionalGeneration"],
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
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        decoder_start_token_id=1,
        suppress_tokens=None,
        begin_suppress_tokens=None,
        tie_word_embeddings=tie_word_embeddings,
    )
    torch.manual_seed(42)
    model = WhisperForConditionalGeneration(config).eval()
    return model if dtype is None else model.to(dtype)


@requires_transformers("5.24")
@requires_onnx_light("0.2.14")
class TestBlockWhisper(ExtTestCase):
    def make_session(self, proto):
        from onnx_light.onnx.reference import ReferenceEvaluator

        return ReferenceEvaluator(proto)

    def export(self, model, component, quantization=None, target_opset=None):
        from yobx.torch import ExportOptions, to_onnx

        return to_onnx(
            model,
            target_opset=target_opset,
            export_options=ExportOptions(
                strategy="block",
                block_component=component,
                block_quantization=quantization,
                block_contrib_ops=quantization is None,
            ),
        ).get_proto()

    def run_encoder(self, model, features, quantization=None, target_opset=None):
        sess = self.make_session(self.export(model, "encoder", quantization, target_opset))
        return dict(zip(sess.output_names, sess.run(None, {"input_features": features})))

    def empty_cache(self, model, batch, np_dtype):
        config = model.config
        heads = config.decoder_attention_heads
        shape = (batch, heads, 0, config.d_model // heads)
        return {
            f"past_key_values.{i}.{kind}": np.zeros(shape, dtype=np_dtype)
            for i in range(config.decoder_layers)
            for kind in ("key", "value")
        }

    def common_forward(self, model, quantization, atol, rtol, target_opset=None):
        import torch

        np_dtype = {torch.float32: np.float32, torch.float16: np.float16}[model.dtype]
        config = model.config
        features = (
            np.random.default_rng(0)
            .standard_normal((2, config.num_mel_bins, 2 * config.max_source_positions))
            .astype(np_dtype)
        )
        encoded = self.run_encoder(model, features, quantization, target_opset)
        reference = copy.deepcopy(model).float()
        with torch.no_grad():
            expected = reference.model.encoder(torch.from_numpy(features).float())
        hidden = expected.last_hidden_state
        np.testing.assert_allclose(
            hidden.numpy(),
            encoded["encoder_hidden_states"].astype(np.float32),
            atol=atol,
            rtol=rtol,
        )
        for i, layer in enumerate(reference.model.decoder.layers):
            with torch.no_grad():
                key = layer.encoder_attn.k_proj(hidden).reshape(2, -1, 2, 16).transpose(1, 2)
            np.testing.assert_allclose(
                key.numpy(),
                encoded[f"cross_key_values.{i}.key"].astype(np.float32),
                atol=atol,
                rtol=rtol,
            )

        sess = self.make_session(self.export(model, "decoder", quantization, target_opset))
        cross = {k: v for k, v in encoded.items() if k.startswith("cross_key_values")}
        input_ids = np.array([[1, 5, 7], [1, 9, 11]], dtype=np.int64)
        feed = {
            "input_ids": input_ids,
            "attention_mask": np.ones((2, 3), dtype=np.int64),
            "position_ids": np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64),
            **self.empty_cache(model, 2, np_dtype),
            **cross,
        }
        results = dict(zip(sess.output_names, sess.run(None, feed)))
        with torch.no_grad():
            prefill = reference(
                encoder_outputs=(hidden,),
                decoder_input_ids=torch.from_numpy(input_ids),
                use_cache=True,
            )
        np.testing.assert_allclose(
            prefill.logits.numpy(), results["logits"].astype(np.float32), atol=atol, rtol=rtol
        )
        feed = {
            "input_ids": np.array([[13], [17]], dtype=np.int64),
            "attention_mask": np.ones((2, 4), dtype=np.int64),
            "position_ids": np.array([[3], [3]], dtype=np.int64),
            **{
                f"past_key_values.{i}.{kind}": results[f"present.{i}.{kind}"]
                for i in range(config.decoder_layers)
                for kind in ("key", "value")
            },
            **cross,
        }
        (logits,) = sess.run(["logits"], feed)
        with torch.no_grad():
            decode = reference(
                encoder_outputs=(hidden,),
                decoder_input_ids=torch.tensor([[13], [17]]),
                cache=prefill.past_key_values,
            )
        np.testing.assert_allclose(
            decode.logits.numpy(), logits.astype(np.float32), atol=atol, rtol=rtol
        )

    def test_whisper_fp32(self):
        import torch

        self.common_forward(_make_model(torch.float32), None, atol=1e-4, rtol=1e-3)

    def test_whisper_fp16(self):
        import torch

        self.common_forward(_make_model(torch.float16), None, atol=2e-2, rtol=1e-1)

    def test_whisper_gelu_erf_opset18(self):
        import torch

        for component in ("encoder", "decoder"):
            with self.subTest(component=component):
                proto = self.export(_make_model(torch.float32), component, target_opset=18)
                op_types = {node.op_type for node in proto.graph.node}
                self.assertIn("Erf", op_types)
                self.assertNotIn("Gelu", op_types)

    def test_whisper_fp32_opset18(self):
        import torch

        self.common_forward(
            _make_model(torch.float32), None, atol=1e-4, rtol=1e-3, target_opset=18
        )

    def test_whisper_fp16_opset18(self):
        import torch

        self.common_forward(
            _make_model(torch.float16), None, atol=2e-2, rtol=1e-1, target_opset=18
        )

    def test_whisper_int8(self):
        import torch

        self.common_forward(_make_model(torch.float32), "int8", atol=5e-2, rtol=1e-1)

    def test_whisper_untied_proj_out(self):
        import torch

        model = _make_model(tie_word_embeddings=False)
        self.assertIsNot(model.proj_out.weight, model.model.decoder.embed_tokens.weight)
        proto = self.export(model, "decoder")
        self.assertIn("proj_out.weight", {init.name for init in proto.graph.initializer})
        with torch.no_grad():
            model.proj_out.weight.mul_(2)
        self.common_forward(model, None, atol=1e-4, rtol=1e-3)

    def transformers_generate(self, model, features, prompt, max_new_tokens, eos_token_ids=None):
        import torch
        from transformers import GenerationConfig
        from transformers.generation import GenerationMixin

        with torch.no_grad():
            return GenerationMixin.generate(
                model,
                encoder_outputs=model.model.encoder(torch.from_numpy(features)),
                decoder_input_ids=torch.from_numpy(prompt),
                generation_config=GenerationConfig(
                    decoder_start_token_id=1,
                    bos_token_id=1,
                    pad_token_id=0,
                    eos_token_id=eos_token_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                ),
            ).numpy()

    def whisper_feeds(self, model, batch=2):
        config = model.config
        features = (
            np.random.default_rng(1)
            .standard_normal((batch, config.num_mel_bins, 2 * config.max_source_positions))
            .astype(np.float32)
        )
        prompt = np.array([[1, 3, 4], [1, 5, 6]][:batch], dtype=np.int64)
        return {
            "input_ids": prompt,
            "input_features": features,
            **self.empty_cache(model, batch, np.float32),
        }

    def test_whisper_onnx_light_generate(self):
        """Generates a batch with the native pipeline runtime and the reference evaluator."""
        from onnx_light.onnx_py._onnxpykernels import runtime
        from yobx.container import ExportArtifact
        from yobx.torch.in_transformers.builders import build_block_model

        model = _make_model()
        config = model.config
        feeds = self.whisper_feeds(model)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "whisper.pipeline"
            build_block_model(
                model, contrib_ops=False, large_model=True, external_threshold=16, filename=path
            )
            unloaded = ExportArtifact.load(path, load_large_initializers=False).get_pipeline(
                include_weights=False
            )
            for stage in (unloaded.encoder, unloaded.prefill):
                self.assertTrue(any(t.external_data for t in stage.graph.initializer))
            pipeline = ExportArtifact.load(path).get_pipeline()
            self.assertTrue(pipeline.HasField("encoder"))
            self.assertEqual(list(pipeline.eos_token_ids), [config.eos_token_id])
            self.assertEqual(
                len(pipeline.prefill.graph.persistent_bindings), 2 * config.decoder_layers
            )
            self.assertEqual(
                {p.name for p in path.parent.iterdir() if p.suffix == ".onnx"}, set()
            )
            for stage in (pipeline.encoder, pipeline.prefill):
                self.assertFalse(any(t.external_data for t in stage.graph.initializer))
            context = runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(18)))
            options = runtime.GenerationOptions()
            options.max_new_tokens = 6
            options.eos_token_ids = []
            tokens = np.from_dlpack(
                runtime.LoadedRuntimePipeline(str(path), context).generate(
                    context, feeds, options
                )
            )
            artifact = build_block_model(model, contrib_ops=False)
            encoder = artifact.pipeline.encoder.get_proto()
            encoder.graph.output[1].type.tensor_type.elem_type = onnx.TensorProto.INT64
            invalid = Path(folder) / "invalid.pipeline"
            with self.assertRaisesRegex(ValueError, "encoder"):
                artifact.save(invalid)
            self.assertFalse(invalid.exists())
        python_tokens = self.make_session(pipeline.prefill).generate(
            feeds, max_new_tokens=6, encoder=self.make_session(pipeline.encoder)
        )
        expected = self.transformers_generate(
            model, feeds["input_features"], feeds["input_ids"], 6
        )
        self.assertEqual(expected.shape, (2, 9))
        np.testing.assert_array_equal(expected, tokens)
        np.testing.assert_array_equal(expected, python_tokens)

    def test_whisper_onnx_light_generate_stops_at_eos(self):
        """Stops when every row emitted an end-of-sequence token and pads finished rows."""
        from yobx.torch.in_transformers.builders import build_block_model

        model = _make_model()
        feeds = self.whisper_feeds(model)
        pipeline = build_block_model(model, contrib_ops=False).get_pipeline()
        encoder = self.make_session(pipeline.encoder)
        sess = self.make_session(pipeline.prefill)
        free = sess.generate(feeds, max_new_tokens=6, encoder=encoder)
        # The first row ends at its first token, the second one later.
        eos = [int(free[0, 3]), int(free[1, -1])]
        self.assertNotIn(eos[1], free[1, 3:6].tolist())
        tokens = sess.generate(
            feeds, max_new_tokens=6, encoder=encoder, eos_token_ids=eos, pad_token_id=0
        )
        expected = self.transformers_generate(
            model, feeds["input_features"], feeds["input_ids"], 6, eos
        )
        self.assertGreater(expected.shape[1], 5)
        self.assertEqual(expected[0, 4:].tolist(), [0] * (expected.shape[1] - 4))
        np.testing.assert_array_equal(expected, tokens)

    def test_whisper_quantization_rewriting(self):
        """Applies the quantization rewritings of both stages of a saved pipeline."""
        from onnx_light.onnx.numpy_helper import to_array
        from onnx_light.onnx_core.optimization import apply_rewritings_to_model
        from yobx.container import ExportArtifact
        from yobx.torch.in_transformers.builders import build_block_model

        model = _make_model()
        direct = build_block_model(model, quantization="int4", contrib_ops=False).get_pipeline()
        config = model.config
        features = (
            np.random.default_rng(1)
            .standard_normal((1, config.num_mel_bins, 2 * config.max_source_positions))
            .astype(np.float32)
        )
        for large_model in (False, True):
            with self.subTest(large_model=large_model), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "whisper.pipeline"
                build_block_model(
                    model,
                    quantization="int4",
                    quantization_rewriting=True,
                    contrib_ops=False,
                    large_model=large_model,
                    external_threshold=16,
                    filename=path,
                )
                pipeline = ExportArtifact.load(path).get_pipeline()
                for stage in ("encoder", "prefill"):
                    expected = getattr(direct, stage)
                    rewritten = apply_rewritings_to_model(
                        getattr(pipeline, stage), getattr(pipeline, stage).rewritings["int4"]
                    )
                    weights = {
                        str(i.name): to_array(i)
                        for i in expected.graph.initializer
                        if "_Q4G" in str(i.name)
                    }
                    got = {
                        str(i.name): to_array(i)
                        for i in rewritten.graph.initializer
                        if "_Q4G" in str(i.name)
                    }
                    self.assertGreater(len(weights), 0)
                    self.assertEqual(set(weights), set(got))
                    for name, value in weights.items():
                        np.testing.assert_array_equal(value, got[name])
                    if stage == "encoder":
                        self.assertTrue(all(n.startswith("encoder/") for n in weights))
                        inputs = {"input_features": features}
                        np.testing.assert_array_equal(
                            self.make_session(expected).run(None, inputs)[0],
                            self.make_session(rewritten).run(None, inputs)[0],
                        )

    def test_whisper_fp4_external_weights(self):
        """Packs two FP4 codes per byte in the external weights."""
        from onnx_light.onnx.numpy_helper import to_array
        from yobx.container import ExportArtifact
        from yobx.torch.in_transformers.builders import build_block_model

        model = _make_model()
        kwargs = dict(target_opset=23, quantization="fp4", contrib_ops=False)
        direct = build_block_model(model, **kwargs).get_pipeline()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "whisper.pipeline"
            build_block_model(
                model, large_model=True, external_threshold=16, filename=path, **kwargs
            )
            unloaded = ExportArtifact.load(path, load_large_initializers=False).get_pipeline(
                include_weights=False
            )
            pipeline = ExportArtifact.load(path).get_pipeline()
        for stage in ("encoder", "prefill"):
            external = {
                str(i.name)
                for i in getattr(unloaded, stage).graph.initializer
                if i.data_type == onnx.TensorProto.FLOAT4E2M1 and i.external_data
            }
            self.assertGreater(len(external), 0)
            expected = {str(i.name): i for i in getattr(direct, stage).graph.initializer}
            for init in getattr(pipeline, stage).graph.initializer:
                if str(init.name) in external:
                    np.testing.assert_array_equal(
                        to_array(expected[str(init.name)]).astype(np.float32),
                        to_array(init).astype(np.float32),
                    )

    def test_whisper_short_audio(self):
        """The encoder accepts fewer frames than the 30 seconds transformers requires."""
        import torch
        from transformers import WhisperForConditionalGeneration

        model = _make_model()
        config = model.config
        frames = 10
        features = (
            np.random.default_rng(2)
            .standard_normal((1, config.num_mel_bins, frames))
            .astype(np.float32)
        )
        encoded = self.run_encoder(model, features)
        self.assertEqual(encoded["encoder_hidden_states"].shape, (1, frames // 2, config.d_model))
        self.assertEqual(
            encoded["cross_key_values.0.key"].shape,
            (1, config.decoder_attention_heads, frames // 2, 16),
        )
        short_config = copy.deepcopy(config)
        short_config.max_source_positions = frames // 2
        short = WhisperForConditionalGeneration(short_config).eval()
        weights = model.state_dict()
        name = "model.encoder.embed_positions.weight"
        weights[name] = weights[name][: frames // 2]
        short.load_state_dict(weights)
        with torch.no_grad():
            hidden = short.model.encoder(torch.from_numpy(features)).last_hidden_state
        np.testing.assert_allclose(
            hidden.numpy(), encoded["encoder_hidden_states"], atol=1e-4, rtol=1e-3
        )

        sess = self.make_session(self.export(model, "decoder"))
        input_ids = np.array([[1, 5, 7]], dtype=np.int64)
        (logits,) = sess.run(
            ["logits"],
            {
                "input_ids": input_ids,
                "attention_mask": np.ones((1, 3), dtype=np.int64),
                "position_ids": np.arange(3, dtype=np.int64)[None],
                **self.empty_cache(model, 1, np.float32),
                **{k: v for k, v in encoded.items() if k.startswith("cross_key_values")},
            },
        )
        with torch.no_grad():
            expected = model(
                encoder_outputs=(hidden,), decoder_input_ids=torch.from_numpy(input_ids)
            ).logits
        np.testing.assert_allclose(expected.numpy(), logits, atol=1e-4, rtol=1e-3)

    def test_whisper_rejects_unknown_component(self):
        from yobx.torch.in_transformers.builders import build_block_model

        model = _make_model()
        with self.assertRaisesRegex(ValueError, "requires a component in"):
            build_block_model(model, component="audio")

    def test_block_component_requires_block_strategy(self):
        from yobx.torch import ExportOptions

        with self.assertRaisesRegex(ValueError, "requires strategy='block'"):
            ExportOptions(block_component="encoder")

    def test_llama_rejects_component(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from yobx.torch.in_transformers.builders import build_block_model

        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=16,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
            )
        ).eval()
        with self.assertRaisesRegex(ValueError, "builds a single graph"):
            build_block_model(model, component="decoder")


if __name__ == "__main__":
    unittest.main(verbosity=2)
