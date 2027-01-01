"""
Checks the ``block`` strategy on a tiny random
:class:`transformers.Gemma3ForConditionalGeneration`, evaluated with onnx-light.
"""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from yobx.ext_test_case import ExtTestCase, requires_onnx_light, requires_transformers

# Outside the vocabulary: transformers and the decoder gather token 0 instead.
IMAGE_TOKEN = 100
BOI_TOKEN = 93
EOI_TOKEN = 94


def _make_model(
    dtype=None, tie_word_embeddings=True, final_logit_softcapping=None, image_token=IMAGE_TOKEN
):
    import torch
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration

    config = Gemma3Config(
        text_config=dict(
            vocab_size=96,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            query_pre_attn_scalar=16,
            sliding_window=4,
            layer_types=["sliding_attention", "sliding_attention", "full_attention"],
            max_position_embeddings=64,
            final_logit_softcapping=final_logit_softcapping,
        ),
        vision_config=dict(
            model_type="siglip_vision_model",
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            image_size=16,
            patch_size=4,
            num_channels=3,
        ),
        mm_tokens_per_image=4,
        boi_token_index=BOI_TOKEN,
        eoi_token_index=EOI_TOKEN,
        image_token_index=image_token,
        tie_word_embeddings=tie_word_embeddings,
    )
    torch.manual_seed(42)
    model = Gemma3ForConditionalGeneration(config).eval()
    with torch.no_grad():
        # Norms and the projection are initialized to zero, random values check them.
        for name, param in model.named_parameters():
            if "norm" in name or "projection" in name:
                param.normal_(0, 0.2)
    return model if dtype is None else model.to(dtype)


def _prompt(image_token=IMAGE_TOKEN):
    """Returns two prompts, each with one image of four tokens."""
    image = [BOI_TOKEN] + [image_token] * 4 + [EOI_TOKEN]
    return np.array([[2, 5, *image, 7, 8, 9], [2, *image, 11, 12, 13, 14]], dtype=np.int64)


@requires_transformers("5.24")
@requires_onnx_light("0.2.14")
class TestBlockGemma3(ExtTestCase):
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

    def empty_cache(self, model, batch, np_dtype):
        config = model.config.text_config
        shape = (batch, config.num_key_value_heads, 0, config.head_dim)
        return {
            f"past_key_values.{i}.{kind}": np.zeros(shape, dtype=np_dtype)
            for i in range(config.num_hidden_layers)
            for kind in ("key", "value")
        }

    def common_forward(self, model, quantization, atol, rtol, target_opset=None):
        import ml_dtypes
        import torch

        np_dtype = {
            torch.float32: np.float32,
            torch.float16: np.float16,
            torch.bfloat16: ml_dtypes.bfloat16,
        }[model.dtype]
        config = model.config
        size = config.vision_config.image_size
        pixels = np.random.default_rng(0).standard_normal((2, 3, size, size)).astype(np_dtype)
        sess = self.make_session(self.export(model, "vision", quantization, target_opset))
        (features,) = sess.run(None, {"pixel_values": pixels})
        self.assertEqual(features.shape, (2, config.mm_tokens_per_image, 32))
        reference = copy.deepcopy(model).float()
        with torch.no_grad():
            expected = reference.model.get_image_features(
                torch.from_numpy(pixels.astype(np.float32))
            )
        np.testing.assert_allclose(
            expected.pooler_output.numpy(), features.astype(np.float32), atol=atol, rtol=rtol
        )

        sess = self.make_session(self.export(model, "decoder", quantization, target_opset))
        image_token = config.image_token_id
        input_ids = _prompt(image_token)
        length = input_ids.shape[1]
        feed = {
            "input_ids": input_ids,
            "attention_mask": np.ones((2, length), dtype=np.int64),
            "position_ids": np.tile(np.arange(length, dtype=np.int64), (2, 1)),
            "image_features": features,
            **self.empty_cache(model, 2, np_dtype),
        }
        results = dict(zip(sess.output_names, sess.run(None, feed)))
        with torch.no_grad():
            prefill = reference(
                input_ids=torch.from_numpy(input_ids),
                pixel_values=torch.from_numpy(pixels.astype(np.float32)),
                token_type_ids=torch.from_numpy((input_ids == image_token).astype(np.int64)),
                use_cache=True,
            )
        np.testing.assert_allclose(
            prefill.logits.numpy(), results["logits"].astype(np.float32), atol=atol, rtol=rtol
        )
        cache = prefill.past_key_values
        # Decodes beyond the sliding window, image_features stays the same.
        for step in range(5):
            total = length + step + 1
            new_ids = np.array([[20 + step], [30 + step]], dtype=np.int64)
            feed = {
                "input_ids": new_ids,
                "attention_mask": np.ones((2, total), dtype=np.int64),
                "position_ids": np.full((2, 1), total - 1, dtype=np.int64),
                "image_features": features,
                **{
                    name.replace("present", "past_key_values"): value
                    for name, value in results.items()
                    if name.startswith("present")
                },
            }
            results = dict(zip(sess.output_names, sess.run(None, feed)))
            with torch.no_grad():
                decode = reference(
                    input_ids=torch.from_numpy(new_ids),
                    attention_mask=torch.ones((2, total), dtype=torch.int64),
                    cache=cache,
                    use_cache=True,
                )
            cache = decode.past_key_values
            np.testing.assert_allclose(
                decode.logits.numpy(), results["logits"].astype(np.float32), atol=atol, rtol=rtol
            )

    def test_gemma3_fp32(self):
        import torch

        self.common_forward(_make_model(torch.float32), None, atol=1e-4, rtol=1e-3)

    def test_gemma3_fp32_opset18(self):
        import torch

        model = _make_model(torch.float32)
        for component in ("vision", "decoder"):
            with self.subTest(component=component):
                op_types = {
                    node.op_type for node in self.export(model, component, None, 18).graph.node
                }
                self.assertIn("Tanh", op_types)
                self.assertNotIn("Gelu", op_types)
        self.common_forward(model, None, atol=1e-4, rtol=1e-3, target_opset=18)

    def test_gemma3_fp16(self):
        import torch

        self.common_forward(_make_model(torch.float16), None, atol=2e-2, rtol=1e-1)

    def test_gemma3_bf16_opset22(self):
        import torch

        self.common_forward(
            _make_model(torch.bfloat16), None, atol=5e-2, rtol=1e-1, target_opset=22
        )

    def test_gemma3_bf16_vision_requires_opset22(self):
        import torch

        with self.assertRaisesRegex(NotImplementedError, "opset 22"):
            self.export(_make_model(torch.bfloat16), "vision", target_opset=18)

    def test_gemma3_image_token_in_vocabulary(self):
        """Real checkpoints use an image token inside the vocabulary."""
        self.common_forward(_make_model(image_token=95), None, atol=1e-4, rtol=1e-3)

    def test_gemma3_int8(self):
        import torch

        self.common_forward(_make_model(torch.float32), "int8", atol=5e-2, rtol=1e-1)

    def test_gemma3_untied_lm_head(self):
        import torch

        model = _make_model(tie_word_embeddings=False)
        self.assertIsNot(model.lm_head.weight, model.model.language_model.embed_tokens.weight)
        proto = self.export(model, "decoder")
        self.assertIn("lm_head.weight", {init.name for init in proto.graph.initializer})
        with torch.no_grad():
            model.lm_head.weight.mul_(2)
        self.common_forward(model, None, atol=1e-4, rtol=1e-3)

    def test_gemma3_ignores_final_logit_softcapping(self):
        """Gemma3ForConditionalGeneration returns the raw lm_head logits."""
        model = _make_model(final_logit_softcapping=0.5)
        self.assertNotIn(
            "Tanh", {node.op_type for node in self.export(model, "decoder").graph.node}
        )
        self.common_forward(model, None, atol=1e-4, rtol=1e-3)

    def test_gemma3_image_attention_is_bidirectional(self):
        """Image tokens attend to the next tokens of the same image."""
        import torch

        model = _make_model()
        size = model.config.vision_config.image_size
        pixels = np.random.default_rng(1).standard_normal((1, 3, size, size)).astype(np.float32)
        (features,) = self.make_session(self.export(model, "vision")).run(
            None, {"pixel_values": pixels}
        )
        input_ids = _prompt()[:1]
        length = input_ids.shape[1]
        (logits,) = self.make_session(self.export(model, "decoder")).run(
            ["logits"],
            {
                "input_ids": input_ids,
                "attention_mask": np.ones((1, length), dtype=np.int64),
                "position_ids": np.arange(length, dtype=np.int64)[None],
                "image_features": features,
                **self.empty_cache(model, 1, np.float32),
            },
        )
        with torch.no_grad():
            causal = model(
                input_ids=torch.from_numpy(input_ids), pixel_values=torch.from_numpy(pixels)
            ).logits.numpy()
        first_image = int(np.argmax(input_ids[0] == IMAGE_TOKEN))
        self.assertGreater(np.abs(causal[0, first_image] - logits[0, first_image]).max(), 1e-4)

    def transformers_generate(self, model, prompt, pixels, max_new_tokens, eos_token_ids=None):
        import torch
        from transformers import GenerationConfig

        with torch.no_grad():
            return model.generate(
                input_ids=torch.from_numpy(prompt),
                pixel_values=torch.from_numpy(pixels),
                token_type_ids=torch.from_numpy((prompt == IMAGE_TOKEN).astype(np.int64)),
                attention_mask=torch.ones(prompt.shape, dtype=torch.int64),
                generation_config=GenerationConfig(
                    bos_token_id=2,
                    pad_token_id=0,
                    eos_token_id=eos_token_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                ),
            ).numpy()

    def gemma3_feeds(self, model):
        size = model.config.vision_config.image_size
        pixels = np.random.default_rng(2).standard_normal((2, 3, size, size)).astype(np.float32)
        return {
            "input_ids": _prompt(),
            "pixel_values": pixels,
            **self.empty_cache(model, 2, np.float32),
        }

    def test_gemma3_onnx_light_generate(self):
        """Generates a batch with the native pipeline runtime and the reference evaluator."""
        from onnx_light.onnx_py._onnxpykernels import runtime
        from yobx.container import ExportArtifact
        from yobx.torch import ExportOptions, to_onnx

        model = _make_model()
        layers = model.config.text_config.num_hidden_layers
        feeds = self.gemma3_feeds(model)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gemma3.pipeline"
            to_onnx(
                model,
                filename=path,
                large_model=True,
                external_threshold=16,
                export_options=ExportOptions(strategy="block", block_contrib_ops=False),
            )
            unloaded = ExportArtifact.load(path, load_large_initializers=False).get_pipeline(
                include_weights=False
            )
            for stage in (unloaded.encoder, unloaded.prefill):
                self.assertTrue(any(t.external_data for t in stage.graph.initializer))
            pipeline = ExportArtifact.load(path).get_pipeline()
            opset = {o.domain: o.version for o in pipeline.prefill.opset_import}[""]
            context = runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(opset)))
            options = runtime.GenerationOptions()
            options.max_new_tokens = 6
            options.eos_token_ids = []
            tokens = np.from_dlpack(
                runtime.LoadedRuntimePipeline(str(path), context).generate(
                    context, feeds, options
                )
            )
        self.assertTrue(pipeline.HasField("encoder"))
        self.assertEqual(list(pipeline.eos_token_ids), [model.config.text_config.eos_token_id])
        self.assertEqual(len(pipeline.prefill.graph.persistent_bindings), 2 * layers)
        python_tokens = self.make_session(pipeline.prefill).generate(
            feeds, encoder=self.make_session(pipeline.encoder), max_new_tokens=6
        )
        # Six new tokens go beyond the sliding window.
        expected = self.transformers_generate(model, feeds["input_ids"], feeds["pixel_values"], 6)
        self.assertEqual(expected.shape, (2, 17))
        np.testing.assert_array_equal(expected, tokens)
        np.testing.assert_array_equal(expected, python_tokens)

    def test_gemma3_onnx_light_generate_stops_at_eos(self):
        """Stops when every row emitted an end-of-sequence token and pads finished rows."""
        from yobx.torch.in_transformers.builders import build_block_model

        model = _make_model()
        feeds = self.gemma3_feeds(model)
        pipeline = build_block_model(model, contrib_ops=False).get_pipeline()
        encoder = self.make_session(pipeline.encoder)
        sess = self.make_session(pipeline.prefill)
        free = sess.generate(feeds, max_new_tokens=6, encoder=encoder)
        length = feeds["input_ids"].shape[1]
        # The first row ends at its first token, the second one emits it later.
        eos = [int(free[0, length])]
        self.assertNotIn(eos[0], free[1, length : length + 2].tolist())
        self.assertIn(eos[0], free[1, length + 2 :].tolist())
        tokens = sess.generate(
            feeds, max_new_tokens=6, encoder=encoder, eos_token_ids=eos, pad_token_id=0
        )
        expected = self.transformers_generate(
            model, feeds["input_ids"], feeds["pixel_values"], 6, eos
        )
        self.assertGreater(expected.shape[1], length + 2)
        self.assertEqual(
            expected[0, length + 1 :].tolist(), [0] * (expected.shape[1] - length - 1)
        )
        np.testing.assert_array_equal(expected, tokens)

    def test_gemma3_rejects_unknown_component(self):
        from yobx.torch.in_transformers.builders import build_block_model

        model = _make_model()
        with self.assertRaisesRegex(ValueError, "requires a component in"):
            build_block_model(model, component="audio")

    def test_block_component_requires_block_strategy(self):
        from yobx.torch import ExportOptions

        with self.assertRaisesRegex(ValueError, "requires strategy='block'"):
            ExportOptions(block_component="vision")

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
