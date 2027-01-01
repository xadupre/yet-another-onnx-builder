import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlsplit

from yobx._command_lines_parser import main
from yobx.ext_test_case import (
    ExtTestCase,
    requires_onnx_light,
    requires_torch,
    requires_transformers,
)
from yobx.transformers_model import load_transformers_model


class TestTransformersModel(ExtTestCase):
    @requires_torch("2.0")
    @requires_transformers("5.0")
    def test_load_pretrained_with_fewer_layers(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel

        model = GPT2LMHeadModel(GPT2Config(n_layer=3, n_head=2, n_embd=8, vocab_size=16))
        with TemporaryDirectory() as folder:
            source = Path(folder) / "pretrained"
            target = Path(folder) / "reduced"
            model.save_pretrained(source)
            main(["model-id", "-m", str(source), "-o", str(target), "--num-hidden-layers", "2"])
            reduced = load_transformers_model(target, local_files_only=True)
        self.assertIsInstance(reduced, GPT2LMHeadModel)
        self.assertFalse(reduced.training)
        self.assertEqual(len(reduced.transformer.h), 2)
        retained = {
            name: tensor for name, tensor in model.state_dict().items() if ".h.2." not in name
        }
        torch.testing.assert_close(reduced.state_dict(), retained)

    @requires_torch("2.0")
    @requires_transformers("5.0")
    def test_load_random_from_config_only(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel

        config = GPT2Config(
            n_layer=1, n_head=2, n_embd=8, vocab_size=16, architectures=["GPT2LMHeadModel"]
        )
        with TemporaryDirectory() as folder:
            config.save_pretrained(folder)
            model = load_transformers_model(
                folder, random_weights=True, num_hidden_layers=2, dtype=torch.float16
            )
        self.assertIsInstance(model, GPT2LMHeadModel)
        self.assertEqual(len(model.transformer.h), 2)
        self.assertEqual(model.dtype, torch.float16)
        self.assertEqual(model.config.dtype, torch.float16)

    @requires_torch("2.0")
    @requires_transformers("5.24")
    def test_load_hybrid_model_with_depth_override(self):
        from yobx.torch.in_transformers.models import get_cached_configuration

        model_id = "local/GraniteMoeHybrid"
        config = get_cached_configuration(model_id)
        original_layers = list(config.layer_types)
        with self.assertRaisesRegex(ValueError, "Cannot increase num_hidden_layers.*layer_types"):
            load_transformers_model(
                model_id, config=config, random_weights=True, num_hidden_layers=3
            )
        self.assertEqual(config.num_hidden_layers, 2)
        self.assertEqual(config.layer_types, original_layers)

        reduced = load_transformers_model(
            model_id, config=config, random_weights=True, num_hidden_layers=1
        )
        self.assertEqual(reduced.config.layer_types, original_layers[:1])
        self.assertEqual(len(reduced.model.layers), 1)

        expanded = load_transformers_model(
            model_id, config=config, random_weights=True, num_hidden_layers=3
        )
        self.assertEqual(expanded.config.layer_types, original_layers[:1] * 3)
        self.assertEqual(len(expanded.model.layers), 3)

    @requires_torch("2.0")
    @requires_transformers("5.24")
    @requires_onnx_light("0.2.14")
    def test_export_dummy_transformers_checkpoint_with_block_quantization(self):
        from onnx_light import onnx
        from transformers import LlamaConfig

        config = LlamaConfig(
            architectures=["LlamaForCausalLM"],
            hidden_size=8,
            intermediate_size=16,
            max_position_embeddings=32,
            num_attention_heads=2,
            num_hidden_layers=2,
            num_key_value_heads=1,
            vocab_size=16,
        )
        with TemporaryDirectory() as folder:
            config_only = Path(folder) / "config-only"
            checkpoint = Path(folder) / "checkpoint"
            output = Path(folder) / "decoder.pipeline"
            config.save_pretrained(config_only)
            main(
                [
                    "model-id",
                    "-m",
                    str(config_only),
                    "-o",
                    str(checkpoint),
                    "--random-weights",
                    "--num-hidden-layers",
                    "1",
                ]
            )
            self.assertEqual(LlamaConfig.from_pretrained(checkpoint).num_hidden_layers, 1)
            self.assertEqual(LlamaConfig.from_pretrained(config_only).num_hidden_layers, 2)
            main(
                [
                    "export",
                    str(checkpoint),
                    "--format",
                    "transformers",
                    "--strategy",
                    "block",
                    "-o",
                    str(output),
                    "--block-quantization",
                    "int4",
                    "--block-quantization-block-size",
                    "16",
                    "--block-quantization-method",
                    "least_squares",
                    "--block-contrib-ops",
                    "no",
                ]
            )
            pipeline = onnx.load(str(output))
            self.assertIn("config.json", {prop.key for prop in pipeline.metadata_props})
            exported = pipeline.prefill
            self.assertIn("logits", {out.name for out in exported.graph.output})
            self.assertNotIn("com.microsoft", {op.domain for op in exported.opset_import})
            self.assertIn("MatMul4Bits", {function.name for function in exported.functions})
            names = [init.name for init in exported.graph.initializer]
            self.assertTrue(any(name.endswith(".weight_Q4G16") for name in names), names)
            with self.assertRaisesRegex(ValueError, "power of two"):
                main(
                    [
                        "export",
                        str(checkpoint),
                        "--format",
                        "transformers",
                        "--strategy",
                        "block",
                        "-o",
                        str(Path(folder) / "zero.pipeline"),
                        "--block-quantization",
                        "int4",
                        "--block-quantization-block-size",
                        "0",
                    ]
                )

    def test_dummy_checkpoint_rejects_nonempty_destination(self):
        with TemporaryDirectory() as folder:
            original = Path(folder) / "config.json"
            original.write_text("original", encoding="utf-8")
            error = StringIO()
            with redirect_stderr(error), self.assertRaises(SystemExit) as caught:
                main(["model-id", "-m", "unused/model", "-o", folder])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("--output must be a new or empty directory", error.getvalue())
            self.assertEqual(original.read_text(encoding="utf-8"), "original")

    @unittest.skipUnless(find_spec("huggingface_hub"), "Requires huggingface_hub")
    def test_download_snapshot_without_loading_model(self):
        files = {
            "config.json": b'{"model_type":"gpt2"}',
            "model.safetensors.index.json": json.dumps(
                {
                    "weight_map": {
                        "a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors",
                    }
                }
            ).encode(),
            "model-00001-of-00002.safetensors": b"first shard (not loadable as tensors)",
            "model-00002-of-00002.safetensors": b"second shard (not loadable as tensors)",
        }
        sha = "a" * 40
        repo_id = "test/model"
        revision = "test-tag"

        class HubHandler(BaseHTTPRequestHandler):
            def do_HEAD(self):
                self.respond(send_body=False)

            def do_GET(self):
                self.respond(send_body=True)

            def respond(self, send_body):
                path = urlsplit(self.path).path
                if path == f"/api/models/{repo_id}/revision/{revision}":
                    body = json.dumps(
                        {
                            "id": repo_id,
                            "sha": sha,
                            "siblings": [{"rfilename": name} for name in files],
                        }
                    ).encode()
                    content_type = "application/json"
                elif path == f"/api/models/{repo_id}/tree/{sha}":
                    body = json.dumps(
                        [
                            {"type": "file", "path": name, "size": len(data), "oid": sha}
                            for name, data in files.items()
                        ]
                    ).encode()
                    content_type = "application/json"
                elif (
                    path.startswith(f"/{repo_id}/resolve/{sha}/")
                    and path.rsplit("/", 1)[-1] in files
                ):
                    body = files[path.rsplit("/", 1)[-1]]
                    content_type = "application/octet-stream"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Repo-Commit", sha)
                self.send_header("ETag", f'"{sha}"')
                self.end_headers()
                if send_body:
                    self.wfile.write(body)

        with (
            TemporaryDirectory() as folder,
            ThreadingHTTPServer(("127.0.0.1", 0), HubHandler) as server,
        ):
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                root = Path(folder)
                output = root / "checkpoint"
                result = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import sys; sys.modules.update(torch=None, transformers=None); "
                            "from yobx.transformers_model import download_transformers_model; "
                            "print(download_transformers_model("
                            "sys.argv[1], sys.argv[2], revision=sys.argv[3]))"
                        ),
                        repo_id,
                        str(output),
                        revision,
                    ],
                    env={
                        **os.environ,
                        "HF_ENDPOINT": f"http://127.0.0.1:{server.server_port}",
                        "HF_HOME": str(root / "hub"),
                        "HF_HUB_CACHE": str(root / "hub" / "cache"),
                        "HF_HUB_OFFLINE": "0",
                        "NO_PROXY": "127.0.0.1",
                    },
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                downloaded = Path(result.stdout.strip())
                self.assertTrue(
                    downloaded.samefile(output), f"{downloaded} did not match {output}"
                )
                for name, data in files.items():
                    self.assertEqual((output / name).read_bytes(), data, name)
            finally:
                server.shutdown()
                worker.join()
