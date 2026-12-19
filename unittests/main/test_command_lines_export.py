import os
import pickle
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy
from onnx_light import onnx

from yobx._command_lines_parser import get_main_parser, main
from yobx.container import load_pipeline_stage
from yobx.ext_test_case import (
    ExtTestCase,
    requires_onnx_light,
    requires_onnxruntime,
    requires_sklearn,
    requires_torch,
    requires_transformers,
)


class TestCommandLineExport(ExtTestCase):
    def run_export(self, *args):
        """Runs the installed entry point against the source checkout."""
        env = os.environ.copy()
        root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
        result = subprocess.run(
            [sys.executable, "-m", "yobx", "export", *map(str, args)],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def check_cli_error(self, args, expected):
        """Checks that invalid arguments fail without producing an export."""
        output = StringIO()
        with redirect_stderr(output), self.assertRaises(SystemExit) as caught:
            main(["export", *map(str, args)])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(expected, output.getvalue())

    def test_help(self):
        output = StringIO()
        with redirect_stdout(output):
            get_main_parser().print_help()
        self.assertIn("export", output.getvalue())
        output = StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as caught:
            main(["export", "--help"])
        self.assertEqual(caught.exception.code, 0)
        self.assertIn("--example", output.getvalue())
        self.assertIn("execute arbitrary code", " ".join(output.getvalue().split()))

    def test_checkpoint_options_require_transformers_format(self):
        self.check_cli_error(
            ["model.pt", "-o", "model.onnx", "--revision", "main"],
            "checkpoint options require --format transformers",
        )
        self.check_cli_error(
            ["hub/model", "-o", "model.onnx", "--format", "transformers", "--shape", "1,4"],
            "derive their inputs from the model",
        )
        self.check_cli_error(
            ["hub/model", "-o", "model.onnx", "--format", "transformers", "--dtype", "int8"],
            "requires one dtype",
        )

    @requires_sklearn()
    def test_verbose_prints_node_type_distribution(self):
        from sklearn.linear_model import LinearRegression

        X = numpy.random.default_rng(0).standard_normal((8, 3)).astype(numpy.float32)
        model = LinearRegression().fit(X, X[:, 0])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pkl"
            output = Path(folder) / "model.onnx"
            with path.open("wb") as stream:
                pickle.dump(model, stream)
            stdout = StringIO()
            with redirect_stdout(stdout):
                main(["export", str(path), "-o", str(output), "--shape", "batch,3", "-v", "1"])
            proto = onnx.load(str(output))
            text = stdout.getvalue()
            self.assertIn(f"Node type distribution ({len(proto.graph.node)} nodes):", text)
            for op_type in {node.op_type for node in proto.graph.node}:
                self.assertIn(f"  {op_type}: ", text)

    @requires_sklearn()
    @requires_onnxruntime()
    def test_sklearn_pickle_dynamic_input(self):
        import onnxruntime
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X = numpy.random.default_rng(42).standard_normal((12, 4)).astype(numpy.float32)
        model = make_pipeline(StandardScaler(), LinearRegression()).fit(X, X[:, 0] + X[:, 1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pickle"
            output = Path(folder) / "model.onnx"
            with path.open("wb") as stream:
                pickle.dump(model, stream)
            self.run_export(
                path,
                "-o",
                output,
                "--shape",
                "batch,4",
                "--dtype",
                "float32",
                "--input-name",
                "features",
                "--opset",
                "18",
            )
            proto = onnx.load(str(output))
            self.assertEqual({op.domain: op.version for op in proto.opset_import}[""], 18)
            shape = proto.graph.input[0].type.tensor_type.shape
            self.assertEqual(shape.dim[0].dim_param, "batch")
            self.assertEqual(shape.dim[1].dim_value, 4)
            session = onnxruntime.InferenceSession(
                str(output), providers=["CPUExecutionProvider"]
            )
            for batch in (1, 5):
                actual = session.run(None, {"features": X[:batch]})[0].reshape(-1)
                numpy.testing.assert_allclose(actual, model.predict(X[:batch]), atol=1e-5)

    @requires_sklearn()
    @requires_onnxruntime()
    def test_joblib_and_example_input(self):
        import joblib
        import onnxruntime
        from sklearn.preprocessing import StandardScaler

        X = numpy.arange(12, dtype=numpy.float64).reshape(3, 4)
        model = StandardScaler().fit(X)
        with tempfile.TemporaryDirectory() as folder:
            example = Path(folder) / "features.npy"
            numpy.save(example, X)
            for suffix, extra in ((".joblib", ()), (".pkl", ("--format", "joblib"))):
                with self.subTest(suffix=suffix):
                    path = Path(folder) / f"model{suffix}"
                    output = Path(folder) / f"model-{suffix[1:]}.onnx"
                    joblib.dump(model, path)
                    main(
                        [
                            "export",
                            str(path),
                            "-o",
                            str(output),
                            "--example",
                            str(example),
                            "--opset",
                            "18",
                            *extra,
                        ]
                    )
                    session = onnxruntime.InferenceSession(
                        str(output), providers=["CPUExecutionProvider"]
                    )
                    self.assertEqual(session.get_inputs()[0].shape, [3, 4])
                    self.assertEqual(session.get_inputs()[0].type, "tensor(double)")
                    actual = session.run(None, {"X": X})[0]
                    numpy.testing.assert_allclose(actual, model.transform(X), atol=1e-5)

    @requires_torch()
    @requires_onnxruntime()
    def test_pytorch_saved_and_pickled_modules(self):
        import onnxruntime
        import torch

        torch.manual_seed(42)
        model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Dropout(0.5))
        X = torch.randn(5, 4)
        with tempfile.TemporaryDirectory() as folder:
            cases = (
                ("model.pt", "torch", ()),
                ("model.pkl", "pickle", ()),
                ("torch-in-pickle.pkl", "torch", ("--format", "torch")),
            )
            for filename, serialization, extra in cases:
                with self.subTest(filename=filename):
                    path = Path(folder) / filename
                    output = Path(folder) / f"{filename}.onnx"
                    if serialization == "torch":
                        torch.save(model, path)
                    else:
                        with path.open("wb") as stream:
                            pickle.dump(model, stream)
                    self.run_export(
                        path, "-o", output, "--shape", "batch,4", "--opset", "18", *extra
                    )
                    session = onnxruntime.InferenceSession(
                        str(output), providers=["CPUExecutionProvider"]
                    )
                    self.assertEqual(session.get_inputs()[0].shape, ["batch", 4])
                    for batch in (1, 5):
                        actual = session.run(None, {"X": X[:batch].numpy()})[0]
                        expected = model.eval()(X[:batch]).detach().numpy()
                        numpy.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
                    model.train()

    @requires_torch()
    @requires_transformers("5.24")
    @requires_onnx_light("0.2.14")
    def test_pytorch_block_strategy_without_examples(self):
        import torch
        from onnx_light.onnx import checker
        from transformers import LlamaConfig, LlamaForCausalLM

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
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "decoder.pt"
            output = Path(folder) / "decoder.pipeline"
            torch.save(model, path)
            args = [str(path), "-o", str(output), "--strategy", "block", "--opset", "18"]
            self.check_cli_error(
                [*args, "--shape", "1,4"], "--strategy block derives its inputs from the model"
            )
            self.check_cli_error(
                [str(path), "-o", str(Path(folder) / "decoder.onnx"), "--strategy", "block"],
                "--strategy block saves a PipelineProto",
            )
            self.assertFalse(output.exists())
            main(["export", *args])
            self.assertIn("config.json", os.listdir(folder))
            proto = load_pipeline_stage(str(output))
            checker.check_model(proto)
            self.assertIn("past_key_values.0.key", {value.name for value in proto.graph.input})
            self.assertIn("logits", {value.name for value in proto.graph.output})

    @requires_torch()
    @requires_onnxruntime()
    def test_pytorch_multiple_examples(self):
        import onnxruntime
        import torch
        from yobx.torch.tiny_models import TinyBroadcastAddModel

        left = numpy.arange(8, dtype=numpy.float32).reshape(2, 4)
        right = left + 10
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pth"
            output = Path(folder) / "model.onnx"
            left_path = Path(folder) / "left.npy"
            right_path = Path(folder) / "right.npy"
            torch.save(TinyBroadcastAddModel(), path)
            numpy.save(left_path, left)
            numpy.save(right_path, right)
            main(
                [
                    "export",
                    str(path),
                    "-o",
                    str(output),
                    "--example",
                    str(left_path),
                    "--example",
                    str(right_path),
                    "--shape",
                    "batch,4",
                    "--shape",
                    "batch,4",
                    "--input-name",
                    "left",
                    "--input-name",
                    "right",
                    "--opset",
                    "18",
                ]
            )
            session = onnxruntime.InferenceSession(
                str(output), providers=["CPUExecutionProvider"]
            )
            self.assertEqual([inp.shape for inp in session.get_inputs()], [["batch", 4]] * 2)
            actual = session.run(None, {"left": left, "right": right})[0]
            numpy.testing.assert_allclose(actual, left + right)

    @requires_torch()
    @requires_onnxruntime()
    def test_pytorch_static_float64(self):
        import onnxruntime
        import torch

        model = torch.nn.Linear(4, 2).double().eval()
        X = torch.randn(2, 4, dtype=torch.float64)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            output = Path(folder) / "model.onnx"
            torch.save(model, path)
            main(
                [
                    "export",
                    str(path),
                    "-o",
                    str(output),
                    "--shape",
                    "2,4",
                    "--dtype",
                    "float64",
                    "--opset",
                    "18",
                ]
            )
            session = onnxruntime.InferenceSession(
                str(output), providers=["CPUExecutionProvider"]
            )
            self.assertEqual(session.get_inputs()[0].shape, [2, 4])
            self.assertEqual(session.get_inputs()[0].type, "tensor(double)")
            actual = session.run(None, {"X": X.numpy()})[0]
            numpy.testing.assert_allclose(actual, model(X).detach().numpy(), atol=1e-6)

    @requires_torch()
    @requires_onnxruntime()
    def test_python_file(self):
        import onnxruntime

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.py"
            output = Path(folder) / "model.onnx"
            path.write_text(
                textwrap.dedent("""
                    import torch
                    class Model(torch.nn.Module):
                        def forward(self, x):
                            return torch.relu(x)

                    net = Model()
                    samples = (torch.tensor([[-2., 3., 1.]]),)
                    input_names = ["features"]
                    """),
                encoding="utf-8",
            )
            self.run_export(
                path,
                "-o",
                output,
                "--model-name",
                "net",
                "--args-name",
                "samples",
                "--opset",
                "18",
                "--strategy",
                "new-tracing",
            )
            session = onnxruntime.InferenceSession(
                str(output), providers=["CPUExecutionProvider"]
            )
            X = numpy.array([[-2, 3, 1]], dtype=numpy.float32)
            numpy.testing.assert_array_equal(
                session.run(None, {"features": X})[0], numpy.maximum(X, 0)
            )

    def test_strategy_requires_torch_model(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "query.py"
            path.write_text(
                "model = 'SELECT x FROM t'\nargs = {'x': 'float32'}\n", encoding="utf-8"
            )
            self.check_cli_error(
                [path, "-o", Path(folder) / "query.onnx", "--strategy", "strict"],
                "--strategy requires a PyTorch model",
            )

    def test_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pkl"
            path.write_bytes(b"not a pickle")
            output = Path(folder) / "model.onnx"
            base = [path, "-o", output]
            for extra, message in (
                ([], "provide at least one --shape or --example"),
                (["--shape", "batch,-1"], "Invalid dimension"),
                (["--shape", "batch,,4"], "Invalid dimension"),
                (["--shape", "batch,4", "--dtype", "unknown"], "invalid choice"),
                (["--shape", "batch,4", "--opset", "0"], "--opset must be positive"),
                (
                    ["--shape", "batch,4", "--example", "input.npy", "--dtype", "float32"],
                    "--dtype cannot be combined with --example",
                ),
                (
                    ["--shape", "batch,4", "--shape", "batch,4", "--example", "input.npy"],
                    "provide one --shape per --example",
                ),
                (
                    [
                        "--shape",
                        "batch,4",
                        "--shape",
                        "batch,4",
                        "--input-name",
                        "X",
                        "--input-name",
                        "X",
                    ],
                    "distinct non-empty --input-name",
                ),
            ):
                with self.subTest(extra=extra):
                    self.check_cli_error(base + extra, message)
            self.check_cli_error([path, "-o", path, "--shape", "batch,4"], "must not overwrite")
            self.assertEqual(path.read_bytes(), b"not a pickle")
            self.assertFalse(output.exists())

            first = Path(folder) / "first.npy"
            second = Path(folder) / "second.npy"
            numpy.save(first, numpy.zeros((2, 4), dtype=numpy.float32))
            numpy.save(second, numpy.zeros((3, 4), dtype=numpy.float32))
            self.check_cli_error(
                [*base, "--example", first, "--shape", "batch,5"], "does not match example"
            )
            self.check_cli_error(
                [
                    *base,
                    "--example",
                    first,
                    "--example",
                    second,
                    "--shape",
                    "batch,4",
                    "--shape",
                    "batch,4",
                ],
                "inconsistent example sizes",
            )
            self.check_cli_error([path, "-o", first, "--example", first], "must not overwrite")
            self.assertEqual(numpy.load(first).shape, (2, 4))

    @requires_torch()
    def test_pytorch_state_dict_is_rejected(self):
        import torch

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.pt"
            output = Path(folder) / "model.onnx"
            torch.save(torch.nn.Linear(4, 2).state_dict(), path)
            self.check_cli_error([path, "-o", output, "--shape", "batch,4"], "state_dict alone")
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
