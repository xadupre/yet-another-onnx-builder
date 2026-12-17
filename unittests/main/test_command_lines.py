import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from onnx_light import onnx
from onnx_light.onnx import helper
from yobx.ext_test_case import ExtTestCase
from yobx._command_lines_parser import (
    _cmd_stats,
    get_parser_bench_report,
    get_parser_find,
    get_parser_print,
    get_parser_stats,
    main,
    process_outputname,
)


class TestCommandLines(ExtTestCase):
    def test_process_outputname(self):
        self.assertEqual("ggg.g", process_outputname("ggg.g", "hhh.h"))
        self.assertEqual("hhh.ggg.h", process_outputname("+.ggg", "hhh.h"))

    def test_main_parser(self):
        st = StringIO()
        with redirect_stdout(st):
            main(["--help"])
        text = st.getvalue()
        self.assertIn("bench-report", text)
        self.assertIn("saves a Transformers checkpoint with pretrained or random weights", text)
        self.assertIn("displays an ONNX model as text, DOT, or Mermaid", text)
        for command in (
            "agg",
            "aggregate-benchmarks",
            "dot",
            "dummy",
            "export-transformers",
            "load-transformers",
            "mermaid",
            "partition",
            "render-gallery",
            "run-doc-examples",
            "validate",
        ):
            with self.subTest(command=command):
                self.assertNotIn(f"\n  {command} ", text)
                error = StringIO()
                with redirect_stderr(error), self.assertRaises(SystemExit) as caught:
                    main([command, "--help"])
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(f"unknown command {command!r}", error.getvalue())

    def test_parser_print(self):
        st = StringIO()
        with redirect_stdout(st):
            get_parser_print().print_help()
        text = st.getvalue()
        self.assertIn("pretty", text)
        self.assertIn("onnx-compact", text)

    def test_parser_find(self):
        st = StringIO()
        with redirect_stdout(st):
            get_parser_find().print_help()
        text = st.getvalue()
        self.assertIn("names", text)

    def test_parser_bench_report(self):
        st = StringIO()
        with redirect_stdout(st):
            get_parser_bench_report().print_help()
        text = st.getvalue()
        self.assertIn("usage: bench-report", text)
        self.assertIn("--recent", text)

    def test_parser_bench_report_cmd(self):
        parser = get_parser_bench_report()
        args = parser.parse_args(
            [
                "o.xlsx",
                "*.zip",
                "--sbs",
                "dynamo:exporter=onnx-dynamo,opt=ir,attn_impl=eager",
                "--sbs",
                "custom:exporter=custom,opt=default,attn_impl=eager",
            ]
        )
        self.assertEqual(
            args.sbs,
            {
                "custom": {"attn_impl": "eager", "exporter": "custom", "opt": "default"},
                "dynamo": {"attn_impl": "eager", "exporter": "onnx-dynamo", "opt": "ir"},
            },
        )

    def test_parser_stats(self):
        st = StringIO()
        with redirect_stdout(st):
            get_parser_stats().print_help()
        text = st.getvalue()
        self.assertIn("--output", text)
        self.assertIn("--verbose", text)

    def test_stats_reports_without_flops(self):
        """Reports node counts and exports per-node shapes without cost fields."""
        import pandas

        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("Relu", ["X"], ["Y"], name="relu")],
                "stats",
                [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, ["N", 3])],
                [helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, ["N", 3])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=10,
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.onnx"
            onnx.save(model, str(path))
            output = StringIO()
            with redirect_stdout(output):
                _cmd_stats(["stats", str(path)])
            self.assertIn("Number of nodes: 1", output.getvalue())
            self.assertIn("Relu: 1", output.getvalue())
            self.assertNotIn("FLOPs", output.getvalue())
            for extension in ("csv", "xlsx"):
                with self.subTest(extension=extension):
                    target = Path(directory) / f"stats.{extension}"
                    _cmd_stats(["stats", str(path), "-o", str(target)])
                    read = pandas.read_csv if extension == "csv" else pandas.read_excel
                    frame = read(target)
                    self.assertEqual(
                        list(frame.columns), ["op_type", "name", "inputs", "outputs"]
                    )
                    self.assertEqual(frame["op_type"].tolist(), ["Relu"])
                    self.assertIn("N", frame["outputs"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
