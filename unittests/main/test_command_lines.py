import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from onnx_light import onnx
from onnx_light.onnx import helper
from yobx.ext_test_case import ExtTestCase
from yobx._command_lines_parser import (
    _cmd_stats,
    get_main_parser,
    get_parser_agg,
    get_parser_dot,
    get_parser_export_transformers,
    get_parser_find,
    get_parser_partition,
    get_parser_print,
    get_parser_render_gallery,
    get_parser_run_doc_examples,
    get_parser_stats,
    get_parser_validate,
    process_outputname,
)


class TestCommandLines(ExtTestCase):
    def test_parser_validate_opset(self):
        parser = get_parser_validate()
        self.assertEqual(parser.parse_args(["-m", "model"]).opset, 28)
        self.assertEqual(parser.parse_args(["-m", "model", "--opset", "18"]).opset, 18)

    def test_process_outputname(self):
        self.assertEqual("ggg.g", process_outputname("ggg.g", "hhh.h"))
        self.assertEqual("hhh.ggg.h", process_outputname("+.ggg", "hhh.h"))

    def test_main_parser(self):
        st = StringIO()
        with redirect_stdout(st):
            get_main_parser().print_help()
        text = st.getvalue()
        self.assertIn("agg", text)
        self.assertIn("dot", text)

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

    def test_parser_agg(self):
        st = StringIO()
        with redirect_stdout(st):
            get_parser_agg().print_help()
        text = st.getvalue()
        self.assertIn("--recent", text)

    def test_parser_dot(self):
        st = StringIO()
        with redirect_stdout(st):
            get_parser_dot().print_help()
        text = st.getvalue()
        self.assertIn("--run", text)

    def test_parser_export_transformers(self):
        args = get_parser_export_transformers().parse_args(
            [
                "-m",
                "arnir0/Tiny-LLM",
                "-o",
                "decoder.onnx",
                "--dtype",
                "float16",
                "--block-quantization",
                "int4",
                "--no-block-contrib-ops",
            ]
        )
        self.assertEqual(args.model, "arnir0/Tiny-LLM")
        self.assertEqual(args.output, "decoder.onnx")
        self.assertEqual(args.dtype, "float16")
        self.assertEqual(args.block_quantization, "int4")
        self.assertFalse(args.block_contrib_ops)

    def test_parser_partition(self):
        st = StringIO()
        with redirect_stdout(st):
            get_parser_partition().print_help()
        text = st.getvalue()
        self.assertIn("regex", text)

    def test_parser_agg_cmd(self):
        parser = get_parser_agg()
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

    def test_parser_run_doc_examples(self):
        st = StringIO()
        with redirect_stdout(st):
            get_parser_run_doc_examples().print_help()
        text = st.getvalue()
        self.assertIn("--timeout", text)
        self.assertIn("--ext", text)
        self.assertIn("inputs", text)

    def test_main_parser_has_run_doc_examples(self):
        st = StringIO()
        with redirect_stdout(st):
            get_main_parser().print_help()
        text = st.getvalue()
        self.assertIn("run-doc-examples", text)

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

    def test_main_parser_has_stats(self):
        st = StringIO()
        with redirect_stdout(st):
            get_parser_render_gallery().print_help()
        text = st.getvalue()
        self.assertNotIn("--output", text)
        self.assertIn("inputs", text)

    def test_parser_render_gallery(self):
        st = StringIO()
        with redirect_stdout(st):
            get_parser_render_gallery().print_help()
        text = st.getvalue()
        self.assertNotIn("--output", text)
        self.assertIn("inputs", text)
        self.assertIn("render-gallery", text)

    def test_parser_render_gallery_args(self):
        parser = get_parser_render_gallery()
        args = parser.parse_args(["docs/examples/core/plot_dot_graph.py", "-v", "1"])
        self.assertEqual(args.inputs, ["docs/examples/core/plot_dot_graph.py"])
        self.assertFalse(hasattr(args, "output"))
        self.assertEqual(args.verbose, 1)

    def test_main_parser_has_render_gallery(self):
        st = StringIO()
        with redirect_stdout(st):
            get_main_parser().print_help()
        text = st.getvalue()
        self.assertIn("stats", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
