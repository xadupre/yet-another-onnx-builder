import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from yobx.ext_test_case import ExtTestCase, ignore_warnings, skipif_ci_windows
from yobx._command_lines_parser import main
from yobx.helpers.cube_helper import enumerate_csv_files


class TestCommandLines(ExtTestCase):
    @property
    def dummy_path(self):
        return os.path.abspath(os.path.join(os.path.dirname(__file__), "data", "two_nodes.onnx"))

    def test_a_parser_print(self):
        for fmt in ["raw", "pretty", "printer", "shape", "dot", "mermaid"]:
            with self.subTest(format=fmt):
                st = StringIO()
                with redirect_stdout(st):
                    main(["print", fmt, self.dummy_path])
                text = st.getvalue()
                self.assertIn("Add", text)

    def test_parser_print_native_symbolic_shapes(self):
        from onnx_light import onnx
        from onnx_light.onnx import helper

        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Concat", ["X", "Y"], ["joined"], axis=1),
                    helper.make_node("Identity", ["joined"], ["Z"]),
                ],
                "concat",
                [
                    helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, ["N", "left"]),
                    helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, ["N", "right"]),
                ],
                [helper.make_tensor_value_info("Z", onnx.TensorProto.FLOAT, None)],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "symbolic.onnx")
            onnx.save(model, path)
            original = onnx.load(path).SerializeToString()
            output = StringIO()
            with redirect_stdout(output):
                main(["print", "shape", path])
            text = output.getvalue()
            self.assertIn("left+right", text)
            self.assertIn("--SHAPE--", text)
            self.assertIn("--TYPE--", text)
            self.assertEqual(onnx.load(path).SerializeToString(), original)
            model.graph.input[0].type.tensor_type.ClearField("shape")
            onnx.save(model, path)
            with self.assertRaisesRegex(ValueError, "unknown rank"):
                main(["print", "shape", path])

    def test_b_parser_find(self):
        st = StringIO()
        with redirect_stdout(st):
            main(["find", "-i", self.dummy_path, "-n", "node_Add_188"])
        text = st.getvalue()
        self.assertIsInstance(text, str)

    def test_c_parser_find_v2(self):
        st = StringIO()
        with redirect_stdout(st):
            main(["find", "-i", self.dummy_path, "-n", "node_Add_188", "--v2"])
        text = st.getvalue()
        self.assertIsInstance(text, str)

    @ignore_warnings(UserWarning)
    @skipif_ci_windows("crashing")
    def test_bench_report(self):
        path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "helpers", "data"))
        assert list(enumerate_csv_files([f"{path}/*.zip"]))
        output = self.get_dump_file("test_bench_report.xlsx")
        st = StringIO()
        with redirect_stdout(st):
            main(["bench-report", output, f"{path}/*.zip", "--filter", ".*.csv", "-v", "1"])
        text = st.getvalue()
        self.assertIn("[CubeLogs.to_excel] plots 1 plots", text)
        self.assertExists(output)

    def test_print_output_files(self):
        with tempfile.TemporaryDirectory() as directory:
            for fmt, extension, marker in [
                ("dot", "dot", "digraph"),
                ("mermaid", "mmd", "flowchart"),
            ]:
                with self.subTest(format=fmt):
                    target = Path(directory) / f"model.{extension}"
                    with (
                        redirect_stdout(StringIO()) as output,
                        redirect_stderr(StringIO()) as err,
                    ):
                        main(["print", fmt, self.dummy_path, "-o", str(target), "-v", "1"])
                    self.assertEqual(output.getvalue(), "")
                    self.assertIn(fmt, err.getvalue())
                    text = target.read_text(encoding="utf-8")
                    self.assertIn(marker, text)
                    self.assertIn("Add", text)

    @unittest.skipUnless(shutil.which("dot"), "Graphviz dot not available")
    def test_print_dot_svg(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "model.dot"
            main(["print", "dot", self.dummy_path, "-o", str(target), "--run", "svg"])
            self.assertIn("<svg", target.with_suffix(".dot.svg").read_text(encoding="utf-8"))

    def test_print_run_requires_dot_and_output(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "model.mmd"
            for args in [
                ["dot", self.dummy_path],
                ["mermaid", self.dummy_path, "-o", str(target)],
            ]:
                with self.subTest(args=args):
                    error = StringIO()
                    with redirect_stderr(error), self.assertRaises(SystemExit) as caught:
                        main(["print", *args, "--run", "svg"])
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn("--run requires 'dot' format and --output", error.getvalue())
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
