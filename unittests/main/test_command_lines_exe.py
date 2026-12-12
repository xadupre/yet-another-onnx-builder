import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from yobx.ext_test_case import ExtTestCase, ignore_warnings, skipif_ci_windows
from yobx._command_lines_parser import main
from yobx.helpers.cube_helper import enumerate_csv_files


class TestCommandLines(ExtTestCase):
    @property
    def dummy_path(self):
        return os.path.abspath(os.path.join(os.path.dirname(__file__), "data", "two_nodes.onnx"))

    def test_a_parser_print(self):
        for fmt in ["raw", "pretty", "printer", "shape", "dot"]:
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
    def test_d_parser_agg(self):
        path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "helpers", "data"))
        assert list(enumerate_csv_files([f"{path}/*.zip"]))
        output = self.get_dump_file("test_parser_agg.xlsx")
        st = StringIO()
        with redirect_stdout(st):
            main(["agg", output, f"{path}/*.zip", "--filter", ".*.csv", "-v", "1"])
        text = st.getvalue()
        self.assertIn("[CubeLogs.to_excel] plots 1 plots", text)
        self.assertExists(output)

    @ignore_warnings(UserWarning)
    def test_e_parser_dot(self):
        output = self.get_dump_file("test_i_parser_dot.dot")
        args = ["dot", self.dummy_path, "-v", "1", "-o", output]
        if not self.unit_test_going():
            args.extend(["--run", "svg"])

        st = StringIO()
        with redirect_stdout(st):
            try:
                main(args)
            except FileNotFoundError:
                self.skipTest("dot not available")
        text = st.getvalue()
        if text:
            # text is empty is dot is not installed,
            # dot may be missing
            self.assertInOr(("converts into dot", "No such file or directory"), text)

    def test_f_parser_partition(self):
        output = self.get_dump_file("test_parser_partition.onnx")
        st = StringIO()
        with redirect_stdout(st):
            main(["partition", self.dummy_path, output, "-v", "1"])
        text = st.getvalue()
        self.assertIn("-- done", text)

    def test_g_render_gallery_to_auto_folder(self):
        example = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "docs",
                "examples",
                "core",
                "plot_dot_graph.py",
            )
        )
        if not os.path.isfile(example):
            self.skipTest("gallery example not found")
        # Determine the expected output path
        from yobx._command_lines_parser import _gallery_auto_output_path

        out_path = _gallery_auto_output_path(example)
        self.assertIn("auto_examples_core", out_path)
        self.assertTrue(out_path.endswith("plot_dot_graph.rst"))

        # Run the command
        st = StringIO()
        with redirect_stdout(st):
            main(["render-gallery", example, "-v", "1"])

        # Output file must exist with expected content
        self.assertTrue(os.path.isfile(out_path), f"Expected {out_path!r} to exist")
        with open(out_path, encoding="utf-8") as fh:
            content = fh.read()
        self.assertIn(".. _l-plot-dot-graph:", content)
        self.assertIn(".. code-block:: python", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
