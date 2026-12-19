"""
Unit tests for :class:`~yobx.container.ExportArtifact` and
:class:`~yobx.container.ExportReport`.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

import numpy as np
from onnx_light import onnx
from onnx_light.onnx import helper as oh
from yobx.container import ExportArtifact, ExportReport, FunctionPieces, GenerationPipeline
from yobx.ext_test_case import ExtTestCase, skipif_ci_windows


def _make_simple_model():
    """Return a minimal ModelProto (identity on a float32 vector)."""
    X = oh.make_tensor_value_info("X", onnx.TensorProto.FLOAT, ["N", 4])
    Y = oh.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, ["N", 4])
    node = oh.make_node("Identity", ["X"], ["Y"])
    graph = oh.make_graph([node], "g", [X], [Y])
    model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)])
    return model


def _make_relu_model():
    """Return a ModelProto with a Relu node (static shapes)."""
    X = oh.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [4, 8])
    Y = oh.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [4, 8])
    node = oh.make_node("Relu", ["X"], ["Y"])
    graph = oh.make_graph([node], "g", [X], [Y])
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)])


def _make_matmul_model():
    """Return a ModelProto with a MatMul + Add node."""
    X = oh.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [3, 4])
    W = oh.make_tensor_value_info("W", onnx.TensorProto.FLOAT, [4, 2])
    B = oh.make_tensor_value_info("B", onnx.TensorProto.FLOAT, [3, 2])
    Z = oh.make_tensor_value_info("Z", onnx.TensorProto.FLOAT, [3, 2])
    mm = oh.make_node("MatMul", ["X", "W"], ["T"])
    add = oh.make_node("Add", ["T", "B"], ["Z"])
    graph = oh.make_graph([mm, add], "g", [X, W, B], [Z])
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)])


class TestExportReport(ExtTestCase):
    def test_empty(self):
        r = ExportReport()
        self.assertEqual(r.stats, [])
        self.assertEqual(r.extra, {})

    def test_stats_stored(self):
        stats = [{"pattern": "p1", "added": 1, "removed": 0, "time_in": 0.01}]
        r = ExportReport(stats=stats)
        self.assertEqual(len(r.stats), 1)
        self.assertEqual(r.stats[0]["pattern"], "p1")

    def test_update_extra(self):
        r = ExportReport()
        r.update({"time_total": 0.42, "source": "test"})
        self.assertIn("time_total", r.extra)
        self.assertAlmostEqual(r.extra["time_total"], 0.42)

    def test_to_dict(self):
        r = ExportReport(stats=[{"pattern": "a"}], extra={"k": "v"})
        d = r.to_dict()
        self.assertIn("stats", d)
        self.assertIn("extra", d)
        self.assertEqual(d["extra"]["k"], "v")

    def test_repr0(self):
        r = ExportReport(stats=[{"x": 1}, {"x": 2}], extra={"k": "v"})
        text = repr(r)
        self.assertIn("ExportReport", text)
        self.assertIn("n_stats=2", text)

    def test_to_string_empty(self):
        r = ExportReport()
        text = r.to_string()
        self.assertIsInstance(text, str)

    def test_to_string_with_extra(self):
        r = ExportReport(extra={"time_total": 0.42, "source": "test"})
        text = r.to_string()
        self.assertIn("extra", text)
        self.assertIn("time_total", text)
        self.assertIn("0.42", text)

    def test_to_string_with_stats(self):
        stats = [
            {"pattern": "p1", "added": 1, "removed": 2, "time_in": 0.01},
            {"pattern": "p1", "added": 0, "removed": 1, "time_in": 0.02},
            {"pattern": "p2", "added": 2, "removed": 0, "time_in": 0.005},
        ]
        r = ExportReport(stats=stats)
        text = r.to_string()
        self.assertIn("stats", text)
        self.assertIn("p1", text)

    def test_to_string_with_build_stats(self):
        from yobx.container import BuildStats

        bs = BuildStats()
        bs["time_export_write_model"] = 0.5
        r = ExportReport(build_stats=bs)
        text = r.to_string()
        self.assertIn("build_stats", text)
        self.assertIn("time_export_write_model", text)

    @skipif_ci_windows("issue with excel")
    def test_to_excel(self):
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            return
        import pandas

        stats = [
            {"pattern": "p1", "added": 1, "removed": 2, "time_in": 0.01},
            {"pattern": "p2", "added": 0, "removed": 1, "time_in": 0.02},
        ]
        r = ExportReport(stats=stats, extra={"time_total": 0.42})
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = os.path.join(tmp, "report.xlsx")
            r.to_excel(path)
            self.assertTrue(os.path.exists(path))
            # Verify sheets
            sheets = pandas.ExcelFile(path).sheet_names
            self.assertIn("stats", sheets)
            self.assertIn("stats_agg", sheets)
            self.assertIn("extra", sheets)
            # Read back stats
            df = pandas.read_excel(path, sheet_name="stats")
            self.assertEqual(len(df), 2)
            # Read back extra
            df_extra = pandas.read_excel(path, sheet_name="extra")
            self.assertIn("key", df_extra.columns)
            self.assertIn("value", df_extra.columns)

    @skipif_ci_windows("issue with excel")
    def test_to_excel_with_build_stats(self):
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            return
        import pandas
        from yobx.container import BuildStats

        bs = BuildStats()
        bs["time_export_write_model"] = 0.5
        r = ExportReport(extra={"k": "v"}, build_stats=bs)
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = os.path.join(tmp, "report_bs.xlsx")
            r.to_excel(path)
            self.assertTrue(os.path.exists(path))
            sheets = pandas.ExcelFile(path).sheet_names
            self.assertIn("build_stats", sheets)
            df_bs = pandas.read_excel(path, sheet_name="build_stats")
            self.assertEqual(list(df_bs.columns), ["key", "value"])

    # ------------------------------------------------------------------
    # node_stats tests
    # ------------------------------------------------------------------

    def test_node_stats_empty_by_default(self):
        r = ExportReport()
        self.assertEqual(r.node_stats, [])

    def test_node_stats_init(self):
        rows = [{"op_type": "Relu", "count": 2}]
        r = ExportReport(node_stats=rows)
        self.assertEqual(len(r.node_stats), 1)
        self.assertEqual(r.node_stats[0]["op_type"], "Relu")

    def test_compute_node_stats_identity(self):
        """Identity node should appear in node_stats with count=1."""
        r = ExportReport()
        r.compute_node_stats(_make_simple_model())
        self.assertGreater(len(r.node_stats), 0)
        op_types = {row["op_type"] for row in r.node_stats}
        self.assertIn("Identity", op_types)
        identity_row = next(row for row in r.node_stats if row["op_type"] == "Identity")
        self.assertEqual(identity_row["count"], 1)

    def test_compute_node_stats_relu_static(self):
        """Counts Relu nodes in a model with static shapes."""
        r = ExportReport()
        r.compute_node_stats(_make_relu_model())
        relu_rows = [row for row in r.node_stats if row["op_type"] == "Relu"]
        self.assertEqual(len(relu_rows), 1)
        self.assertEqual(relu_rows[0]["count"], 1)
        self.assertEqual(relu_rows[0], {"op_type": "Relu", "count": 1})

    def test_compute_node_stats_matmul(self):
        """Counts MatMul and Add nodes."""
        r = ExportReport()
        r.compute_node_stats(_make_matmul_model())
        op_types = {row["op_type"] for row in r.node_stats}
        self.assertIn("MatMul", op_types)
        self.assertIn("Add", op_types)
        mm_row = next(row for row in r.node_stats if row["op_type"] == "MatMul")
        add_row = next(row for row in r.node_stats if row["op_type"] == "Add")
        self.assertEqual(mm_row["count"], 1)
        self.assertEqual(add_row["count"], 1)

    def test_compute_node_stats_chained(self):
        """compute_node_stats returns self (method chaining)."""
        r = ExportReport()
        result = r.compute_node_stats(_make_relu_model())
        self.assertIs(result, r)

    def test_repr_includes_n_node_stats(self):
        rows = [{"op_type": "Relu", "count": 1}]
        r = ExportReport(node_stats=rows)
        text = repr(r)
        self.assertIn("n_node_stats=1", text)

    def test_to_dict_includes_node_stats(self):
        rows = [{"op_type": "Add", "count": 3}]
        r = ExportReport(node_stats=rows)
        d = r.to_dict()
        self.assertIn("node_stats", d)
        self.assertEqual(len(d["node_stats"]), 1)

    def test_to_string_includes_node_stats(self):
        r = ExportReport()
        r.compute_node_stats(_make_relu_model())
        text = r.to_string()
        self.assertIn("node_stats", text)
        self.assertIn("Relu", text)

    def test_update_merges_node_stats(self):
        r1 = ExportReport(node_stats=[{"op_type": "Relu", "count": 1}])
        r2 = ExportReport(node_stats=[{"op_type": "Add", "count": 2}])
        r1.update(r2)
        self.assertEqual(len(r1.node_stats), 2)

    @skipif_ci_windows("issue with excel")
    def test_to_excel_with_node_stats(self):
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            return
        import pandas

        r = ExportReport()
        r.compute_node_stats(_make_matmul_model())
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = os.path.join(tmp, "report_ns.xlsx")
            r.to_excel(path)
            self.assertTrue(os.path.exists(path))
            sheets = pandas.ExcelFile(path).sheet_names
            self.assertIn("node_stats", sheets)
            df_ns = pandas.read_excel(path, sheet_name="node_stats")
            self.assertIn("op_type", df_ns.columns)
            self.assertIn("count", df_ns.columns)
            self.assertEqual(list(df_ns.columns), ["op_type", "count"])
            op_types = set(df_ns["op_type"].tolist())
            self.assertIn("MatMul", op_types)
            self.assertIn("Add", op_types)

    def test_discrepancies_empty_by_default(self):
        r = ExportReport()
        self.assertEqual(r.discrepancies, [])

    def test_discrepancies_stored(self):
        rows = [
            {"index": 0, "SUCCESS": True, "abs": 0.0, "rel": 0.0},
            {"index": 1, "SUCCESS": False, "abs": 1e-3, "rel": 1e-2},
        ]
        r = ExportReport(discrepancies=rows)
        self.assertEqual(len(r.discrepancies), 2)
        self.assertTrue(r.discrepancies[0]["SUCCESS"])
        self.assertFalse(r.discrepancies[1]["SUCCESS"])

    def test_to_dict_includes_discrepancies(self):
        rows = [{"index": 0, "SUCCESS": True, "abs": 0.0, "rel": 0.0}]
        r = ExportReport(discrepancies=rows)
        d = r.to_dict()
        self.assertIn("discrepancies", d)
        self.assertEqual(len(d["discrepancies"]), 1)

    def test_repr_includes_n_discrepancies(self):
        rows = [{"index": 0, "SUCCESS": True}]
        r = ExportReport(discrepancies=rows)
        text = repr(r)
        self.assertIn("n_discrepancies=1", text)

    @skipif_ci_windows("issue with excel")
    def test_to_excel_with_discrepancies(self):
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            return
        import pandas

        rows = [
            {"index": 0, "SUCCESS": True, "abs": 0.0, "rel": 0.0},
            {"index": 1, "SUCCESS": False, "abs": 1e-3, "rel": 1e-2},
        ]
        r = ExportReport(discrepancies=rows)
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = os.path.join(tmp, "report_disc.xlsx")
            r.to_excel(path)
            self.assertTrue(os.path.exists(path))
            sheets = pandas.ExcelFile(path).sheet_names
            self.assertIn("discrepancies", sheets)
            df_disc = pandas.read_excel(path, sheet_name="discrepancies")
            self.assertIn("index", df_disc.columns)
            self.assertIn("SUCCESS", df_disc.columns)
            self.assertEqual(len(df_disc), 2)

    @skipif_ci_windows("issue with excel")
    def test_to_excel_no_discrepancies_sheet_when_empty(self):
        """The 'discrepancies' sheet must not appear when discrepancies is empty."""
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            return
        import pandas

        r = ExportReport(extra={"k": "v"})
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = os.path.join(tmp, "report_nodisc.xlsx")
            r.to_excel(path)
            self.assertTrue(os.path.exists(path))
            sheets = pandas.ExcelFile(path).sheet_names
            self.assertNotIn("discrepancies", sheets)

    def test_to_string_with_discrepancies(self):
        rows = [{"index": 0, "SUCCESS": True, "abs": 0.0}]
        r = ExportReport(discrepancies=rows)
        text = r.to_string()
        self.assertIn("discrepancies", text)

    def test_update_merges_discrepancies(self):
        rows1 = [{"index": 0, "SUCCESS": True}]
        rows2 = [{"index": 1, "SUCCESS": False}]
        r1 = ExportReport(discrepancies=rows1)
        r2 = ExportReport(discrepancies=rows2)
        r1.update(r2)
        self.assertEqual(len(r1.discrepancies), 2)

    def _artifact(self):
        model = _make_simple_model()
        report = ExportReport(
            stats=[{"pattern": "p1", "added": 1, "removed": 2, "time_in": 0.01}],
            extra={"time_total": 0.1},
        )
        return ExportArtifact(proto=model, report=report)

    def test_attributes(self):
        artifact = self._artifact()
        self.assertIsNotNone(artifact.proto)
        self.assertIsNone(artifact.container)
        self.assertIsNone(artifact.filename)
        self.assertIsInstance(artifact.report, ExportReport)

    def test_filename_stored(self):
        artifact = ExportArtifact(proto=_make_simple_model(), filename="model.onnx")
        self.assertEqual(artifact.filename, "model.onnx")

    def test_get_proto_no_container(self):
        artifact = self._artifact()
        proto = artifact.get_proto(include_weights=True)
        self.assertIsInstance(proto, onnx.ModelProto)
        # Same object when there is no container
        self.assertIs(proto, artifact.proto)

    def test_get_proto_no_container_no_weights(self):
        artifact = self._artifact()
        proto = artifact.get_proto(include_weights=False)
        self.assertIsInstance(proto, onnx.ModelProto)
        self.assertIs(proto, artifact.proto)

    def test_save(self):
        artifact = self._artifact()
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = os.path.join(tmp, "model.onnx")
            returned = artifact.save(path)
            self.assertTrue(os.path.exists(path))
            self.assertIsInstance(returned, onnx.ModelProto)
            self.assertEqual(artifact.filename, path)
            # A report Excel file should be produced alongside the .onnx file.
            excel_path = os.path.join(tmp, "model.xlsx")
            self.assertTrue(os.path.exists(excel_path))

    def test_save_without_excel_dependencies(self):
        """Saves and reloads a model without optional Excel dependencies."""
        code = textwrap.dedent("""
            import pathlib
            import sys
            import tempfile

            sys.modules[sys.argv[1]] = None

            from onnx_light import onnx
            from onnx_light.onnx import helper
            from yobx.container import ExportArtifact, ExportReport

            model = helper.make_model(helper.make_graph([], "empty", [], []))
            report = ExportReport(extra={"time_total": 0.1})
            artifact = ExportArtifact(proto=model, report=report)
            with tempfile.TemporaryDirectory() as directory:
                path = pathlib.Path(directory) / "model.onnx"
                assert artifact.save(str(path)) is model
                assert artifact.filename == str(path)
                assert path.is_file()
                assert not path.with_suffix(".xlsx").exists()
                loaded = ExportArtifact.load(str(path))
                assert isinstance(loaded.proto, onnx.ModelProto)
                assert loaded.proto.SerializeToString() == model.SerializeToString()
            assert not report.node_stats
            """)
        for dependency in ("openpyxl", "pandas"):
            with self.subTest(dependency=dependency):
                result = subprocess.run(
                    [sys.executable, "-c", code, dependency],
                    cwd=os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_save_non_model_proto_raises(self):
        """Saving a FunctionProto directly should raise TypeError."""
        import os
        import tempfile

        artifact = ExportArtifact(proto=onnx.FunctionProto())

        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = os.path.join(tmp, "fn.onnx")
            with self.assertRaises(TypeError):
                artifact.save(path)

    def test_repr(self):
        artifact = self._artifact()
        text = repr(artifact)
        self.assertIn("ExportArtifact", text)
        self.assertIn("ModelProto", text)
        self.assertIn("filename=None", text)
        self.assertIn("container=None", text)

    def test_load(self):
        artifact = self._artifact()
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = os.path.join(tmp, "model.onnx")
            artifact.save(path)
            loaded = ExportArtifact.load(path)
            self.assertIsInstance(loaded, ExportArtifact)
            self.assertIsInstance(loaded.proto, onnx.ModelProto)
            self.assertIsNone(loaded.container)
            self.assertEqual(loaded.filename, path)

    def test_reference_evaluator_accepts_artifact(self):
        """ExtendedReferenceEvaluator should accept an ExportArtifact."""
        from yobx.reference import ExtendedReferenceEvaluator

        artifact = self._artifact()
        ref = ExtendedReferenceEvaluator(artifact)
        X = np.random.randn(3, 4).astype(np.float32)
        (Y,) = ref.run(None, {"X": X})
        np.testing.assert_allclose(Y, X)

    def test_from_sql_to_onnx(self):
        """sql_to_onnx should return an ExportArtifact."""
        from yobx.sql import sql_to_onnx
        from yobx.reference import ExtendedReferenceEvaluator

        dtypes = {"a": np.float32, "b": np.float32}
        artifact = sql_to_onnx(
            "SELECT a + b AS total FROM t", dtypes, return_optimize_report=True
        )
        self.assertIsInstance(artifact, ExportArtifact)
        self.assertIsInstance(artifact.report, ExportReport)
        self.assertIsInstance(artifact.proto, onnx.ModelProto)
        self.assertIsNone(artifact.container)

        # Can be passed to ExtendedReferenceEvaluator
        ref = ExtendedReferenceEvaluator(artifact)
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        (total,) = ref.run(None, {"a": a, "b": b})
        np.testing.assert_allclose(total, a + b, rtol=1e-5)

    def test_to_onnx_function_returns_artifact(self):
        from yobx.reference import ExtendedReferenceEvaluator

        artifact = ExportArtifact(
            proto=oh.make_function(
                "test_domain",
                "double",
                ["X"],
                ["Y"],
                [oh.make_node("Add", ["X", "X"], ["Y"])],
                [oh.make_opsetid("", 18)],
            ),
            function=FunctionPieces(),
        )

        self.assertIsInstance(artifact, ExportArtifact)
        self.assertIsInstance(artifact.proto, onnx.FunctionProto)
        self.assertIsNone(artifact.container)
        # function field is always set for function exports
        self.assertIsNotNone(artifact.function)
        self.assertIsInstance(artifact.function, FunctionPieces)
        # No initializers in this simple function
        self.assertIsNone(artifact.function.initializers_name)
        self.assertIsNone(artifact.function.initializers_dict)
        self.assertIsNone(artifact.function.initializers_renaming)

        # Proto should be usable with ExtendedReferenceEvaluator
        ref = ExtendedReferenceEvaluator(artifact)
        X = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        (Y,) = ref.run(None, {"X": X})
        np.testing.assert_allclose(Y, X + X)

    def test_to_onnx_function_with_initializers_returns_artifact(self):
        """Stores native function pieces with externally owned initializer values."""
        np_weights = np.arange(6).reshape((2, 3)).astype(np.float32)
        artifact = ExportArtifact(
            proto=oh.make_function(
                "test_domain",
                "linear",
                ["X", "weights"],
                ["Y"],
                [oh.make_node("MatMul", ["X", "weights"], ["Y"])],
                [oh.make_opsetid("", 18)],
            ),
            function=FunctionPieces(
                initializers_name=["weights"],
                initializers_dict={"weights": np_weights},
                initializers_renaming={"weights": "weights"},
            ),
        )

        self.assertIsInstance(artifact, ExportArtifact)
        self.assertIsInstance(artifact.proto, onnx.FunctionProto)
        # function field carries the initializer data
        self.assertIsNotNone(artifact.function)
        self.assertIsInstance(artifact.function, FunctionPieces)
        self.assertIsNotNone(artifact.function.initializers_name)
        self.assertIsNotNone(artifact.function.initializers_dict)
        self.assertIsNotNone(artifact.function.initializers_renaming)
        self.assertGreater(len(artifact.function.initializers_name), 0)

    def test_compute_node_stats_on_artifact(self):
        """ExportArtifact.compute_node_stats populates report.node_stats."""
        artifact = ExportArtifact(proto=_make_matmul_model())
        result = artifact.compute_node_stats()
        self.assertIs(result, artifact)
        self.assertIsNotNone(artifact.report)
        self.assertIsInstance(artifact.report, ExportReport)
        self.assertGreater(len(artifact.report.node_stats), 0)
        op_types = {row["op_type"] for row in artifact.report.node_stats}
        self.assertIn("MatMul", op_types)
        self.assertIn("Add", op_types)

    def test_compute_node_stats_no_op_on_function_proto(self):
        """compute_node_stats on a FunctionProto artifact does nothing."""
        artifact = ExportArtifact(proto=onnx.FunctionProto())
        artifact.compute_node_stats()
        # report stays None (or empty node_stats) — no crash
        if artifact.report is not None:
            self.assertEqual(artifact.report.node_stats, [])

    @skipif_ci_windows("issue with excel")
    def test_save_includes_node_stats_in_excel(self):
        """Saves an Excel file with node counts populated automatically."""
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            return
        import pandas

        artifact = ExportArtifact(
            proto=_make_matmul_model(), report=ExportReport(extra={"time_total": 0.1})
        )
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = os.path.join(tmp, "model.onnx")
            artifact.save(path)
            excel_path = os.path.join(tmp, "model.xlsx")
            self.assertTrue(os.path.exists(excel_path))
            sheets = pandas.ExcelFile(excel_path).sheet_names
            self.assertIn("node_stats", sheets)
            df_ns = pandas.read_excel(excel_path, sheet_name="node_stats")
            self.assertIn("op_type", df_ns.columns)
            self.assertIn("count", df_ns.columns)
            op_types = set(df_ns["op_type"].tolist())
            self.assertIn("MatMul", op_types)
            self.assertIn("Add", op_types)
            self.assertEqual(list(df_ns.columns), ["op_type", "count"])
            self.assertEqual(set(sheets), {"extra", "node_stats"})


class TestGenerationPipeline(ExtTestCase):
    def _pipeline(self):
        return GenerationPipeline(
            configs={"config.json": '{"a": 1, "transformers_version": "1"}'},
            eos_token_ids=[2, 3],
            pad_token_id=0,
            name="tiny",
        )

    def test_save_writes_metadata_and_config_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.pipeline")
            self._pipeline().save(_make_simple_model(), path)
            loaded = onnx.load(path)
            self.assertIsInstance(loaded, onnx.PipelineProto)
            self.assertEqual(GenerationPipeline.from_proto(loaded), self._pipeline())
            self.assertEqual(list(loaded.eos_token_ids), [2, 3])
            with open(os.path.join(folder, "config.json")) as f:
                self.assertEqual(f.read(), '{"a": 1, "transformers_version": "1"}')

    def test_save_keeps_existing_identical_config(self):
        with tempfile.TemporaryDirectory() as folder:
            config = os.path.join(folder, "config.json")
            with open(config, "w") as f:
                f.write('{"transformers_version": "2", "a": 1}')
            self._pipeline().save(_make_simple_model(), os.path.join(folder, "m.pipeline"))
            with open(config) as f:
                self.assertEqual(f.read(), '{"transformers_version": "2", "a": 1}')

    def test_save_rejects_conflicting_config(self):
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "config.json"), "w") as f:
                f.write('{"a": 2}')
            path = os.path.join(folder, "m.pipeline")
            with self.assertRaisesRegex(ValueError, "differs from the configuration"):
                self._pipeline().save(_make_simple_model(), path)
            self.assertFalse(os.path.exists(path))

    def test_save_rejects_wrong_extension(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "m.onnx")
            with self.assertRaisesRegex(ValueError, "must end with"):
                self._pipeline().save(_make_simple_model(), path)
            self.assertEqual(os.listdir(folder), [])

    def test_from_proto_ignores_unknown_metadata(self):
        pipeline = self._pipeline().make_proto(_make_simple_model())
        pipeline.metadata_props.add(key="../outside.json", value="{}")
        restored = GenerationPipeline.from_proto(pipeline)
        self.assertEqual(restored.configs, self._pipeline().configs)
        self.assertEqual(restored.metadata, {"../outside.json": "{}"})
        with tempfile.TemporaryDirectory() as folder:
            restored.write_configs(folder)
            self.assertEqual(os.listdir(folder), ["config.json"])
            self.assertIn(
                "../outside.json",
                {p.key for p in restored.make_proto(_make_simple_model()).metadata_props},
            )
        with self.assertRaisesRegex(ValueError, "Unexpected configuration file"):
            GenerationPipeline(configs={"../outside.json": "{}"}).write_configs("unused")

    def test_from_proto_rejects_unsupported_pipeline(self):
        pipeline = self._pipeline().make_proto(_make_simple_model())
        pipeline.input_ids_name = "tokens"
        with self.assertRaisesRegex(ValueError, "input_ids_name"):
            GenerationPipeline.from_proto(pipeline)
        pipeline = self._pipeline().make_proto(_make_simple_model())
        pipeline.decode.CopyFrom(_make_simple_model())
        with self.assertRaisesRegex(ValueError, "decode"):
            GenerationPipeline.from_proto(pipeline)

    def test_artifact_load_pipeline_with_external_weights(self):
        X = oh.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [4])
        Y = oh.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [4])
        weight = oh.make_tensor("W", onnx.TensorProto.FLOAT, [4], [1.0, 2.0, 3.0, 4.0])
        graph = oh.make_graph([oh.make_node("Add", ["X", "W"], ["Y"])], "g", [X], [Y], [weight])
        model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)])
        with tempfile.TemporaryDirectory() as folder:
            onnx_path = os.path.join(folder, "m.onnx")
            onnx.save(model, onnx_path, save_as_external_data=True, size_threshold=0)
            prefill = onnx.load(onnx_path, load_external_data=False)
            path = os.path.join(folder, "m.pipeline")
            self._pipeline().save(prefill, path)
            restored = ExportArtifact.load(path)
            got = restored.proto.graph.initializer[0]
            self.assertFalse(len(got.external_data))
            self.assertEqual(oh.tensor_dtype_to_np_dtype(got.data_type), np.float32)
            with tempfile.TemporaryDirectory() as other:
                restored.save(os.path.join(other, "copy.pipeline"))
                saved = onnx.load(os.path.join(other, "copy.pipeline"))
                self.assertFalse(len(saved.prefill.graph.initializer[0].external_data))

    def test_artifact_save_and_load_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "m.pipeline")
            artifact = ExportArtifact(proto=_make_simple_model(), pipeline=self._pipeline())
            saved = artifact.save(path)
            self.assertIsInstance(saved, onnx.PipelineProto)
            restored = ExportArtifact.load(path)
            self.assertEqual(restored.pipeline, self._pipeline())
            self.assertEqual([n.op_type for n in restored.proto.graph.node], ["Identity"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
