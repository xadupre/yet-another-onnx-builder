"""Tests the converter bridge against the published native onnx-light wheel."""

import importlib.util
import importlib.metadata
import gc
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest
import weakref

import numpy
from onnx_light import onnx
from onnx_light.onnx import checker
from onnx_light.onnx.reference import ReferenceEvaluator


def requires_onnxruntime():
    """Skips a test if :epkg:`onnxruntime` is not installed."""
    return unittest.skipUnless(
        importlib.util.find_spec("onnxruntime"), "onnxruntime not installed"
    )


@unittest.skipUnless(importlib.util.find_spec("onnx_light"), "onnx-light wheel is not installed")
class TestOnnxLightGraphBuilder(unittest.TestCase):
    def make_builder(self, *args, **kwargs):
        from yobx.builder.onnxlight import OnnxLightGraphBuilder

        return OnnxLightGraphBuilder(*args, **kwargs)

    @requires_onnxruntime()
    def test_runtime_compatible_ir_versions(self):
        import onnxruntime

        values = numpy.array([1.0, -2.0], dtype=numpy.float32)
        for opset, ir_version in [(21, 10), (23, 11), (24, 12), (25, 13), (26, 13), (27, 13)]:
            with self.subTest(opset=opset):
                builder = self.make_builder(opset)
                builder.make_tensor_input("X", onnx.TensorProto.FLOAT, [2])
                builder.op.Identity("X", outputs=["Y"])
                builder.make_tensor_output("Y")
                model = builder.to_onnx(optimize=False).proto
                self.assertEqual(model.ir_version, ir_version)
                self.assertEqual({o.domain: o.version for o in model.opset_import}, {"": opset})
                session = onnxruntime.InferenceSession(
                    model.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                numpy.testing.assert_array_equal(session.run(None, {"X": values})[0], values)

    def test_import_model_with_anonymous_dimensions(self):
        from onnx_light.onnx import helper

        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("Identity", ["X"], ["Y"])],
                "anonymous_dimensions",
                [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, ["batch", 2])],
                [helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, ["batch", 2])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        for value in [*model.graph.input, *model.graph.output]:
            value.type.tensor_type.shape.dim[0].ClearField("dim_param")
        builder = self.make_builder(model)
        self.assertEqual(builder.get_shape("X"), ("X_dim_0", 2))
        self.assertFalse(model.graph.input[0].type.tensor_type.shape.dim[0].HasField("dim_param"))
        self.assertEqual(
            builder.to_native(optimize=False)
            .graph.input[0]
            .type.tensor_type.shape.dim[0]
            .dim_param,
            "X_dim_0",
        )

    def test_graph_interface_does_not_build_graph(self):
        builder = self.make_builder(18)

        def fail():
            raise AssertionError("Reading graph descriptors must not assemble the graph.")

        builder.inner_builder.build_graph = fail
        builder.inner_builder.to_onnx = fail
        self.assertEqual(builder.input_names, [])
        self.assertEqual(builder.output_names, [])
        inputs, outputs = builder.inputs, builder.outputs
        self.assertIs(inputs, builder.inner_builder.inputs)
        self.assertIs(outputs, builder.inner_builder.outputs)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 2))
        builder.make_tensor_input("Y", onnx.TensorProto.FLOAT, ("batch", 2))
        builder.op.Add("X", "Y", outputs=["sum"])
        weight = builder.make_initializer("weight", numpy.ones(2, dtype=numpy.float32))
        builder.op.Neg("sum", outputs=["negative"])
        builder.set_shape("negative", ("result_batch", 2))
        builder.make_tensor_output(["negative", "sum"])
        self.assertEqual(builder.input_names, ["X", "Y"])
        self.assertEqual(builder.output_names, ["negative", "sum"])
        self.assertEqual([str(value.name) for value in inputs], ["X", "Y"])
        self.assertEqual([str(value.name) for value in outputs], ["negative", "sum"])
        self.assertEqual(
            builder.outputs[0].type.tensor_type.shape.dim[0].dim_param, "result_batch"
        )
        self.assertEqual([str(node.op_type) for node in builder.nodes], ["Add", "Neg"])
        self.assertIs(builder.nodes[-1], builder.last_added_node)
        self.assertIs(builder.initializers_dict[weight], builder.initializers_dict[weight])
        builder.inner_builder.remove_unused_nodes()
        self.assertNotIn(weight, builder.initializers_dict)
        self.assertEqual(len(builder.functions), 0)

    def test_function_registry_does_not_export_model(self):
        from yobx.builder.onnxlight import FunctionOptions

        child = self.make_builder(18)
        child.make_tensor_input("X", onnx.TensorProto.FLOAT, (2,))
        child.make_tensor_output(child.op.Neg("X"))
        builder = self.make_builder(18)

        def fail():
            raise AssertionError("Reading function definitions must not export the model.")

        builder.inner_builder.to_onnx = fail
        _, key = builder.make_local_function(
            child,
            FunctionOptions(name="Negate", domain="local"),
            metadata_props={"source": "test"},
            infer_shapes=False,
        )
        self.assertTrue(builder.inner_builder.has_local_function(key[1], key[0]))
        function = builder.functions[key]
        self.assertEqual(function.node[0].op_type, "Neg")
        self.assertEqual(
            {str(prop.key): str(prop.value) for prop in function.metadata_props},
            {"source": "test"},
        )
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2,))
        builder.make_node(key[1], ["X"], ["Y"], domain=key[0])
        builder.make_tensor_output("Y")
        self.assertEqual(builder.inline_functions(), 1)
        self.assertNotIn(key, builder.functions)
        self.assertEqual(builder.nodes[0].op_type, "Neg")

        imported = self.make_builder(
            onnx.helper.make_model(
                onnx.helper.make_graph(
                    [onnx.helper.make_node(key[1], ["X"], ["Y"], domain=key[0])],
                    "graph",
                    [onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [2])],
                    [onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [2])],
                ),
                functions=[function],
                opset_imports=[
                    onnx.helper.make_opsetid("", 18),
                    onnx.helper.make_opsetid(key[0], 1),
                ],
            )
        )
        imported.inner_builder.to_onnx = fail
        self.assertIn(key, imported.functions)
        self.assertEqual(imported.inline_functions(), 1)
        self.assertNotIn(key, imported.functions)
        self.assertEqual(imported.nodes[0].op_type, "Neg")

    def test_imported_graph_interface_preserves_metadata(self):
        from onnx_light.onnx import helper

        input_info = helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, (5, 3))
        input_info.doc_string = "source"
        output_info = helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, None)
        output_info.doc_string = "result"
        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("Identity", ["X"], ["Y"])], "graph", [input_info], [output_info]
            ),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        builder = self.make_builder(model)
        self.assertEqual(builder.inputs[0].doc_string, "source")
        self.assertEqual(builder.outputs[0].doc_string, "result")
        self.assertEqual(builder.outputs[0].type.tensor_type.shape.dim[0].dim_value, 5)
        builder.op.Neg("Y")
        self.assertEqual(builder.inputs[0].doc_string, "source")
        self.assertEqual(builder.inputs[0].type.tensor_type.shape.dim[0].dim_value, 5)
        self.assertEqual(builder.output_names, ["Y"])

    def test_unused_input_update_preserves_metadata_and_forwarded_output(self):
        helper = onnx.helper
        value = helper.make_tensor_value_info("sizes", onnx.TensorProto.INT64, ["n"])
        value.doc_string = "shape input"
        model = helper.make_model(
            helper.make_graph([], "graph", [value], [value]),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        builder = self.make_builder(model)
        builder.set_value_shape("sizes", (2, 3))
        builder.set_shape("sizes", (2,))
        self.assertEqual(builder.value_as_shape("sizes"), (2, 3))
        self.assertEqual(builder.inputs[0].doc_string, "shape input")
        for descriptor in (builder.inputs[0], builder.outputs[0]):
            self.assertEqual(descriptor.type.tensor_type.shape.dim[0].dim_value, 2)
        exported = builder.to_native(optimize=False, inline=False)
        checker.check_model(exported)
        self.assertEqual(exported.graph.input[0].doc_string, "shape input")
        self.assertEqual(exported.graph.input[0].type.tensor_type.shape.dim[0].dim_value, 2)
        self.assertEqual(exported.graph.output[0].type.tensor_type.shape.dim[0].dim_value, 2)

    def test_remove_unused_option(self):
        from yobx.builder.onnxlight import OnnxLightOptimizationOptions

        for remove_unused in (False, True):
            for constant_folding in (False, True):
                with self.subTest(remove_unused=remove_unused, constant_folding=constant_folding):
                    builder = self.make_builder(
                        18,
                        optimization_options=OnnxLightOptimizationOptions(
                            patterns=[],
                            remove_unused=remove_unused,
                            constant_folding=constant_folding,
                        ),
                    )
                    builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3))
                    builder.op.Abs("X", outputs=["unused"])
                    builder.op.Identity("X", outputs=["Y"])
                    builder.make_tensor_output("Y")
                    op_types = [node.op_type for node in builder.to_native().graph.node]
                    self.assertEqual(
                        op_types, ["Identity"] if remove_unused else ["Abs", "Identity"]
                    )

    def test_optimize_keeps_named_boundaries(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3))
        builder.op.Identity("X", outputs=["unused_relay"])
        builder.op.Abs("X", outputs=["relay"])
        builder.op.Identity("relay", outputs=["Y"])
        builder.op.Neg("X", outputs=["unused"])
        builder.make_tensor_output("Y")

        model = builder.to_onnx(keep_names={"relay", "unused_relay"}).get_proto()
        self.assertEqual([o.name for o in model.graph.output], ["Y"])
        self.assertEqual(
            {name for node in model.graph.node for name in node.output},
            {"relay", "unused_relay", "Y"},
        )
        checker.check_model(model)

    def test_converter_metadata_and_scalar_initializers(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 4), device=-1)
        dim = builder.unique_dimension_name("batch")
        self.assertTrue(dim.startswith("batch"))
        self.assertNotEqual(dim, "batch")
        self.assertNotEqual(builder.unique_dimension_name("batch"), dim)
        builder.make_tensor_input("Y")
        builder.set_type_shape_or_rank("Y", "X")
        self.assertEqual(builder.get_shape("Y"), ("batch", 4))
        self.assertEqual(builder.get_device("Y"), -1)
        name = builder.make_initializer("weight", numpy.int64(4), parameter_name="layer.weight")
        self.assertEqual(name, "layer.weight")
        self.assertEqual(builder.get_shape(name), ())
        self.assertEqual(builder.get_constant(name).dtype, numpy.dtype("int64"))
        with self.assertRaises(TypeError):
            builder.set_device("Y", "cuda")

    def test_device_annotations_copy_only_explicit_inputs(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, [2], device=0)
        builder.make_tensor_input("P", onnx.TensorProto.INT64, [1], device=-1)
        shape = builder.op.Shape("X")
        self.assertEqual(builder.inner_builder.get_device(shape), -1)
        self.assertFalse(builder.inner_builder.has_device("X"))

        builder.set_device(shape, 1)
        self.assertEqual(builder.get_device(shape), 1)
        self.assertEqual(builder.inner_builder.get_device(shape), -1)
        builder.set_device(shape, -2)
        self.assertFalse(builder.has_device(shape))
        with self.assertRaises(KeyError):
            builder.get_device(shape)
        self.assertEqual(builder.inner_builder.get_device(shape), -1)

        child = builder.make_subset_builder(["X", "P", shape])
        self.assertEqual(child.get_device("X"), 0)
        self.assertEqual(child.get_device("P"), -1)
        self.assertFalse(child.has_device(shape))
        self.assertFalse(child.inner_builder.has_device("X"))
        child.set_device("X", -2)
        self.assertFalse(child.has_device("X"))
        self.assertEqual(builder.get_device("X"), 0)

    def test_device_annotations_do_not_constrain_export_rewrites(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, [2])
        alias = builder.op.Identity("X")
        builder.make_tensor_output(builder.op.Neg(alias))
        baseline = builder.to_native()
        self.assertEqual([node.op_type for node in baseline.graph.node], ["Neg"])

        builder.set_device("X", 0)
        builder.set_device(alias, -1)
        self.assertFalse(builder.inner_builder.has_device(alias))
        self.assertEqual(builder.to_native().SerializeToString(), baseline.SerializeToString())
        self.assertEqual(builder.get_device(alias), -1)

    def test_folded_float_constant_roundtrip(self):
        builder = self.make_builder(18)
        builder.op.Constant(value_float=3.14, outputs=["Y"])
        builder.make_tensor_output("Y")
        model = builder.to_native()
        self.assertEqual(len(model.graph.node), 0)
        model = self.make_builder(model).to_native()
        actual = ReferenceEvaluator(model).run(None, {})[0]
        numpy.testing.assert_array_equal(actual, numpy.asarray(3.14, dtype=numpy.float32))

    def test_constant_where_bfloat16(self):
        from ml_dtypes import bfloat16
        from yobx.builder.onnxlight import OnnxLightOptimizationOptions
        from yobx.reference import ExtendedReferenceEvaluator

        for dtype in (numpy.float32, bfloat16):
            with self.subTest(dtype=dtype):
                builder = self.make_builder(
                    18, optimization_options=OnnxLightOptimizationOptions(patterns=[])
                )
                builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2,))
                builder.op.Where(
                    numpy.array([True, False]),
                    numpy.array([1, 2], dtype=dtype),
                    numpy.array([-3, -4], dtype=dtype),
                    outputs=["selected"],
                )
                builder.op.Cast("selected", to=onnx.TensorProto.FLOAT, outputs=["converted"])
                builder.op.Add("X", "converted", outputs=["Y"])
                builder.make_tensor_output("Y")
                model = builder.to_native()
                self.assertEqual(
                    any(node.op_type == "Where" for node in model.graph.node), dtype is bfloat16
                )
                actual = ExtendedReferenceEvaluator(model).run(
                    None, {"X": numpy.array([10, 20], dtype=numpy.float32)}
                )[0]
                numpy.testing.assert_array_equal(
                    actual, numpy.array([11, 16], dtype=numpy.float32)
                )

    @requires_onnxruntime()
    def test_constant_reduce_prod_dtype_support(self):
        import onnxruntime
        from yobx.builder.onnxlight import OnnxLightOptimizationOptions

        for dtype, tensor_type in (
            (numpy.float32, onnx.TensorProto.FLOAT),
            (numpy.int64, onnx.TensorProto.INT64),
        ):
            with self.subTest(dtype=dtype):
                builder = self.make_builder(
                    18,
                    ir_version=10,
                    optimization_options=OnnxLightOptimizationOptions(patterns=[]),
                )
                builder.make_tensor_input("X", tensor_type, (2,))
                builder.op.ReduceProd(
                    numpy.array([2, 3, 4], dtype=dtype),
                    numpy.array([0], dtype=numpy.int64),
                    outputs=["product"],
                    keepdims=0,
                )
                builder.op.Add("X", "product", outputs=["Y"])
                builder.make_tensor_output("Y")
                model = builder.to_native()
                self.assertEqual(
                    any(node.op_type == "ReduceProd" for node in model.graph.node),
                    dtype is numpy.int64,
                )
                session = onnxruntime.InferenceSession(
                    model.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                actual = session.run(None, {"X": numpy.array([1, 2], dtype=dtype)})[0]
                numpy.testing.assert_array_equal(actual, numpy.array([25, 26], dtype=dtype))

    def test_native_function_export_constants_and_parameters(self):
        from yobx.builder.onnxlight import FunctionOptions

        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 4))
        weights = numpy.arange(12, dtype=numpy.float32).reshape(4, 3)
        builder.op.MatMul("X", weights, outputs=["Y"])
        builder.make_tensor_output("Y")
        feeds = {"X": numpy.arange(8, dtype=numpy.float32).reshape(2, 4)}
        for return_initializer in (False, True):
            with self.subTest(return_initializer=return_initializer):
                artifact = builder.to_onnx(
                    optimize=False,
                    function_options=FunctionOptions(
                        name="Linear", domain="custom", return_initializer=return_initializer
                    ),
                )
                self.assertIsInstance(artifact.proto, onnx.FunctionProto)
                self.assertEqual(str(artifact.proto.name), "Linear")
                values = {**feeds, **artifact.function.initializers_dict}
                actual = ReferenceEvaluator(artifact.proto).run(None, values)[0]
                numpy.testing.assert_array_equal(actual, feeds["X"] @ weights)
                self.assertEqual(len(artifact.proto.input), 2 if return_initializer else 1)
        self.assertEqual(len(builder.initializers_dict), 1)

    def test_export_removes_stale_execution_hints(self):
        from onnx_light.onnx import helper

        first = helper.make_node("Sin", ["X"], ["intermediate"])
        first.metadata_props.add(key="onnx_light.release_after", value="X")
        first.metadata_props.add(key="onnx_light.inplace_reuse", value="0:0:equal")
        first.metadata_props.add(key="custom-note", value="preserved")
        model = helper.make_model(
            helper.make_graph(
                [first, helper.make_node("Add", ["intermediate", "X"], ["Y"])],
                "stale_release",
                [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [2])],
                [helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [2])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                exported = self.make_builder(model).to_native(optimize=optimize)
                metadata = {
                    str(prop.key): str(prop.value)
                    for prop in exported.graph.node[0].metadata_props
                }
                self.assertEqual(metadata["custom-note"], "preserved")
                self.assertNotIn("onnx_light.release_after", metadata)
                self.assertNotIn("onnx_light.inplace_reuse", metadata)
                x = numpy.array([0.25, 0.5], dtype=numpy.float32)
                actual = ReferenceEvaluator(exported).run(None, {"X": x})[0]
                numpy.testing.assert_allclose(actual, numpy.sin(x) + x)

    def test_native_local_function_division_by_constant(self):
        from yobx.builder.onnxlight import FunctionOptions

        for reciprocal in (False, True):
            for inline in (False, True):
                with self.subTest(reciprocal=reciprocal, inline=inline):
                    function = self.make_builder(18)
                    function.make_tensor_input("X", onnx.TensorProto.FLOAT, (2,))
                    constant = numpy.array([2.0], dtype=numpy.float32)
                    inputs = [constant, "X"] if reciprocal else ["X", constant]
                    function.op.Div(*inputs, outputs=["Y"])
                    function.make_tensor_output("Y")
                    builder = self.make_builder(18)
                    builder.make_tensor_input("A", onnx.TensorProto.FLOAT, (2,))
                    _, key = builder.make_local_function(
                        function,
                        FunctionOptions(
                            name="Divide", domain="custom", move_initializer_to_constant=True
                        ),
                    )
                    builder.make_node(key[1], ["A"], ["B"], domain=key[0])
                    builder.make_tensor_output("B")
                    model = builder.to_native(inline=inline)
                    checker.check_model(model)
                    self.assertEqual(
                        [
                            (str(f.domain), str(f.name))
                            for f in model.functions
                            if f.domain == "custom"
                        ],
                        [] if inline else [key],
                    )
                    value = numpy.array([4.0, 8.0], dtype=numpy.float32)
                    actual = ReferenceEvaluator(model).run(None, {"A": value})[0]
                    expected = constant / value if reciprocal else value / constant
                    numpy.testing.assert_array_equal(actual, expected)

    def test_native_local_function_converter_registration(self):
        from yobx.builder.onnxlight import FunctionOptions

        function = self.make_builder(18)
        function.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 4))
        weights = numpy.ones((4, 3), dtype=numpy.float32)
        function.op.MatMul("X", weights, outputs=["Y"])
        function.make_tensor_output("Y")
        builder = self.make_builder(18)
        builder.make_tensor_input("A", onnx.TensorProto.FLOAT, (2, 4))
        initializers, key = builder.make_local_function(
            function,
            FunctionOptions(name="Linear", domain="custom", move_initializer_to_constant=True),
        )
        self.assertEqual(initializers, [])
        self.assertEqual(key, ("custom", "Linear"))
        builder.make_node(key[1], ["A"], ["B"], domain=key[0])
        self.assertEqual(builder.get_shape("B"), (2, 3))
        builder.make_tensor_output("B")
        feeds = {"A": numpy.ones((2, 4), dtype=numpy.float32)}
        for inline in (False, True):
            with self.subTest(inline=inline):
                model = builder.to_native(optimize=False, inline=inline)
                self.assertEqual(len(model.functions), 0 if inline else 1)
                actual = ReferenceEvaluator(model).run(None, feeds)[0]
                numpy.testing.assert_array_equal(actual, feeds["A"] @ weights)

    def test_native_local_function_renames_exact_division(self):
        from yobx.builder.onnxlight import FunctionOptions

        function = self.make_builder(18)
        function.make_tensor_input("X", onnx.TensorProto.FLOAT, ("n",))
        function.op.Reshape("X", numpy.array([2, -1], dtype=numpy.int64), outputs=["Y"])
        function.make_tensor_output("Y")

        for dim, expected in (("batch", "batch/:2"), ("batch+2", "(batch+2)/:2")):
            with self.subTest(dim=dim):
                builder = self.make_builder(18)
                builder.make_tensor_input("A", onnx.TensorProto.FLOAT, (dim,))
                initializers, key = builder.make_local_function(
                    function,
                    FunctionOptions(
                        name="ReshapeByTwo", domain="custom", move_initializer_to_constant=True
                    ),
                )
                builder.make_node(key[1], ["A", *initializers], ["B"], domain=key[0])
                self.assertEqual(builder.get_shape("B"), (2, expected))

    def test_native_local_function_with_explicit_output_annotations(self):
        from yobx.builder.onnxlight import FunctionOptions

        opsets = {"": 18, "custom": 1}
        function = self.make_builder(opsets)
        function.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3))
        function.make_node("Unknown", ["X"], ["Y"], domain="custom", _infer_shapes=False)
        function.set_type("Y", onnx.TensorProto.FLOAT)
        function.set_shape("Y", (2, 3))
        function.make_tensor_output("Y")

        builder = self.make_builder(opsets)
        builder.make_tensor_input("A", onnx.TensorProto.FLOAT, (2, 3))
        options = FunctionOptions(name="Opaque", domain="custom", merge_allowed=True)
        _, key = builder.make_local_function(function, options, infer_shapes=False)
        self.assertEqual(
            builder.make_local_function(function, options, infer_shapes=False)[1], key
        )
        with self.assertRaisesRegex(ValueError, "different shape inference mode"):
            builder.make_local_function(function, options)
        self.assertFalse(builder.shapes_context.has_custom_shape_inference_function(*key))
        builder.make_node(key[1], ["A"], ["B"], domain=key[0], _infer_shapes=False)
        builder.set_type("B", onnx.TensorProto.FLOAT)
        builder.set_shape("B", (2, 3))
        builder.make_tensor_output("B")
        model = builder.to_onnx(optimize=False, inline=False).proto
        checker.check_model(model)
        self.assertEqual(len(model.functions), 1)
        self.assertEqual(builder.get_shape("B"), (2, 3))

    def test_native_optimization_preserves_custom_domain_shapes(self):
        builder = self.make_builder({"": 18, "com.microsoft": 1})
        builder.make_tensor_input("A", onnx.TensorProto.FLOAT, ("batch", 4))
        builder.make_tensor_input("B", onnx.TensorProto.FLOAT, (3, 4))
        builder.make_node("CDist", ["A", "B"], ["Y"], domain="com.microsoft", metric="euclidean")
        builder.make_tensor_output("Y")
        model = builder.to_native(optimize=True)
        self.assertEqual(
            ("batch", 3),
            tuple(
                dimension.dim_param or dimension.dim_value
                for dimension in model.graph.output[0].type.tensor_type.shape.dim
            ),
        )

    def test_inlining_preserves_native_rotary_fusions(self):
        from yobx.builder.onnxlight import OnnxLightOptimizationOptions
        from yobx.builder.onnxlight import FunctionOptions

        values = numpy.arange(48, dtype=numpy.float32).reshape(1, 2, 3, 8) / 48
        cos_half = numpy.full((1, 1, 3, 4), 0.8, dtype=numpy.float32)
        sin_half = numpy.full((1, 1, 3, 4), 0.6, dtype=numpy.float32)
        cosine = numpy.concatenate([cos_half, cos_half], axis=-1)
        sine = numpy.concatenate([sin_half, sin_half], axis=-1)
        rotated = numpy.concatenate([-values[..., 4:], values[..., :4]], axis=-1)
        expected = values * cosine + rotated * sine
        feeds = {"X": values, "cos_half": cos_half, "sin_half": sin_half}

        for standard in (False, True):
            with self.subTest(standard=standard):
                patterns = ["FunctionHalfRotaryEmbedding"]
                if standard:
                    patterns.append("RotaryEmbedding")
                builder = self.make_builder(
                    24, optimization_options=OnnxLightOptimizationOptions(patterns)
                )
                builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 2, 3, 8))
                for name in ("cos_half", "sin_half"):
                    builder.make_tensor_input(name, onnx.TensorProto.FLOAT, ("batch", 1, 3, 4))
                cos = builder.op.Concat("cos_half", "cos_half", axis=-1)
                sin = builder.op.Concat("sin_half", "sin_half", axis=-1)
                left, right = builder.op.Split(
                    "X", numpy.array([4, 4], dtype=numpy.int64), axis=-1, outputs=2
                )
                rotation = builder.op.Concat(builder.op.Neg(right), left, axis=-1)
                output = builder.op.Add(builder.op.Mul("X", cos), builder.op.Mul(rotation, sin))
                function = self.make_builder(24)
                function.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 2, 3, 8))
                function.op.Identity("X", outputs=["Y"])
                function.make_tensor_output("Y")
                _, key = builder.make_local_function(
                    function, FunctionOptions(name="PassThrough", domain="custom")
                )
                builder.make_node(key[1], [output], ["Y"], domain=key[0])
                builder.make_tensor_output("Y")

                artifact = builder.to_onnx(inline=True, return_optimize_report=True)
                model = artifact.proto
                checker.check_model(model)
                op_types = [node.op_type for node in model.graph.node]
                self.assertIn("RotaryEmbedding" if standard else "HalfRotaryEmbedding", op_types)
                self.assertNotIn("PassThrough", op_types)
                self.assertFalse(any(f.name == "PassThrough" for f in model.functions))
                if not standard:
                    self.assertTrue(any(f.name == "HalfRotaryEmbedding" for f in model.functions))
                applied = {row["pattern"] for row in artifact.report.stats}
                self.assertTrue(set(patterns).issubset(applied))
                actual = ReferenceEvaluator(model).run(None, feeds)[0]
                numpy.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
                repeated = builder.to_native(inline=True)
                self.assertIn(
                    "RotaryEmbedding" if standard else "HalfRotaryEmbedding",
                    [node.op_type for node in repeated.graph.node],
                )
                checker.check_model(repeated)
                numpy.testing.assert_allclose(
                    ReferenceEvaluator(repeated).run(None, feeds)[0],
                    expected,
                    rtol=1e-6,
                    atol=1e-6,
                )
                outer = self.make_builder(24)
                for name, shape in (
                    ("X", ("batch", 2, 3, 8)),
                    ("cos_half", ("batch", 1, 3, 4)),
                    ("sin_half", ("batch", 1, 3, 4)),
                ):
                    outer.make_tensor_input(name, onnx.TensorProto.FLOAT, shape)
                _, key = outer.make_local_function(
                    builder, FunctionOptions(name="FusedRotary", domain="custom"), optimize=True
                )
                outer.make_node(key[1], list(feeds), ["Y"], domain=key[0])
                outer.make_tensor_output("Y")
                nested = outer.to_native(inline=False, optimize=False)
                checker.check_model(nested)
                if not standard:
                    self.assertTrue(
                        any(f.name == "HalfRotaryEmbedding" for f in nested.functions)
                    )
                numpy.testing.assert_allclose(
                    ReferenceEvaluator(nested).run(None, feeds)[0], expected, rtol=1e-6, atol=1e-6
                )

    def test_inlining_preserves_native_attention_fusion(self):
        from yobx.builder.onnxlight import OnnxLightOptimizationOptions
        from yobx.builder.onnxlight import FunctionOptions

        builder = self.make_builder(
            24, optimization_options=OnnxLightOptimizationOptions(["FunctionAttention"])
        )
        builder.make_tensor_input("Q", onnx.TensorProto.FLOAT, (1, 2, 3, 4))
        for name in ("K", "V"):
            builder.make_tensor_input(name, onnx.TensorProto.FLOAT, (1, 2, 5, 4))
        builder.make_tensor_input("mask", onnx.TensorProto.BOOL, (1, 1, 3, 5))
        scale = numpy.array([0.5], dtype=numpy.float32)
        zero = numpy.array([0], dtype=numpy.float32)
        scores = builder.op.MatMul(
            builder.op.Mul("Q", scale),
            builder.op.Transpose(builder.op.Mul("K", scale), perm=[0, 1, 3, 2]),
        )
        bias = builder.op.Where("mask", zero, numpy.array([-numpy.inf], dtype=numpy.float32))
        probabilities = builder.op.Softmax(builder.op.Add(scores, bias), axis=-1)
        filtered = builder.op.Where(builder.op.IsNaN(probabilities), zero, probabilities)
        output = builder.op.MatMul(filtered, "V")
        function = self.make_builder(24)
        function.make_tensor_input("X", onnx.TensorProto.FLOAT, (1, 2, 3, 4))
        function.op.Identity("X", outputs=["Y"])
        function.make_tensor_output("Y")
        _, key = builder.make_local_function(
            function, FunctionOptions(name="PassThrough", domain="custom")
        )
        builder.make_node(key[1], [output], ["Y"], domain=key[0])
        builder.make_tensor_output("Y")

        artifact = builder.to_onnx(inline=True, return_optimize_report=True)
        checker.check_model(artifact.proto)
        self.assertIn("FunctionAttention", {row["pattern"] for row in artifact.report.stats})
        self.assertTrue(any(f.name.startswith("LocalAttention") for f in artifact.functions))
        self.assertFalse(any(f.name == "PassThrough" for f in artifact.functions))
        feeds = {
            "Q": numpy.arange(24, dtype=numpy.float32).reshape(1, 2, 3, 4) / 24,
            "K": numpy.arange(40, dtype=numpy.float32).reshape(1, 2, 5, 4) / 40,
            "V": numpy.arange(40, dtype=numpy.float32).reshape(1, 2, 5, 4) / 20,
            "mask": numpy.ones((1, 1, 3, 5), dtype=numpy.bool_),
        }
        feeds["mask"][..., 0, -1] = False
        scores = (feeds["Q"] * scale) @ numpy.swapaxes(feeds["K"] * scale, -1, -2)
        scores = numpy.where(feeds["mask"], scores, -numpy.inf)
        probabilities = numpy.exp(scores - scores.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        expected = probabilities @ feeds["V"]
        actual = ReferenceEvaluator(artifact.proto).run(None, feeds)[0]
        numpy.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_native_local_function_merge_and_rename(self):
        from yobx.builder.onnxlight import FunctionOptions

        function = self.make_builder(18)
        function.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3))
        function.op.Add("X", numpy.ones(3, dtype=numpy.float32), outputs=["Y"])
        function.make_tensor_output("Y")
        builder = self.make_builder(18)
        options = FunctionOptions(
            name="AddBias", domain="custom", return_initializer=True, merge_allowed=True
        )
        first = builder.make_local_function(function, options)
        second = builder.make_local_function(function, options)
        self.assertEqual(first, second)
        self.assertEqual(len(builder.functions), 1)
        self.assertEqual(len(builder.initializers_dict), 1)
        with self.assertRaisesRegex(ValueError, "already exists"):
            builder.make_local_function(
                function, FunctionOptions(name="AddBias", domain="custom")
            )
        _, renamed = builder.make_local_function(
            function, FunctionOptions(name="AddBias", domain="custom", rename_allowed=True)
        )
        self.assertEqual(renamed, ("custom", "AddBias_2"))
        self.assertEqual(len(builder.functions), 2)

    def test_native_local_function_merge_requires_matching_descriptors(self):
        from yobx.builder.onnxlight import FunctionOptions

        def make_function(rows):
            function = self.make_builder(18)
            function.make_tensor_input("X", onnx.TensorProto.FLOAT, (rows, 3))
            function.op.Add("X", numpy.ones(3, dtype=numpy.float32), outputs=["Y"])
            function.make_tensor_output("Y")
            return function

        builder = self.make_builder(18)
        options = FunctionOptions(
            name="AddBias",
            domain="custom",
            merge_allowed=True,
            rename_allowed=True,
            move_initializer_to_constant=True,
        )
        _, first_key = builder.make_local_function(make_function(2), options)
        _, second_key = builder.make_local_function(make_function(5), options)
        self.assertEqual(first_key, ("custom", "AddBias"))
        self.assertEqual(second_key, ("custom", "AddBias_2"))
        self.assertEqual(len(builder.functions), 2)

        builder.make_tensor_input("X2", onnx.TensorProto.FLOAT, (2, 3))
        builder.make_tensor_input("X5", onnx.TensorProto.FLOAT, (5, 3))
        builder.make_node(first_key[1], ["X2"], ["Y2"], domain=first_key[0])
        builder.make_node(second_key[1], ["X5"], ["Y5"], domain=second_key[0])
        self.assertEqual(builder.get_shape("Y2"), (2, 3))
        self.assertEqual(builder.get_shape("Y5"), (5, 3))

    def test_native_nested_functions_and_imported_annotations(self):
        from yobx.builder.onnxlight import FunctionOptions

        leaf = self.make_builder(18)
        leaf.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 3))
        leaf.op.Add("X", numpy.ones(3, dtype=numpy.float32), outputs=["Y"])
        leaf.make_tensor_output("Y")
        wrapper = self.make_builder(18)
        wrapper.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 3))
        wrapper.make_local_function(leaf, FunctionOptions(name="Bias", domain="custom"))
        wrapper.op.Neg(wrapper.op.Bias("X", domain="custom"), outputs=["Y"])
        wrapper.make_tensor_output("Y")

        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 3))
        builder.set_shape("X", (5, 3))
        options = FunctionOptions(name="NegativeBias", domain="custom", merge_allowed=True)
        first = builder.make_local_function(wrapper, options)
        self.assertEqual(builder.make_local_function(wrapper, options), first)
        self.assertEqual(len(builder.functions), 2)
        builder.op.Neg(builder.op.NegativeBias("X", domain="custom"), outputs=["Y"])
        builder.make_tensor_output("Y")
        self.assertEqual(builder.get_shape("Y"), (5, 3))

        imported = self.make_builder(builder.to_native(optimize=False, inline=False))
        imported.op.Bias("Y", domain="custom", outputs=["Z"])
        imported.make_tensor_output("Z")
        self.assertEqual(imported.get_shape("Z"), (5, 3))
        subset = imported.make_subset_builder(["X"], add_local_functions=True)
        subset.op.NegativeBias("X", domain="custom", outputs=["Z"])
        subset.make_tensor_output("Z")
        feeds = {"X": numpy.arange(15, dtype=numpy.float32).reshape(5, 3)}
        for inline in (False, True):
            for optimize in (False, True):
                with self.subTest(inline=inline, optimize=optimize):
                    model = imported.to_native(optimize=optimize, inline=inline)
                    checker.check_model(model)
                    self.assertEqual(
                        {str(f.name) for f in model.functions if f.domain == "custom"},
                        set() if inline else {"Bias", "NegativeBias"},
                    )
                    actual = ReferenceEvaluator(model).run(None, feeds)
                    numpy.testing.assert_array_equal(actual[0], feeds["X"] + 1)
                    numpy.testing.assert_array_equal(actual[1], feeds["X"] + 2)
                    model = subset.to_native(optimize=optimize, inline=inline)
                    checker.check_model(model)
                    numpy.testing.assert_array_equal(
                        ReferenceEvaluator(model).run(None, feeds)[0], -(feeds["X"] + 1)
                    )

    def test_native_nested_function_name_collisions(self):
        """Renames generated functions and their callers without merging distinct constants."""
        from onnx_light.onnx import helper, numpy_helper
        from yobx.builder.onnxlight import FunctionOptions

        for domain in ("onnx.light.rewriting", "custom.nested"):
            with self.subTest(domain=domain):
                builder = self.make_builder(18)
                builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3))
                builder.make_tensor_input("C", onnx.TensorProto.BOOL, ())
                for index in range(2):
                    constant = helper.make_function(
                        domain,
                        "PrepareInitializer_0",
                        [],
                        ["B"],
                        [
                            helper.make_node(
                                "Constant",
                                [],
                                ["B"],
                                value=numpy_helper.from_array(
                                    numpy.full(3, index + 1, dtype=numpy.float32)
                                ),
                            )
                        ],
                        [helper.make_opsetid("", 18)],
                    )
                    wrapper = helper.make_function(
                        domain,
                        "PrepareWrapper",
                        [],
                        ["B"],
                        [helper.make_node("PrepareInitializer_0", [], ["B"], domain=domain)],
                        [helper.make_opsetid(domain, 1)],
                    )
                    branch = helper.make_graph(
                        [
                            helper.make_node("PrepareWrapper", [], ["B"], domain=domain),
                            helper.make_node("Add", ["X", "B"], ["Y"]),
                        ],
                        "branch",
                        [],
                        [helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [2, 3])],
                    )
                    graph = helper.make_graph(
                        [
                            helper.make_node(
                                "If", ["C"], ["Y"], then_branch=branch, else_branch=branch
                            )
                        ],
                        "function",
                        [
                            helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [2, 3]),
                            helper.make_tensor_value_info("C", onnx.TensorProto.BOOL, []),
                        ],
                        [helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [2, 3])],
                    )
                    function = self.make_builder(
                        helper.make_model(
                            graph,
                            functions=[constant, wrapper],
                            opset_imports=[
                                helper.make_opsetid("", 18),
                                helper.make_opsetid(domain, 1),
                            ],
                        )
                    )
                    options = FunctionOptions(name=f"Bias{index}", domain="custom")
                    if index and domain == "custom.nested":
                        before = set(builder.functions)
                        with self.assertRaisesRegex(ValueError, "Conflicting nested"):
                            builder.make_local_function(function, options)
                        self.assertEqual(set(builder.functions), before)
                        continue
                    _, key = builder.make_local_function(function, options)
                    builder.make_node(key[1], ["X", "C"], [f"Y{index}"], domain=key[0])
                    builder.make_tensor_output(f"Y{index}")
                if domain == "onnx.light.rewriting":
                    self.assertIn((domain, "PrepareInitializer_0_2"), builder.functions)
                    self.assertIn((domain, "PrepareWrapper_2"), builder.functions)
                feeds = {"X": numpy.zeros((2, 3), dtype=numpy.float32)}
                for inline in (False, True):
                    model = builder.to_native(optimize=False, inline=inline)
                    checker.check_model(model)
                    for condition in (False, True):
                        actual = ReferenceEvaluator(model).run(
                            None, {**feeds, "C": numpy.array(condition)}
                        )
                        for index, value in enumerate(actual):
                            numpy.testing.assert_array_equal(value, feeds["X"] + index + 1)

    def test_native_imported_function_referenced_attribute(self):
        from onnx_light.onnx import helper

        attribute = onnx.AttributeProto()
        attribute.name = "alpha"
        attribute.ref_attr_name = "slope"
        attribute.type = onnx.AttributeProto.FLOAT
        node = helper.make_node("LeakyRelu", ["X"], ["Y"])
        node.attribute.append(attribute)
        function = helper.make_function(
            "custom",
            "Activation",
            ["X"],
            ["Y"],
            [node],
            [helper.make_opsetid("", 18)],
            attributes=["slope"],
        )
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "Activation", ["X"], ["activation"], domain="custom", slope=0.25
                    ),
                    helper.make_node("Neg", ["activation"], ["Y"]),
                ],
                "referenced_attribute",
                [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [2, 3])],
                [helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [2, 3])],
            ),
            functions=[function],
            opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("custom", 1)],
        )
        builder = self.make_builder(model)
        builder.op.Activation("Y", domain="custom", slope=0.5, outputs=["Z"])
        builder.make_tensor_output("Z")
        feeds = {"X": numpy.arange(-3, 3, dtype=numpy.float32).reshape(2, 3)}
        expected = -numpy.where(feeds["X"] < 0, feeds["X"] * 0.25, feeds["X"])
        for inline in (False, True):
            with self.subTest(inline=inline):
                exported = builder.to_native(inline=inline)
                checker.check_model(exported)
                actual = ReferenceEvaluator(exported).run(None, feeds)
                numpy.testing.assert_array_equal(actual[0], expected)
                numpy.testing.assert_array_equal(
                    actual[1], numpy.where(expected < 0, expected * 0.5, expected)
                )

    def test_native_nested_function_overloads(self):
        from onnx_light.onnx import helper
        from yobx.builder.onnxlight import FunctionOptions

        dtype = onnx.TensorProto.FLOAT
        child = self.make_builder(18)
        child.make_tensor_input("X", dtype, (2,))
        for overload, op in (("absolute", "Abs"), ("negative", "Neg")):
            function = helper.make_function(
                "custom",
                "Transform",
                ["X"],
                ["Y"],
                [helper.make_node(op, ["X"], ["Y"])],
                [helper.make_opsetid("", 18)],
            )
            function.overload = overload
            child.inner_builder.make_local_function(function)
        child.set_opset("custom", 1)
        for overload in ("absolute", "negative"):
            child.make_node("Transform", ["X"], [overload], domain="custom", overload=overload)
            child.make_tensor_output(overload)

        builder = self.make_builder(18)
        builder.make_tensor_input("X", dtype, (2,))
        _, key = builder.make_local_function(
            child, FunctionOptions(name="BothTransforms", domain="custom")
        )
        builder.make_node(key[1], ["X"], ["abs", "neg"], domain=key[0])
        builder.make_tensor_output(["abs", "neg"])
        overload_keys = {("custom", "Transform", name) for name in ("absolute", "negative")}
        self.assertEqual(set(builder.functions), overload_keys | {key})
        feeds = {"X": numpy.array([-2.0, 3.0], dtype=numpy.float32)}
        for inline in (False, True):
            with self.subTest(inline=inline):
                exported = builder.to_native(optimize=False, inline=inline)
                checker.check_model(exported)
                absolute, negative = ReferenceEvaluator(exported).run(None, feeds)
                numpy.testing.assert_array_equal(absolute, numpy.abs(feeds["X"]))
                numpy.testing.assert_array_equal(negative, -feeds["X"])

    def test_native_nested_function_merge_rejects_conflicting_body(self):
        from yobx.builder.onnxlight import FunctionOptions

        def make_wrapper(bias):
            leaf = self.make_builder(18)
            leaf.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3))
            leaf.op.Add("X", numpy.full(3, bias, dtype=numpy.float32), outputs=["Y"])
            leaf.make_tensor_output("Y")
            wrapper = self.make_builder(18)
            wrapper.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3))
            wrapper.make_local_function(leaf, FunctionOptions(name="Bias", domain="custom"))
            wrapper.op.Bias("X", domain="custom", outputs=["Y"])
            wrapper.make_tensor_output("Y")
            return wrapper

        builder = self.make_builder(18)
        options = FunctionOptions(name="Wrapper", domain="custom", merge_allowed=True)
        builder.make_local_function(make_wrapper(1), options)
        before = builder.to_native(optimize=False, inline=False).SerializeToString()
        with self.assertRaisesRegex(ValueError, "Conflicting nested local function"):
            builder.make_local_function(make_wrapper(2), options)
        self.assertEqual(
            builder.to_native(optimize=False, inline=False).SerializeToString(), before
        )

    def test_native_cleanup_removes_unused_initializers(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3))
        builder.make_initializer("unused", numpy.ones(3, dtype=numpy.float32))
        builder.op.Add("X", numpy.ones(3, dtype=numpy.float32), outputs=["Y"])
        builder.make_tensor_output("Y")
        builder.remove_unused()
        self.assertNotIn("unused", builder.initializers_dict)
        exported = builder.to_native()
        checker.check_model(exported)
        feeds = {"X": numpy.zeros((2, 3), dtype=numpy.float32)}
        numpy.testing.assert_array_equal(
            ReferenceEvaluator(exported).run(None, feeds)[0], feeds["X"] + 1
        )

    def test_native_export_tracks_captured_subgraph_values(self):
        from onnx_light.onnx import helper

        branch = helper.make_graph(
            [
                helper.make_node("Add", ["X", "bias"], ["sum"]),
                helper.make_node("Neg", ["sum"], ["branch_output"]),
            ],
            "branch",
            [],
            [helper.make_tensor_value_info("branch_output", onnx.TensorProto.FLOAT, [2])],
        )
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "Constant",
                        [],
                        ["bias"],
                        value=onnx.numpy_helper.from_array(
                            numpy.array([2, 3], dtype=numpy.float32)
                        ),
                    ),
                    helper.make_node(
                        "If", ["condition"], ["Y"], then_branch=branch, else_branch=branch
                    ),
                    helper.make_node("Identity", ["X"], ["unused"]),
                ],
                "captures",
                [
                    helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [2]),
                    helper.make_tensor_value_info("condition", onnx.TensorProto.BOOL, []),
                ],
                [helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [2])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        builder = self.make_builder(model)
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                exported = builder.to_native(optimize=optimize)
                checker.check_model(exported)
                for condition in (False, True):
                    result = ReferenceEvaluator(exported).run(
                        None,
                        {
                            "X": numpy.array([4, 5], dtype=numpy.float32),
                            "condition": numpy.array(condition),
                        },
                    )[0]
                    numpy.testing.assert_array_equal(
                        result, numpy.array([-6, -8], dtype=numpy.float32)
                    )

    def test_native_export_tracks_forwarded_subgraph_outputs(self):
        from onnx_light.onnx import helper

        branch = helper.make_graph(
            [helper.make_node("Identity", ["bias"], ["forwarded"])],
            "forward",
            [],
            [helper.make_tensor_value_info("forwarded", onnx.TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Identity", ["X"], ["bias"]),
                    helper.make_node(
                        "If", ["condition"], ["Y"], then_branch=branch, else_branch=branch
                    ),
                ],
                "forwarded_capture",
                [
                    helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1]),
                    helper.make_tensor_value_info("condition", onnx.TensorProto.BOOL, []),
                ],
                [helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                exported = self.make_builder(model).to_native(optimize=optimize)
                checker.check_model(exported)
                feeds = {"X": numpy.array([3], dtype=numpy.float32)}
                for condition in (False, True):
                    result = ReferenceEvaluator(exported).run(
                        None, {**feeds, "condition": numpy.array(condition)}
                    )[0]
                    numpy.testing.assert_array_equal(result, feeds["X"])

    def test_native_import_rejects_invalid_dependencies(self):
        from onnx_light.onnx import helper

        model = helper.make_model(
            helper.make_graph([], "empty", [], []), opset_imports=[helper.make_opsetid("", 18)]
        )
        model.graph.node.extend(
            [
                helper.make_node("Identity", ["B"], ["A"]),
                helper.make_node("Identity", ["A"], ["B"]),
            ]
        )
        with self.assertRaises(ValueError):
            self.make_builder(model)
        model.graph.ClearField("node")
        model.graph.node.append(helper.make_node("Identity", ["missing"], ["A"]))
        with self.assertRaisesRegex(ValueError, "missing"):
            self.make_builder(model)

    def test_dimension_materialization_uses_native_shape_operators(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 3))
        name = builder.get_dimension_as_result("batch")
        self.assertEqual(builder.get_shape(name), ())
        self.assertEqual(builder.value_as_shape(name), ("batch",))
        builder.make_tensor_output(name)
        model = builder.to_native(optimize=False)
        actual = ReferenceEvaluator(model).run(
            None, {"X": numpy.ones((5, 3), dtype=numpy.float32)}
        )[0]
        self.assertEqual(actual, 5)
        with self.assertRaisesRegex(ValueError, "No input shape"):
            builder.get_dimension_as_result("missing")

    def test_native_export_without_reference_imports(self):
        code = textwrap.dedent("""
            import importlib.abc
            import os
            import sys
            import tempfile

            blocked = (
                "onnx", "yobx.xbuilder", "yobx.reference"
            )

            class RejectReferenceImports(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if any(fullname == name or fullname.startswith(name + ".")
                           for name in blocked):
                        raise AssertionError("Non-native import attempted: " + fullname)
                    return None

            sys.meta_path.insert(0, RejectReferenceImports())

            from onnx_light import onnx
            from yobx.builder.onnxlight import (
                OnnxLightGraphBuilder, OnnxLightOptimizationOptions
            )

            options = OnnxLightOptimizationOptions(["TransposeTranspose"])
            builder = OnnxLightGraphBuilder(18, ir_version=8, optimization_options=options)
            builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("N", 3))
            builder.set_shape("X", ("batch", 3))
            transposed = builder.op.Transpose("X", perm=[1, 0])
            result = builder.op.Transpose(transposed, perm=[1, 0], outputs=["Y"])
            assert builder.get_shape(result) == ("batch", 3)
            assert builder.shapes_context.get(result).dtype == onnx.TensorProto.FLOAT
            builder.make_tensor_output(result)
            native = builder.to_native()
            assert isinstance(native, onnx.ModelProto)
            assert [str(node.op_type) for node in native.graph.node] == ["Identity"]
            assert native.ir_version == 8
            assert [str(opset.domain) for opset in native.opset_import] == [""]
            assert all(str(node.domain) == "" for node in native.graph.node)
            assert len(builder.to_native(optimize=False).graph.node) == 2
            artifact = builder.to_onnx(return_optimize_report=True)
            assert isinstance(artifact.proto, onnx.ModelProto)
            assert artifact.report.extra["rewrites"] == 1
            assert len(artifact.proto.graph.node) == 1
            from yobx.container import ExportArtifact
            with tempfile.TemporaryDirectory(dir=".") as directory:
                path = os.path.join(directory, "native.onnx")
                artifact.save(path)
                assert os.path.exists(os.path.join(directory, "native.xlsx"))
                reloaded = ExportArtifact.load(path)
                assert isinstance(reloaded.proto, onnx.ModelProto)
                assert len(reloaded.proto.graph.node) == 1

            original = builder.to_native(optimize=False)
            original.producer_name = "native-producer"
            original.producer_version = "sentinel-version"
            original.domain = "sentinel-domain"
            original.model_version = 42
            original.doc_string = "model documentation"
            original.graph.name = "original graph"
            original.graph.doc_string = "graph documentation"
            original.metadata_props.add(key="model-key", value="model-value")
            original.graph.metadata_props.add(key="graph-key", value="graph-value")
            original_bytes = original.SerializeToString()
            imported = OnnxLightGraphBuilder(original, optimization_options=options)
            restored = imported.to_native()
            assert [str(node.op_type) for node in restored.graph.node] == ["Identity"]
            assert restored.ir_version == original.ir_version == 8
            for field in ("producer_name", "producer_version", "domain",
                          "model_version", "doc_string"):
                assert getattr(restored, field) == getattr(original, field), field
            assert restored.graph.name == original.graph.name
            assert restored.graph.doc_string == original.graph.doc_string
            assert {str(p.key): str(p.value) for p in restored.metadata_props} == {
                "model-key": "model-value"
            }
            assert {str(p.key): str(p.value) for p in restored.graph.metadata_props} == {
                "graph-key": "graph-value"
            }
            assert original.SerializeToString() == original_bytes
            assert len(imported.to_native(optimize=False).graph.node) == 2
            reparsed = onnx.ModelProto()
            reparsed.ParseFromString(restored.SerializeToString())
            assert len(reparsed.graph.node) == 1
            overridden = OnnxLightGraphBuilder(original, ir_version=10)
            assert overridden.to_native(optimize=False).ir_version == 10

            default_ir = OnnxLightGraphBuilder(18)
            default_ir.make_tensor_input("X", onnx.TensorProto.FLOAT, [3])
            default_ir.make_tensor_output("X")
            assert default_ir.to_native(optimize=False).ir_version == (
                default_ir.inner_builder.to_onnx().ir_version
            )
            assert not any(
                module == name or module.startswith(name + ".")
                for module in sys.modules for name in blocked
            )
            print("native-only export and metadata roundtrip passed")
            """)
        root = Path(__file__).resolve().parents[3]
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]),
            },
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("native-only export and metadata roundtrip passed", result.stdout)

    def test_native_constant_folding_without_evaluator_import(self):
        code = textwrap.dedent("""
            import importlib.abc
            import sys
            import numpy

            class RejectEvaluatorImports(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    blocked = (
                        "onnx", "yobx.reference", "onnx_light.onnx.reference",
                        "onnx_light._reference",
                    )
                    if any(fullname == name or fullname.startswith(name + ".")
                           for name in blocked):
                        raise AssertionError("Evaluator import attempted: " + fullname)
                    return None

            sys.meta_path.insert(0, RejectEvaluatorImports())
            from yobx.builder.onnxlight import OnnxLightGraphBuilder
            from onnx_light.onnx import checker

            builder = OnnxLightGraphBuilder(18)
            builder.make_tensor_input("X", 1, (2, 3))
            shape = builder.op.Concat(
                numpy.array([2], dtype=numpy.int64),
                numpy.array([3], dtype=numpy.int64),
                axis=0,
            )
            builder.op.Reshape("X", shape, outputs=["Y"])
            builder.make_tensor_output("Y")
            model = builder.to_native()
            checker.check_model(model)
            assert all(str(node.op_type) != "Concat" for node in model.graph.node)
            assert builder.get_shape("Y") == (2, 3)
            print("native Concat folding without evaluator passed")
            """)
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join([os.getcwd(), os.environ.get("PYTHONPATH", "")]),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("native Concat folding without evaluator passed", result.stdout)

    def test_dynamic_add_native_engines(self):
        from onnx_light.onnx_core.graph_builder import GraphBuilder
        from onnx_light.onnx_core.shape_inference import ShapesContext
        from yobx.typing import GraphBuilderExtendedProtocol

        builder = self.make_builder(18)
        self.assertIsInstance(builder.inner_builder, GraphBuilder)
        self.assertIsInstance(builder.shapes_context, ShapesContext)
        self.assertIsInstance(builder, GraphBuilderExtendedProtocol)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 3))
        builder.make_tensor_input("Y", onnx.TensorProto.FLOAT, ("batch", 3))
        output = builder.op.Add("X", "Y", outputs="Z")
        self.assertEqual(output, "Z")
        self.assertEqual(builder.get_shape(output), ("batch", 3))
        self.assertEqual(builder.get_type(output), onnx.TensorProto.FLOAT)
        builder.make_tensor_output(output)
        artifact = builder.to_onnx(optimize=False, return_optimize_report=True)
        checker.check_model(artifact.proto)
        self.assertEqual(artifact.proto.ir_version, 8)
        self.assertEqual(artifact.report.extra["backend"], "onnx-light")
        self.assertEqual(builder.input_names, ["X", "Y"])
        self.assertEqual(builder.output_names, ["Z"])
        for batch in (1, 5):
            x = numpy.arange(batch * 3, dtype=numpy.float32).reshape(batch, 3)
            actual = ReferenceEvaluator(artifact.proto).run(None, {"X": x, "Y": x + 1})[0]
            numpy.testing.assert_array_equal(actual, x + x + 1)

    def test_native_pattern_report_and_import(self):
        from yobx.builder.onnxlight import OnnxLightOptimizationOptions

        source = onnx.helper.make_model(
            onnx.helper.make_graph(
                [
                    onnx.helper.make_node("Transpose", ["X"], ["T"], perm=[1, 0]),
                    onnx.helper.make_node("Transpose", ["T"], ["Y"], perm=[1, 0]),
                ],
                "original_graph",
                [onnx.helper.make_tensor_value_info("X", 1, ["N", 3])],
                [onnx.helper.make_tensor_value_info("Y", 1, ["N", 3])],
            ),
            opset_imports=[onnx.helper.make_opsetid("", 18)],
            ir_version=8,
            producer_name="metadata-producer",
            producer_version="version",
        )
        source.domain = "example"
        source.model_version = 42
        source.doc_string = "model documentation"
        source.graph.doc_string = "graph documentation"
        source.graph.metadata_props.add(key="graph-key", value="graph-value")
        source.metadata_props.add(key="custom", value="preserved")
        original_bytes = source.SerializeToString()
        builder = self.make_builder(
            source, optimization_options=OnnxLightOptimizationOptions(["TransposeTranspose"])
        )
        unoptimized = builder.to_onnx(optimize=False).proto
        self.assertEqual(len(unoptimized.graph.node), 2)
        artifact = builder.to_onnx(return_optimize_report=True)
        self.assertEqual([node.op_type for node in artifact.proto.graph.node], ["Identity"])
        self.assertEqual(artifact.report.extra["rewrites"], 1)
        self.assertEqual(artifact.report.stats[0]["pattern"], "TransposeTranspose")
        self.assertEqual(artifact.report.stats[0]["added"], 1)
        self.assertEqual(artifact.report.stats[0]["removed"], 2)
        for model in (
            unoptimized,
            artifact.proto,
            builder.to_native(optimize=False, inline=False),
        ):
            self.assertEqual(model.producer_name, source.producer_name)
            self.assertEqual(model.producer_version, source.producer_version)
            self.assertEqual(model.domain, source.domain)
            self.assertEqual(model.model_version, source.model_version)
            self.assertEqual(model.ir_version, source.ir_version)
            self.assertEqual(model.doc_string, source.doc_string)
            self.assertEqual(model.graph.doc_string, source.graph.doc_string)
            self.assertEqual(model.graph.name, source.graph.name)
            self.assertEqual(
                [(p.key, p.value) for p in model.graph.metadata_props],
                [(p.key, p.value) for p in source.graph.metadata_props],
            )
            self.assertEqual(
                [(p.key, p.value) for p in model.metadata_props],
                [(p.key, p.value) for p in source.metadata_props],
            )
        self.assertEqual(source.SerializeToString(), original_bytes)
        self.assertEqual(len(builder.to_onnx(optimize=False).proto.graph.node), 2)
        checker.check_model(artifact.proto)

    def test_native_pattern_report_aggregates_rewrites(self):
        from yobx.builder.onnxlight import OnnxLightOptimizationOptions

        for constant_folding in (False, True):
            with self.subTest(constant_folding=constant_folding):
                builder = self.make_builder(
                    18,
                    optimization_options=OnnxLightOptimizationOptions(
                        ["TransposeTranspose"], constant_folding=constant_folding
                    ),
                )
                for index in range(2):
                    name = f"X{index}"
                    builder.make_tensor_input(name, 1, (2, 3))
                    transposed = builder.op.Transpose(name, perm=[1, 0])
                    output = builder.op.Transpose(transposed, perm=[1, 0])
                    builder.make_tensor_output(output)
                artifact = builder.to_onnx(return_optimize_report=True)
                self.assertEqual(artifact.report.extra["rewrites"], 2)
                self.assertEqual(len(artifact.report.stats), 1)
                row = artifact.report.stats[0]
                self.assertEqual(row["pattern"], "TransposeTranspose")
                self.assertEqual(row["added"], 2)
                self.assertEqual(row["removed"], 4)
                self.assertGreater(row["time_in"], 0)
                checker.check_model(artifact.proto)

    def test_empty_patterns_are_really_empty(self):
        from yobx.builder.onnxlight import OnnxLightOptimizationOptions

        builder = self.make_builder(18, optimization_options=OnnxLightOptimizationOptions([]))
        builder.make_tensor_input("X", 1, ("N", 3))
        transposed = builder.op.Transpose("X", perm=[1, 0])
        output = builder.op.Transpose(transposed, perm=[1, 0])
        builder.make_tensor_output(output)
        artifact = builder.to_onnx(return_optimize_report=True)
        self.assertEqual(artifact.report.extra["rewrites"], 0)
        self.assertEqual([node.op_type for node in artifact.proto.graph.node], ["Transpose"] * 2)

    def test_shape_type_overrides_and_rank(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", 1, ("N", 3))
        native_builder = builder.inner_builder
        builder.set_type("X", 11)
        builder.set_shape("X", ("batch", 4))
        self.assertEqual(builder.shapes_context.get("X").dtype, 11)
        self.assertIs(builder.inner_builder, native_builder)
        self.assertEqual(builder.inputs[0].type.tensor_type.elem_type, 11)
        self.assertEqual(builder.inputs[0].type.tensor_type.shape.dim[1].dim_value, 4)
        self.assertEqual(native_builder.inputs[0].type.tensor_type.elem_type, 11)
        self.assertEqual(native_builder.inputs[0].type.tensor_type.shape.dim[1].dim_value, 4)
        self.assertEqual(builder.inner_builder.get_shape("X").dtype, 11)
        self.assertEqual(builder.inner_builder.get_shape("X").shape.dims(), ["batch", 4])
        output = builder.op.Identity("X")
        self.assertEqual(builder.get_type(output), 11)
        self.assertEqual(builder.get_shape(output), ("batch", 4))
        builder.make_tensor_output(output)
        artifact = builder.to_onnx(optimize=False)
        checker.check_model(artifact.proto)
        self.assertEqual(artifact.proto.graph.output[0].type.tensor_type.elem_type, 11)
        builder.make_tensor_input("rank_only")
        builder.set_type("rank_only", onnx.TensorProto.FLOAT)
        self.assertEqual(builder.get_type("rank_only"), onnx.TensorProto.FLOAT)
        self.assertFalse(builder.has_rank("rank_only"))
        builder.set_rank("rank_only", 3)
        self.assertTrue(builder.has_rank("rank_only"))
        self.assertEqual(builder.get_rank("rank_only"), 3)
        self.assertEqual(builder.get_shape("rank_only"), (None, None, None))
        with self.assertRaises(ValueError):
            builder.set_rank("rank_only", 2)
        with self.assertRaises(ValueError):
            builder.set_shape("rank_only", (0, 3))

    def test_tensor_rank_distinctions_survive_inference_and_export(self):
        for shape in (None, (), (None, None)):
            with self.subTest(shape=shape):
                builder = self.make_builder({"": 18, "custom": 1})
                dtype = onnx.TensorProto.FLOAT
                builder.make_tensor_input("X", dtype, ())
                value = builder.make_node("Unknown", ["X"], "value", domain="custom")
                if shape is not None:
                    builder.set_shape(value, shape)
                builder.set_type(value, dtype)
                output = builder.make_node(
                    "Identity", [value], "Y", _infer_shapes=shape is not None
                )
                for name in (value, output):
                    self.assertEqual(builder.get_type(name), dtype)
                    self.assertEqual(builder.shapes_context.has_shape(name), shape is not None)
                    self.assertEqual(builder.has_rank(name), shape is not None)
                    if shape is not None:
                        self.assertEqual(builder.get_shape(name), shape)
                builder.make_tensor_output(output)
                graph = builder.to_native(optimize=False, inline=False).graph
                annotations = {
                    str(info.name): info for info in [*graph.value_info, *graph.output]
                }
                for name in (value, output):
                    tensor_type = annotations[name].type.tensor_type
                    self.assertEqual(tensor_type.elem_type, dtype)
                    self.assertEqual(tensor_type.HasField("shape"), shape is not None)
                    if shape is not None:
                        self.assertEqual(len(tensor_type.shape.dim), len(shape))
                        for dimension in tensor_type.shape.dim:
                            self.assertFalse(
                                dimension.HasField("dim_param") and str(dimension.dim_param)
                            )
                            self.assertFalse(dimension.HasField("dim_value"))

    def test_untyped_output_does_not_acquire_a_native_scalar(self):
        builder = self.make_builder({"": 18, "custom": 1})
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ())
        builder.make_node("Unknown", ["X"], "Y", domain="custom")
        builder.make_tensor_output(
            "Y", elem_type=onnx.TensorProto.UNDEFINED, allow_untyped_output=True
        )
        self.assertFalse(builder.shapes_context.has_shape("Y"))
        self.assertFalse(builder.has_type("Y"))

    def test_reject_input_annotation_changes_after_consumer(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 3))
        builder.op.Identity("X", outputs=["Y"])
        builder.make_tensor_output("Y")
        imported = self.make_builder(builder.to_native(optimize=False))
        for current in (builder, imported):
            with self.subTest(imported=current is imported):
                current.set_type("X", onnx.TensorProto.FLOAT)
                current.set_shape("X", ("batch", 3))
                with self.assertRaisesRegex(ValueError, "input 'X' with consumers"):
                    current.set_type("X", onnx.TensorProto.DOUBLE)
                with self.assertRaisesRegex(ValueError, "input 'X' with consumers"):
                    current.set_shape("X", (5, 3))
                self.assertEqual(current.get_type("X"), onnx.TensorProto.FLOAT)
                self.assertEqual(current.get_shape("X"), ("batch", 3))
                self.assertEqual(current.get_shape("Y"), ("batch", 3))

    def test_reject_input_annotation_changes_after_subgraph_capture(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2,))
        builder.make_tensor_input("condition", onnx.TensorProto.BOOL, ())
        branch = onnx.helper.make_graph(
            [onnx.helper.make_node("Identity", ["X"], ["value"])],
            "branch",
            [],
            [onnx.helper.make_tensor_value_info("value", onnx.TensorProto.FLOAT, (2,))],
        )
        builder.op.If("condition", then_branch=branch, else_branch=branch)
        with self.assertRaisesRegex(ValueError, "input 'X' with consumers"):
            builder.set_shape("X", (3,))

    def test_input_annotation_changes_with_nested_graph_list(self):
        helper = onnx.helper
        leaf = helper.make_graph(
            [helper.make_node("Identity", ["X"], ["value"])],
            "leaf",
            [],
            [helper.make_tensor_value_info("value", onnx.TensorProto.FLOAT, (2,))],
        )
        graph_list = helper.make_node("GraphList", [], ["result"], domain="custom", graphs=[leaf])
        for shadowed in (False, True):
            with self.subTest(shadowed=shadowed):
                builder = self.make_builder({"": 18, "custom": 1})
                if not shadowed:
                    builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2,))
                builder.make_tensor_input("condition", onnx.TensorProto.BOOL, ())
                branch = helper.make_graph(
                    [graph_list],
                    "branch",
                    [],
                    [helper.make_tensor_value_info("result", onnx.TensorProto.FLOAT, (2,))],
                    initializer=(
                        [helper.make_tensor("X", onnx.TensorProto.FLOAT, (2,), [0.0, 1.0])]
                        if shadowed
                        else []
                    ),
                )
                builder.op.If("condition", then_branch=branch, else_branch=branch)
                if shadowed:
                    # Native node creation disallows shadowing an already-visible outer name.
                    builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2,))
                    builder.set_type("X", onnx.TensorProto.DOUBLE)
                    builder.set_shape("X", (3,))
                    self.assertEqual(builder.get_type("X"), onnx.TensorProto.DOUBLE)
                    self.assertEqual(builder.get_shape("X"), (3,))
                else:
                    with self.assertRaisesRegex(ValueError, "input 'X' with consumers"):
                        builder.set_type("X", onnx.TensorProto.DOUBLE)
                    with self.assertRaisesRegex(ValueError, "input 'X' with consumers"):
                        builder.set_shape("X", (3,))

    def test_reject_annotations_before_node_creation(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3))
        for setter, value in (
            (builder.set_type, onnx.TensorProto.INT64),
            (builder.set_shape, (6,)),
            (builder.set_rank, 1),
            (builder.set_value_shape, (6,)),
        ):
            with self.subTest(setter=setter.__name__), self.assertRaisesRegex(KeyError, "Y"):
                setter("Y", value)
        self.assertFalse(builder.has_type("Y"))
        self.assertFalse(builder.has_shape("Y"))
        self.assertIsNone(builder.value_as_shape("Y"))

        builder.op.Identity("X", outputs=["Y"])
        self.assertEqual(builder.get_type("Y"), onnx.TensorProto.FLOAT)
        self.assertEqual(builder.get_shape("Y"), (2, 3))

    def test_initializer_names_constants_and_shapes(self):
        builder = self.make_builder(18)
        values = numpy.array([2, 3], dtype=numpy.int64)
        first = builder.make_initializer("shape", values)
        second = builder.make_initializer("shape", values)
        self.assertNotEqual(first, second)
        self.assertTrue(builder.is_constant(first))
        numpy.testing.assert_array_equal(builder.get_constant(first), values)
        self.assertEqual(builder.value_as_shape(first), (2, 3))
        self.assertEqual(builder.get_constant(first, as_shape=True), (2, 3))
        self.assertIsNone(builder.get_constant("missing", exc=False))
        with self.assertRaises(ValueError):
            builder.make_initializer("shape", values, give_unique_name=False)
        with self.assertRaises(TypeError):
            builder.make_initializer("bad", object())
        reference_tensor = onnx.numpy_helper.from_array(numpy.ones((2, 3), dtype=numpy.float32))
        name = builder.make_initializer("reference", reference_tensor)
        builder.make_tensor_output(name)
        checker.check_model(builder.to_onnx(optimize=False).proto)
        with builder.prefix_name_context("step"), builder.prefix_name_context("nested"):
            scoped = builder.unique_name("shape")
        self.assertTrue(scoped.startswith("step__nested__shape"))
        self.assertTrue(builder.unique_name("fresh").startswith("fresh"))

    def test_native_value_reservation_avoids_existing_node_names(self):
        candidate = self.make_builder(18).unique_name("value")
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, [2])
        builder.op.Identity("X", outputs=["Y"], name=candidate)
        reserved = builder.unique_name("value")
        self.assertNotEqual(reserved, candidate)
        self.assertNotEqual(builder.unique_name("value"), reserved)
        self.assertFalse(builder.has_name(reserved))
        builder.op.Identity("Y", outputs=[reserved])
        self.assertTrue(builder.has_name(reserved))

    def test_unique_dimension_name_avoids_imported_symbol(self):
        symbol = self.make_builder(18).unique_dimension_name("dim")
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, [symbol])
        builder.make_tensor_output(builder.op.Identity("X"))
        restored = self.make_builder(builder.to_native(optimize=False))
        self.assertNotEqual(restored.unique_dimension_name("dim"), symbol)

    def test_reserve_preferred_names_preserves_available_names(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, [2])
        names = builder.reserve_preferred_names(["X", "Y", "Y", "", ""])
        self.assertEqual(names[1], "Y")
        self.assertNotIn("X", names)
        self.assertNotIn("", names)
        self.assertEqual(len(set(names)), len(names))
        for name in names:
            builder.op.Identity("X", outputs=[name])
            builder.make_tensor_output(name)
        self.assertEqual(builder.output_names, names)

    def test_numpy_initializer_borrowed_storage_and_lifetime(self):
        values = numpy.arange(12, dtype=numpy.float32).reshape(3, 4)
        pointer = values.ctypes.data
        released = []
        source = weakref.ref(values, lambda _: released.append(True))
        builder = self.make_builder(18)
        builder.make_initializer("weight", values)
        self.assertEqual(
            numpy.from_dlpack(builder.initializers_dict["weight"]).ctypes.data, pointer
        )
        builder.make_tensor_output("weight")
        del values
        gc.collect()
        self.assertIsNotNone(source())
        model = builder.to_native(optimize=False)
        self.assertEqual(numpy.from_dlpack(model.graph.initializer[0]).ctypes.data, pointer)
        checker.check_model(model)
        serialized = onnx.ModelProto()
        serialized.ParseFromString(model.SerializeToString())
        numpy.testing.assert_array_equal(
            ReferenceEvaluator(serialized).run(None, {})[0],
            numpy.arange(12, dtype=numpy.float32).reshape(3, 4),
        )
        del builder
        gc.collect()
        self.assertIsNotNone(source())
        del model, serialized
        gc.collect()
        self.assertIsNone(source())
        self.assertEqual(released, [True])

    def test_numpy_initializer_unsupported_layout_copies(self):
        values = numpy.arange(12, dtype=numpy.float32)[::2]
        builder = self.make_builder(18)
        builder.make_initializer("weight", values)
        self.assertNotEqual(
            numpy.from_dlpack(builder.initializers_dict["weight"]).ctypes.data, values.ctypes.data
        )
        numpy.testing.assert_array_equal(builder.get_constant("weight"), values)
        big_endian = numpy.array([2, 3], dtype=">i4")
        builder.make_initializer("big_endian", big_endian)
        numpy.testing.assert_array_equal(builder.get_constant("big_endian"), big_endian)

    def test_small_integer_initializer_supports_shape_inference_chain(self):
        values = [numpy.array([1], dtype=numpy.int32)]
        if importlib.util.find_spec("torch"):
            import torch

            values.append(torch.tensor([1], dtype=torch.int32))
        for value in values:
            with self.subTest(source=type(value).__name__):
                builder = self.make_builder(18)
                builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 3))
                axes = builder.make_initializer("axes", value)
                axes_i64 = builder.op.Cast(axes, to=onnx.TensorProto.INT64)
                axes_1d = builder.op.Reshape(axes_i64, numpy.array([-1], dtype=numpy.int64))
                output = builder.op.ReduceMean("X", axes_1d, keepdims=0)
                self.assertEqual(builder.get_rank(output), 1)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_torch_initializer_borrowed_storage_and_lifetime(self):
        import torch

        values = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        pointer = values.data_ptr()
        released = []
        source = weakref.ref(values, lambda _: released.append(True))
        builder = self.make_builder(18)
        builder.make_initializer("weight", values)
        self.assertEqual(
            numpy.from_dlpack(builder.initializers_dict["weight"]).ctypes.data, pointer
        )
        builder.make_tensor_output("weight")
        del values
        gc.collect()
        self.assertIsNotNone(source())
        model = builder.to_native(optimize=False)
        self.assertEqual(numpy.from_dlpack(model.graph.initializer[0]).ctypes.data, pointer)
        checker.check_model(model)
        serialized = onnx.ModelProto()
        serialized.ParseFromString(model.SerializeToString())
        numpy.testing.assert_array_equal(
            ReferenceEvaluator(serialized).run(None, {})[0],
            numpy.arange(12, dtype=numpy.float32).reshape(3, 4),
        )
        del builder
        gc.collect()
        self.assertIsNotNone(source())
        del model, serialized
        gc.collect()
        self.assertIsNone(source())
        self.assertEqual(released, [True])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_torch_initializer_unsupported_layout_rejected(self):
        import torch

        builder = self.make_builder(18)
        with self.assertRaisesRegex(ValueError, "contiguous, strided CPU"):
            builder.make_initializer("weight", torch.arange(12).reshape(3, 4)[:, ::2])
        with self.assertRaisesRegex(ValueError, "contiguous, strided CPU"):
            builder.make_initializer("weight", torch.eye(3).to_sparse())
        with self.assertRaisesRegex(ValueError, "unsupported dtype"):
            builder.make_initializer("weight", torch.empty(3, dtype=torch.float4_e2m1fn_x2))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_torch_gradient_initializer_preserves_borrowed_storage(self):
        import torch

        values = torch.arange(4, dtype=torch.float32, requires_grad=True)
        source = weakref.ref(values)
        pointer = values.data_ptr()
        builder = self.make_builder(18)
        builder.make_initializer("weight", values)
        builder.make_tensor_output("weight")
        del values
        gc.collect()
        self.assertIsNone(source())
        model = builder.to_native(optimize=False)
        self.assertEqual(numpy.from_dlpack(model.graph.initializer[0]).ctypes.data, pointer)
        del builder
        gc.collect()
        expected = numpy.arange(4, dtype=numpy.float32)
        numpy.testing.assert_array_equal(numpy.from_dlpack(model.graph.initializer[0]), expected)
        serialized = onnx.ModelProto()
        serialized.ParseFromString(model.SerializeToString())
        numpy.testing.assert_array_equal(
            ReferenceEvaluator(serialized).run(None, {})[0], expected
        )

    @requires_onnxruntime()
    def test_requested_node_names_are_unique(self):
        builder = self.make_builder(18, ir_version=8)
        builder.make_tensor_input("X", 1, ("batch", 3))
        first = builder.op.Add("X", numpy.array(1, dtype=numpy.float32), name="main")
        second = builder.op.Mul(first, numpy.array(2, dtype=numpy.float32), name="main")
        output = builder.op.Relu(second, name="main_2")
        builder.make_tensor_output(output)
        names = [str(node.name) for node in builder.nodes]
        self.assertEqual(names[0], "main")
        self.assertEqual(len(set(names)), 3)
        self.assertNotIn(builder.unique_name("main"), names)

        restored = self.make_builder(builder.to_native(optimize=False))
        identity = restored.op.Identity(output, name="main")
        restored.make_tensor_output(identity)
        restored_names = [str(node.name) for node in restored.nodes]
        self.assertEqual(restored_names[:-1], names)
        self.assertNotIn(restored_names[-1], names)
        model = restored.to_onnx(optimize=False).proto
        self.assertEqual([str(node.name) for node in model.graph.node], restored_names)
        checker.check_model(model)

        from onnxruntime import InferenceSession

        session = InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        x = numpy.arange(6, dtype=numpy.float32).reshape(2, 3) - 2
        for actual in session.run(None, {"X": x}):
            numpy.testing.assert_array_equal(actual, numpy.maximum((x + 1) * 2, 0))

    @requires_onnxruntime()
    def test_native_optimizer_node_names_are_unique(self):
        from onnxruntime import InferenceSession
        from yobx.builder.onnxlight import OnnxLightOptimizationOptions

        builder = self.make_builder(
            18, optimization_options=OnnxLightOptimizationOptions(["ReduceArgTopK"])
        )
        builder.make_tensor_input("X", 1, ("N", 3))
        maximum = builder.op.ReduceMax(
            "X", numpy.array([1], dtype=numpy.int64), keepdims=0, name="reduce"
        )
        index = builder.op.ArgMax("X", axis=1, keepdims=0, name="join_ridx")
        builder.make_tensor_output([maximum, index])
        artifact = builder.to_onnx(return_optimize_report=True)
        self.assertTrue(any(row["pattern"] == "ReduceArgTopK" for row in artifact.report.stats))
        names = [str(node.name) for node in artifact.proto.graph.node if node.name]
        self.assertEqual(len(names), len(set(names)))
        prefix = "ReduceArgTopKPattern--join_ridx"
        self.assertIn(prefix, names)
        self.assertEqual(sum(name.startswith(f"{prefix}_") for name in names), 1)
        native = builder.to_native()
        self.assertEqual([str(node.name) for node in native.graph.node if node.name], names)
        session = InferenceSession(
            artifact.proto.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        x = numpy.array([[1, 3, 2], [9, 0, 1]], dtype=numpy.float32)
        maximum, index = session.run(None, {"X": x})
        numpy.testing.assert_array_equal(maximum, x.max(axis=1))
        numpy.testing.assert_array_equal(index, x.argmax(axis=1))

    @requires_onnxruntime()
    def test_export_normalizes_all_node_name_scopes(self):
        from onnxruntime import InferenceSession

        nodes = [
            onnx.helper.make_node("Identity", ["captured"], ["A"], name="repeat"),
            onnx.helper.make_node("Relu", ["A"], ["B"], name="repeat"),
            onnx.helper.make_node("Identity", ["B"], ["Y"], name="repeat_2"),
        ]
        branch = onnx.helper.make_graph(
            nodes, "branch", [], [onnx.helper.make_tensor_value_info("Y", 1, ["N", 3])]
        )
        model = onnx.helper.make_model(
            onnx.helper.make_graph(
                [
                    onnx.helper.make_node("Identity", ["X"], ["outer"], name="if"),
                    onnx.helper.make_node("Identity", ["outer"], ["captured"], name="if"),
                    onnx.helper.make_node(
                        "If",
                        ["condition"],
                        ["result"],
                        name="if_2",
                        then_branch=branch,
                        else_branch=branch,
                    ),
                ],
                "main",
                [
                    onnx.helper.make_tensor_value_info("X", 1, ["N", 3]),
                    onnx.helper.make_tensor_value_info("condition", 9, []),
                ],
                [onnx.helper.make_tensor_value_info("result", 1, ["N", 3])],
            ),
            opset_imports=[onnx.helper.make_opsetid("", 18)],
            ir_version=8,
        )
        model.functions.append(
            onnx.helper.make_function(
                "native.test",
                "unused",
                ["captured"],
                ["Y"],
                nodes,
                [onnx.helper.make_opsetid("", 18)],
            )
        )
        original = model.SerializeToString()
        builder = self.make_builder(model)
        normalized = builder.to_native(optimize=False, inline=False)
        scopes = [(normalized.graph.node, "if"), (normalized.functions[0].node, "repeat")]
        scopes.extend(
            (attribute.g.node, "repeat") for attribute in normalized.graph.node[2].attribute
        )
        for scope, prefix in scopes:
            names = [str(node.name) for node in scope]
            self.assertEqual(len(names), 3)
            self.assertEqual(len(set(names)), len(names))
            self.assertEqual(names[0], prefix)
            self.assertTrue(names[1].startswith(f"{prefix}_"))
            self.assertEqual(names[2], f"{prefix}_2")
        self.assertEqual(model.SerializeToString(), original)
        session = InferenceSession(
            builder.to_onnx(optimize=False, inline=False).proto.SerializeToString(),
            providers=["CPUExecutionProvider"],
        )
        x = numpy.array([[-1, 2, 3]], dtype=numpy.float32)
        actual = session.run(None, {"X": x, "condition": numpy.array(True)})[0]
        numpy.testing.assert_array_equal(actual, numpy.maximum(x, 0))

    @unittest.skipUnless(
        "scikit-learn" in importlib.metadata.packages_distributions().get("sklearn", []),
        "scikit-learn is not installed",
    )
    @requires_onnxruntime()
    def test_sklearn_converter_repeated_node_names(self):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        from sklearn.tree import DecisionTreeRegressor
        from onnxruntime import InferenceSession
        from yobx.sklearn import to_onnx
        from yobx.builder.onnxlight import OnnxLightGraphBuilder

        x = numpy.array([[1, 2, 3], [2, 4, 9]], dtype=numpy.float32)
        y = numpy.array([1, 2], dtype=numpy.float32)
        estimators = [
            MinMaxScaler(),
            make_pipeline(StandardScaler(), Ridge()),
            make_pipeline(StandardScaler(), DecisionTreeRegressor(random_state=0)),
        ]
        for estimator in estimators:
            with self.subTest(estimator=type(estimator).__name__):
                estimator.fit(x, y)
                artifact = to_onnx(
                    estimator, (x,), target_opset=21, builder_cls=OnnxLightGraphBuilder
                )
                names = [str(node.name) for node in artifact.proto.graph.node if node.name]
                self.assertEqual(len(names), len(set(names)))
                session = InferenceSession(
                    artifact.proto.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                expected = (
                    estimator.predict(x)
                    if hasattr(estimator, "predict")
                    else estimator.transform(x)
                )
                actual = session.run(None, {"X": x})[0].reshape(expected.shape)
                numpy.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    def test_any_opset_helpers_and_multi_outputs(self):
        for opset in (11, 13, 18):
            with self.subTest(opset=opset):
                builder = self.make_builder(opset)
                builder.make_tensor_input("X", 1, ("N", 3))
                reduced = builder.op.ReduceMeanAnyOpset(
                    "X", numpy.array([1], dtype=numpy.int64), keepdims=1
                )
                squeezed = builder.op.SqueezeAnyOpset(
                    reduced, numpy.array([1], dtype=numpy.int64), outputs=["Y"]
                )
                builder.make_tensor_output(squeezed)
                model = builder.to_onnx(optimize=False).proto
                checker.check_model(model)
                x = numpy.arange(6, dtype=numpy.float32).reshape(2, 3)
                actual = ReferenceEvaluator(model).run(None, {"X": x})[0]
                numpy.testing.assert_allclose(actual, x.mean(axis=1))
        builder = self.make_builder(18)
        builder.make_tensor_input("X", 1, ("N", 3))
        values, indices = builder.op.TopK("X", numpy.array([1], dtype=numpy.int64))
        self.assertIsInstance(values, str)
        self.assertEqual(builder.get_type(indices), onnx.TensorProto.INT64)

    def test_split_num_outputs_attribute_and_explicit_names(self):
        for names in (None, ["left", "right"]):
            with self.subTest(outputs=names):
                builder = self.make_builder(18)
                builder.make_tensor_input("X", 1, ("N", 4))
                outputs = builder.op.Split("X", axis=1, num_outputs=2, outputs=names)
                self.assertIsInstance(outputs, tuple)
                self.assertEqual(len(outputs), 2)
                if names is not None:
                    self.assertEqual(outputs, tuple(names))
                builder.make_tensor_output(outputs)
                model = builder.to_native(optimize=False)
                self.assertEqual(len(model.graph.node[0].output), 2)
                attributes = {str(a.name): a.i for a in model.graph.node[0].attribute}
                self.assertEqual(attributes["num_outputs"], 2)
                model = builder.to_onnx(optimize=False).proto
                checker.check_model(model)
                x = numpy.arange(8, dtype=numpy.float32).reshape(2, 4)
                left, right = ReferenceEvaluator(model).run(None, {"X": x})
                numpy.testing.assert_array_equal(left, x[:, :2])
                numpy.testing.assert_array_equal(right, x[:, 2:])
        builder = self.make_builder(18)
        builder.make_tensor_input("X", 1, ("N", 4))
        with self.assertRaisesRegex(ValueError, "must match"):
            builder.op.Split("X", outputs=["Y"], num_outputs=2)
        with self.assertRaisesRegex(ValueError, "requires outputs"):
            builder.op.Split("X")
        explicit_split = builder.op.Split(
            "X", numpy.array([1, 3], dtype=numpy.int64), axis=1, outputs=["Y", "Z"]
        )
        builder.make_tensor_output(explicit_split)
        checker.check_model(builder.to_onnx(optimize=False).proto)

    def test_native_attributes_and_graph_export(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", 1, ("N", 3))
        output = builder.make_node(
            "Transpose", "X", attributes=[onnx.helper.make_attribute("perm", [1, 0])]
        )
        self.assertEqual(builder.get_shape(output), (3, "N"))
        builder.make_tensor_output(output)
        graph = builder.to_onnx(optimize=False, as_graph_proto=True).proto
        self.assertIsInstance(graph, onnx.GraphProto)
        self.assertEqual(graph.node[0].attribute[0].ints, [1, 0])

    def test_unknown_dimensions_and_explicit_rank(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", 1, (None, 3))
        output = builder.op.Identity("X")
        self.assertEqual(builder.get_shape(output), (None, 3))
        builder.make_tensor_output(output)
        checker.check_model(builder.to_onnx(optimize=False).proto)
        builder = self.make_builder(18)
        builder.make_tensor_input("X", 1, None)
        self.assertFalse(builder.has_rank("X"))
        with self.assertRaisesRegex(NotImplementedError, "declared rank"):
            builder.op.Identity("X")
        builder.set_rank("X", 2)
        output = builder.op.Identity("X")
        self.assertEqual(builder.get_rank(output), 2)
        source = onnx.helper.make_model(
            onnx.helper.make_graph(
                [],
                "unranked",
                [onnx.helper.make_tensor_value_info("X", 1, None)],
                [onnx.helper.make_tensor_value_info("X", 1, None)],
            ),
            opset_imports=[onnx.helper.make_opsetid("", 18)],
        )
        with self.assertRaisesRegex(NotImplementedError, "declared rank"):
            self.make_builder(source)

    def test_native_subgraph_attributes(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("condition", onnx.TensorProto.BOOL, ())
        values = numpy.array([1, 2], dtype=numpy.float32)
        branch = onnx.helper.make_graph(
            [
                onnx.helper.make_node(
                    "Constant", [], ["value"], value=onnx.numpy_helper.from_array(values)
                )
            ],
            "branch",
            [],
            [onnx.helper.make_tensor_value_info("value", 1, [2])],
        )
        output = builder.op.If("condition", then_branch=branch, else_branch=branch)
        self.assertEqual(builder.get_shape(output), (2,))
        builder.make_tensor_output(output)
        model = builder.to_onnx(optimize=False).proto
        checker.check_model(model)
        actual = ReferenceEvaluator(model).run(None, {"condition": numpy.array(True)})[0]
        numpy.testing.assert_array_equal(actual, values)

    def test_native_custom_shape_callback(self):
        builder = self.make_builder({"": 18, "custom": 1})
        builder.make_tensor_input("X", 1, ("N", 3))
        seen = []

        def callback(context, node):
            seen.append(str(node.op_type))
            context.set(str(node.output[0]), context.get(str(node.input[0])))

        builder.shapes_context.set_custom_shape_inference_function("custom", "Unknown", callback)
        output = builder.make_node("Unknown", ["X"], domain="custom")
        self.assertEqual(seen, ["Unknown"])
        self.assertEqual(builder.get_shape(output), ("N", 3))
        builder.make_tensor_output(output)
        checker.check_model(builder.to_onnx(optimize=False).proto)

    def test_native_shape_context_is_shared(self):
        builder = self.make_builder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 3))
        native_builder = builder.inner_builder
        native_builder.update_input(
            onnx.helper.make_tensor_value_info("X", onnx.TensorProto.DOUBLE, ["batch", 4])
        )
        output = builder.op.Neg("X")
        self.assertEqual(builder.get_type("X"), onnx.TensorProto.DOUBLE)
        self.assertEqual(builder.get_shape(output), ("batch", 4))
        self.assertEqual(builder.get_type(output), onnx.TensorProto.DOUBLE)
        builder.make_tensor_output(output)
        model = builder.to_native(optimize=False)
        checker.check_model(model)
        self.assertEqual(model.graph.input[0].type.tensor_type.elem_type, onnx.TensorProto.DOUBLE)

    def test_native_callback_runs_once_without_rebuilding_for_annotations(self):
        builder = self.make_builder({"": 18, "custom": 1})
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 3))
        builder.make_tensor_input("unused", onnx.TensorProto.FLOAT, (2,))
        native_builder = builder.inner_builder
        seen = []

        def callback(context, node):
            seen.append(str(node.output[0]))
            context.set(str(node.output[0]), context.get(str(node.input[0])))

        native_builder.shapes.set_custom_shape_inference_function("custom", "Unknown", callback)
        builder.make_node("Unknown", ["X"], ["Y"], domain="custom")
        self.assertEqual(builder.get_shape("Y"), ("batch", 3))
        builder.set_shape("unused", (3,))
        self.assertEqual(seen, ["Y"])
        builder.set_shape("Y", (None, 3))
        builder.make_tensor_output("Y")
        builder.make_node("Unknown", ["Y"], ["Z"], domain="custom")
        self.assertIs(builder.inner_builder, native_builder)
        self.assertEqual(seen, ["Y", "Z"])
        self.assertEqual(builder.get_shape("Z"), (None, 3))

    def test_sql_projection_and_filter(self):
        from yobx.builder.onnxlight import OnnxLightGraphBuilder
        from yobx.sql import sql_to_onnx

        artifact = sql_to_onnx(
            "SELECT a + b AS total FROM t WHERE a > 0",
            {"a": numpy.float32, "b": numpy.float32},
            target_opset=18,
            builder_cls=OnnxLightGraphBuilder,
        )
        checker.check_model(artifact.proto)
        a = numpy.array([1, -2, 3], dtype=numpy.float32)
        b = numpy.array([4, 5, 6], dtype=numpy.float32)
        actual = ReferenceEvaluator(artifact.proto).run(None, {"a": a, "b": b})[0]
        numpy.testing.assert_array_equal(actual, numpy.array([5, 9], dtype=numpy.float32))

    def test_numpy_tracing_proxy_inputs(self):
        from yobx.builder.onnxlight import OnnxLightGraphBuilder
        from yobx.sql import to_onnx

        def transform(x):
            return numpy.sqrt(numpy.abs(x) + numpy.float32(1))

        x = numpy.array([-1, 2, 3], dtype=numpy.float32)
        artifact = to_onnx(transform, x, target_opset=21, builder_cls=OnnxLightGraphBuilder)
        checker.check_model(artifact.proto)
        actual = ReferenceEvaluator(artifact.proto).run(None, {"X": x})[0]
        numpy.testing.assert_allclose(actual, transform(x), rtol=1e-6)

    def test_unsupported_options_fail_explicitly(self):
        from yobx.builder.onnxlight import OnnxLightOptimizationOptions

        with self.assertRaisesRegex(TypeError, "OnnxLightOptimizationOptions"):
            self.make_builder(18, optimization_options=object())
        self.assertTrue(OnnxLightOptimizationOptions("default+onnxruntime").pattern_names())
        with self.assertRaisesRegex(ValueError, "Unsupported native patterns"):
            OnnxLightOptimizationOptions([object()])
        with self.assertRaises(ValueError):
            OnnxLightOptimizationOptions(max_iter=-2)
        with self.assertRaisesRegex(ValueError, "remove_unused must be a boolean"):
            OnnxLightOptimizationOptions(remove_unused=None)
        with self.assertRaisesRegex(ValueError, "constant_folding must be a boolean"):
            OnnxLightOptimizationOptions(constant_folding={"Transpose"})
        with self.assertRaisesRegex(ValueError, "verbose"):
            OnnxLightOptimizationOptions(verbose=1)
        with self.assertRaisesRegex(ValueError, "processor"):
            OnnxLightOptimizationOptions(processor="CPU")
        builder = self.make_builder(18)
        with self.assertRaises(NotImplementedError):
            builder.to_onnx(large_model=True, as_graph_proto=True)
        with self.assertRaisesRegex(ValueError, "Output mask has length"):
            builder.to_onnx(mask_outputs=[True])
        with self.assertRaises(NotImplementedError):
            builder.set_sequence("S", 1)
        with self.assertRaisesRegex(ValueError, "Register the opset"):
            builder.make_node("Unknown", [], domain="unregistered")

    @unittest.skipUnless(
        "scikit-learn" in importlib.metadata.packages_distributions().get("sklearn", []),
        "scikit-learn is not installed",
    )
    def test_sklearn_linear_regression(self):
        from sklearn.linear_model import LinearRegression
        from yobx.builder.onnxlight import OnnxLightGraphBuilder
        from yobx.sklearn import to_onnx

        x = numpy.random.default_rng(0).normal(size=(20, 3)).astype(numpy.float32)
        y = x @ numpy.array([1, 2, 3], dtype=numpy.float32) + 4
        estimator = LinearRegression().fit(x, y)
        artifact = to_onnx(estimator, (x,), target_opset=18, builder_cls=OnnxLightGraphBuilder)
        checker.check_model(artifact.proto)
        for rows in (2, 7):
            inputs = x[:rows]
            actual = ReferenceEvaluator(artifact.proto).run(None, {"X": inputs})[0]
            numpy.testing.assert_allclose(
                actual.reshape(-1), estimator.predict(inputs), rtol=1e-5, atol=1e-5
            )


if __name__ == "__main__":
    unittest.main()
