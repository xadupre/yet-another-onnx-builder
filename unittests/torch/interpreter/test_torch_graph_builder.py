"""Tests the onnx-light graph builder adapter used by Torch conversion."""

import unittest

import numpy
from onnx_light import onnx

from yobx.ext_test_case import ExtTestCase, has_onnxruntime
from yobx.torch.interpreter._wrap_dim import WrapDim
from yobx.torch.interpreter._wrap_sym import WrapSym
from yobx.torch.interpreter.graph_builder import TorchOnnxLightGraphBuilder
from yobx.builder.onnxlight import FunctionOptions


class TestTorchOnnxLightGraphBuilder(ExtTestCase):
    """Tests Torch-specific helpers without running a full model export."""

    def test_constructor_and_child_builder_preserve_adapter(self):
        """Accepts legacy export state and preserves the subclass in children."""
        builder = TorchOnnxLightGraphBuilder(
            18,
            input_names=["X"],
            args=(1,),
            kwargs={"flag": True},
            dynamic_shapes=({0: "batch"},),
            local_domain="torch.local",
            output_names=["Y"],
            output_dynamic_shapes=({0: "batch"},),
            signature="signature",
            check_empty_source=True,
            graph_module="graph",
            exe_path="test",
        )
        self.assertEqual(builder.input_args, (1,))
        self.assertEqual(builder.input_kwargs, {"flag": True})
        self.assertIn("batch", builder.dynamic_objects)
        child = builder.empty_copy(as_function=True)
        self.assertIsInstance(child, TorchOnnxLightGraphBuilder)
        self.assertTrue(child.as_function)
        self.assertEqual(child.local_domain, "torch.local")

    def test_naming_rank_type_stats_and_users(self):
        """Provides Torch naming, rank, dtype, statistics, and user bookkeeping."""
        import torch

        builder = TorchOnnxLightGraphBuilder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3))
        self.assertEqual(builder.rank("X"), 2)
        node_name = builder.unique_node_name("node")
        self.assertTrue(node_name.startswith("node"))
        self.assertNotEqual(builder.unique_node_name("node"), node_name)
        builder.op.Identity("X", outputs=["identity"], name=node_name)
        self.assertEqual(str(builder.nodes[-1].name), node_name)
        builder.set_shapes_types("Y", "run_node", ("", ("Y", torch.float16, torch.Size([2, 3]))))
        self.assertEqual(builder.get_type_known("Y"), onnx.TensorProto.FLOAT16)
        builder.add_stat("aten", "relu")
        builder.add_stat("aten", "relu")
        self.assertEqual(builder.statistics_, {"aten": {"relu": 2}})
        builder.register_users("X", ["relu", "add"])
        self.assertEqual(builder._registered_users["X"], {"relu", "add"})
        with self.assertRaises(AssertionError):
            builder.register_users("X", [])

    def test_node_metadata_keeps_native_shape_callbacks(self):
        """Preserves registered callbacks when a Torch node carries metadata."""
        builder = TorchOnnxLightGraphBuilder({"": 18, "custom": 1})
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 3))
        native = builder.inner_builder
        seen = []

        def callback(context, node):
            output = str(node.output[0])
            seen.append(output)
            context.set(output, context.get(str(node.input[0])))

        native.shapes.set_custom_shape_inference_function("custom", "Copy", callback)
        builder.make_node(
            "Copy", ["X"], ["Y"], domain="custom", metadata_props={"source": "test"}
        )
        builder.make_node("Copy", ["Y"], ["Z"], domain="custom")
        builder.make_tensor_output("Z")
        model = builder.to_native(optimize=False, inline=False)

        self.assertIs(builder.inner_builder, native)
        self.assertEqual(seen, ["Y", "Z"])
        self.assertEqual(builder.get_shape("Z"), ("batch", 3))
        self.assertIn(
            ("source", "test"), [(p.key, p.value) for p in model.graph.node[0].metadata_props]
        )

    def test_node_metadata_survives_native_cleanup(self):
        """Preserves metadata for surviving nodes after removal and rewiring."""
        builder = TorchOnnxLightGraphBuilder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3))
        builder.make_node("Neg", ["X"], ["unused"], metadata_props={"source": "removed"})
        builder.op.Identity("X", outputs=["alias"])
        builder.make_node("Relu", ["alias"], ["Y"], metadata_props={"source": "retained"})
        builder.make_tensor_output("Y")

        builder.remove_unused()
        builder.remove_identity_nodes()
        model = builder.to_native(optimize=False, inline=False)

        self.assertEqual([str(node.op_type) for node in model.graph.node], ["Relu"])
        node = model.graph.node[0]
        self.assertEqual(list(node.input), ["X"])
        self.assertEqual(
            {str(prop.key): str(prop.value) for prop in node.metadata_props}["source"], "retained"
        )

    def test_noncontiguous_torch_initializer_uses_copying_fallback(self):
        """Copies non-contiguous Torch parameters accepted by the exporter adapter."""
        import torch

        value = torch.arange(15, dtype=torch.float32).reshape(3, 5).T
        self.assertFalse(value.is_contiguous())
        builder = TorchOnnxLightGraphBuilder(18)
        name = builder.make_initializer("weight", value)
        numpy.testing.assert_array_equal(builder.get_constant(name), value.numpy())
        self.assertNotEqual(
            numpy.from_dlpack(builder.initializers_dict[name]).ctypes.data, value.data_ptr()
        )

    def test_sparse_torch_initializer_is_explicitly_rejected(self):
        """Passes sparse tensors to the native initializer layout validation."""
        import torch

        builder = TorchOnnxLightGraphBuilder(18)
        with self.assertRaisesRegex(ValueError, "contiguous, strided CPU"):
            builder.make_initializer("weight", torch.eye(3).to_sparse())

    def test_make_shape_from_results_static_and_dynamic(self):
        """Builds cached static and dynamic runtime shape tensors."""
        builder = TorchOnnxLightGraphBuilder(18, dynamic_shapes=({0: "batch"},))
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 3))

        static = builder.make_shape_from_results([2, 3])
        numpy.testing.assert_array_equal(
            builder.get_constant(static), numpy.array([2, 3], dtype=numpy.int64)
        )
        self.assertEqual(static, builder.make_shape_from_results([2, 3]))

        dynamic = builder.make_shape_from_results(["batch", 3], name="reshape")
        self.assertEqual(builder.get_type(dynamic), onnx.TensorProto.INT64)
        self.assertEqual(builder.get_shape(dynamic), (2,))
        self.assertEqual(builder.value_as_shape(dynamic), ("batch", 3))
        self.assertEqual(dynamic, builder.make_shape_from_results(["batch", 3]))
        self.assertIn("Gather", [str(node.op_type) for node in builder.nodes])
        self.assertIn("Concat", [str(node.op_type) for node in builder.nodes])

    def test_dynamic_shape_and_compatibility_helpers(self):
        """Normalizes dynamic specifications and compares symbolic shapes."""
        builder = TorchOnnxLightGraphBuilder(18, dynamic_shapes={"X": {0: "batch"}})
        shape = builder.get_input_dynamic_shape("X", 0, (2, 3))
        self.assertEqual(shape, ("batch", 3))
        self.assertTrue(builder.is_dynamic_shape(shape))
        self.assertFalse(builder.is_dynamic_shape((2, 3)))
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, shape)
        builder.make_tensor_input("Y", onnx.TensorProto.FLOAT, ("other", 3))
        self.assertFalse(builder.same_shape("X", "Y"))
        builder._check_two_shapes_are_compatible(
            builder.get_shape("X"), builder.get_shape("Y"), name="XY"
        )
        self.assertTrue(builder.same_shape("X", "Y"))
        with self.assertRaises(AssertionError):
            builder._check_two_shapes_are_compatible((2, 3), (2, 4), name="bad")

    def test_make_new_dynamic_shape_uses_valid_wrappers(self):
        """Creates fresh dimensions without constructing invalid Torch SymInt values."""
        builder = TorchOnnxLightGraphBuilder(18)
        shape = builder.make_new_dynamic_shape(2, prefix="fresh")
        self.assertTrue(all(isinstance(dimension, WrapDim) for dimension in shape))
        names = builder.verify_dynamic_shape(shape)
        self.assertEqual(len(names), 2)
        self.assertTrue(names[0].startswith("fresh_d0"))
        self.assertTrue(names[1].startswith("fresh_d1"))
        self.assertIs(builder.WrapSym, WrapSym)
        self.assertEqual(builder.WrapSym(shape[0]).name, names[0])
        self.assertIn(names[0], builder.dynamic_objects)
        self.assertIn(names[1], builder.dynamic_objects)

    def test_dynamic_expression_function_names_are_not_dimensions(self):
        """Registers function expressions while validating their dimension arguments."""
        builder = TorchOnnxLightGraphBuilder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("s70", "s9"))
        for expression in (
            "Max(s70,s9)",
            "Min(s70,2*s9)",
            "CeilToInt(FloatTrueDiv(s70,s9))",
            "Max(s70,Min(s9,4))",
        ):
            with self.subTest(expression=expression):
                builder.add_dynamic_object(expression, expression, parse=True)
                self.assertIn(expression, builder.dynamic_objects)
        self.assertNotIn("Max", builder.dynamic_objects)
        self.assertEqual(builder._expression_names("Max+Max(s70,s9)"), {"Max", "s70", "s9"})
        for expression in ("Max(s70,missing)", "Max(missing,Min(s70,s9))"):
            with self.subTest(expression=expression):
                before = builder.dynamic_objects.copy()
                reverse_before = {
                    key: list(values) for key, values in builder.dynamic_objects_rev.items()
                }
                sources_before = {
                    key: list(values) for key, values in builder.dynamic_dimensions_source.items()
                }
                with self.assertRaisesRegex(AssertionError, "unknown dimensions.*missing"):
                    builder.add_dynamic_object(
                        expression, expression, name="Y", dim=0, parse=True
                    )
                self.assertEqual(builder.dynamic_objects, before)
                self.assertEqual(builder.dynamic_objects_rev, reverse_before)
                self.assertEqual(builder.dynamic_dimensions_source, sources_before)

    def test_set_shape_normalizes_symbolic_dimensions_without_guards(self):
        """Preserves unbacked symbols and expressions without forcing integer guards."""
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        environment = ShapeEnv()
        dimension = environment.create_unbacked_symint()
        builder = TorchOnnxLightGraphBuilder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", "width", 3))
        builder.set_shape("X", (dimension, 2 * dimension, numpy.int64(3)))
        expected = (str(dimension), str(2 * dimension).replace(" ", ""), 3)
        self.assertEqual(builder.get_shape("X"), expected)
        self.assertEqual(builder.get_type("X"), onnx.TensorProto.FLOAT)
        self.assertEqual(environment.guards, [])
        builder.set_shape("X", (None, 2 * dimension, 3), set_if_more_precise=True)
        self.assertEqual(builder.get_shape("X"), expected)
        with self.assertRaisesRegex(ValueError, "Invalid shape"):
            builder.set_shape("X", (dimension, 0, 3))
        builder.set_shape("X", (dimension, 0, 3), allow_zero=True)
        self.assertEqual(builder.get_shape("X"), (str(dimension), 0, 3))
        self.assertEqual(environment.guards, [])

    def test_device_propagation_through_native_nodes(self):
        """Propagates agreed devices without guessing across mixed devices."""
        builder = TorchOnnxLightGraphBuilder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3), device=0)
        builder.make_tensor_input("Z", onnx.TensorProto.FLOAT, (2, 3), device=1)
        added = builder.op.Add("X", numpy.array(1, dtype=numpy.float32))
        reshaped = builder.op.Reshape(added, numpy.array([6], dtype=numpy.int64))
        reduced = builder.op.ReduceSumAnyOpset(reshaped, keepdims=0)
        self.assertEqual(builder.get_device(reduced), 0)
        self.assertEqual(builder.get_shape(reduced), ())
        self.assertFalse(builder.has_device(builder.op.Add("X", "Z")))

        builder.make_tensor_input("P", onnx.TensorProto.INT64, (2,), device=-1)
        shape = builder.op.Shape("X")
        self.assertFalse(builder.has_device(shape))
        self.assertEqual(builder.get_device(builder.op.Add(shape, "P")), -1)
        alias = builder.make_node("Identity", ["X"], _propagate_device=False)
        self.assertFalse(builder.has_device(alias))
        builder.set_device(alias, 0)
        builder.set_device(alias, -2)
        self.assertFalse(builder.has_device(alias))

    def test_device_transfer_replaces_inferred_device(self):
        """Records the requested device instead of inheriting the source device."""
        import torch
        from yobx.torch.interpreter._aten_methods import aten_meth_to

        builder = TorchOnnxLightGraphBuilder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3), device=0)
        result = aten_meth_to(builder, None, ["Y"], "X", torch.device("cpu"), torch.float64)
        self.assertEqual(builder.get_device(result), -1)
        self.assertEqual(builder.get_type(result), onnx.TensorProto.DOUBLE)
        self.assertEqual(builder.get_shape(result), (2, 3))

    def test_full_like_with_tensor_fill_uses_target_device(self):
        """Uses the requested device rather than the fill scalar's device."""
        import torch
        from yobx.torch.interpreter._aten_functions import aten_full_like

        builder = TorchOnnxLightGraphBuilder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3), device=0)
        builder.make_tensor_input("fill", onnx.TensorProto.FLOAT, (), device=-1)
        result = aten_full_like(builder, None, ["Y"], "X", "fill", device=torch.device("cuda:1"))
        self.assertEqual(builder.get_device(result), 1)
        self.assertEqual(builder.get_shape(result), (2, 3))

    def test_complex_abs_annotates_custom_output(self):
        """Supplies the real output type and shape for a custom-domain node."""
        from yobx.torch.interpreter._aten_functions import aten_abs

        builder = TorchOnnxLightGraphBuilder(18)
        builder.make_tensor_input("X", onnx.TensorProto.COMPLEX64, ("batch", 3), device=0)
        result = aten_abs(builder, None, ["Y"], "X")
        self.assertEqual(result, "Y")
        self.assertEqual(builder.get_type(result), onnx.TensorProto.FLOAT)
        self.assertEqual(builder.get_shape(result), ("batch", 3))
        self.assertEqual(builder.get_device(result), 0)

    def test_broadcast_tensors_expands_singletons(self):
        """Broadcasts values instead of reshaping and preserves both dtypes."""
        from yobx.torch.interpreter._aten_functions import aten_broadcast_tensors

        builder = TorchOnnxLightGraphBuilder(18)
        builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 1))
        builder.make_tensor_input("Y", onnx.TensorProto.INT64, (1, 3))
        outputs = aten_broadcast_tensors(builder, None, ["broadcast"], ["X", "Y"])
        builder.make_tensor_output(outputs)
        x = numpy.array([[1], [2]], dtype=numpy.float32)
        y = numpy.array([[3, 4, 5]], dtype=numpy.int64)
        model = builder.to_onnx(optimize=False)
        for actual, expected in zip(
            self.make_inference_session(model).run(None, {"X": x, "Y": y}),
            numpy.broadcast_arrays(x, y),
        ):
            self.assertEqual(actual.dtype, expected.dtype)
            numpy.testing.assert_array_equal(actual, expected)

    def test_static_slice_bounds_use_native_inference(self):
        """Preserves constant bounds, including zero ends, with native slice inference."""
        from yobx.torch.interpreter._aten_functions import aten_slice_Tensor

        x = numpy.arange(12, dtype=numpy.float32).reshape(2, 6)
        for start, end, step in ((0, 3, 1), (1, None, 1), (0, 0, 1), (-4, -1, 1), (0, 6, 2)):
            for batch in (2, "batch"):
                with self.subTest(start=start, end=end, step=step, batch=batch):
                    builder = TorchOnnxLightGraphBuilder(18)
                    builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (batch, 6))
                    aten_slice_Tensor(
                        builder, None, ["Y"], "X", dim=1, start=start, end=end, step=step
                    )
                    builder.make_tensor_output("Y")
                    expected = x[:, start:end:step]
                    self.assertEqual(builder.get_shape("Y"), (batch, expected.shape[1]))
                    model = builder.to_onnx(optimize=False)
                    actual = self.make_inference_session(model).run(None, {"X": x})[0]
                    numpy.testing.assert_array_equal(actual, expected)

    def test_getitem_slice_infers_symbolic_stride_and_empty_bounds(self):
        """Preserves the native symbolic length and recognizes a provably empty slice."""
        import operator
        from torch.fx import Graph
        from onnx_light.onnx_core.expressions import evaluate_expression
        from yobx.torch.interpreter._aten_getitem import getitem

        for index, expand in (
            (slice(None, None, 2), True),
            (slice(3, 0), False),
            (slice(-1, -3), False),
        ):
            with self.subTest(index=index):
                graph = Graph()
                inputs = graph.placeholder("x"), (None, index) if expand else index
                node = graph.call_function(operator.getitem, inputs)
                builder = TorchOnnxLightGraphBuilder(18, ir_version=10)
                builder.make_tensor_input("x", onnx.TensorProto.FLOAT, ("batch", 6))
                result = getitem(builder, None, ["Y"], node)
                shape = builder.get_shape(result)
                if expand:
                    self.assertEqual((shape[0], shape[2]), (1, 6))
                    self.assertIsInstance(shape[1], str)
                else:
                    self.assertEqual(shape, (0, 6))
                self.assertEqual(builder.get_type(result), onnx.TensorProto.FLOAT)
                builder.make_tensor_output(result)
                session = self.make_inference_session(builder.to_onnx(optimize=False))
                for batch in (2, 5):
                    x = numpy.arange(batch * 6, dtype=numpy.float32).reshape(batch, 6)
                    expected = x[index]
                    if expand:
                        self.assertEqual(
                            evaluate_expression(shape[1], {"batch": batch}), expected.shape[0]
                        )
                        expected = expected[None, ...]
                    numpy.testing.assert_array_equal(session.run(None, {"x": x})[0], expected)

    def test_getitem_gather_infers_nonleading_axis(self):
        """Replaces the selected axis without losing an untouched symbolic dimension."""
        from yobx.torch.interpreter._aten_functions import _aten_tensor_int1

        x = numpy.arange(12, dtype=numpy.float32).reshape(2, 6)
        for indices in ([-1, 2, 2], []):
            with self.subTest(indices=indices):
                builder = TorchOnnxLightGraphBuilder(18, ir_version=10)
                builder.make_tensor_input("X", onnx.TensorProto.FLOAT, ("batch", 6))
                result = _aten_tensor_int1(builder, None, ["Y"], "X", indices, [-1], [])
                self.assertEqual(builder.get_shape(result), ("batch", len(indices)))
                self.assertEqual(builder.get_type(result), onnx.TensorProto.FLOAT)
                builder.make_tensor_output(result)
                session = self.make_inference_session(builder.to_onnx(optimize=False))
                numpy.testing.assert_array_equal(session.run(None, {"X": x})[0], x[:, indices])

    def test_flatten_uses_native_output_shape(self):
        """Preserves unflattened axes when native inference handles partial flattening."""
        from yobx.torch.interpreter._aten_functions import aten_flatten_using_ints

        x = numpy.arange(24, dtype=numpy.float32).reshape(2, 3, 4)
        for batch in (2, "batch"):
            for end_dim, shape in ((-1, (24,)), (0, (2, 3, 4)), (1, (6, 4)), (-2, (6, 4))):
                with self.subTest(batch=batch, end_dim=end_dim):
                    builder = TorchOnnxLightGraphBuilder(18)
                    builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (batch, 3, 4))
                    aten_flatten_using_ints(
                        builder, None, ["Y"], "X", start_dim=0, end_dim=end_dim
                    )
                    builder.make_tensor_output("Y")
                    self.assertEqual(builder.get_rank("Y"), len(shape))
                    model = builder.to_onnx(optimize=False)
                    actual = self.make_inference_session(model).run(None, {"X": x})[0]
                    numpy.testing.assert_array_equal(actual, x.reshape(shape))

    def test_take_preserves_input_and_indices_shapes(self):
        """Keeps the input shape and propagates scalar or multidimensional indices."""
        from yobx.reference import ExtendedReferenceEvaluator
        from yobx.torch.interpreter._aten_functions import aten_take

        x = numpy.arange(9, dtype=numpy.float32).reshape(3, 3)
        for batch in (3, "batch"):
            for values in (8, [0, -1, 7], [[8, 1], [-2, 4]]):
                indices = numpy.array(values, dtype=numpy.int64)
                with self.subTest(batch=batch, indices_shape=indices.shape):
                    builder = TorchOnnxLightGraphBuilder(18)
                    builder.make_tensor_input("X", onnx.TensorProto.FLOAT, (batch, 3))
                    builder.make_tensor_input("indices", onnx.TensorProto.INT64, indices.shape)
                    aten_take(builder, None, ["Y"], "X", "indices")
                    builder.make_tensor_output("Y")
                    self.assertEqual(builder.get_shape("X"), (batch, 3))
                    self.assertEqual(builder.get_shape("Y"), indices.shape)
                    artifact = builder.to_onnx()
                    evaluators = [ExtendedReferenceEvaluator(artifact)]
                    if has_onnxruntime():
                        evaluators.append(self.make_inference_session(artifact))
                    for evaluator in evaluators:
                        actual = evaluator.run(None, {"X": x, "indices": indices})[0]
                        numpy.testing.assert_array_equal(actual, numpy.take(x, indices))

    def test_legacy_export_symbolic_intermediate_shapes(self):
        """Exports and executes dynamic intermediates with the published native builder."""
        import torch
        from yobx.torch.interpreter.onnx_export import to_onnx

        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Sigmoid()).eval()
        artifact = to_onnx(
            model,
            (torch.randn(2, 3),),
            target_opset=21,
            input_names=["X"],
            dynamic_shapes=({0: torch.export.Dim("batch")},),
        )
        session = self.make_inference_session(artifact)
        for batch in (1, 2, 5):
            with self.subTest(batch=batch):
                x = torch.randn(batch, 3)
                actual = session.run(None, {"X": x.numpy()})[0]
                numpy.testing.assert_allclose(
                    actual, model(x).detach().numpy(), rtol=1e-5, atol=1e-6
                )

    def test_tensor_split_registers_data_dependent_output_shapes(self):
        """Exports nested tensor outputs with newly introduced symbolic dimensions."""
        import torch
        from yobx.reference import ExtendedReferenceEvaluator
        from yobx.torch.interpreter.onnx_export import to_onnx

        class Model(torch.nn.Module):
            def forward(self, x, indices):
                return torch.tensor_split(x, indices, dim=0)

        model = Model()
        x = torch.arange(18, dtype=torch.float32).reshape(6, 3)
        artifact = to_onnx(model, (x, torch.tensor([1, 4])), target_opset=21)
        evaluators = [ExtendedReferenceEvaluator(artifact)]
        if has_onnxruntime():
            evaluators.append(self.make_inference_session(artifact))
        for indices in (torch.tensor([1, 4]), torch.tensor([0, 6]), torch.tensor([2, 3])):
            with self.subTest(indices=indices.tolist()):
                expected = model(x, indices)
                for evaluator in evaluators:
                    actual = evaluator.run(None, {"x": x.numpy(), "indices": indices.numpy()})
                    self.assertEqual(len(actual), len(expected))
                    for result, reference in zip(actual, expected):
                        numpy.testing.assert_array_equal(result, reference.numpy())

    def test_sequence_input_and_local_function_helpers(self):
        """Declares sequence inputs and exposes native local-function metadata."""
        builder = TorchOnnxLightGraphBuilder(18, input_names=["renamed_sequence"])
        builder.make_tensor_sequence_input("sequence", onnx.TensorProto.FLOAT, (2, 3))
        self.assertEqual(builder.current_input, 1)
        self.assertEqual(builder.input_names, ["renamed_sequence"])
        self.assertTrue(builder.is_sequence("renamed_sequence"))
        self.assertTrue(builder.is_sequence("sequence"))
        self.assertEqual(
            builder.get_sequence("sequence"),
            {
                "dtype": onnx.TensorProto.FLOAT,
                "shapes": ((2, 3),),
                "ranks": (2,),
                "unknown": False,
            },
        )
        self.assertTrue(builder.inputs[0].type.HasField("sequence_type"), builder.inputs[0])
        position = builder.make_initializer("", numpy.array(0, dtype=numpy.int64))
        item = builder.make_node("SequenceAt", ["sequence", position], ["item"])
        self.assertEqual(item, "item")
        self.assertEqual(builder.get_type(item), onnx.TensorProto.FLOAT)
        self.assertEqual(builder.get_shape(item), (2, 3))
        builder.make_tensor_output(item)
        onnx.checker.check_model(builder.to_native(optimize=False))

        child = TorchOnnxLightGraphBuilder(18, as_function=True)
        child.make_tensor_input("x", onnx.TensorProto.FLOAT, (2, 3))
        child.op.Neg("x", outputs=["y"])
        child.make_tensor_output("y")
        parent = TorchOnnxLightGraphBuilder(18)
        parent.make_tensor_input("X", onnx.TensorProto.FLOAT, (2, 3))
        options = FunctionOptions(
            name="neg",
            domain="torch.local",
            export_as_function=True,
            inline=False,
            move_initializer_to_constant=True,
            return_initializer=True,
        )
        self.assertEqual(
            parent.make_nodes(child, ["X"], ["Y"], function_options=options, optimize=False), "Y"
        )
        self.assertTrue(parent.has_local_function("neg", "torch.local"))
        self.assertTrue(parent.has_local_function("neg", "torch.local", builder=True))
        self.assertEqual(parent.get_local_function_outputs("neg", "torch.local"), ("y",))
        self.assertEqual(parent.get_shape("Y"), (2, 3))

    def test_process_orchestration(self):
        """Runs graph lifecycle hooks and skips trailing unused scalar inputs."""

        class Node:
            def __init__(self, name, op, target, users=None, value=None):
                self.name = name
                self.op = op
                self.target = target
                self.users = users or {}
                self.meta = {} if value is None else {"val": value}

        class Graph:
            def __init__(self, nodes):
                self.nodes = nodes

        class Module:
            def __init__(self, graph):
                self.graph = graph

        class Interpreter:
            def __init__(self):
                self.events = []

            def start_graph(self, graph):
                self.events.append(("start", graph))

            def run_node(self, node, source_lines=None):
                self.events.append(("node", node.name, source_lines))

            def end_graph(self, graph):
                self.events.append(("end", graph))

        used = Node("X", "placeholder", "X", users={"neg": None}, value=object())
        unused = Node("flag", "placeholder", "flag", value=True)
        output = Node("output", "output", "output", value=object())
        graph = Graph([used, unused, output])
        interpreter = Interpreter()
        builder = TorchOnnxLightGraphBuilder(18)
        builder.process(Module(graph), interpreter, source_lines={"source": ()})
        self.assertEqual(
            [event[1] for event in interpreter.events if event[0] == "node"], ["X", "output"]
        )
        self.assertEqual(interpreter.events[0], ("start", graph))
        self.assertEqual(interpreter.events[-1], ("end", graph))

    def test_legacy_fx_interpreter_uses_adapter(self):
        """Runs a simple legacy FX lowering with the dedicated adapter."""
        import torch

        from yobx.torch.export_options import ExportOptions
        from yobx.torch.interpreter.interpreter import FxGraphInterpreter, GraphBuilder

        class Model(torch.nn.Module):
            def forward(self, x):
                """Applies a ReLU operation."""
                return torch.relu(x)

        self.assertIs(GraphBuilder, TorchOnnxLightGraphBuilder)
        graph_module = torch.fx.symbolic_trace(Model())
        example = torch.randn(2, 3)
        for node in graph_module.graph.nodes:
            if node.op == "placeholder":
                node.meta["val"] = example
            elif node.op == "call_function":
                node.meta["val"] = torch.relu(example)
        builder = TorchOnnxLightGraphBuilder(18, args=(example,), graph_module=graph_module)
        interpreter = FxGraphInterpreter(
            builder,
            lambda *args, **kwargs: None,
            example_inputs=(example,),
            export_options=ExportOptions(),
        )
        builder.process(graph_module, interpreter)
        self.assertEqual(builder.output_names, ["output"])
        self.assertEqual([str(node.op_type) for node in builder.nodes], ["Relu", "Identity"])

    def test_fx_function_mode_accepts_missing_example_and_unknown_output_rank(self):
        """Lowers a local function without example metadata while validating model inputs."""
        import torch

        from yobx.torch.export_options import ExportOptions
        from yobx.torch.interpreter.interpreter import FxGraphInterpreter

        graph = torch.fx.Graph()
        argument = graph.placeholder("x")
        output = graph.output(argument)
        builder = TorchOnnxLightGraphBuilder(18)
        child = builder.make_subset_builder([])

        def interpreter(current):
            return FxGraphInterpreter(
                current,
                lambda *args, **kwargs: None,
                example_inputs=(None,),
                export_options=ExportOptions(),
            )

        function_fx = interpreter(child)
        self.assertEqual(function_fx.placeholder(argument), "x")
        self.assertEqual(child.input_names, ["x"])
        self.assertFalse(child.has_rank("x"))
        child.set_type("x", onnx.TensorProto.FLOAT)
        self.assertEqual(function_fx.output(output), ["output"])
        artifact = child.to_onnx(
            optimize=False,
            function_options=FunctionOptions(
                name="identity", domain="torch.local", export_as_function=True
            ),
        )
        function = artifact.proto
        self.assertIsInstance(function, onnx.FunctionProto)
        self.assertEqual(list(function.input), ["x"])
        self.assertEqual(list(function.output), ["output"])

        model_fx = interpreter(builder)
        self.assertIsNone(model_fx.placeholder(argument))
        self.assertEqual(builder.input_names, [])
        argument.meta["val"] = torch.empty(2, 3)
        with self.assertRaisesRegex(AssertionError, "is None but it is used"):
            interpreter(builder).placeholder(argument)
        builder.make_tensor_input("x")
        builder.set_type("x", onnx.TensorProto.FLOAT)
        with self.assertRaisesRegex(RuntimeError, "has_rank=False"):
            model_fx.output(output)

    def test_legacy_export_factory_uses_adapter(self):
        """Constructs the dedicated adapter in the legacy export setup."""
        import torch

        from yobx.torch.export_options import ExportOptions
        from yobx.torch.interpreter.onnx_export import _make_builder_interpreter

        class Model(torch.nn.Module):
            def forward(self, x):
                """Returns one tensor operation."""
                return torch.relu(x)

        example = torch.randn(2, 3)
        _, builder, _, _ = _make_builder_interpreter(
            Model(), args=(example,), export_options=ExportOptions(), target_opset=18
        )
        self.assertIsInstance(builder, TorchOnnxLightGraphBuilder)


if __name__ == "__main__":
    unittest.main(verbosity=2)
