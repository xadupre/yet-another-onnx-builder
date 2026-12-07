"""Tests descriptive ONNX exports of Torch and Transformers architectures."""

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy
from onnx_light import onnx
from onnx_light.onnx import checker, helper, numpy_helper


def _metadata(model):
    """Returns the architecture metadata stored on an ONNX model."""
    properties = {str(item.key): str(item.value) for item in model.metadata_props}
    return json.loads(properties["yobx.architecture"])


def _attribute(node, name):
    """Returns an ONNX node attribute as a Python value."""
    attribute = next(item for item in node.attribute if str(item.name) == name)
    value = helper.get_attribute_value(attribute)
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _nodes(model):
    """Returns the main graph and local-function nodes."""
    return list(model.graph.node) + [
        node for function in model.functions for node in function.node
    ]


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires torch.")
class TestArchitectureOnnx(unittest.TestCase):
    def make_tied_model(self):
        """Creates a small model with tied, buffered and unused state."""
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(7, 4)
                self.head = torch.nn.Linear(4, 7, bias=False)
                self.head.weight = self.embed.weight
                self.unused = torch.nn.Linear(4, 2)
                self.register_buffer("offset", torch.arange(7, dtype=torch.float32))
                self.register_buffer("temporary", torch.tensor(2.0), persistent=False)

            def forward(self, ids):
                return self.head(self.embed(ids)) + self.offset + self.temporary

        return Model().eval()

    def test_weight_modes_preserve_ties_and_unobserved_state(self):
        import torch
        from yobx.torch import to_arch_onnx

        model = self.make_tied_model()
        args = (torch.tensor([[1, 2, 3]]),)
        originals = dict(model.named_parameters(remove_duplicate=False))
        originals.update(dict(model.named_buffers(remove_duplicate=False)))
        for mode in ("metadata", "inputs", "inline"):
            with self.subTest(weights=mode):
                proto = to_arch_onnx(model, args, weights=mode).proto
                checker.check_model(proto)
                metadata = _metadata(proto)
                tied = next(
                    state for state in metadata["state"] if state["name"] == "embed.weight"
                )
                self.assertEqual(tied["aliases"], ["head.weight"])
                self.assertEqual(tied["shape"], [7, 4])
                self.assertIn("unused.weight", [state["name"] for state in metadata["state"]])
                self.assertIn("temporary", [state["name"] for state in metadata["state"]])
                unused = next(
                    module for module in metadata["modules"] if module["path"] == "unused"
                )
                self.assertFalse(unused["traced"])
                input_names = {str(value.name) for value in proto.graph.input}
                initializers = {str(value.name): value for value in proto.graph.initializer}
                if mode == "metadata":
                    self.assertEqual(input_names, {"ids"})
                    self.assertFalse(initializers)
                    sources = [node for node in proto.graph.node if str(node.op_type) == "State"]
                    self.assertEqual(len(sources), len(metadata["state"]))
                elif mode == "inputs":
                    self.assertEqual(
                        input_names, {"ids"} | {state["value"] for state in metadata["state"]}
                    )
                    self.assertFalse(initializers)
                else:
                    self.assertEqual(input_names, {"ids"})
                    self.assertEqual(
                        set(initializers), {state["value"] for state in metadata["state"]}
                    )
                    for state in metadata["state"]:
                        numpy.testing.assert_array_equal(
                            numpy_helper.to_array(initializers[state["value"]]),
                            originals[state["name"]].detach().numpy(),
                        )

    def test_external_weights_round_trip(self):
        import torch
        from yobx.torch import to_arch_onnx

        model = self.make_tied_model()
        artifact = to_arch_onnx(
            model,
            (torch.tensor([[1, 2]]),),
            weights="inline",
            large_model=True,
            external_threshold=0,
        )
        self.assertIsNotNone(artifact.container)
        self.assertTrue(
            all(
                tensor.data_location == onnx.TensorProto.EXTERNAL
                for tensor in artifact.proto.graph.initializer
            )
        )
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "architecture.onnx")
            artifact.save(path)
            self.assertTrue(os.path.isfile(path + ".data"))
            loaded = onnx.load(path, load_external_data=True)
            checker.check_model(loaded)
            state = next(
                item for item in _metadata(loaded)["state"] if item["name"] == "embed.weight"
            )
            tensor = next(
                item for item in loaded.graph.initializer if str(item.name) == state["value"]
            )
            numpy.testing.assert_array_equal(
                numpy_helper.to_array(tensor), model.embed.weight.detach().numpy()
            )

    def test_bfloat16_weights_keep_their_bits(self):
        import torch
        from yobx.torch import to_arch_onnx

        model = torch.nn.Linear(3, 2).to(torch.bfloat16)
        proto = to_arch_onnx(
            model, (torch.ones(2, 3, dtype=torch.bfloat16),), weights="inline"
        ).proto
        checker.check_model(proto)
        initializer = next(
            tensor for tensor in proto.graph.initializer if str(tensor.name) == "parameter.weight"
        )
        self.assertEqual(initializer.data_type, onnx.TensorProto.BFLOAT16)
        self.assertEqual(
            bytes(initializer.raw_data), model.weight.detach().view(torch.uint8).numpy().tobytes()
        )

    def test_distinct_parameter_views_record_shared_storage(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
                self.weight = torch.nn.Parameter(base)
                self.transposed = torch.nn.Parameter(base.T)
                self.unrelated = torch.nn.Parameter(torch.zeros(4, 4))

            def forward(self, x):
                return x @ self.weight + x @ self.transposed

        model = Model()
        proto = to_arch_onnx(model, (torch.ones(2, 4),), weights="inline").proto
        checker.check_model(proto)
        states = {state["name"]: state for state in _metadata(proto)["state"]}
        weight, transposed = states["weight"], states["transposed"]
        self.assertNotEqual(weight["value"], transposed["value"])
        self.assertEqual(weight["storage_group"], transposed["storage_group"])
        self.assertNotEqual(weight["storage_group"], states["unrelated"]["storage_group"])
        self.assertEqual(weight["stride"], [4, 1])
        self.assertEqual(transposed["stride"], [1, 4])
        initializers = {str(tensor.name): tensor for tensor in proto.graph.initializer}
        numpy.testing.assert_array_equal(
            numpy_helper.to_array(initializers[transposed["value"]]),
            model.transposed.detach().numpy(),
        )

    def test_captured_tensor_constants_follow_weight_mode(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Model(torch.nn.Module):
            def forward(self, x):
                return x + torch.tensor([1.0, 2.0, 3.0])

        args = (torch.ones(2, 3),)
        metadata_model = to_arch_onnx(Model(), args, weights="metadata").proto
        inline_model = to_arch_onnx(Model(), args, weights="inline").proto
        checker.check_model(metadata_model)
        checker.check_model(inline_model)
        constant = next(
            state for state in _metadata(metadata_model)["state"] if state["kind"] == "constant"
        )
        self.assertEqual(constant["shape"], [3])
        self.assertFalse(metadata_model.graph.initializer)
        initializer = next(
            tensor
            for tensor in inline_model.graph.initializer
            if str(tensor.name) == constant["value"]
        )
        numpy.testing.assert_array_equal(numpy_helper.to_array(initializer), [1.0, 2.0, 3.0])

    def test_repeated_modules_keep_call_boundaries_and_residual_edges(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x).relu() + x

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.block = Block()

            def forward(self, x):
                return self.block(self.block(x))

        proto = to_arch_onnx(Model(), (torch.rand(2, 4),)).proto
        checker.check_model(proto)
        calls = [
            node
            for node in proto.graph.node
            if str(node.domain) == "org.yobx.architecture"
            and str(node.op_type) != "State"
            and _attribute(node, "module_path") == "block"
        ]
        self.assertEqual(len(calls), 2)
        self.assertIn(str(calls[0].output[0]), [str(value) for value in calls[1].input])
        functions = {str(function.name): function for function in proto.functions}
        body = functions[str(calls[0].op_type)]
        linear = next(
            node
            for node in body.node
            if str(node.domain) == "org.yobx.architecture"
            and _attribute(node, "module_path") == "block.linear"
        )
        add = next(node for node in body.node if str(node.op_type) == "aten.add.Tensor")
        self.assertIn(str(body.input[0]), [str(value) for value in add.input])
        self.assertEqual(str(linear.input[0]), str(body.input[0]))

    def test_multi_output_aliases_and_constant_outputs(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Reduce(torch.nn.Module):
            def forward(self, x):
                return torch.max(x, dim=1)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.reduce = Reduce()

            def forward(self, x):
                values, indices = self.reduce(x)
                return {
                    "values": values,
                    "indices": indices,
                    "again": values,
                    "none": None,
                    "n": 3,
                }

        proto = to_arch_onnx(Model(), (torch.rand(2, 3),)).proto
        checker.check_model(proto)
        outputs = _metadata(proto)["outputs"]
        self.assertEqual(len(outputs), 5)
        self.assertEqual(outputs[3]["constant"], None)
        self.assertEqual(outputs[4]["constant"], 3)
        names = [str(value.name) for value in proto.graph.output]
        self.assertEqual(len(names), 3)
        self.assertEqual(len(set(names)), 3)
        max_node = next(node for node in _nodes(proto) if str(node.op_type) == "aten.max.dim")
        self.assertEqual([str(value) for value in max_node.output], names[:2])
        alias = next(node for node in proto.graph.node if str(node.op_type) == "Identity")
        self.assertEqual(list(alias.input), [names[0]])
        self.assertEqual(list(alias.output), [names[2]])
        self.assertEqual(proto.graph.output[1].type.tensor_type.elem_type, onnx.TensorProto.INT64)

    def test_dynamic_shape_annotations_follow_trace(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.relu(x + 1)

        batch = torch.export.Dim("batch", min=1, max=8)
        proto = to_arch_onnx(Model(), (torch.rand(3, 4),), dynamic_shapes=({0: batch},)).proto
        checker.check_model(proto)
        input_dim = str(proto.graph.input[0].type.tensor_type.shape.dim[0].dim_param)
        output_dim = str(proto.graph.output[0].type.tensor_type.shape.dim[0].dim_param)
        self.assertTrue(input_dim)
        self.assertEqual(input_dim, output_dim)
        self.assertEqual(_metadata(proto)["shape_constraints"][input_dim], "VR[1, 8]")

    def test_opaque_module_observes_calls_without_inventing_its_body(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Opaque(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 3)

            def forward(self, x):
                if x.sum().item() > 0:
                    return self.linear(x)
                return -x

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.opaque = Opaque()

            def forward(self, x, scale=2):
                return {"result": self.opaque(x).relu() * scale}

        model = Model().eval()
        with self.assertRaises(torch.fx.proxy.TraceError):
            torch.fx.symbolic_trace(model)
        proto = to_arch_onnx(model, (torch.ones(2, 3),), opaque_modules=["opaque"]).proto
        checker.check_model(proto)
        metadata = _metadata(proto)
        self.assertEqual(metadata["tracing"], "fx_opaque")
        self.assertIn("dict", metadata["output_spec"])
        opaque = next(node for node in proto.graph.node if str(node.op_type) == "Opaque")
        self.assertEqual(_attribute(opaque, "module_path"), "opaque")
        self.assertEqual(_attribute(opaque, "opaque"), 1)
        self.assertEqual(
            json.loads(_attribute(opaque, "owned_state_json")),
            ["opaque.linear.weight", "opaque.linear.bias"],
        )
        self.assertEqual(list(opaque.input), ["x"])
        self.assertFalse(any("Opaque" in str(function.name) for function in proto.functions))
        relu = next(node for node in proto.graph.node if str(node.op_type) == "relu")
        self.assertEqual(str(relu.input[0]), str(opaque.output[0]))

    def test_selecting_a_shared_module_alias_makes_all_calls_opaque(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Leaf(torch.nn.Module):
            def forward(self, x):
                return x.sin()

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.first = Leaf()
                self.alias = self.first
                self.recursive = {}
                self.recursive["self"] = self.recursive

            def forward(self, x):
                return self.first(x) + self.alias(x)

        proto = to_arch_onnx(Model(), (torch.rand(2, 3),), opaque_modules=["alias"]).proto
        checker.check_model(proto)
        leaves = [node for node in proto.graph.node if str(node.op_type) == "Leaf"]
        self.assertEqual(len(leaves), 2)
        self.assertTrue(all(_attribute(node, "opaque") == 1 for node in leaves))
        self.assertFalse(any("sin" in str(node.op_type) for node in _nodes(proto)))
        self.assertNotIn("recursive", _metadata(proto)["modules"][0]["attributes"])

    def test_opaque_tracing_preserves_repeated_surrounding_calls(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Block(torch.nn.Module):
            def forward(self, x):
                return x.sin() + x

        class Opaque(torch.nn.Module):
            def forward(self, x):
                return x.relu()

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.block = Block()
                self.opaque = Opaque()

            def forward(self, x):
                return self.opaque(self.block(self.block(x)))

        proto = to_arch_onnx(Model(), (torch.rand(2, 3),), opaque_modules=["opaque"]).proto
        checker.check_model(proto)
        blocks = [
            node
            for node in proto.graph.node
            if str(node.domain) == "org.yobx.architecture"
            and _attribute(node, "module_path") == "block"
        ]
        self.assertEqual(len(blocks), 2)
        self.assertIn(str(blocks[0].output[0]), [str(value) for value in blocks[1].input])

    def test_native_builder_preserves_outputless_module_calls(self):
        import torch
        from yobx.builder.onnxlight import OnnxLightGraphBuilder
        from yobx.torch import to_arch_onnx

        class SideEffect(torch.nn.Module):
            def forward(self, x):
                torch._assert(x.sum() > 0, "positive sample required")

        class Leaf(torch.nn.Module):
            def forward(self, x):
                return x.relu()

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.side = SideEffect()
                self.leaf = Leaf()

            def forward(self, x):
                self.side(x)
                return self.leaf(x)

        artifact = to_arch_onnx(Model(), (torch.ones(2, 3),), opaque_modules=["leaf"])
        self.assertIsInstance(artifact.builder, OnnxLightGraphBuilder)
        proto = artifact.proto
        checker.check_model(proto)
        call = next(node for node in proto.graph.node if str(node.op_type) == "SideEffect")
        function = next(function for function in proto.functions if function.name == call.op_type)
        assertion = next(node for node in function.node if str(node.op_type) == "torch._assert")
        self.assertEqual(list(call.output), [])
        self.assertEqual(list(function.output), [])
        self.assertEqual(list(assertion.output), [])
        self.assertEqual(_metadata(proto)["synthetic_effect_outputs"], [])

    def test_compile_graph_breaks_keep_connections_and_output_aliases(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Model(torch.nn.Module):
            def forward(self, x):
                first = x.sin()
                torch._dynamo.graph_break()
                last = first.cos()
                return {"result": last, "saved": first, "again": last, "none": None}

        proto = to_arch_onnx(Model(), (torch.ones(2),), tracing="compile").proto
        checker.check_model(proto)
        metadata = _metadata(proto)
        self.assertEqual(metadata["tracing"], "torch.compile")
        self.assertEqual(len(metadata["compile_segments"]), 2)
        self.assertFalse(metadata["opaque_values"])
        sin = next(node for node in proto.graph.node if str(node.op_type) == "sin")
        cos = next(node for node in proto.graph.node if str(node.op_type) == "cos")
        alias = next(node for node in proto.graph.node if str(node.op_type) == "Identity")
        self.assertEqual(list(cos.input), list(sin.output))
        self.assertEqual(list(alias.input), list(cos.output))
        self.assertEqual(
            [str(value.name) for value in proto.graph.output],
            [str(cos.output[0]), str(sin.output[0]), str(alias.output[0])],
        )
        self.assertIsNone(metadata["outputs"][-1]["constant"])

    def test_compile_marks_untraced_python_values_opaque(self):
        import torch
        from yobx.torch import to_arch_onnx

        @torch.compiler.disable
        def eager(x):
            return x.cos()

        class Model(torch.nn.Module):
            def forward(self, x):
                return eager(x.sin()).relu()

        proto = to_arch_onnx(Model(), (torch.ones(2),), tracing="compile").proto
        checker.check_model(proto)
        metadata = _metadata(proto)
        self.assertEqual(len(metadata["compile_segments"]), 2)
        self.assertEqual(len(metadata["opaque_values"]), 1)
        source = next(node for node in proto.graph.node if str(node.op_type) == "OpaqueValue")
        relu = next(node for node in proto.graph.node if str(node.op_type) == "relu")
        self.assertEqual(list(source.input), [])
        self.assertEqual(list(relu.input), list(source.output))
        self.assertFalse(any(str(node.op_type) == "cos" for node in _nodes(proto)))

    def test_compile_tracks_mutation_across_graph_breaks(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Model(torch.nn.Module):
            def forward(self, x):
                x.add_(2)
                torch._dynamo.graph_break()
                x.mul_(3)
                return x

        sample = torch.ones(2)
        proto = to_arch_onnx(Model(), (sample,), tracing="compile").proto
        checker.check_model(proto)
        add = next(node for node in proto.graph.node if str(node.op_type) == "add_")
        mul = next(node for node in proto.graph.node if str(node.op_type) == "mul_")
        self.assertEqual(list(mul.input), list(add.output))
        self.assertEqual(str(proto.graph.output[0].name), str(mul.output[0]))
        torch.testing.assert_close(sample, torch.full((2,), 9.0))

    def test_compile_tracks_mutations_inside_graph_and_marks_view_aliases_opaque(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Model(torch.nn.Module):
            def forward(self, x):
                x.add_(2)
                first = x.sin()
                x.mul_(3)
                return x + first

        proto = to_arch_onnx(Model(), (torch.ones(2),), tracing="compile").proto
        checker.check_model(proto)
        add = next(node for node in proto.graph.node if str(node.op_type) == "add_")
        sin = next(node for node in proto.graph.node if str(node.op_type) == "sin")
        mul = next(node for node in proto.graph.node if str(node.op_type) == "mul_")
        result = next(node for node in proto.graph.node if str(node.op_type) == "_operator.add")
        self.assertEqual(list(sin.input), list(add.output))
        self.assertEqual(list(mul.input), list(add.output))
        self.assertEqual(list(result.input), [str(mul.output[0]), str(sin.output[0])])

        class ViewModel(torch.nn.Module):
            def forward(self, x):
                view = x.view(2, 2)
                view.add_(2)
                return x * 3

        viewed = to_arch_onnx(ViewModel(), (torch.ones(4),), tracing="compile").proto
        checker.check_model(viewed)
        multiply = next(
            node for node in viewed.graph.node if str(node.op_type) == "_operator.mul"
        )
        opaque = next(node for node in viewed.graph.node if str(node.op_type) == "OpaqueValue")
        self.assertEqual(list(multiply.input), list(opaque.output))

    def test_compile_marks_eager_inplace_changes_opaque(self):
        import torch
        from yobx.torch import to_arch_onnx

        @torch.compiler.disable
        def mutate(x):
            return x.add_(2)

        class Model(torch.nn.Module):
            def forward(self, x):
                return mutate(x.sin()).cos()

        proto = to_arch_onnx(Model(), (torch.ones(2),), tracing="compile").proto
        checker.check_model(proto)
        sin = next(node for node in proto.graph.node if str(node.op_type) == "sin")
        cos = next(node for node in proto.graph.node if str(node.op_type) == "cos")
        source = next(node for node in proto.graph.node if str(node.op_type) == "OpaqueValue")
        self.assertNotEqual(list(cos.input), list(sin.output))
        self.assertEqual(list(cos.input), list(source.output))

    def test_compile_marks_unversioned_graph_breaks_opaque(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Model(torch.nn.Module):
            def forward(self, x):
                first = x.sin()
                torch._dynamo.graph_break()
                return first.cos()

        with torch.inference_mode():
            proto = to_arch_onnx(Model(), (torch.ones(2),), tracing="compile").proto
        checker.check_model(proto)
        metadata = _metadata(proto)
        self.assertTrue(metadata["compile_unversioned_tensors"])
        sin = next(node for node in proto.graph.node if str(node.op_type) == "sin")
        cos = next(node for node in proto.graph.node if str(node.op_type) == "cos")
        self.assertNotEqual(list(cos.input), list(sin.output))
        self.assertTrue(any(str(node.op_type) == "OpaqueValue" for node in proto.graph.node))

    def test_compile_propagates_execution_errors(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Model(torch.nn.Module):
            def forward(self, x):
                x.sin()
                torch._dynamo.graph_break()
                raise ValueError("sample failed")

        with self.assertRaisesRegex(ValueError, "sample failed"):
            to_arch_onnx(Model(), (torch.ones(2),), tracing="compile")

    def test_compile_retraces_precompiled_module_and_tied_parameters(self):
        import torch
        from yobx.torch import to_arch_onnx

        model = self.make_tied_model()
        compiled = torch.compile(model, backend="eager")
        proto = to_arch_onnx(
            compiled, (torch.tensor([[1, 2]]),), tracing="compile", weights="inputs"
        ).proto
        checker.check_model(proto)
        metadata = _metadata(proto)
        tied = next(state for state in metadata["state"] if state["name"] == "embed.weight")
        self.assertIn("head.weight", tied["aliases"])
        self.assertIn(tied["value"], [str(value.name) for value in proto.graph.input])
        self.assertNotIn("_orig_mod", [module["path"] for module in metadata["modules"]])
        self.assertTrue(
            any(module["path"] == "embed" and module["traced"] for module in metadata["modules"])
        )

    def test_compile_records_captured_tensors_and_effect_only_operations(self):
        import torch
        from yobx.torch import to_arch_onnx

        class EffectOnly(torch.nn.Module):
            def forward(self):
                torch._C._log_api_usage_once("yobx.architecture.tests")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.offset = torch.tensor([1.0, 2.0, 3.0])
                self.effect = EffectOnly()

            def forward(self, x):
                self.effect()
                return x + self.offset

        model = Model()
        proto = to_arch_onnx(model, (torch.ones(3),), tracing="compile", weights="inline").proto
        checker.check_model(proto)
        metadata = _metadata(proto)
        state = next(value for value in metadata["state"] if value["name"] == "offset")
        self.assertEqual(state["kind"], "constant")
        tensor = next(
            tensor for tensor in proto.graph.initializer if tensor.name == state["value"]
        )
        numpy.testing.assert_array_equal(numpy_helper.to_array(tensor), model.offset.numpy())
        call = next(node for node in proto.graph.node if str(node.op_type) == "EffectOnly")
        function = next(function for function in proto.functions if function.name == call.op_type)
        effect = next(node for node in function.node if "log_api_usage_once" in str(node.op_type))
        for node in (call, effect):
            self.assertEqual(list(node.input), [])
            self.assertEqual(_attribute(node, "yobx_synthetic_output"), 1)
            self.assertIn(str(node.output[0]), metadata["synthetic_effect_outputs"])
        self.assertEqual(len(metadata["synthetic_effect_outputs"]), 2)

    def test_dynamic_control_flow_subgraphs_are_explicitly_opaque(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Model(torch.nn.Module):
            def forward(self, predicate, x):
                return torch.cond(predicate, lambda v: v.sin(), lambda v: v.cos(), (x,))

        proto = to_arch_onnx(Model(), (torch.tensor(True), torch.rand(2, 3))).proto
        checker.check_model(proto)
        self.assertEqual(_metadata(proto)["opaque_subgraphs"], ["true_graph_0", "false_graph_0"])
        cond = next(node for node in proto.graph.node if str(node.op_type) == "cond")
        args = _attribute(cond, "args_json")
        self.assertIn('"opaque": "fx_subgraph"', args)
        self.assertEqual([str(name) for name in cond.input], ["predicate", "x"])

    def test_meta_weights_and_invalid_options(self):
        import torch
        from yobx.torch import to_arch_onnx

        model = torch.nn.Linear(3, 3, device="meta")
        args = (torch.empty(2, 3, device="meta"),)
        proto = to_arch_onnx(model, args, weights="metadata").proto
        checker.check_model(proto)
        states = _metadata(proto)["state"]
        self.assertNotEqual(states[0]["storage_group"], states[1]["storage_group"])
        with self.assertRaisesRegex(ValueError, "without concrete tensor storage"):
            to_arch_onnx(model, args, weights="inline")
        with self.assertRaisesRegex(ValueError, "weights must"):
            to_arch_onnx(model, args, weights="bad")
        with self.assertRaisesRegex(ValueError, "tracing must"):
            to_arch_onnx(model, args, tracing="bad")
        with self.assertRaisesRegex(ValueError, "large_model requires"):
            to_arch_onnx(model, args, large_model=True)
        with self.assertRaisesRegex(ValueError, "existing non-root module paths"):
            to_arch_onnx(model, args, opaque_modules=["missing"])
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            to_arch_onnx(model, args, external_threshold=-1)

        sequential = torch.nn.Sequential(torch.nn.ReLU())
        for option in (
            {"dynamic_shapes": ({0: torch.export.Dim("batch")},)},
            {"opaque_modules": ["0"]},
            {"strict": True},
        ):
            with (
                self.subTest(option=option),
                self.assertRaisesRegex(ValueError, "tracing='compile' cannot be combined"),
            ):
                to_arch_onnx(sequential, (torch.ones(2, 3),), tracing="compile", **option)
        with self.assertRaisesRegex(ValueError, "cannot be combined with dynamic_shapes"):
            to_arch_onnx(
                sequential,
                (torch.ones(2, 3),),
                opaque_modules=["0"],
                dynamic_shapes=({0: torch.export.Dim("batch")},),
            )

        class Variadic(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.child = torch.nn.ReLU()

            def forward(self, x, **kwargs):
                return self.child(x)

        with self.assertRaisesRegex(NotImplementedError, r"without \*args/\*\*kwargs"):
            to_arch_onnx(Variadic(), (torch.ones(2, 3),), opaque_modules=["child"])

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Requires transformers.")
    def test_tiny_transformers_llama_hierarchy(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from yobx.torch import to_arch_onnx

        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            use_cache=False,
            tie_word_embeddings=True,
        )
        model = LlamaForCausalLM(config).eval()
        proto = to_arch_onnx(
            model, kwargs={"input_ids": torch.tensor([[1, 2, 3]]), "use_cache": False}
        ).proto
        checker.check_model(proto)
        metadata = _metadata(proto)
        tied = next(
            state for state in metadata["state"] if state["name"] == "model.embed_tokens.weight"
        )
        self.assertIn("lm_head.weight", tied["aliases"])
        self.assertEqual(metadata["configuration"]["attributes"]["hidden_size"], 16)
        self.assertTrue(
            any(
                "specialized" in entry and entry["specialized"] is False
                for entry in metadata["inputs"]
            )
        )
        calls = {
            _attribute(node, "module_path"): node
            for node in _nodes(proto)
            if str(node.domain) == "org.yobx.architecture" and str(node.op_type) != "State"
        }
        self.assertIn("model.layers.0", calls)
        self.assertIn("model.layers.0.self_attn", calls)
        self.assertIn("model.layers.0.self_attn.q_proj", calls)
        functions = {str(function.name): function for function in proto.functions}
        decoder = functions[str(calls["model.layers.0"].op_type)]
        child_paths = [
            _attribute(node, "module_path")
            for node in decoder.node
            if str(node.domain) == "org.yobx.architecture"
        ]
        self.assertIn("model.layers.0.self_attn", child_paths)
        self.assertIn("model.layers.0.mlp", child_paths)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Requires transformers.")
    def test_compile_transformers_llama_hierarchy(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from yobx.torch import to_arch_onnx

        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            use_cache=False,
            tie_word_embeddings=True,
        )
        proto = to_arch_onnx(
            LlamaForCausalLM(config).eval(),
            kwargs={"input_ids": torch.tensor([[1, 2, 3]]), "use_cache": False},
            tracing="compile",
        ).proto
        checker.check_model(proto)
        metadata = _metadata(proto)
        self.assertEqual(metadata["tracing"], "torch.compile")
        self.assertEqual(metadata["configuration"]["attributes"]["hidden_size"], 16)
        traced = {module["path"] for module in metadata["modules"] if module["traced"]}
        self.assertIn("model.layers.0.self_attn.q_proj", traced)
        self.assertIn("model.layers.0.mlp", traced)
        tied = next(
            state for state in metadata["state"] if state["name"] == "model.embed_tokens.weight"
        )
        self.assertIn("lm_head.weight", tied["aliases"])

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Requires transformers.")
    def test_tiny_transformers_encoder_decoder_connections(self):
        import torch
        from transformers import T5Config, T5ForConditionalGeneration
        from yobx.torch import to_arch_onnx

        config = T5Config(
            vocab_size=32,
            d_model=16,
            d_ff=32,
            num_layers=1,
            num_decoder_layers=1,
            num_heads=4,
            d_kv=4,
            decoder_start_token_id=0,
            use_cache=False,
        )
        proto = to_arch_onnx(
            T5ForConditionalGeneration(config).eval(),
            kwargs={
                "input_ids": torch.tensor([[1, 2, 3]]),
                "decoder_input_ids": torch.tensor([[0, 4]]),
                "use_cache": False,
            },
        ).proto
        checker.check_model(proto)
        shared = next(
            state for state in _metadata(proto)["state"] if state["name"] == "shared.weight"
        )
        self.assertIn("encoder.embed_tokens.weight", shared["aliases"])
        self.assertIn("decoder.embed_tokens.weight", shared["aliases"])
        calls = {
            _attribute(node, "module_path"): node
            for node in proto.graph.node
            if str(node.domain) == "org.yobx.architecture" and str(node.op_type) != "State"
        }
        encoder_output = {str(name) for name in calls["encoder"].output}
        decoder_input = {str(name) for name in calls["decoder"].input}
        self.assertTrue(encoder_output & decoder_input)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Requires transformers.")
    def test_transformers_cache_inputs_and_outputs(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from yobx.torch import register_flattening_functions, to_arch_onnx
        from yobx.torch.in_transformers.cache_helper import make_dynamic_cache

        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            use_cache=True,
        )
        for tracing in ("export", "compile"):
            with self.subTest(tracing=tracing):
                cache = make_dynamic_cache([(torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4))])
                with register_flattening_functions(patch_transformers=True):
                    proto = to_arch_onnx(
                        LlamaForCausalLM(config).eval(),
                        kwargs={
                            "input_ids": torch.tensor([[3]]),
                            "cache": cache,
                            "use_cache": True,
                        },
                        tracing=tracing,
                    ).proto
                checker.check_model(proto)
                input_names = {str(value.name) for value in proto.graph.input}
                expected_cache = (
                    {"cache_key_0", "cache_value_0"}
                    if tracing == "export"
                    else {"cache_0", "cache_1"}
                )
                self.assertTrue(expected_cache.issubset(input_names))
                self.assertEqual(len(proto.graph.output), 3)
                self.assertIn("DynamicCache", _metadata(proto)["output_spec"])

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Requires transformers.")
    def test_architecture_command(self):
        from transformers import LlamaConfig
        from yobx._command_lines_parser import main

        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        with tempfile.TemporaryDirectory() as folder:
            config.save_pretrained(folder)
            output = os.path.join(folder, "architecture.onnx")
            for flags, n_inputs, n_outputs in (
                ([], 1, 1),
                (["--use-cache"], 1, 3),
                (["--past-length", "2", "--sequence-length", "1"], 3, 3),
            ):
                with self.subTest(flags=flags):
                    main(["architecture", "-m", folder, "-o", output, *flags])
                    proto = onnx.load(output)
                    checker.check_model(proto)
                    self.assertEqual(len(proto.graph.input), n_inputs)
                    self.assertEqual(len(proto.graph.output), n_outputs)
                    self.assertEqual(
                        "DynamicCache" in _metadata(proto)["output_spec"], n_outputs > 1
                    )
                    if n_inputs > 1:
                        self.assertEqual(
                            {str(value.name) for value in proto.graph.input},
                            {"input_ids", "cache_key_0", "cache_value_0"},
                        )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                main(["architecture", "-m", folder, "-o", output, "-v"])
            text = stdout.getvalue()
            self.assertIn("[architecture] tracing 3 tokens", text)
            self.assertIn(f"[architecture] saved {output!r}", text)
            self.assertIn("1 inputs, 1 outputs", text)
            self.assertIn("[architecture] done in", text)
            main(
                [
                    "architecture",
                    "-m",
                    folder,
                    "-o",
                    output,
                    "--past-length",
                    "2",
                    "--sequence-length",
                    "1",
                    "--tracing",
                    "execution",
                ]
            )
            proto = onnx.load(output)
            checker.check_model(proto)
            self.assertEqual(len(proto.graph.input), 3)
            self.assertEqual(len(proto.graph.output), 3)
            self.assertEqual(_metadata(proto)["tracing"], "execution")

    def test_architecture_command_help(self):
        result = subprocess.run(
            [sys.executable, "-m", "yobx", "architecture", "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--past-length", result.stdout)
        self.assertIn("--backend", result.stdout)
        self.assertIn("--attention-backend", result.stdout)

    def test_execution_capture_preserves_modules_and_parent_operations(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x) + x

        model = torch.nn.Sequential(Block(), torch.nn.ReLU())
        proto = to_arch_onnx(model, (torch.ones(2, 4),), tracing="execution").proto
        checker.check_model(proto)
        metadata = _metadata(proto)
        self.assertEqual(metadata["tracing"], "execution")
        self.assertEqual(metadata["execution"]["triton_source_capture"], "no_cuda_profiler")
        self.assertFalse(metadata["opaque_values"])
        calls = {call["path"]: call for call in metadata["execution_calls"]}
        self.assertIn("aten::linear", calls["0.linear"]["operators"])
        self.assertIn("aten::add", calls["0"]["operators"])
        self.assertEqual(set(calls), {"", "0", "0.linear", "1"})
        self.assertTrue(proto.functions)
        nodes = _nodes(proto)
        linear = next(node for node in nodes if str(node.op_type) == "Linear")
        self.assertIn("aten::linear", json.loads(_attribute(linear, "operators_json")))
        self.assertTrue(any(str(node.op_type) == "aten.add.Tensor" for node in nodes))
        for module in model.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_execution_mutations_and_unobserved_aliases(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Inplace(torch.nn.Module):
            def forward(self, x):
                x.add_(2)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mutate = Inplace()

            def forward(self, x):
                view = x.view_as(x)
                self.mutate(x)
                return x + 1, view + 1

        tensor = torch.ones(2, 4)
        with torch.inference_mode():
            proto = to_arch_onnx(Model(), (tensor,), tracing="execution").proto
        checker.check_model(proto)
        torch.testing.assert_close(tensor, torch.full((2, 4), 3.0))
        nodes = _nodes(proto)
        mutation = next(node for node in nodes if str(node.op_type) == "Inplace")
        addition = next(node for node in nodes if str(node.op_type) == "aten.add.Tensor")
        self.assertEqual(str(addition.input[0]), str(mutation.output[0]))
        self.assertEqual(len(_metadata(proto)["opaque_values"]), 1)

    def test_execution_failure_removes_hooks_and_dispatch_mode(self):
        import torch
        from yobx.torch import to_arch_onnx

        class Failure(torch.nn.Module):
            def forward(self, x):
                raise ValueError("execution failed")

        model = torch.nn.Sequential(Failure())
        with self.assertRaisesRegex(ValueError, "execution failed"):
            to_arch_onnx(model, (torch.ones(2),), tracing="execution")
        for module in model.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)
        proto = to_arch_onnx(torch.nn.ReLU(), (torch.ones(2),), tracing="execution").proto
        checker.check_model(proto)

    def test_execution_captures_triton_source_on_the_right_nodes(self):
        import torch

        if not torch.cuda.is_available() or not importlib.util.find_spec("triton"):
            self.skipTest("Requires CUDA and Triton.")
        import triton
        import triton.language
        from yobx.torch import to_arch_onnx

        runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
        chain = getattr(runtime, "launch_enter_hook", None)
        if not all(hasattr(chain, name) for name in ("add", "remove", "calls")):
            self.skipTest("Requires composable Triton launch hooks.")

        @triton.jit
        def leaf_kernel(X, Y, N: triton.language.constexpr, BLOCK: triton.language.constexpr):
            offsets = triton.language.arange(0, BLOCK)
            x = triton.language.load(X + offsets, offsets < N, other=0)
            triton.language.store(Y + offsets, x + 1, offsets < N)

        @triton.jit
        def operation_kernel(
            X, Y, N: triton.language.constexpr, BLOCK: triton.language.constexpr
        ):
            offsets = triton.language.arange(0, BLOCK)
            x = triton.language.load(X + offsets, offsets < N, other=0)
            triton.language.store(Y + offsets, x + 1, offsets < N)

        @triton.jit
        def direct_kernel(X, Y, N: triton.language.constexpr, BLOCK: triton.language.constexpr):
            offsets = triton.language.arange(0, BLOCK)
            x = triton.language.load(X + offsets, offsets < N, other=0)
            triton.language.store(Y + offsets, x + 1, offsets < N)

        @torch.library.custom_op("yobx_architecture_test::triton_opaque", mutates_args=())
        def triton_opaque(x: torch.Tensor) -> torch.Tensor:
            first = torch.empty_like(x)
            operation_kernel[(1,)](x, first, x.numel(), 16)
            result = torch.empty_like(x)
            operation_kernel[(1,)](first, result, x.numel(), 16)
            return result

        class Leaf(torch.nn.Module):
            def forward(self, x):
                result = torch.empty_like(x)
                leaf_kernel[(1,)](x, result, x.numel(), 16)
                return result

        class TritonKernel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.leaf = Leaf()
                self.result = None

            def forward(self, x):
                middle = triton_opaque(self.leaf(x))
                result = torch.empty_like(middle)
                direct_kernel[(1,)](middle, result, middle.numel(), 16)
                self.result = result
                return result

        class Failure(torch.nn.Module):
            def forward(self, x):
                result = torch.empty_like(x)
                leaf_kernel[(1,)](x, result, x.numel(), 16)
                raise ValueError("failure after Triton launch")

        prior_calls = list(chain.calls)
        previous_launches = []

        def previous_hook(metadata):
            previous_launches.append(metadata.data["name"])

        chain.add(previous_hook)
        try:
            model = torch.nn.Sequential(TritonKernel())
            sample = torch.arange(8, device="cuda", dtype=torch.float32)
            artifact = to_arch_onnx(model, (sample,), tracing="execution")
            torch.testing.assert_close(model[0].result, sample + 4)
            self.assertEqual(chain.calls, [*prior_calls, previous_hook])
            with self.assertRaisesRegex(ValueError, "failure after Triton launch"):
                to_arch_onnx(Failure(), (sample,), tracing="execution")
            self.assertEqual(chain.calls, [*prior_calls, previous_hook])
        finally:
            chain.remove(previous_hook)
        self.assertIn("leaf_kernel", previous_launches)
        self.assertIn("operation_kernel", previous_launches)
        self.assertIn("direct_kernel", previous_launches)

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "architecture.onnx")
            artifact.save(path)
            proto = onnx.load(path)
        checker.check_model(proto)
        self.assertEqual(_metadata(proto)["execution"]["triton_source_capture"], "launch_hook")
        nodes = _nodes(proto)
        leaf = next(node for node in nodes if str(node.op_type) == "Leaf")
        operation = next(
            node
            for node in nodes
            if str(node.op_type) == "yobx_architecture_test.triton_opaque.default"
        )
        direct = next(
            node
            for node in nodes
            if str(node.op_type) == "TritonKernel" and str(node.domain) == "org.yobx.torch"
        )
        for node, kernel in (
            (leaf, leaf_kernel),
            (operation, operation_kernel),
            (direct, direct_kernel),
        ):
            with self.subTest(kernel=kernel.__name__):
                properties = {str(prop.key): str(prop.value) for prop in node.metadata_props}
                entries = json.loads(properties["yobx.triton.kernels"])
                self.assertEqual(len(entries), 1)
                entry = entries[0]
                self.assertEqual(entry["name"], kernel.__name__)
                self.assertEqual(entry["source"], kernel.src)
                self.assertTrue(entry["source_available"])
                self.assertEqual(os.path.realpath(entry["file"]), os.path.realpath(__file__))
                self.assertGreater(entry["line"], 0)
                self.assertTrue(entry["function"].endswith(kernel.__name__))
                visible = json.loads(_attribute(node, "triton_kernels_json"))
                self.assertEqual(visible[0]["file"], entry["file"])
                self.assertNotIn("source", visible[0])
        self.assertEqual(str(proto.graph.output[0].name), str(direct.output[1]))

    def test_execution_observer_selects_decode_forward(self):
        import torch
        from yobx.torch._architecture_execution import ArchitectureObserver

        model = torch.nn.ReLU()
        with ArchitectureObserver(model, forward_index=1) as observer:
            model(torch.ones(3, 4))
            self.assertIsNone(observer.artifact)
            model(torch.ones(1, 4))
            proto = observer.artifact.proto
            model(torch.ones(2, 4))
            self.assertIs(observer.artifact.proto, proto)
        checker.check_model(proto)
        dimensions = proto.graph.input[0].type.tensor_type.shape.dim
        self.assertEqual([dim.dim_value for dim in dimensions], [1, 4])

    def test_execution_rejects_export_options(self):
        import torch
        from yobx.torch import to_arch_onnx

        for options in ({"strict": True}, {"dynamic_shapes": {}}, {"opaque_modules": ["0"]}):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "cannot be combined"),
            ):
                to_arch_onnx(
                    torch.nn.Sequential(torch.nn.ReLU()),
                    (torch.ones(2),),
                    tracing="execution",
                    **options,
                )
        with self.assertRaisesRegex(ValueError, "eager, uncompiled"):
            to_arch_onnx(torch.compile(torch.nn.ReLU()), (torch.ones(2),), tracing="execution")

    def test_vllm_command_rejects_invalid_options_before_loading(self):
        from yobx._command_lines_parser import main

        for flags in (
            ["--past-length", "3", "--sequence-length", "2"],
            ["--gpu-memory-utilization", "1.5"],
            ["--kv-cache-memory-mb", "0"],
            ["--tracing", "compile"],
        ):
            with self.subTest(flags=flags), self.assertRaises(SystemExit) as error:
                main(
                    [
                        "architecture",
                        "--backend",
                        "vllm",
                        "-m",
                        "unused-model",
                        "-o",
                        "unused-output.onnx",
                        *flags,
                    ]
                )
            self.assertEqual(error.exception.code, 2)

    @unittest.skipUnless(os.environ.get("YOBX_TEST_VLLM") == "1", "Requires vLLM and a GPU.")
    def test_vllm_architecture_command_real_generation(self):
        from transformers import LlamaConfig, Qwen3Config

        dimensions = {
            "vocab_size": 32,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
        }
        cases = (
            (
                "llama",
                LlamaConfig(architectures=["LlamaForCausalLM"], **dimensions),
                (("prefill", []), ("decode", ["--past-length", "3", "--sequence-length", "1"])),
            ),
            (
                "qwen3",
                Qwen3Config(architectures=["Qwen3ForCausalLM"], head_dim=32, **dimensions),
                (("prefill", []),),
            ),
        )
        for model_name, config, phases in cases:
            with tempfile.TemporaryDirectory() as folder:
                config.save_pretrained(folder)
                for phase, flags in phases:
                    with self.subTest(model=model_name, phase=phase):
                        output = os.path.join(folder, f"{phase}.onnx")
                        result = subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "yobx",
                                "architecture",
                                "--backend",
                                "vllm",
                                "-m",
                                folder,
                                "-o",
                                output,
                                "--dtype",
                                "float16",
                                "--attention-backend",
                                "TRITON_ATTN",
                                "--gpu-memory-utilization",
                                "0.25",
                                *flags,
                            ],
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        proto = onnx.load(output)
                        checker.check_model(proto)
                        metadata = _metadata(proto)
                        self.assertEqual(metadata["execution"]["phase"], phase)
                        calls = metadata["execution_calls"]
                        self.assertTrue(
                            any(
                                "Triton" in module.get("backend", "")
                                for module in metadata["modules"]
                            )
                        )
                        self.assertTrue(any(call["kernels"] for call in calls))
                        self.assertTrue(any("vllm" in call["implementation"] for call in calls))
                        attention = next(
                            node
                            for node in _nodes(proto)
                            if str(node.op_type)
                            in ("vllm.unified_attention_with_output.default", "Attention")
                        )
                        self.assertIn("Triton", _attribute(attention, "backend"))
                        observed = json.loads(_attribute(attention, "kernels_json"))
                        self.assertTrue(observed)
                        properties = {
                            str(prop.key): str(prop.value) for prop in attention.metadata_props
                        }
                        sources = json.loads(properties["yobx.triton.kernels"])
                        self.assertTrue(
                            any(
                                isinstance(source["name"], str)
                                and "attention" in source["name"].lower()
                                and source["name"] in observed
                                and source["source_available"]
                                and source["file"]
                                and "def " in source["source"]
                                for source in sources
                            ),
                            sources,
                        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
