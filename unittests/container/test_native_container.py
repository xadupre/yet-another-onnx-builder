"""Validates native artifacts and external-data ownership without reference ONNX."""

import os
import tempfile
import unittest

import numpy
from onnx_light import onnx
from onnx_light.onnx import helper, numpy_helper
from onnx_light.onnx.reference import ReferenceEvaluator

from yobx.container import (
    ExportArtifact,
    ExtendedModelContainer,
    GenerationPipeline,
    make_large_tensor_proto,
)
from yobx.container.model_container import _get_all_tensors, uses_external_data


class TestNativeContainer(unittest.TestCase):
    def make_container(self):
        first = numpy.arange(4, dtype=numpy.float32).reshape(2, 2)
        second = numpy.full((2, 2), 3, dtype=numpy.float32)
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Add", ["X", "first"], ["T"]),
                    helper.make_node("Add", ["T", "second"], ["Y"]),
                ],
                "external",
                [helper.make_tensor_value_info("X", 1, [2, 2])],
                [helper.make_tensor_value_info("Y", 1, [2, 2])],
                [
                    make_large_tensor_proto("#first", "first", 1, [2, 2]),
                    make_large_tensor_proto("#second", "second", 1, [2, 2]),
                    numpy_helper.from_array(numpy.array(["native"], dtype=object), "labels"),
                ],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=8,
        )
        model.metadata_props.add(key="owner", value="native")
        return ExtendedModelContainer(model, {"#first": first, "#second": second}), first + second

    def test_invalid_pipeline_does_not_overwrite_weights(self):
        def make_stage(input_name, output_name, extra_inputs=()):
            weight = numpy.array([1.0], dtype=numpy.float32)
            tensor = make_large_tensor_proto("#weight", "weight", 1, [1])
            inputs = [
                helper.make_tensor_value_info(name, 1, [1])
                for name in (input_name, *extra_inputs)
            ]
            graph = helper.make_graph(
                [helper.make_node("Add", [input_name, "weight"], [output_name])],
                "stage",
                inputs,
                [helper.make_tensor_value_info(output_name, 1, [1])],
                [tensor],
            )
            model = helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8
            )
            return ExtendedModelContainer(model, {"#weight": weight}), weight

        for together in (True, False):
            for direct in (True, False):
                with self.subTest(together=together, direct=direct):
                    prefill, prefill_weight = make_stage("input_ids", "logits", ("hidden",))
                    encoder, encoder_weight = make_stage("features", "hidden")
                    pipeline = GenerationPipeline(
                        encoder=ExportArtifact(proto=encoder.model_proto, container=encoder)
                    )
                    artifact = ExportArtifact(
                        proto=prefill.model_proto, container=prefill, pipeline=pipeline
                    )
                    with tempfile.TemporaryDirectory() as directory:
                        path = os.path.join(directory, "model.pipeline")

                        def save(target):
                            if direct:
                                return pipeline.save(
                                    prefill.get_model_with_data(), target, together
                                )
                            return artifact.save(target, together)

                        save(path)
                        files = {}
                        for name in os.listdir(directory):
                            with open(os.path.join(directory, name), "rb") as stream:
                                files[name] = stream.read()
                        self.assertGreater(len(files), 1)
                        prefill_weight[:] = 2
                        encoder_weight[:] = 3
                        encoder.model_proto.graph.output[0].type.tensor_type.elem_type = (
                            onnx.TensorProto.INT64
                        )
                        with self.assertRaisesRegex(ValueError, "encoder"):
                            save(path)
                        with self.assertRaisesRegex(ValueError, "encoder"):
                            save(os.path.join(directory, "invalid.pipeline"))
                        self.assertEqual(set(os.listdir(directory)), set(files))
                        for name, content in files.items():
                            with open(os.path.join(directory, name), "rb") as stream:
                                self.assertEqual(stream.read(), content)

    def test_external_data_roundtrips(self):
        for together in (True, False):
            with self.subTest(all_tensors_to_one_file=together):
                container, expected = self.make_container()
                artifact = ExportArtifact(proto=container.model_proto, container=container)
                original = artifact.SerializeToString()
                with tempfile.TemporaryDirectory(dir=".") as directory:
                    path = os.path.join(directory, "model.onnx")
                    saved = artifact.save(path, all_tensors_to_one_file=together)
                    self.assertIsInstance(saved, onnx.ModelProto)
                    self.assertEqual(artifact.SerializeToString(), original)
                    loaded = ExportArtifact.load(path)
                    self.assertIsInstance(loaded.proto, onnx.ModelProto)
                    self.assertIsInstance(loaded.container, ExtendedModelContainer)
                    self.assertEqual(len(loaded.container.large_initializers), 2)
                    self.assertEqual(
                        [(entry.key, entry.value) for entry in loaded.metadata_props],
                        [("owner", "native")],
                    )
                    embedded = loaded.get_proto()
                    self.assertFalse(
                        any(uses_external_data(t) for t in _get_all_tensors(embedded))
                    )
                    actual = ReferenceEvaluator(embedded).run(
                        None, {"X": numpy.zeros((2, 2), dtype=numpy.float32)}
                    )[0]
                    numpy.testing.assert_array_equal(actual, expected)
                    strings = next(t for t in embedded.graph.initializer if t.name == "labels")
                    numpy.testing.assert_array_equal(numpy_helper.to_array(strings), ["native"])
                    deferred = ExportArtifact.load(path, load_large_initializers=False)
                    self.assertEqual(deferred.container.large_initializers, {})
                    with self.assertRaisesRegex(RuntimeError, "Unable to find"):
                        deferred.get_proto()
                    deferred.container._load_large_initializers(path)
                    self.assertEqual(len(deferred.container.large_initializers), 2)
                    self.assertIsInstance(deferred.get_proto(), onnx.ModelProto)
                    reserialized = os.path.join(directory, "resaved.onnx")
                    loaded.save(reserialized, all_tensors_to_one_file=not together)
                    self.assertIsInstance(
                        ExportArtifact.load(reserialized).get_proto(), onnx.ModelProto
                    )

    def test_file_initializers_roundtrip_without_embedding(self):
        weights = {
            "first": numpy.arange(600_000, dtype=numpy.float32).reshape(300, 2000).T,
            "second": numpy.array([9, 8, 7], dtype=">i4"),
        }
        container = ExtendedModelContainer()
        initializers = [
            container.add_file_initializer(name, value) for name, value in weights.items()
        ]
        outputs = [
            helper.make_tensor_value_info(tensor.name, tensor.data_type, list(tensor.dims))
            for tensor in initializers
        ]
        container.model_proto = helper.make_model(
            helper.make_graph([], "external", [], outputs, initializers)
        )
        self.assertTrue(
            all(not tensor.raw_data for tensor in container.model_proto.graph.initializer)
        )
        for together in (True, False):
            with self.subTest(together=together), tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, "model.onnx")
                container.save(path, all_tensors_to_one_file=together)
                model = onnx.load(path, load_external_data=True)
                for tensor in model.graph.initializer:
                    numpy.testing.assert_array_equal(
                        numpy_helper.to_array(tensor), weights[tensor.name]
                    )

    def test_save_streamed_preserves_weight_offsets(self):
        first = numpy.array([1, 2], dtype=numpy.float32)
        second = numpy.array([3, 4], dtype=numpy.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "streamed.onnx")
            with open(path + ".data", "w+b") as stream:
                container = ExtendedModelContainer(weight_file=stream)
                unused = numpy.array([99], dtype=numpy.float32)
                container.add_file_initializer("unused", unused)
                a = container.add_file_initializer("a", first)
                b = container.add_file_initializer("b", second)
                extra = numpy_helper.from_array(first + second, name="extra")
                container.model_proto = helper.make_model(
                    helper.make_graph([], "streamed", [], [], [b, a, extra])
                )
                container.externalize_initializers(threshold=1)
                saved = container.save_streamed(path)
                offsets = [
                    int(
                        next(
                            entry.value for entry in tensor.external_data if entry.key == "offset"
                        )
                    )
                    for tensor in saved.graph.initializer
                ]
                self.assertEqual(
                    offsets,
                    [
                        unused.nbytes + first.nbytes,
                        unused.nbytes,
                        unused.nbytes + first.nbytes + second.nbytes,
                    ],
                )
                stream.seek(0)
                self.assertEqual(
                    stream.read(),
                    unused.tobytes()
                    + first.tobytes()
                    + second.tobytes()
                    + (first + second).tobytes(),
                )
            loaded = onnx.load(path, load_external_data=True)
            for tensor, expected in zip(
                loaded.graph.initializer, [second, first, first + second]
            ):
                numpy.testing.assert_array_equal(numpy_helper.to_array(tensor), expected)

    def test_nested_attribute_external_data(self):
        def branch(name):
            return helper.make_graph(
                [
                    helper.make_node(
                        "Constant",
                        [],
                        ["value"],
                        value=make_large_tensor_proto(f"#{name}", "weight", 1, [2]),
                    )
                ],
                name,
                [],
                [helper.make_tensor_value_info("value", 1, [2])],
            )

        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "If",
                        ["condition"],
                        ["Y"],
                        then_branch=branch("then"),
                        else_branch=branch("else"),
                    )
                ],
                "nested",
                [helper.make_tensor_value_info("condition", 9, [])],
                [helper.make_tensor_value_info("Y", 1, [2])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=8,
        )
        values = {
            "#then": numpy.array([1, 2], dtype=numpy.float32),
            "#else": numpy.array([3, 4], dtype=numpy.float32),
        }
        container = ExtendedModelContainer(model, values)
        with tempfile.TemporaryDirectory(dir=".") as directory:
            path = os.path.join(directory, "nested.onnx")
            container.save(path)
            restored = ExtendedModelContainer().load(path)
            self.assertEqual(len(restored.large_initializers), 2)
            embedded = restored.get_model_with_data()
            self.assertFalse(any(uses_external_data(t) for t in _get_all_tensors(embedded)))
            actual = ReferenceEvaluator(embedded).run(None, {"condition": numpy.array(True)})[0]
            numpy.testing.assert_array_equal(actual, values["#then"])

    def test_native_builder_large_export(self):
        from yobx.builder.onnxlight import OnnxLightGraphBuilder

        builder = OnnxLightGraphBuilder(18)
        builder.make_tensor_input("X", 1, ("batch", 3))
        weights = numpy.array([1, 2, 3], dtype=numpy.float32)
        output = builder.op.Add("X", weights)
        builder.make_tensor_output(output)
        artifact = builder.to_onnx(large_model=True, external_threshold=0, optimize=False)
        self.assertIsInstance(artifact.container, ExtendedModelContainer)
        self.assertTrue(uses_external_data(artifact.proto.graph.initializer[0]))
        self.assertEqual(len(artifact.container.large_initializers), 1)
        self.assertFalse(uses_external_data(artifact.get_proto().graph.initializer[0]))
        with tempfile.TemporaryDirectory(dir=".") as directory:
            path = os.path.join(directory, "large.onnx")
            artifact.save(path)
            loaded = ExportArtifact.load(path)
            actual = ReferenceEvaluator(loaded.get_proto()).run(
                None, {"X": numpy.zeros((2, 3), dtype=numpy.float32)}
            )[0]
            numpy.testing.assert_array_equal(actual, numpy.broadcast_to(weights, (2, 3)))

    def test_invalid_external_storage(self):
        container, _ = self.make_container()
        with self.assertRaises(TypeError):
            container.model_proto = object()
        with self.assertRaises(TypeError):
            ExportArtifact(proto=object())
        with self.assertRaises(TypeError):
            ExportArtifact(container=object())
        with self.assertRaises(NotImplementedError):
            make_large_tensor_proto("#strings", "strings", onnx.TensorProto.STRING, [1])
        with self.assertRaises(ValueError):
            _ = ExtendedModelContainer().model_proto
        with self.assertRaises(ValueError):
            container.externalize_initializers(-1)
        with self.assertRaises(ValueError):
            container.externalize_initializers(0)
        with self.assertRaises(TypeError):
            container.get_raw_data(object())
        with self.assertRaises(NotImplementedError):
            container.to_ir()


if __name__ == "__main__":
    unittest.main()
