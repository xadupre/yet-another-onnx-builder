import itertools
import os
import unittest
from typing import Any, List, Optional
import numpy as np
from yobx._onnx_shim import onnx
import onnx_light.onnx.helper as oh
from onnx_light.onnx.checker import check_model
import torch
from yobx.ext_test_case import (
    ExtTestCase,
    has_onnxruntime,
    skipif_ci_windows,
    requires_torch,
    requires_onnxruntime,
    requires_onnxscript,
    requires_transformers,
    ignore_warnings,
    hide_stdout,
)
from yobx.helpers import max_diff
from yobx.torch.torch_helper import torch_deepcopy
from yobx.torch.patch import apply_patches_for_model
from yobx.torch import use_dyn_not_str
from yobx.reference import ExtendedReferenceEvaluator
from yobx.torch import ExportOptions
from yobx.torch.torch_helper import torch_dtype_to_onnx_dtype
from yobx.torch.interpreter import to_onnx
from yobx.torch.interpreter._torch_helper import _tune_thresholds_histc
from yobx.builder.onnxlight import OnnxLightOptimizationOptions as OptimizationOptions
from yobx.helpers import string_type


class TestOnnxExportAten(ExtTestCase):
    def _call_exporter(
        self,
        test_name: str,
        exporter: str,
        model: torch.nn.Module,
        inputs: List[Any],
        decomposition: bool = False,
        verbose: int = 0,
        optimize: bool = False,
        strict: bool = False,
        patterns: Optional[str] = None,
        dynamic_shapes: Optional[Any] = None,
        processor: str = "CPU",
    ) -> str:
        import torch

        if not os.path.exists("dump_test"):
            os.mkdir("dump_test")
        filename = os.path.join(
            "dump_test", f"{test_name}_{exporter}_{'dec' if decomposition else ''}.onnx"
        )
        if exporter == "script":
            torch.onnx.export(model, inputs, filename, opset_version=18)
        elif exporter == "dynamo":
            torch.onnx.export(model, inputs, filename, dynamo=True, dynamic_shapes=dynamic_shapes)
        else:
            export_options = ExportOptions(
                decomposition_table="all" if decomposition else None,
                strict=strict,
                backed_size_oblivious=False,
            )
            opt_options = (
                OptimizationOptions(
                    patterns=patterns, processor=None if processor == "CPU" else processor
                )
                if patterns or processor != "CPU"
                else None
            )
            to_onnx(
                model,
                inputs,
                target_opset=21,
                filename=filename,
                export_options=export_options,
                verbose=verbose,
                optimize=optimize,
                options=opt_options,
                dynamic_shapes=dynamic_shapes,
            )
        return filename

    @requires_onnxruntime()
    def test_aten_embedding_bag_padding_idx(self):
        class Model(torch.nn.Module):
            def forward(self, weight, indices, offsets, sample_weights=None):
                return torch.nn.functional.embedding_bag(
                    indices,
                    weight,
                    offsets,
                    mode=mode,
                    padding_idx=padding_idx,
                    per_sample_weights=sample_weights,
                    include_last_offset=include_last_offset,
                )

        model = Model()
        weight = torch.tensor([[100.0, 100.0], [-4.0, -2.0], [-1.0, -3.0]])
        for mode, padding_idx, include_last_offset, weighted in [
            ("sum", 0, False, False),
            ("mean", 0, False, False),
            ("max", 0, False, False),
            ("sum", -1, True, True),
            ("sum", None, True, False),
        ]:
            with self.subTest(mode=mode, padding_idx=padding_idx, weighted=weighted):
                pad = 2 if padding_idx == -1 else 0
                indices = torch.tensor([pad, 1, 2 - pad, pad, pad])
                offsets = torch.tensor([0, 4, 5, 5] if include_last_offset else [0, 4, 5])
                inputs = (weight, indices, offsets)
                if weighted:
                    inputs += (torch.tensor([float("nan"), 2.0, -0.5, 99.0, 3.0]),)
                expected = model(*inputs)
                onx = to_onnx(model, inputs, target_opset=18, optimize=False)
                self.assertEqual(len(onx.graph.output), 1)
                dims = onx.graph.output[0].type.tensor_type.shape.dim
                self.assertEqual(len(dims), expected.ndim)
                for dim, size in zip(dims, expected.shape):
                    if dim.HasField("dim_value"):
                        self.assertEqual(dim.dim_value, size)
                self.assert_conversion_with_ort_on_cpu(onx, (expected,), inputs)

    @skipif_ci_windows("not working on windows")
    def test_aten_roll_neg(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.roll(x, -1, -1)

        model = Model()
        x = (torch.arange(4 * 3) + 10).reshape((1, -1, 4)).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_roll_neg", "custom", model, (x,))
        check_model(onnx.load(model_path))

        sess = ExtendedReferenceEvaluator(model_path)
        feeds = dict(zip(sess.input_names, [x.numpy()]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected.to(int), got.astype(int))

    @skipif_ci_windows("not working on windows")
    def test_aten_roll_pos(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.roll(x, 1, -1)

        model = Model()
        x = (torch.arange(4 * 3) + 10).reshape((1, -1, 4)).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_roll_pos", "custom", model, (x,))
        check_model(onnx.load(model_path))

        sess = ExtendedReferenceEvaluator(model_path)
        feeds = dict(zip(sess.input_names, [x.numpy()]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected.to(int), got.astype(int))

    @skipif_ci_windows("not working on windows")
    def test_aten_cumprod(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.cumprod(x, dim=-1)

        model = Model()
        x = torch.randn(2, 3, 5).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_cumprod", "custom", model, (x,))
        check_model(onnx.load(model_path))

        sess = ExtendedReferenceEvaluator(model_path)
        feeds = dict(zip(sess.input_names, [x.numpy()]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-5)

    @requires_onnxruntime()
    @skipif_ci_windows("broken")
    def test_aten_index_put_3d_nd_case_1(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.params = torch.zeros((1, 8192, 4), dtype=torch.float32)

            def forward(self, index, update):
                copy = self.params.clone()
                copy[..., index] = update
                return copy

        model = Model()
        update = (torch.arange(4 * 8192) + 10).reshape((-1, 4)).to(torch.float32)
        index = torch.from_numpy(np.array([0, 3, 2, 1])).to(torch.int64)
        expected = model(index, update)
        model_path = self._call_exporter(
            "test_aten_index_put_3d_nd_case_1", "custom", model, (index, update), strict=True
        )
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [index.numpy(), update.numpy()]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    @skipif_ci_windows("broken")
    def test_aten_index_put_3d_nd_case_2(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.params = torch.zeros((1, 8192, 6), dtype=torch.float32)

            def forward(self, index, update):
                copy = self.params.clone()
                copy[..., index] = update
                return copy

        model = Model()
        update = (torch.arange(4 * 8192) + 10).reshape((-1, 4)).to(torch.float32)
        index = torch.from_numpy(np.array([0, 3, 2, 5])).to(torch.int64)
        expected = model(index, update)
        model_path = self._call_exporter(
            "test_aten_index_put_3d_nd_case_2", "custom", model, (index, update), strict=True
        )
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [index.numpy(), update.numpy()]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    def test_aten_interpolate_bilinear(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                y = torch.nn.functional.interpolate(
                    x, scale_factor=2.0, mode="bilinear", recompute_scale_factor=False
                )
                return y

        model = Model()
        x = torch.randn(1, 2, 3, 4, requires_grad=False)
        expected = model(x)
        model_path = self._call_exporter("test_aten_interpolate_bilinear", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-5)

    @requires_onnxruntime()
    def test_aten_interpolate_bilinear_scale(self):
        class Model(torch.nn.Module):
            def __init__(self, scale):
                super().__init__()
                self.scale = scale

            def forward(self, x):
                return torch.nn.functional.interpolate(
                    x, scale_factor=self.scale, mode="bilinear", align_corners=False
                )

        scales = ((4, (2.0, 3.0)), (4, 1.5), (4, 0.5), (4, (1.7, 0.4)), (10, (1.5, 0.7)))
        for (width, scale), tracing in itertools.product(scales, (False, "tracing")):
            with self.subTest(width=width, scale=scale, tracing=tracing):
                x = torch.arange(4 * width, dtype=torch.float32).reshape(1, 1, 4, width)
                model = Model(scale)
                expected = model(x)
                onx = to_onnx(
                    model,
                    (x,),
                    target_opset=18,
                    optimize=False,
                    export_options=ExportOptions(tracing=tracing) if tracing else None,
                ).proto
                dims = onx.graph.output[0].type.tensor_type.shape.dim
                self.assertEqual(tuple(d.dim_value for d in dims), tuple(expected.shape))
                self.assert_conversion_with_ort_on_cpu(onx, (expected,), (x,), atol=1e-5)

    @requires_onnxruntime()
    def test_aten_upsample_bilinear_explicit_size_and_scales(self):
        class Model(torch.nn.Module):
            def __init__(self, size, scales, align_corners):
                super().__init__()
                self.size = size
                self.scales = scales
                self.align_corners = align_corners

            def forward(self, x):
                return torch.ops.aten.upsample_bilinear2d.default(
                    x, self.size, self.align_corners, *self.scales
                )

        x = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        for size, scales, align_corners, dtype in (
            ((6, 6), (1.7, 1.7), False, torch.float32),
            ((7, 3), (1.7, None), False, torch.float32),
            ((4, 5), (1.1, 1.4), False, torch.float32),
            ((7, 3), (1.7, 1.7), True, torch.float32),
            ((6, 6), (1.7, 1.7), False, torch.float64),
        ):
            with self.subTest(size=size, scales=scales, align_corners=align_corners, dtype=dtype):
                inp = x.to(dtype)
                model = Model(size, scales, align_corners)
                expected = model(inp)
                onx = to_onnx(model, (inp,), target_opset=18, optimize=False).proto
                dims = onx.graph.output[0].type.tensor_type.shape.dim
                self.assertEqual(tuple(d.dim_value for d in dims), tuple(expected.shape))
                self.assert_conversion_with_ort_on_cpu(onx, (expected,), (inp,), atol=1e-5)

    @requires_onnxruntime()
    def test_aten_upsample_bilinear_byte_scales(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_bilinear2d.default(x, [3, 3], False, 0.5, 0.5)

        model = Model()
        x = torch.tensor([[[[0, 1], [0, 0]]]], dtype=torch.uint8)
        onx = to_onnx(model, (x,), target_opset=11, optimize=False).proto
        self.assert_conversion_with_ort_on_cpu(onx, (model(x),), (x,))

    @requires_onnxruntime()
    def test_aten_interpolate_bilinear_explicit_size(self):
        class Model(torch.nn.Module):
            def __init__(self, size):
                super().__init__()
                self.size = size

            def forward(self, x):
                return torch.nn.functional.interpolate(
                    x, size=self.size, mode="bilinear", align_corners=False
                )

        x = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
        for size, tracing in itertools.product((6, (6, 6), (6, 5), [5, 6]), (False, True)):
            with self.subTest(size=size, tracing=tracing):
                model = Model(size)
                expected = model(x)
                onx = to_onnx(
                    model,
                    (x,),
                    target_opset=18,
                    optimize=False,
                    export_options=ExportOptions(tracing=tracing),
                ).proto
                self.assertEqual(len(onx.graph.output), 1)
                dims = onx.graph.output[0].type.tensor_type.shape.dim
                self.assertEqual(tuple(d.dim_value for d in dims), tuple(expected.shape))
                self.assert_conversion_with_ort_on_cpu(onx, (expected,), (x,), atol=1e-5)

    @requires_onnxruntime()
    def test_aten_interpolate_bilinear_antialias(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.interpolate(
                    x, size=(8, 8), mode="bilinear", antialias=True
                )

        model = Model()
        x = torch.linspace(-1.0, 1.0, 1 * 2 * 16 * 16, dtype=torch.float32).reshape(1, 2, 16, 16)
        expected = model(x)
        model_path = self._call_exporter(
            "test_aten_interpolate_bilinear_antialias", "custom", model, (x,)
        )
        check_model(onnx.load(model_path))
        onx = onnx.load(model_path)
        resizes = [n for n in onx.graph.node if n.op_type == "Resize"]
        self.assertEqual(len(resizes), 1)
        attrs = {a.name: a for a in resizes[0].attribute}
        self.assertIn("antialias", attrs)
        self.assertEqual(attrs["antialias"].i, 1)

        import onnxruntime

        sess = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)[0]
        # ONNX Resize antialias and PyTorch _upsample_bilinear2d_aa
        # implement compatible but not bit-identical antialiased downsampling.
        self.assertEqualArray(expected, got, atol=0.3)

    @requires_onnxruntime()
    def test_aten_interpolate_bicubic_antialias(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.interpolate(
                    x, size=(8, 8), mode="bicubic", antialias=True
                )

        model = Model()
        x = torch.randn(1, 2, 16, 16, requires_grad=False)
        expected = model(x)
        model_path = self._call_exporter(
            "test_aten_interpolate_bicubic_antialias", "custom", model, (x,)
        )
        check_model(onnx.load(model_path))
        onx = onnx.load(model_path)
        resizes = [n for n in onx.graph.node if n.op_type == "Resize"]
        self.assertEqual(len(resizes), 1)
        attrs = {a.name: a for a in resizes[0].attribute}
        self.assertIn("antialias", attrs)
        self.assertEqual(attrs["antialias"].i, 1)

        import onnxruntime

        sess = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=0.3)

    @requires_onnxruntime()
    def test_aten_nn_functional_bilinear(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(5, 3, 4))
                self.bias = torch.nn.Parameter(torch.randn(5))

            def forward(self, x1, x2):
                return torch.nn.functional.bilinear(x1, x2, self.weight, self.bias)

        model = Model()
        x1 = torch.randn(2, 3)
        x2 = torch.randn(2, 4)
        expected = model(x1, x2)
        model_path = self._call_exporter(
            "test_aten_nn_functional_bilinear", "custom", model, (x1, x2)
        )
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(
            zip([i.name for i in sess.get_inputs()], [x1.detach().numpy(), x2.detach().numpy()])
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-5)

    @requires_onnxruntime()
    def test_aten_nonzero_1(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                y = torch.nonzero(x)
                return y

        model = Model()
        x = (torch.randn(3, 4, requires_grad=False) < 0.4).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_nonzeros_1", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-5)

    @requires_onnxruntime()
    def test_aten_nonzero_1_d3(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                y = torch.nonzero(x)
                return y

        model = Model()
        x = (torch.randn(3, 4, 5, requires_grad=False) < 0.4).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_nonzeros_1_d3", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-5)

    @requires_onnxruntime()
    def test_aten_nonzero_1_d1(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                y = torch.nonzero(x)
                return y

        model = Model()
        x = (torch.randn(20, requires_grad=False) < 0.4).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_nonzeros_1_d1", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-5)

    @requires_onnxruntime()
    def test_aten_nonzero_tuple(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                y = torch.nonzero(x, as_tuple=True)
                return y

        model = Model()
        x = (torch.randn(3, 4, requires_grad=False) < 0.4).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_nonzeros_tuple", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqual(len(expected), 2)
        self.assertEqual(len(got), 2)
        for a, b in zip(expected, got):
            self.assertEqualArray(a, b, atol=1e-5)

    @requires_onnxruntime()
    def test_aten_nonzero_tuple_d3(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                y = torch.nonzero(x, as_tuple=True)
                return y

        model = Model()
        x = (torch.randn(3, 4, 5, requires_grad=False) < 0.4).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_nonzeros_tuple_d3", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqual(len(expected), 3)
        self.assertEqual(len(got), 3)
        for a, b in zip(expected, got):
            self.assertEqualArray(a, b, atol=1e-5)

    @requires_onnxruntime()
    def test_aten_nonzero_tuple_d1(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                y = torch.nonzero(x, as_tuple=True)
                return y

        model = Model()
        x = (torch.randn(34, requires_grad=False) < 0.4).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_nonzeros_tuple_d1", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqual(len(expected), 1)
        self.assertEqual(len(got), 1)
        for a, b in zip(expected, got):
            self.assertEqualArray(a, b, atol=1e-5)

    def test_as_strided_numpy(self):
        import torch

        def np_as_strided_1(x, shape, strides):
            assert len(shape) == len(x.shape) == 4
            y = np.empty(
                shape, dtype=oh.tensor_dtype_to_np_dtype(torch_dtype_to_onnx_dtype(x.dtype))
            )
            cs = (shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1)
            x_flat = x.flatten()
            y_flat = y.flatten()

            for i in range(shape[0]):
                for j in range(shape[1]):
                    for k in range(shape[2]):
                        for l in range(shape[3]):  # noqa: E741
                            pos_y = i * cs[0] + j * cs[1] + k * cs[2] + l * cs[3]
                            pos_x = (
                                i * strides[0] + j * strides[1] + k * strides[2] + l * strides[3]
                            )
                            y_flat[pos_y] = x_flat[pos_x]
            return y_flat.reshape(shape)

        def np_as_strided_2(x, shape, strides):
            assert len(shape) == len(x.shape) == 4
            n_elems = np.prod(shape)
            indices = np.zeros(np.prod(shape), dtype=np.int64)
            shape_c = (shape[3] * shape[2] * shape[1], shape[2] * shape[3], shape[3], 1)
            for dim, dimc, stride in zip(shape, shape_c, strides):
                i = ((np.arange(n_elems) // dimc) % dim) * stride
                indices += i
            return x.flatten()[indices].reshape(shape)

        shape_x = (2, 2, 8, 8)
        shape = (2, 2, 8, 4)
        strides = (128, 8, 16, 1)
        x = torch.arange(np.prod(shape_x)).reshape(shape_x).to(int)
        expected = torch.as_strided(x, shape, strides)
        y = np_as_strided_1(x, shape, strides)
        self.assertEqualArray(expected, y)
        y = np_as_strided_2(x, shape, strides)
        self.assertEqualArray(expected, y)

        shape_x = (1, 1, 4, 4)
        shape = (1, 1, 4, 4)
        strides = (1, 1, 1, 1)
        x = torch.arange(np.prod(shape_x)).reshape(shape_x).to(int)
        expected = torch.as_strided(x, shape, strides)
        y = np_as_strided_1(x, shape, strides)
        self.assertEqualArray(expected, y)
        y = np_as_strided_2(x, shape, strides)
        self.assertEqualArray(expected, y)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_as_strided(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                y = torch.as_strided(x, (2, 2, 8, 4), (128, 8, 16, 1))
                return y

        model = Model()
        x = torch.randn((2, 2, 8, 8), requires_grad=False)
        expected = model(x)
        model_path = self._call_exporter("test_aten_as_strided", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqualArray(expected, got[0], atol=1e-5)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_as_strided_overlapping(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                y = torch.as_strided(x, (1, 1, 4, 4), (1, 1, 1, 1))
                return y

        model = Model()
        x = torch.randn((1, 1, 4, 4), requires_grad=False)
        expected = model(x)
        model_path = self._call_exporter(
            "test_aten_as_strided_overlapping", "custom", model, (x,)
        )
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqualArray(expected, got[0], atol=1e-5)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_batch_norm_notraining(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Buffer(torch.tensor([5, 7]).to(torch.float32)) * 2
                self.bias = torch.nn.Buffer(torch.tensor([4, 5]).to(torch.float32)) * 0.1
                self.running_mean = torch.nn.Buffer(torch.tensor([1, 4]).to(torch.float32)) * 0.5
                self.running_var = torch.nn.Buffer(torch.tensor([1, 4]).to(torch.float32)) * 0.6

            def forward(self, x):
                return torch.batch_norm(
                    x,
                    self.weight,
                    self.bias,
                    running_mean=self.running_mean,
                    running_var=self.running_var,
                    training=False,
                    momentum=0.5,
                    eps=0.6,
                    cudnn_enabled=False,
                )

        model = Model()
        x = torch.randn((2, 2, 8, 8), requires_grad=False)
        expected = model(x)
        model_path = self._call_exporter("test_aten_batch_norm_notraining", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqualArray(expected, got[0], atol=1e-5)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    @requires_torch("2.6", "avoid _native_batch_norm_legit_functional")
    def test_aten_batch_norm_training(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Buffer(torch.tensor([5, 7]).to(torch.float32)) * 2
                self.bias = torch.nn.Buffer(torch.tensor([4, 5]).to(torch.float32)) * 0.1
                self.running_mean = torch.nn.Buffer(torch.tensor([1, 4]).to(torch.float32)) * 0.5
                self.running_var = torch.nn.Buffer(torch.tensor([1, 4]).to(torch.float32)) * 0.6

            def forward(self, x):
                return torch.batch_norm(
                    x,
                    self.weight,
                    self.bias,
                    running_mean=self.running_mean,
                    running_var=self.running_var,
                    training=True,
                    momentum=0.5,
                    eps=0.6,
                    cudnn_enabled=False,
                )

        model = Model()
        x = torch.randn((2, 2, 8, 8), requires_grad=False)
        expected = model(x)
        model_path = self._call_exporter("test_aten_batch_norm_training", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqualArray(expected, got[0], atol=1e-5)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    @requires_torch("2.6", "avoid _native_batch_norm_legit_functional")
    def test_aten_batch_norm_training16(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Buffer(
                    torch.abs(torch.randn((16,), dtype=torch.float16)) + 1
                )
                self.bias = torch.nn.Buffer(torch.randn((16,), dtype=torch.float16))
                self.running_mean = torch.nn.Buffer(torch.randn((16,), dtype=torch.float16))
                self.running_var = torch.nn.Buffer(
                    torch.abs(torch.randn((16,), dtype=torch.float16)) + 1
                )

            def forward(self, x):
                return torch.batch_norm(
                    x,
                    self.weight,
                    self.bias,
                    running_mean=self.running_mean,
                    running_var=self.running_var,
                    training=True,
                    momentum=0,
                    eps=0.006,
                    cudnn_enabled=False,
                )

        model = Model()
        x = torch.randn((1, 16, 27), requires_grad=False).to(torch.float16)
        expected = model(x)
        model_path = self._call_exporter("test_aten_batch_norm_training16", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqualArray(expected, got[0], atol=1e-2)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_index_tensor_2_5(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.i1 = torch.nn.Buffer(
                    torch.tensor([[[5, 7]]]).to(torch.int64).reshape((2, 1, 1))
                )
                self.i2 = torch.nn.Buffer(
                    torch.tensor([[2, 3, 4]]).to(torch.int64).reshape((3, 1))
                )
                self.i3 = torch.nn.Buffer(torch.tensor([7, 8, 9, 10]).to(torch.int64))

            def forward(self, x):
                return x[:, :, self.i1, self.i2, self.i3]

        model = Model()
        x = torch.arange(2 * 2 * 8 * 8 * 16).reshape((2, 2, 8, 8, 16)).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_index_tensor_2_5", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqualArray(expected, got[0], atol=1e-5)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_index_tensor_2_4(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.i2 = torch.nn.Buffer(
                    torch.tensor([[2, 3, 4]]).to(torch.int64).reshape((3, 1))
                )
                self.i3 = torch.nn.Buffer(torch.tensor([7, 8, 9, 10]).to(torch.int64))

            def forward(self, x):
                return x[:, :, self.i2, self.i3]

        model = Model()
        x = torch.arange(2 * 2 * 8 * 16).reshape((2, 2, 8, 16)).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_index_tensor_2_4", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqualArray(expected, got[0], atol=1e-5)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_index_tensor_2_4_1_1(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.i2 = torch.nn.Buffer(torch.randint(0, 14, (4, 14, 1, 1)).to(torch.int64))
                self.i3 = torch.nn.Buffer(torch.randint(0, 12, (4, 14)).to(torch.int64))

            def forward(self, x):
                return x[:, :, self.i2, self.i3]

        model = Model()
        x = torch.arange(128 * 24 * 56 * 56).reshape((128, 24, 56, 56)).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_index_tensor_2_4_1_1", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqualArray(expected.reshape((-1,)), got[0].reshape((-1,)), atol=1e-5)
        self.assertEqualArray(expected, got[0], atol=1e-5)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_index_tensor_1_3(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.i2 = torch.nn.Buffer(
                    torch.tensor([[2, 3, 4]]).to(torch.int64).reshape((3, 1))
                )
                self.i3 = torch.nn.Buffer(torch.tensor([7, 8, 9, 10]).to(torch.int64))

            def forward(self, x):
                return x[:, self.i2, self.i3]

        model = Model()
        x = torch.arange(2 * 8 * 16).reshape((2, 8, 16)).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_index_tensor_1_3", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqualArray(expected, got[0], atol=1e-5)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_fmod(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.fmod(42)

        model = Model()
        x = torch.arange(2 * 8 * 16).reshape((2, 8, 16)).to(torch.float32)
        expected = model(x)
        model_path = self._call_exporter("test_aten_fmod", "custom", model, (x,))
        check_model(onnx.load(model_path))

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [x.detach().numpy()]))
        got = sess.run(None, feeds)
        self.assertEqualArray(expected, got[0], atol=1e-5)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_conv(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(16, 32, 1)

            def forward(self, x):
                return self.conv(x) + torch.tensor([1], dtype=x.dtype)

        model = Model()
        xs = (torch.randn((2, 16, 24)),)
        expected = model(*xs)
        model_path = self._call_exporter(
            "test_aten_conv",
            "custom",
            model,
            xs,
            dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
        )
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [x.numpy() for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-5)

        # checking with onnxruntime as well
        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-5)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    @hide_stdout()
    def test_aten_clone_index_Tensor(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, sumx):
                K_33 = x.clone()
                K_33[2:-2, 2:-2, :-1] = sumx[None, :, None]
                K_33[2:-2, 2:-2, -1] = 0.0
                return K_33

        model = Model()
        xs = (
            (torch.arange(7 * 9 * 11) + 10).reshape((7, 9, 11)).to(torch.float32),
            torch.arange(5).to(torch.float32),
        )
        expected = model(*xs)
        model_path = self._call_exporter("test_aten_clone_index_Tensor", "custom", model, xs)
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [x.numpy() for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

        # checking with onnxruntime as well
        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @skipif_ci_windows("not working on windows")
    @hide_stdout()
    def test_aten_clone_index_Tensor_0_2(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind1, ind2):
                return x[ind1, ind2]

        model = Model()
        xs = (
            (torch.arange(2) + 10).reshape((1, 2)).to(torch.float32),
            torch.zeros((1, 1), dtype=torch.int64),
            torch.zeros((1, 2), dtype=torch.int64),
        )
        xsf = (
            torch.zeros((0, 2)),
            torch.zeros((0, 1), dtype=torch.int64),
            torch.zeros((0, 2), dtype=torch.int64),
        )
        expected = model(*xsf)
        model_path = self._call_exporter(
            "test_aten_clone_index_Tensor_0_2", "custom", model, xs, verbose=10
        )
        sess = ExtendedReferenceEvaluator(model_path, verbose=10)
        feeds = dict(zip(sess.input_names, [x.numpy() for x in xsf]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_index_put_mask_bool_fixed_size(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, values):
                x = x.clone()
                x[x < 2] = values
                return x

        model = Model()
        xs = (torch.arange(6).to(torch.float32), torch.tensor([-5, -6], dtype=torch.float32))
        expected = model(*xs)
        model_path = self._call_exporter(
            "test_aten_index_put_mask_bool_fixed_size", "custom", model, xs
        )
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [x.numpy() for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

        # checking with onnxruntime as well
        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_index_put_mask_bool_fixed_broadcast_2d(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, values):
                x = x.clone()
                mask = torch.tensor([True, False, True, True, False]).to(torch.bool)
                x[mask] = values
                return x

        model = Model()
        xs = (
            torch.arange(25).reshape((5, 5)).to(torch.float32),
            torch.tensor([700, 800, 900, 1000, 1100], dtype=torch.float32),
        )
        expected = model(*xs)
        model_path = self._call_exporter(
            "test_aten_index_put_mask_bool_fixed_broadcast_2d", "custom", model, xs
        )
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [x.numpy() for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

        # checking with onnxruntime as well
        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_index_put_mask_bool_fixed_broadcast_3d(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, values):
                x = x.clone()
                mask = torch.tensor([True, False]).to(torch.bool)
                x[mask] = values
                return x
                # return torch.ops.aten.index_put(x, (mask,), values)

        model = Model()
        xs = (
            torch.arange(2 * 3 * 5).reshape((2, 3, 5)).to(torch.float32),
            torch.tensor([700, 800, 900, 1000, 1100], dtype=torch.float32),
        )
        expected = model(*xs)
        model_path = self._call_exporter(
            "test_aten_index_put_mask_bool_fixed_broadcast_3d", "custom", model, xs
        )
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [x.numpy() for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

        # checking with onnxruntime as well
        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    @skipif_ci_windows("not working on windows")
    def test_aten_index_put_mask_bool_fixed_broadcast_3d_2(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, values):
                x = x.clone()
                mask = torch.tensor([[True, False, False], [True, True, False]]).to(torch.bool)
                x[mask] = values
                return x
                # return torch.ops.aten.index_put(x, (mask,), values)

        model = Model()
        xs = (
            torch.arange(2 * 3 * 5).reshape((2, 3, 5)).to(torch.float32),
            torch.tensor([700, 800, 900, 1000, 1100], dtype=torch.float32),
        )
        expected = model(*xs)
        model_path = self._call_exporter(
            "test_aten_index_put_mask_bool_fixed_broadcast_3d", "custom", model, xs
        )
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [x.numpy() for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

        # checking with onnxruntime as well
        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    def test_aten_take(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind):
                return x.take(ind)

        model = Model()
        xs = (
            torch.arange(2 * 3).reshape((2, 3)).to(torch.float32),
            torch.tensor([0, 2, 5], dtype=torch.int64),
        )
        expected = model(*xs)
        model_path = self._call_exporter("test_aten_take", "custom", model, xs)
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [x.numpy() for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

        # checking with onnxruntime as well
        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    def test_aten_index_tensor_2_1_2(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind1, ind2):
                return x[ind1, ind2]

        model = Model()
        xs = (
            torch.arange(4 * 5).reshape((4, -1)).to(torch.float32),
            torch.tensor([1, 2], dtype=torch.int64).reshape((-1, 1)),
            torch.tensor([[0, 1], [2, 3]], dtype=torch.int64),
        )
        expected = model(*xs)
        model_path = self._call_exporter("test_aten_index_tensor_2_1_2", "custom", model, xs)
        sess = ExtendedReferenceEvaluator(model_path)
        feeds = dict(zip(sess.input_names, [x.numpy() for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

        # checking with onnxruntime as well
        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    @ignore_warnings(FutureWarning)
    def test_aten_index_put_inplace_column_0(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind, vals):
                x = x.clone()
                col = x[:, 0]
                col[ind] = vals
                return x

        model = Model()
        xs = (
            torch.arange(4 * 5).reshape((4, -1)).to(torch.float32),
            torch.tensor([1, 2], dtype=torch.int64),
            torch.tensor([100, 101], dtype=torch.float32),
        )
        expected = model(*xs)

        DYNAMIC = torch.export.Dim.DYNAMIC
        ds = ({0: DYNAMIC, 1: DYNAMIC}, {0: DYNAMIC}, {0: DYNAMIC})
        ep1 = torch.export.export(model, xs, dynamic_shapes=ds, strict=False)
        s1 = str(ep1)
        ep1 = ep1.run_decompositions()
        s2 = str(ep1)
        self.assertNotEqual(s1, s2)

        model_path = self._call_exporter(
            "test_aten_index_put_inplace_column",
            "custom",
            model,
            xs,
            dynamic_shapes=ds,
            decomposition=True,
        )
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [x.numpy() for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

        # checking with onnxruntime as well
        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    def test_aten_index_put_inplace_column_1(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind, vals):
                x = x.clone()
                col = x[1, :]
                col[ind] = vals
                return x

        model = Model()
        xs = (
            torch.arange(4 * 4).reshape((4, -1)).to(torch.float32),
            torch.tensor([1, 2], dtype=torch.int64),
            torch.tensor([100, 101], dtype=torch.float32),
        )
        expected = model(*xs)

        DYNAMIC = torch.export.Dim.DYNAMIC
        ds = ({0: DYNAMIC, 1: DYNAMIC}, {0: DYNAMIC}, {0: DYNAMIC})
        ep1 = torch.export.export(model, xs, dynamic_shapes=ds, strict=False)
        s1 = str(ep1)
        ep1 = ep1.run_decompositions()
        s2 = str(ep1)
        self.assertNotEqual(s1, s2)

        model_path = self._call_exporter(
            "test_aten_index_put_inplace_column",
            "custom",
            model,
            xs,
            dynamic_shapes=ds,
            decomposition=True,
        )
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [x.numpy() for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

        # checking with onnxruntime as well
        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    def test_aten_batch_norm_momentum(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = torch.nn.BatchNorm2d(128, affine=False, momentum=0.3)

            def forward(self, x):
                return self.bn(x)

        model = Model()
        xs = (torch.randn(128, 128, 1, 1),)
        expected = model(*xs)
        model_path = self._call_exporter("test_aten_batch_node", "custom", model, xs)
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [x.numpy() for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-4)

        # checking with onnxruntime as well
        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-4)

    @ignore_warnings(UserWarning)
    def test_aten_scatter_reduce_include_self(self):
        import torch

        skip_ort = {
            ("sum", False, "float16"),
            ("sum", True, "float16"),
            ("prod", False, "float16"),
            ("prod", True, "float16"),
        }

        for red, include, stype in itertools.product(
            ["prod", "sum", "amin", "amax"],
            [False, True],
            ["bfloat16", "float32", "float16", "int32", "int64", "float64"],
        ):
            with self.subTest(reduce=red, include=include, type=stype):
                dtype = getattr(torch, stype)

                class Model(torch.nn.Module):
                    def __init__(self, include, red):
                        super().__init__()
                        self.include = include
                        self.red = red

                    def forward(self, x, indices, updates):
                        x = x.clone()
                        return x.scatter_reduce(
                            0, indices, updates, self.red, include_self=self.include
                        )

                model = Model(include, red)
                xs = (
                    torch.tensor([[-2, 0, 2], [2, -2, 0]], dtype=dtype),
                    torch.tensor([[0, 0, 0], [1, 1, 1]], dtype=torch.int64),
                    torch.tensor([[-1, -1, -1], [-1, -1, -1]], dtype=dtype),
                )
                expected = model(*xs)
                model_path = self._call_exporter(
                    f"test_aten_scatter_{red}_{'include' if include else 'exclude'}_{stype}",
                    "custom",
                    model,
                    xs,
                )
                sess = ExtendedReferenceEvaluator(model_path, verbose=0)
                feeds = dict(zip(sess.input_names, [self.to_numpy(x) for x in xs]))
                got = sess.run(None, feeds)[0]
                self.assertEqualArray(expected, got, atol=1e-6)

                # checking with onnxruntime as well
                if stype == "bfloat16" or not has_onnxruntime():
                    # not supported
                    continue
                key = red, include, stype
                if key in skip_ort:
                    self.skipTest(f"case {key} not supported by onnxruntime")
                import onnxruntime

                sess_options = onnxruntime.SessionOptions()
                sess = onnxruntime.InferenceSession(
                    model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
                )
                got = sess.run(None, feeds)[0]
                self.assertEqualArray(expected, got, atol=1e-5)

    @requires_onnxruntime()
    @ignore_warnings(UserWarning)
    def test_aten_isin(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, elements, test_elements):
                return torch.isin(elements, test_elements)

        model = Model()

        for rk in (1, 2, 3):
            with self.subTest(rank=rk):
                xs = (
                    torch.arange(2 * 3 * 5)
                    .to(torch.int64)
                    .reshape((2 * 3 * 5,) if rk == 1 else ((2 * 3, 5) if rk == 2 else (2, 3, 5))),
                    torch.arange(2 * 3 * 5)[::2].to(torch.int64),
                )
                expected = model(*xs)
                model_path = self._call_exporter("test_aten_isin", "custom", model, xs)
                sess = ExtendedReferenceEvaluator(model_path)
                feeds = dict(zip(sess.input_names, [x.numpy() for x in xs]))
                got = sess.run(None, feeds)[0]
                self.assertEqualArray(expected, got)

                # checking with onnxruntime as well
                import onnxruntime

                sess = onnxruntime.InferenceSession(
                    model_path, providers=["CPUExecutionProvider"]
                )
                got = sess.run(None, feeds)[0]
                self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    @ignore_warnings(UserWarning)
    def test_aten_multinomial(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, elements):
                return torch.multinomial(elements, 5)

        model = Model()

        for rk in (2, 1):
            with self.subTest(rank=rk):
                xs = (
                    (torch.arange(2 * 3 * 5) / (2 * 3 * 5))
                    .to(torch.float32)
                    .reshape((2 * 3 * 5,) if rk == 1 else ((2 * 3, 5) if rk == 2 else (2, 3, 5))),
                )
                expected = model(*xs)
                model_path = self._call_exporter(
                    f"test_aten_multinomial{rk}", "custom", model, xs
                )
                onx = onnx.load(model_path)
                feeds = dict(zip([i.name for i in onx.graph.input], [x.numpy() for x in xs]))

                import onnxruntime

                sess = onnxruntime.InferenceSession(
                    model_path, providers=["CPUExecutionProvider"]
                )
                got = sess.run(None, feeds)[0]
                self.assertEqual(expected.shape, got.shape)
                self.assertEqual(expected.numpy().dtype, got.dtype)

    @requires_onnxruntime()
    @ignore_warnings(UserWarning)
    def test_aten_masked_scatter(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, mask, updates):
                return x.masked_scatter(mask, updates)

        model = Model()

        for rk in (1, 2):
            with self.subTest(rank=rk):
                xs = (
                    torch.tensor([0, 1, 0] if rk == 1 else [[0, 1, 0]], dtype=torch.float32),
                    torch.tensor([[0, 1, 0], [1, 1, 0]], dtype=torch.bool),
                    torch.tensor([[-10, -11, -12], [-13, -14, -15]], dtype=torch.float32),
                )
                self.assertIn("x", string_type(xs, with_shape=True))
                expected = model(*xs)
                model_path = self._call_exporter(
                    f"test_aten_masked_scatter{rk}", "custom", model, xs
                )
                onx = onnx.load(model_path)
                feeds = dict(zip([i.name for i in onx.graph.input], [x.numpy() for x in xs]))

                import onnxruntime

                sess = onnxruntime.InferenceSession(
                    model_path, providers=["CPUExecutionProvider"]
                )
                got = sess.run(None, feeds)[0]
                self.assertEqual(expected.shape, got.shape)
                self.assertEqual(expected.numpy().dtype, got.dtype)

    @requires_onnxruntime()
    def test_aten_masked_scatter_broadcast_mask(self):
        from onnxruntime import InferenceSession, SessionOptions

        class Model(torch.nn.Module):
            def forward(self, x, mask, updates):
                return x.masked_scatter(mask, updates)

        model = Model()
        updates = torch.arange(10, 20, dtype=torch.float32)
        options = SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        for case, shape, mask in (
            ("row_broadcast", (2, 3), torch.tensor([[True, False, True]])),
            ("cross_axis_broadcast", (1, 3), torch.tensor([[True], [False]])),
            ("lower_rank_mask", (2, 3), torch.tensor([True, False, True])),
            ("column_mask", (2, 3), torch.tensor([[True], [False]])),
            ("scalar_mask", (2, 3), torch.tensor(True)),
            ("empty_input", (2, 0), torch.tensor([True])),
        ):
            with self.subTest(case=case):
                x = torch.arange(np.prod(shape), dtype=torch.float32).reshape(shape)
                expected = model(x, mask, updates)
                onx = to_onnx(model, (x, mask, updates), target_opset=18, optimize=False)
                output_shape = onx.proto.graph.output[0].type.tensor_type.shape
                self.assertEqual(len(output_shape.dim), expected.ndim)
                for dim, size in zip(output_shape.dim, expected.shape):
                    if dim.HasField("dim_value"):
                        self.assertEqual(dim.dim_value, size)
                sess = InferenceSession(
                    onx.SerializeToString(), options, providers=["CPUExecutionProvider"]
                )
                feeds = dict(
                    zip(
                        [i.name for i in sess.get_inputs()],
                        [t.numpy() for t in (x, mask, updates)],
                    )
                )
                self.assertEqualArray(expected.numpy(), sess.run(None, feeds)[0])

    @requires_onnxruntime()
    @ignore_warnings(UserWarning)
    def test_aten_masked_scatter_samedim(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, mask, updates):
                return x.masked_scatter(mask, updates)

        model = Model()

        xs = (
            torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.float32),
            torch.tensor([[0, 0, 0, 1, 1], [1, 1, 0, 1, 1]], dtype=torch.bool),
            torch.tensor([[11, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=torch.float32),
        )
        expected = model(*[x.clone() for x in xs])
        DYN = torch.export.Dim.DYNAMIC
        onx = to_onnx(
            model,
            xs,
            target_opset=21,
            dynamic_shapes=({0: DYN, 1: DYN}, {0: DYN, 1: DYN}, {0: DYN, 1: DYN}),
            export_options=ExportOptions(aten_as_function=set()),
        )
        self.dump_onnx("test_aten_masked_scatter_samedim.onnx", onx)

        import onnxruntime

        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [t.numpy() for t in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    @ignore_warnings(UserWarning)
    def test_aten_masked_scatter_notsamedim(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, mask, updates):
                return x.masked_scatter(mask, updates)

        model = Model()

        xs = (
            torch.tensor([0, 0, 0, 0, 0], dtype=torch.float32),
            torch.tensor([[0, 0, 0, 1, 1], [1, 1, 0, 1, 1]], dtype=torch.bool),
            torch.tensor([[11, 1, 2, 3, 4, 12], [5, 6, 7, 8, 9, 13]], dtype=torch.float32),
        )
        expected = model(*[x.clone() for x in xs])
        DYN = torch.export.Dim.DYNAMIC
        onx = to_onnx(
            model,
            xs,
            target_opset=21,
            dynamic_shapes=({0: DYN}, {0: DYN, 1: DYN}, {0: DYN, 1: DYN}),
            export_options=ExportOptions(aten_as_function=set()),
        )
        self.dump_onnx("test_aten_masked_scatter_notsamedim.onnx", onx)

        import onnxruntime

        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        feeds = dict(zip([i.name for i in sess.get_inputs()], [t.numpy() for t in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @ignore_warnings(UserWarning)
    @requires_torch("2.8")
    def test_symbolic(self):
        import torch

        class CustomSymOp(torch.nn.Module):
            def forward(self, x: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
                val = torch.onnx.ops.symbolic(
                    "custom_domain::CustomSymOp",
                    (x, mode),
                    dtype=x.dtype,
                    shape=(*x.shape[:-1], x.shape[-1] * 3),
                    version=1,
                )
                return val

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sub = CustomSymOp()

            def forward(self, x, mod):
                return self.sub(x, mod)

        model = Model()
        inputs = (torch.rand((3, 3)), torch.tensor([1], dtype=torch.int64))
        model.eval()
        onx = to_onnx(model, inputs, target_opset=21, export_options=ExportOptions(strict=False))
        names = [n.op_type for n in onx.graph.node]
        self.assertEqual(names, ["CustomSymOp"])
        domains = sorted(d.domain for d in onx.opset_import)
        self.assertEqual(domains, ["", "custom_domain"])

    @ignore_warnings(UserWarning)
    @requires_torch("2.8")
    def test_symbolic_quantize_dequantize_linear(self):
        # Inspired by pytorch PR #185090: export a model that uses
        # ``torch.onnx.ops.symbolic`` to emit ``QuantizeLinear``/``DequantizeLinear``
        # nodes around regular aten operations (QDQ pattern).
        import torch

        def qdq(x, scale, zero_point):
            q = torch.onnx.ops.symbolic(
                "QuantizeLinear",
                (x, scale, zero_point),
                attrs={},
                dtype=zero_point.dtype,
                shape=x.shape,
            )
            return torch.onnx.ops.symbolic(
                "DequantizeLinear",
                (q, scale, zero_point),
                attrs={},
                dtype=scale.dtype,
                shape=x.shape,
            )

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("scale", torch.tensor(0.1, dtype=torch.float32))
                self.register_buffer("zero_point", torch.tensor(128, dtype=torch.uint8))

            def forward(self, x):
                x = qdq(x, self.scale, self.zero_point)
                y = torch.relu(x + x)
                return qdq(y, self.scale, self.zero_point)

        model = Model().eval()
        inputs = (torch.randn(2, 3),)
        onx = to_onnx(model, inputs, target_opset=21, export_options=ExportOptions(strict=False))
        names = [n.op_type for n in onx.graph.node]
        self.assertEqual(
            names,
            [
                "QuantizeLinear",
                "DequantizeLinear",
                "Add",
                "Relu",
                "QuantizeLinear",
                "DequantizeLinear",
            ],
        )
        domains = [d.domain for d in onx.opset_import]
        # No custom domain should be registered for the default ONNX QDQ ops.
        self.assertEqual(domains, [""])
        check_model(onx.proto)

    @requires_onnxruntime()
    @ignore_warnings(UserWarning)
    def test_aten_index_tensor_rk2_rk4_rk4(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind1, ind2):
                return x[ind1, ind2]

        model = Model()
        xs = (
            torch.rand((2, 33)),
            torch.randint(0, 1, (2, 1, 2, 33)),
            torch.randint(0, 32, (2, 1, 2, 33)),
        )
        expected = model(*xs)
        model_path = self._call_exporter(
            "test_aten_index_tensor_rk2_rk4_rk4", "custom", model, xs
        )
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [self.to_numpy(x) for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-6)

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-5)

    @requires_onnxruntime()
    @ignore_warnings(UserWarning)
    def test_aten_meshgrid(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, y, z):
                return torch.meshgrid(x, y, z)

        x = torch.arange(3).to(torch.int64)
        y = torch.arange(4).to(torch.int64)
        z = torch.arange(5).to(torch.int64)

        model = Model()
        xs = (x, y, z)
        expected = tuple(t.numpy() for t in model(*xs))
        model_path = self._call_exporter("test_aten_meshgrid", "custom", model, xs)
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [self.to_numpy(x) for x in xs]))
        got = sess.run(None, feeds)
        self.assertEqualAny(expected, tuple(got), atol=1e-6)

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)
        self.assertEqualAny(expected, tuple(got), atol=1e-5)

    @requires_onnxruntime()
    @ignore_warnings(UserWarning)
    def test_aten_pow_tensor_scalar(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.pow(x, 0.466)

        x = torch.tensor(4.5, dtype=torch.float32)
        model = Model()
        xs = (x,)
        expected = model(*xs).numpy()
        model_path = self._call_exporter("test_aten_pow_tensor_scalar", "custom", model, xs)
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [self.to_numpy(x) for x in xs]))
        got = sess.run(None, feeds)
        self.assertEqualAny(expected, got[0], atol=1e-6)

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)
        self.assertEqualAny(expected, got[0], atol=1e-5)

    @requires_onnxruntime()
    @ignore_warnings(UserWarning)
    def test_aten_where_only_condition(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.where(x.to(bool))

        x = torch.tensor([0, 1, 3, 0], dtype=torch.float32)
        model = Model()
        xs = (x,)
        expected = [t.numpy() for t in model(*xs)]
        model_path = self._call_exporter("test_aten_where_only_condition", "custom", model, xs)
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [self.to_numpy(x) for x in xs]))
        got = sess.run(None, feeds)
        self.assertEqualAny(expected, got, atol=1e-6)

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)
        self.assertEqualAny(expected, got, atol=1e-5)

    @requires_onnxruntime()
    @ignore_warnings(UserWarning)
    def test_aten_index_put_no_dimension_2_2_0(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind1, ind2):
                cst = torch.tensor(5, dtype=x.dtype)
                x = x.clone()
                x[ind1, ind2] = cst
                return x

        x = torch.zeros((4, 4), dtype=torch.float32)
        ind1 = torch.tensor([1, 2], dtype=torch.int64)
        ind2 = torch.tensor([1, 3], dtype=torch.int64)
        model = Model()
        xs = (x, ind1, ind2)
        expected = model(*xs)
        model_path = self._call_exporter("test_aten_index_put_no_dimension", "custom", model, xs)
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [self.to_numpy(x) for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualAny(expected.numpy(), got, atol=1e-6)

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualAny(expected.numpy(), got, atol=1e-5)

    @requires_onnxruntime()
    @ignore_warnings(UserWarning)
    def test_aten_index_put_no_dimension_3_2_2(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind1, ind2, values):
                x = x.clone()
                x[ind1, ind2] = values
                return x

        x = torch.zeros((4, 4, 4), dtype=torch.float32)
        ind1 = torch.tensor([1, 2], dtype=torch.int64)
        ind2 = torch.tensor([1, 3], dtype=torch.int64)
        values = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.float32)
        model = Model()
        xs = (x, ind1, ind2, values)
        expected = model(*xs)
        model_path = self._call_exporter("test_aten_index_put_no_dimension", "custom", model, xs)
        sess = ExtendedReferenceEvaluator(model_path, verbose=0)
        feeds = dict(zip(sess.input_names, [self.to_numpy(x) for x in xs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualAny(expected.numpy(), got, atol=1e-6)

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualAny(expected.numpy(), got, atol=1e-5)

    @requires_onnxruntime()
    def test_getitem_index_put1(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, value):
                x = x.clone()
                x[:, :, :, : value.shape[-1]] = value
                return x

        inputs = (torch.randn(2, 2, 3, 4), torch.randn(2, 2, 3, 3))
        model = Model()
        expected = model(*inputs)

        # static
        onx = to_onnx(
            model, inputs, target_opset=21, dynamic_shapes=({3: "M"}, {3: "N"}), verbose=0
        )
        self.dump_onnx("test_getitem_index_put1.onnx", onx)
        feeds = dict(zip(["x", "value"], [x.detach().cpu().numpy() for x in inputs]))
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

        import onnxruntime

        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    @requires_onnxruntime()
    def test_getitem_index_put2(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, value):
                x = x.clone()
                x[:, :, :, 1 : value.shape[-1] + 1] = value
                return x

        inputs = (torch.randn(2, 2, 3, 4), torch.randn(2, 2, 3, 3))
        model = Model()
        expected = model(*inputs)

        onx = to_onnx(
            model, inputs, target_opset=21, dynamic_shapes=({3: "M"}, {3: "N"}), verbose=0
        )
        self.dump_onnx("test_getitem_index_put2.onnx", onx)
        feeds = dict(zip(["x", "value"], [x.detach().cpu().numpy() for x in inputs]))
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

        import onnxruntime

        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    @requires_onnxruntime()
    def test_getitem_index_put3(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, value):
                x = x.clone()
                x[:, :, 1 : value.shape[-2] + 1, 1 : value.shape[-1] + 1] = value
                return x

        inputs = (torch.randn(2, 2, 4, 4), torch.randn(2, 2, 3, 3))
        model = Model()
        expected = model(*inputs)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            dynamic_shapes=({2: "M1", 3: "M1"}, {2: "N1", 3: "N2"}),
            verbose=0,
        )
        self.dump_onnx("test_getitem_index_put3.onnx", onx)
        feeds = dict(zip(["x", "value"], [x.detach().cpu().numpy() for x in inputs]))
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

        import onnxruntime

        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    @requires_onnxruntime()
    def test_index_Tensor_21_2(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind1, ind2):
                torch._check(x.shape[1] == ind2.shape[0])
                return x[ind1, ind2]

        inputs = (
            torch.randn(2, 1024),
            torch.tensor([[0, 1]], dtype=torch.int64).T,
            torch.arange(1024, dtype=torch.int64),
        )
        model = Model()
        expected = model(*inputs)

        with apply_patches_for_model(patch_torch=True):
            onx = to_onnx(
                model,
                inputs,
                target_opset=21,
                dynamic_shapes=({0: "A", 1: "B"}, {1: "D"}, {0: "E"}),
                verbose=0,
                export_options=ExportOptions(aten_as_function=set()),
            )
        self.dump_onnx("test_index_Tensor_21_2.onnx", onx)
        feeds = dict(zip(["x", "ind1", "ind2"], [x.detach().cpu().numpy() for x in inputs]))
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

        import onnxruntime

        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    @requires_onnxruntime()
    @hide_stdout()
    def test_index_Tensor_21_2_oblivious(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind1, ind2):
                return x[ind1, ind2]

        inputs = (
            torch.randn(2, 1024),
            torch.tensor([[0, 1]], dtype=torch.int64).T,
            torch.arange(1024, dtype=torch.int64),
        )
        model = Model()
        expected = model(*inputs)

        dynshapes = ({0: "A", 1: "B"}, {0: "C", 1: "D"}, {0: "E"})
        with (
            apply_patches_for_model(patch_torch=2, verbose=10),
            torch.fx.experimental._config.patch(backed_size_oblivious=True),
        ):
            ep = torch.export.export(model, inputs, dynamic_shapes=use_dyn_not_str(dynshapes))
            onx = to_onnx(ep, target_opset=21, dynamic_shapes=dynshapes, verbose=0)
        self.dump_onnx("test_index_Tensor_21_2_oblivious.onnx", onx)
        feeds = dict(zip(["x", "ind1", "ind2"], [x.detach().cpu().numpy() for x in inputs]))
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

        import onnxruntime

        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    @requires_onnxruntime()
    def test_index_put_dynamic(self):
        import torch

        for dimension in [3, 4, 2]:
            with self.subTest(dimension=dimension):

                class Model(torch.nn.Module):

                    def __init__(self, dimension):
                        super().__init__()
                        self.params = torch.zeros(
                            (4, 5)
                            if dimension == 2
                            else ((2, 4, 5) if dimension == 3 else (1, 1, 4, 5))
                        )
                        self.dimension = dimension

                    def forward(self, update, index1, index2):
                        copy = self.params.clone()
                        if self.dimension == 2:
                            copy[index1, index2] = update
                        elif self.dimension == 3:
                            copy[:, index1, index2] = update
                        else:
                            copy[:, :, index1, index2] = update
                        return copy

                update = (torch.arange(2) + 10).reshape((2,)).to(torch.float32)
                index1 = torch.tensor([1, 2], dtype=torch.int64)
                index2 = torch.tensor([3, 4], dtype=torch.int64)
                feeds = dict(zip(["update", "index1", "index2"], (update, index1, index2)))
                expected = Model(dimension)(**feeds)
                onx = to_onnx(
                    Model(dimension),
                    target_opset=21,
                    kwargs=feeds,
                    dynamic_shapes={
                        "update": {0: "dn"},
                        "index1": {0: "dn"},
                        "index2": {0: "dn"},
                    },
                    verbose=0,
                    options=OptimizationOptions(patterns=None, verbose=0),
                )
                self.dump_onnx(f"test_index_put_dynamic_{dimension}.onnx", onx)
                feeds = {k: v.detach().cpu().numpy() for k, v in feeds.items()}
                ref = ExtendedReferenceEvaluator(onx, verbose=0)
                got = ref.run(None, feeds)[0]
                self.assertEqualArray(expected, got, atol=1e-2)

                import onnxruntime

                sess = onnxruntime.InferenceSession(
                    onx.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                got = sess.run(None, feeds)[0]
                self.assertEqualArray(expected, got, atol=1e-2)

    def test_cast_cast_float(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                xb = x.to(torch.bfloat16)
                return (xb + xb).to(torch.float32)

        inputs = (torch.randn(2, 10),)
        model = Model()
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            dynamic_shapes=({0: "A", 1: "B"},),
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_cast_cast_float.onnx", onx)
        op_types = [n.op_type for n in onx.graph.node]
        self.assertEqual(1, op_types.count("Add"))
        self.assertEqual(2, op_types.count("Cast"))

    def test_cast_cast_int(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                xb = x.to(torch.int32)
                return (xb + xb).to(torch.float32)

        inputs = (torch.randn(2, 10),)
        model = Model()
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            dynamic_shapes=({0: "A", 1: "B"},),
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_cast_cast_int.onnx", onx)
        op_types = [n.op_type for n in onx.graph.node]
        self.assertEqual(1, op_types.count("Add"))
        self.assertEqual(2, op_types.count("Cast"))

    @requires_onnxruntime()
    def test_convolution_valid(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(
                    in_channels=1, out_channels=1, kernel_size=3, stride=1, padding=0, bias=False
                )

            def forward(self, x):
                return self.conv(x)

        inputs = (
            torch.tensor(
                [
                    [
                        [
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                            [6.0, 7.0, 8.0, 9.0, 10.0],
                            [11.0, 12.0, 13.0, 14.0, 15.0],
                            [16.0, 17.0, 18.0, 19.0, 20.0],
                            [21.0, 22.0, 23.0, 24.0, 25.0],
                        ]
                    ]
                ]
            ),
        )
        model = Model()
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_convolution_valid.onnx", onx)
        op_types = [n.op_type for n in onx.graph.node]
        self.assertEqual(["Conv"], op_types)

        feeds = dict(zip(["x"], [x.detach().cpu().numpy() for x in inputs]))
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

        import onnxruntime

        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    def test_repeat_interleave_strategy(self):
        import torch

        rep = 2
        t = torch.arange((2 * 3 * 2), dtype=torch.float32).reshape((2, 3, -1))
        r = torch.repeat_interleave(t, rep, dim=1)
        r2 = (
            t.unsqueeze(2)
            .expand((*t.shape[:2], rep, *t.shape[2:]))
            .reshape((*t.shape[:1], t.shape[1] * rep, *t.shape[2:]))
        )
        self.assertEqualArray(r, r2)

    def test_repeat_interleave_int_1(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.repeat_interleave(x, 3, dim=1)

        inputs = (torch.randn(2, 3),)
        model = Model()
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            dynamic_shapes=({0: "A", 1: "B"},),
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_repeat_interleave_int_1.onnx", onx)
        feeds = dict(zip(["x"], [x.detach().cpu().numpy() for x in inputs]))
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    def test_repeat_interleave_int_2(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.repeat_interleave(x, 3, dim=1)

        inputs = (torch.randn(2, 3, 4),)
        model = Model()
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            dynamic_shapes=({0: "A", 1: "B"},),
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_repeat_interleave_int_2.onnx", onx)
        feeds = dict(zip(["x"], [x.detach().cpu().numpy() for x in inputs]))
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    def test_repeat_interleave_tensor(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind):
                return torch.repeat_interleave(x, ind, dim=0)

        inputs = (
            torch.arange(6, dtype=torch.float32).reshape((2, 3)),
            torch.tensor([1, 2], dtype=torch.int64),
        )
        model = Model()
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            dynamic_shapes=({0: "A", 1: "B"}, {0: "C"}),
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_repeat_interleave_tensor.onnx", onx)
        feeds = dict(zip(["x", "ind"], [x.detach().cpu().numpy() for x in inputs]))
        ref = self.check_ort(onx)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    def test_repeat_interleave_tensor_3d(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind):
                return torch.repeat_interleave(x, ind, dim=0)

        inputs = (
            torch.arange(12, dtype=torch.float32).reshape((2, 3, 2)),
            torch.tensor([1, 2], dtype=torch.int64),
        )
        model = Model()
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            dynamic_shapes=({0: "A", 1: "B"}, {0: "C"}),
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_repeat_interleave_tensor_3d.onnx", onx)
        feeds = dict(zip(["x", "ind"], [x.detach().cpu().numpy() for x in inputs]))
        ref = self.check_ort(onx)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    def test_repeat_interleave_tensor_none(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind):
                return torch.repeat_interleave(x, ind)

        inputs = (
            torch.arange(4, dtype=torch.float32).reshape((2, 2)),
            torch.tensor([1, 2, 3, 2], dtype=torch.int64),
        )
        model = Model()
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            dynamic_shapes=({0: "A", 1: "B"}, {0: "C"}),
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_repeat_interleave_tensor_none.onnx", onx)
        feeds = dict(zip(["x", "ind"], [x.detach().cpu().numpy() for x in inputs]))
        ref = self.check_ort(onx)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    @ignore_warnings(FutureWarning)
    def test_repeat_interleave_tensor_none_decompose(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, ind):
                return torch.repeat_interleave(x, ind)

        inputs = (
            torch.arange(4, dtype=torch.float32).reshape((2, 2)),
            torch.tensor([1, 2, 3, 2], dtype=torch.int64),
        )
        model = Model()
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            dynamic_shapes=({0: "A", 1: "B"}, {0: "C"}),
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
            export_options=ExportOptions(decomposition_table="all"),
        )
        self.dump_onnx("test_repeat_interleave_tensor_none_decompose.onnx", onx)
        feeds = dict(zip(["x", "ind"], [x.detach().cpu().numpy() for x in inputs]))
        ref = self.check_ort(onx)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    @ignore_warnings(FutureWarning)
    def test_repeat_interleave_symbolic_tensor(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return torch.repeat_interleave(x, y.shape[1], dim=1) * torch.repeat_interleave(
                    y, x.shape[1], dim=1
                )

        inputs = (
            torch.arange(4, dtype=torch.float32).reshape((2, 2)),
            torch.arange(6, dtype=torch.float32).reshape((2, 3)),
        )
        model = Model()
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            dynamic_shapes=({0: "A", 1: "B"}, {0: "C"}),
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
            export_options=ExportOptions(decomposition_table="all"),
        )
        self.dump_onnx("test_repeat_interleave_symbolic_tensor.onnx", onx)
        feeds = dict(zip(["x", "y"], [x.detach().cpu().numpy() for x in inputs]))
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    @ignore_warnings(RuntimeWarning)
    @requires_onnxruntime("1.24.3")
    def test_attention_scale_dot_product_attention(self):
        import torch

        class ScaledDotProductAttention(torch.nn.Module):
            def forward(self, query, key, value, attn_mask):
                return torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, attn_mask=attn_mask
                )

        model = ScaledDotProductAttention()
        attn_mask = torch.ones(2, 4, 8, 8).bool()
        attn_mask[0, 0, 0, 1:] = False
        query = torch.randn(2, 4, 8, 16)
        key = torch.randn(2, 4, 8, 16)
        value = torch.randn(2, 4, 8, 16)
        inputs = query, key, value, attn_mask
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        for opset in [22, 24]:
            with self.subTest(opset=opset):
                onx = to_onnx(
                    model,
                    inputs,
                    verbose=0,
                    options=OptimizationOptions(patterns="default", verbose=0),
                    target_opset=opset,
                )
                self.dump_onnx(f"test_attention_scale_dot_product_attention_{opset}.onnx", onx)
                feeds = dict(
                    zip(
                        [i.name for i in onx.graph.input],
                        [x.detach().cpu().numpy() for x in inputs],
                    )
                )
                ref = self.check_ort(onx)
                got = ref.run(None, feeds)[0]
                self.assertEqualArray(expected, got, atol=1e-2)

    @ignore_warnings(RuntimeWarning)
    @requires_onnxruntime("1.24.3")
    def test_attention_scale_dot_product_attention_float_mask(self):
        import torch

        class ScaledDotProductAttention(torch.nn.Module):
            def forward(self, query, key, value, attn_mask):
                return torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, attn_mask=attn_mask
                )

        model = ScaledDotProductAttention()
        attn_mask = -torch.randn(2, 4, 8, 8).abs()
        query = torch.randn(2, 4, 8, 16)
        key = torch.randn(2, 4, 8, 16)
        value = torch.randn(2, 4, 8, 16)
        inputs = query, key, value, attn_mask
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        for opset in [22, 24]:
            with self.subTest(opset=opset):
                onx = to_onnx(
                    model,
                    inputs,
                    verbose=0,
                    options=OptimizationOptions(patterns="default", verbose=0),
                    target_opset=opset,
                )
                self.dump_onnx(f"test_attention_scale_dot_product_attention_{opset}.onnx", onx)
                feeds = dict(
                    zip(
                        [i.name for i in onx.graph.input],
                        [x.detach().cpu().numpy() for x in inputs],
                    )
                )
                ref = self.check_ort(onx)
                got = ref.run(None, feeds)[0]
                self.assertEqualArray(expected, got, atol=1e-2)

    @ignore_warnings(RuntimeWarning)
    @requires_onnxruntime("1.24.3")
    @requires_torch("2.5")
    def test_attention_scale_dot_product_attention_gqa(self):
        import torch

        class ScaledDotProductAttention(torch.nn.Module):
            def forward(self, query, key, value, attn_mask):
                return torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, attn_mask=attn_mask, enable_gqa=True
                )

        model = ScaledDotProductAttention()
        attn_mask = torch.ones(2, 4, 8, 8).bool()
        attn_mask[0, 0, 0, :] = False
        query = torch.randn(2, 4, 8, 16)
        key = torch.randn(2, 2, 8, 16)
        value = torch.randn(2, 2, 8, 16)
        inputs = query, key, value, attn_mask
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        for opset in [22, 24]:
            with self.subTest(opset=opset):
                onx = to_onnx(
                    model,
                    inputs,
                    verbose=0,
                    options=OptimizationOptions(patterns="default", verbose=0),
                    target_opset=opset,
                )
                self.dump_onnx(
                    f"test_attention_scale_dot_product_attention_gqa_{opset}.onnx", onx
                )
                feeds = dict(
                    zip(
                        [i.name for i in onx.graph.input],
                        [x.detach().cpu().numpy() for x in inputs],
                    )
                )
                ref = self.check_ort(onx)
                got = ref.run(None, feeds)[0]
                self.assertEqualArray(expected, got, atol=1e-2)

    def test_index_copy(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self, dim: int, alpha: float):
                super().__init__()
                self.dim = dim
                self.alpha = alpha

            def forward(self, x, index, source):
                return x.index_copy(self.dim, index, source)

        model = Model(0, 1)
        x = torch.ones(5, 3, dtype=torch.float32)
        t = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float)
        index = torch.tensor([0, 4, 2])
        inputs = (x, index, t)
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_index_copy.onnx", onx)
        feeds = dict(
            zip([i.name for i in onx.graph.input], [x.detach().cpu().numpy() for x in inputs])
        )
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    def test_index_add_d0(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self, dim: int, alpha: float):
                super().__init__()
                self.dim = dim
                self.alpha = alpha

            def forward(self, x, index, source):
                return x.index_add(self.dim, index, source, alpha=self.alpha)

        for alpha in (1, 1.34):
            model = Model(0, alpha)
            x = torch.ones(5, 3, dtype=torch.float32)
            t = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float)
            index = torch.tensor([0, 4, 2])
            inputs = (x, index, t)
            expected = model(*inputs)
            self.assertEqual(expected.dtype, torch.float32)

            onx = to_onnx(
                model,
                inputs,
                target_opset=21,
                verbose=0,
                options=OptimizationOptions(patterns="default", verbose=0),
            )
            self.dump_onnx(f"test_index_add_{alpha}.onnx", onx)
            feeds = dict(
                zip([i.name for i in onx.graph.input], [x.detach().cpu().numpy() for x in inputs])
            )
            ref = ExtendedReferenceEvaluator(onx, verbose=0)
            got = ref.run(None, feeds)[0]
            self.assertEqualArray(expected, got, atol=1e-2)

    @requires_onnxruntime()
    def test_index_add_d1(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self, dim: int, alpha: float):
                super().__init__()
                self.dim = dim
                self.alpha = alpha

            def forward(self, x, index, source):
                return x.index_add(self.dim, index, source, alpha=self.alpha)

        model = Model(1, 1.34)
        x = torch.ones(3, 5, dtype=torch.float32)
        t = torch.arange(12).to(torch.float).reshape((3, -1))
        index = torch.tensor([0, 4, 2, 4])
        inputs = (x, index, t)
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.float32)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_index_add_d1.onnx", onx)
        feeds = dict(
            zip([i.name for i in onx.graph.input], [x.detach().cpu().numpy() for x in inputs])
        )
        import onnxruntime

        ref = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        # ref = ExtendedReferenceEvaluator(onx, verbose=10)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    def test_index_one_hot_d1(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.one_hot(x, 3)

        model = Model()
        inputs = (torch.arange(0, 5, dtype=torch.int64) % 3,)
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.int64)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_onx_hot_d1.onnx", onx)
        feeds = dict(
            zip([i.name for i in onx.graph.input], [x.detach().cpu().numpy() for x in inputs])
        )
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    def test_index_one_hot_d2(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.one_hot(x, 3)

        model = Model()
        inputs = (torch.arange(0, 10, dtype=torch.int64).reshape((5, -1)) % 3,)
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.int64)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_onx_hot_d2.onnx", onx)
        feeds = dict(
            zip([i.name for i in onx.graph.input], [x.detach().cpu().numpy() for x in inputs])
        )
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    @requires_onnxruntime()
    def test_expand(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.expand(-1, 2)

        model = Model()
        inputs = (torch.arange(0, 5, dtype=torch.int64).reshape((-1, 1)) % 3,)
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.int64)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_expand.onnx", onx)
        feeds = dict(
            zip([i.name for i in onx.graph.input], [x.detach().cpu().numpy() for x in inputs])
        )
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

        import onnxruntime

        ref = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    @requires_onnxruntime()
    def test_diff(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.diff(x, n=2, dim=-1)

        model = Model()
        inputs = (torch.arange(18, dtype=torch.int64).reshape((3, 6)) ** 2,)
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.int64)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_diff.onnx", onx)
        feeds = dict(
            zip([i.name for i in onx.graph.input], [x.detach().cpu().numpy() for x in inputs])
        )
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

        import onnxruntime

        ref = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    @requires_onnxruntime()
    def test_diff_prepend(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, prepend):
                return torch.diff(x, n=2, dim=-1, prepend=prepend)

        model = Model()
        inputs = (
            torch.arange(18, dtype=torch.int64).reshape((3, 6)) ** 2,
            torch.arange(6, dtype=torch.int64).reshape((3, 2)) ** 2,
        )
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.int64)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            verbose=0,
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_diff_prepend.onnx", onx)
        feeds = dict(
            zip([i.name for i in onx.graph.input], [x.detach().cpu().numpy() for x in inputs])
        )
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

        import onnxruntime

        ref = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    @requires_onnxruntime()
    def test_diff_dynamic(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.diff(x, n=2, dim=-1)

        model = Model()
        inputs = (torch.arange(18, dtype=torch.int64).reshape((3, 6)) ** 2,)
        expected = model(*inputs)
        self.assertEqual(expected.dtype, torch.int64)

        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            verbose=0,
            dynamic_shapes=({1: torch.export.Dim.DYNAMIC},),
            options=OptimizationOptions(patterns="default", verbose=0),
        )
        self.dump_onnx("test_diff_dynamic.onnx", onx)
        feeds = dict(
            zip([i.name for i in onx.graph.input], [x.detach().cpu().numpy() for x in inputs])
        )
        ref = ExtendedReferenceEvaluator(onx, verbose=0)
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

        import onnxruntime

        ref = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = ref.run(None, feeds)[0]
        self.assertEqualArray(expected, got, atol=1e-2)

    def test_aten_index_put_mixed_dimensions(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, index, update):
                copy = x.clone()
                copy[:, index] = update
                return copy

        model = Model()
        x = (torch.arange(12) + 10).reshape((1, 3, 4)).to(torch.float32)
        index = torch.tensor([0, 1], dtype=torch.int64)
        update = (torch.arange(8) + 10).reshape((1, 2, 4)).to(torch.float32)
        expected = model(x, index, update)
        model_path = self._call_exporter(
            "test_aten_index_put_mixed_dimensions",
            "custom",
            model,
            (x, index, update),
            strict=False,
            dynamic_shapes=({1: "b", 2: "c"}, {0: "d"}, {1: "f", 2: "g"}),
        )
        check_model(onnx.load(model_path))
        sess = self.check_ort(model_path)
        feeds = dict(
            zip([i.name for i in sess.get_inputs()], [x.numpy(), index.numpy(), update.numpy()])
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    def test_aten_index_copy_0(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, indices, update):
                return x.index_copy(0, indices, update)

        model = Model()
        inputs = (
            torch.zeros((5, 3), dtype=torch.float32),
            torch.tensor([0, 4, 2, 1], dtype=torch.int64),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=torch.float32),
        )
        expected = model(*inputs)
        DYN = torch.export.Dim.DYNAMIC
        model_path = self._call_exporter(
            "test_aten_index_copy_0",
            "custom",
            model,
            inputs,
            strict=False,
            dynamic_shapes=({0: DYN, 1: DYN}, {0: DYN}, {0: DYN, 1: DYN}),
        )
        check_model(onnx.load(model_path))
        sess = self.check_ort(model_path)
        feeds = dict(zip([i.name for i in sess.get_inputs()], [i.numpy() for i in inputs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    def test_aten_index_copy_1(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, indices, update):
                return x.index_copy(1, indices, update)

        model = Model()
        inputs = (
            torch.zeros((5, 7), dtype=torch.float32),
            torch.tensor([0, 4, 2, 1], dtype=torch.int64),
            torch.arange(20, dtype=torch.float32).reshape((5, 4)),
        )
        expected = model(*inputs)
        DYN = torch.export.Dim.DYNAMIC
        model_path = self._call_exporter(
            "test_aten_index_copy_1",
            "custom",
            model,
            inputs,
            strict=False,
            dynamic_shapes=({0: DYN, 1: DYN}, {0: DYN}, {0: DYN, 1: DYN}),
        )
        check_model(onnx.load(model_path))
        sess = self.check_ort(model_path)
        feeds = dict(zip([i.name for i in sess.get_inputs()], [i.numpy() for i in inputs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    def test_aten_index_copy_1_3d(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, indices, update):
                return x.index_copy(1, indices, update)

        model = Model()
        inputs = (
            torch.zeros((5, 7, 3), dtype=torch.float32),
            torch.tensor([0, 4, 2, 1], dtype=torch.int64),
            torch.arange(60, dtype=torch.float32).reshape((5, 4, 3)),
        )
        expected = model(*inputs)
        DYN = torch.export.Dim.DYNAMIC
        model_path = self._call_exporter(
            "test_aten_index_copy_1_3d",
            "custom",
            model,
            inputs,
            strict=False,
            dynamic_shapes=({0: DYN, 1: DYN}, {0: DYN}, {0: DYN, 1: DYN}),
        )
        check_model(onnx.load(model_path))
        sess = self.check_ort(model_path)
        feeds = dict(zip([i.name for i in sess.get_inputs()], [i.numpy() for i in inputs]))
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @skipif_ci_windows("broken")
    def test_aten_index_put_3d_none(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, index, update):
                x = x.clone()
                return torch.ops.aten.index_put(x, [None, index, None], update)

        class Model2(torch.nn.Module):
            def forward(self, x, index, update):
                x = x.clone()
                return torch.ops.aten.index_put(
                    x.transpose(1, 0), [index, None, None], update.transpose(1, 0)
                ).transpose(1, 0)

        model = Model()
        shape = (2, 3, 2)
        N = int(np.prod(shape))
        x = torch.arange(N, dtype=torch.float32).reshape(shape)
        update = (torch.arange(N, dtype=torch.float32).reshape(shape) + 1) * 100
        index = ((torch.arange(shape[-2])).to(torch.int64) + 1) % shape[-2]
        expected = model(x, index, update)
        expected2 = Model2()(x, index, update)
        self.assertEqualArray(expected, expected2)
        DYN = torch.export.Dim.DYNAMIC
        ds_ = [
            ({0: DYN, 1: DYN, 2: DYN}, {0: DYN}, {0: DYN, 1: DYN, 2: DYN}),
            ({0: DYN, 1: DYN}, {0: DYN}, {0: DYN, 1: DYN}),
        ]
        for ii, ds in enumerate(ds_):
            onx = to_onnx(
                model,
                (x, index, update),
                target_opset=21,
                dynamic_shapes=ds,
                export_options=ExportOptions(aten_as_function=set()),
            )
            self.dump_onnx(f"test_aten_index_put_3d_none_{ii}.onnx", onx)
            sess = self.check_ort(onx)
            feeds = dict(
                zip(
                    [i.name for i in sess.get_inputs()],
                    [x.numpy(), index.numpy(), update.numpy()],
                )
            )
            got = sess.run(None, feeds)[0]
            self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    @skipif_ci_windows("broken")
    def test_aten_index_put_4d_none(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, index, update):
                x = x.clone()
                return torch.ops.aten.index_put(x, [None, None, index, None], update)

        model = Model()
        shape = (2, 1, 3, 2)
        N = int(np.prod(shape))
        x = torch.arange(N, dtype=torch.float32).reshape(shape)
        update = (torch.arange(N, dtype=torch.float32).reshape(shape) + 1) * 100
        index = torch.arange(shape[-2], dtype=torch.int64)
        expected = model(x, index, update)
        DYN = torch.export.Dim.DYNAMIC
        ds = ({0: DYN, 2: DYN}, {0: DYN}, {0: DYN, 2: DYN})
        onx = to_onnx(
            model,
            (x, index, update),
            target_opset=21,
            dynamic_shapes=ds,
            export_options=ExportOptions(aten_as_function=set()),
        )
        self.dump_onnx("test_aten_index_put_4d_none.onnx", onx)

        import onnxruntime

        sess_options = onnxruntime.SessionOptions()
        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        feeds = dict(
            zip([i.name for i in sess.get_inputs()], [x.numpy(), index.numpy(), update.numpy()])
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    @skipif_ci_windows("broken")
    def test_aten_index_put_55_2_25(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, index, update):
                return torch.ops.aten.index_put(x, [index], update)

        model = Model()
        x = torch.zeros((5, 5), dtype=torch.float32)
        index = torch.tensor([2, 1], dtype=torch.int64)
        update = (torch.arange(10) + 10).reshape((2, -1)).to(torch.float32)
        expected = model(x, index, update)
        DYN = torch.export.Dim.DYNAMIC
        onx = to_onnx(
            model,
            (x, index, update),
            target_opset=21,
            dynamic_shapes=({0: DYN, 1: DYN}, {0: DYN}, {0: DYN, 1: DYN}),
            export_options=ExportOptions(aten_as_function=set()),
        )
        self.dump_onnx("test_aten_index_put_55_2_25.onnx", onx)

        import onnxruntime

        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        feeds = dict(
            zip([i.name for i in sess.get_inputs()], [x.numpy(), index.numpy(), update.numpy()])
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @requires_onnxruntime()
    @skipif_ci_windows("broken")
    def test_aten_index_put_55_12_25(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, index, update):
                return torch.ops.aten.index_put(x, [index], update)

        model = Model()
        x = torch.zeros((6, 5), dtype=torch.float32)
        index = torch.tensor([[2, 1]], dtype=torch.int64)
        update = (torch.arange(10) + 10).reshape((2, -1)).to(torch.float32)
        expected = model(x, index, update)
        DYN = torch.export.Dim.DYNAMIC
        onx = to_onnx(
            model,
            (x, index, update),
            target_opset=21,
            dynamic_shapes=({0: DYN, 1: DYN}, {1: DYN}, {0: DYN, 1: DYN}),
            export_options=ExportOptions(aten_as_function=set()),
        )
        self.dump_onnx("test_aten_index_put_55_12_25.onnx", onx)

        import onnxruntime

        sess = onnxruntime.InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        feeds = dict(
            zip([i.name for i in sess.get_inputs()], [x.numpy(), index.numpy(), update.numpy()])
        )
        got = sess.run(None, feeds)[0]
        self.assertEqualArray(expected, got)

    @ignore_warnings(FutureWarning)
    def test_aten_inplace_add(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                x[:2, :3] = 1
                return x + 2

        model = Model()
        x = torch.zeros((6, 5), dtype=torch.float32)
        expected = model(x)
        DYN = torch.export.Dim.DYNAMIC
        onx = to_onnx(model, (x,), target_opset=21, dynamic_shapes=({0: DYN, 1: DYN},))
        self.dump_onnx("test_aten_inplace_add.onnx", onx)
        self.assert_conversion_with_ort_on_cpu(onx, (expected,), (x,))

    def test_aten_flip(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.flip(x, [-1]) + 1

        model = Model()
        x = torch.zeros((6, 5), dtype=torch.float32)
        expected = model(x)
        self.assertEqual(x.shape, expected.shape)
        DYN = torch.export.Dim.DYNAMIC
        onx = to_onnx(model, (x,), target_opset=21, dynamic_shapes=({0: DYN, 1: DYN},))
        self.dump_onnx("test_aten_flip.onnx", onx)
        self.assert_conversion_with_ort_on_cpu(onx, (expected,), (x,))

    @requires_onnxruntime()
    def test_aten_slice_scatter_static_integer_bounds(self):
        class Model(torch.nn.Module):
            def forward(self, x, src):
                return torch.slice_scatter(x, src, dim=0, start=start, end=end, step=1)

        x = torch.arange(4, dtype=torch.float32)
        src = torch.full((2,), 99.0)
        for start, end in [(1, 3), (None, 2), (-2, None)]:
            with self.subTest(start=start, end=end):
                model = Model()
                expected = model(x, src)
                onx = to_onnx(model, (x, src), target_opset=18, optimize=False)
                self.assertEqual(len(onx.graph.output), 1)
                dims = onx.graph.output[0].type.tensor_type.shape.dim
                self.assertEqual(tuple(d.dim_value for d in dims), tuple(expected.shape))
                self.assert_conversion_with_ort_on_cpu(onx, (expected,), (x, src))

    @requires_onnxruntime()
    def test_aten_slice_scatter_dynamic_omitted_start(self):
        class Model(torch.nn.Module):
            def forward(self, x, src):
                return torch.slice_scatter(x, src, dim=0, start=None, end=2, step=1)

        model = Model()
        rows = torch.export.Dim("rows", min=3)
        x = torch.arange(4, dtype=torch.float32)
        src = torch.full((2,), 99.0)
        onx = to_onnx(
            model, (x, src), target_opset=18, optimize=False, dynamic_shapes=({0: rows}, {})
        )
        for size in (4, 7):
            with self.subTest(size=size):
                x = torch.arange(size, dtype=torch.float32)
                self.assert_conversion_with_ort_on_cpu(onx, (model(x, src),), (x, src))

    @requires_onnxruntime()
    def test_aten_slice_scatter_dynamic_negative_axis(self):
        class Model(torch.nn.Module):
            def forward(self, x, src):
                return torch.slice_scatter(x, src, dim=-1, start=0, end=2, step=1)

        model = Model()
        width = torch.export.Dim("width", min=3)
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        src = torch.full((2, 2), 99.0)
        onx = to_onnx(
            model, (x, src), target_opset=18, optimize=False, dynamic_shapes=({1: width}, {})
        )
        for size in (4, 7):
            with self.subTest(size=size):
                x = torch.arange(2 * size, dtype=torch.float32).reshape(2, size)
                self.assert_conversion_with_ort_on_cpu(onx, (model(x, src),), (x, src))

    @requires_onnxruntime()
    def test_aten_slice_scatter_dynamic_omitted_end(self):
        class Model(torch.nn.Module):
            def forward(self, x, src):
                return torch.slice_scatter(x, src, start=1, step=1)

        model = Model()
        rows = torch.export.Dim("rows", min=4, max=100)
        x = torch.arange(4, dtype=torch.float32)
        src = torch.full((3,), 99.0)
        onx = to_onnx(
            model,
            (x, src),
            target_opset=18,
            optimize=False,
            dynamic_shapes=({0: rows}, {0: rows - 1}),
        )
        self.assert_conversion_with_ort_on_cpu(onx, (model(x, src),), (x, src))
        x = torch.arange(7, dtype=torch.float32)
        src = torch.full((6,), 99.0)
        self.assert_conversion_with_ort_on_cpu(onx, (model(x, src),), (x, src))

    def test_aten_unbind(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                u = torch.unbind(x, dim=1)
                return torch.cat(u, dim=0)

        model = Model()
        x = torch.zeros((6, 5), dtype=torch.float32)
        expected = model(x)
        onx = to_onnx(model, (x,), target_opset=21)
        self.dump_onnx("test_aten_unbind.onnx", onx)
        self.assert_conversion_with_ort_on_cpu(onx, (expected,), (x,))

    def test_aten_unbind_dynamic(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                u = torch.unbind(x, dim=1)
                return torch.cat(u, dim=0)

        model = Model()
        x = torch.zeros((6, 5), dtype=torch.float32)
        expected = model(x)
        DYN = torch.export.Dim.DYNAMIC
        onx = to_onnx(model, (x,), target_opset=21, dynamic_shapes=({0: DYN},))
        self.dump_onnx("test_aten_unbind_dynamic.onnx", onx)
        self.assert_conversion_with_ort_on_cpu(onx, (expected,), (x,))

    def test_aten_unbind_dynamic2(self):
        # torch.export infers that the unbind dimension (dim=1) must be static
        # because it determines the number of outputs; marking it as DYNAMIC
        # therefore raises a ValueError from torch.export itself.
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                u = torch.unbind(x, dim=1)
                return torch.cat(u, dim=0)

        model = Model()
        x = torch.zeros((6, 5), dtype=torch.float32)
        DYN = torch.export.Dim.DYNAMIC
        with self.assertRaises(ValueError):
            to_onnx(model, (x,), target_opset=21, dynamic_shapes=({0: DYN, 1: DYN},))

    def test_aten_unique_consecutive(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.unique_consecutive(x)

        model = Model()
        x = torch.tensor([0, 1, 2, 2, 3, 3, 0, 0], dtype=torch.int64)
        expected = model(x)
        onx = to_onnx(
            model,
            (x,),
            target_opset=21,
            dynamic_shapes=({0: "length"},),
            export_options=ExportOptions(
                save_ep=self.get_dump_file("test_aten_unique_consecutive.ep")
            ),
        )
        self.dump_onnx("test_aten_unique_consecutive.onnx", onx)
        self.assert_conversion_with_ort_on_cpu(onx, (expected,), (x,))

    def test_aten_unique_consecutive_int32(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.unique_consecutive(x)

        model = Model()
        x = torch.tensor([0, 1, 2, 2, 3, 3, 0, 0], dtype=torch.int32)
        expected = model(x)
        onx = to_onnx(
            model,
            (x,),
            target_opset=21,
            dynamic_shapes=({0: "length"},),
            export_options=ExportOptions(
                save_ep=self.get_dump_file("test_aten_unique_consecutive_32.ep")
            ),
        )
        self.dump_onnx("test_aten_unique_consecutive_32.onnx", onx)
        self.assert_conversion_with_ort_on_cpu(onx, (expected,), (x,))

    def test_aten_unique_consecutive_return(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.unique_consecutive(x, return_inverse=True, return_counts=True)

        model = Model()
        x = torch.tensor([0, 1, 2, 2, 3, 3, 3, 0, 0], dtype=torch.int64)
        expected = model(x)
        onx = to_onnx(
            model,
            (x,),
            target_opset=21,
            dynamic_shapes=({0: "length"},),
            export_options=ExportOptions(
                save_ep=self.get_dump_file("test_aten_unique_consecutive_return.ep")
            ),
        )
        self.dump_onnx("test_aten_unique_consecutive_return.onnx", onx)
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_unique_consecutive_return_32(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.unique_consecutive(x, return_inverse=True, return_counts=True)

        model = Model()
        x = torch.tensor([0, 1, 2, 2, 3, 3, 3, 0, 0], dtype=torch.int32)
        expected_raw = model(x)
        onx = to_onnx(
            model,
            (x,),
            target_opset=21,
            dynamic_shapes=({0: "length"},),
            export_options=ExportOptions(
                save_ep=self.get_dump_file("test_aten_unique_consecutive_return_32.ep")
            ),
        )
        self.dump_onnx("test_aten_unique_consecutive_return_32.onnx", onx)
        # Cast expected to ONNX output types: older torch versions report int32 in
        # the FX graph for inverse/counts even though the runtime returns int64; newer
        # (nightly) versions correctly report int64.  The ONNX model follows the FX
        # graph types, so we align the expected values accordingly.
        _dtype_map = {onnx.TensorProto.INT32: torch.int32, onnx.TensorProto.INT64: torch.int64}
        onnx_dtypes = [
            _dtype_map.get(o.type.tensor_type.elem_type, None) for o in onx.graph.output
        ]
        expected = tuple(
            e.to(d) if d is not None else e for e, d in zip(expected_raw, onnx_dtypes)
        )
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_unique_consecutive_group_boundaries(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.unique_consecutive(x, return_inverse=True, return_counts=True)

        model = Model()
        for x in (
            torch.tensor([2**31 - 1, 2**31 - 1, 1], dtype=torch.int32),
            torch.tensor([2**63 - 1, 2**63 - 1, 1], dtype=torch.int64),
            torch.tensor([[1, 1, 2], [2, 1, 1]], dtype=torch.int64),
            torch.empty((2, 0), dtype=torch.int64),
        ):
            with self.subTest(dtype=x.dtype, shape=x.shape):
                expected = model(x)
                onx = to_onnx(model, (x,), target_opset=18, optimize=False)
                inverse_shape = onx.graph.output[1].type.tensor_type.shape
                self.assertEqual(len(inverse_shape.dim), x.ndim)
                for dim, size in zip(inverse_shape.dim, x.shape):
                    if dim.HasField("dim_value"):
                        self.assertEqual(dim.dim_value, size)
                self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_split_int(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                a, b, c = torch.split(x, 2, dim=1)
                return a + b * 2 + c * 3

        model = Model()
        x = torch.arange(18, dtype=torch.float32).reshape((-1, 6))
        expected = model(x)
        onx = to_onnx(model, (x,), target_opset=21, dynamic_shapes=({0: "length"},))
        self.assertIn("Split", [n.op_type for n in onx.graph.node])
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_split_int_sizes(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                a, b = torch.split(x, [1, 5], dim=1)
                return a + b * 2

        model = Model()
        x = torch.arange(18, dtype=torch.float32).reshape((-1, 6))
        expected = model(x)
        onx = to_onnx(model, (x,), target_opset=21, dynamic_shapes=({0: "length"},))
        self.assertIn("Split", [n.op_type for n in onx.graph.node])
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_split_str_sizes(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                batch = x.shape[0]
                res = torch.split(x, [batch], dim=0)
                return res

        model = Model()
        x = torch.arange(18, dtype=torch.float32).reshape((-1, 6))
        expected = model(x)
        onx = to_onnx(model, (x,), target_opset=21, dynamic_shapes=({0: "length"},))
        self.dump_onnx("test_aten_split_str_sizes.onnx", onx)
        self.assertIn("Split", [n.op_type for n in onx.graph.node])
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_split_str_sizes2(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                splits = [x.shape[0] // 2, x.shape[0] - x.shape[0] // 2]
                res = torch.split(x, splits, dim=0)
                return res

        model = Model()
        x = torch.arange(18, dtype=torch.float32).reshape((-1, 6))
        expected = model(x)
        onx = to_onnx(model, (x,), target_opset=21, dynamic_shapes=({0: "length"},))
        self.dump_onnx("test_aten_split_str_sizes2.onnx", onx)
        self.assertIn("Split", [n.op_type for n in onx.graph.node])
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_tensor_split_sections(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.tensor_split(x, 3, dim=0)

        model = Model()
        x = torch.arange(12, dtype=torch.float32).reshape((6, 2))
        expected = model(x)
        onx = to_onnx(model, (x,), target_opset=21)
        self.dump_onnx("test_aten_tensor_split_sections.onnx", onx)
        self.assertIn("Split", [n.op_type for n in onx.graph.node])
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_tensor_split_sections_unequal(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.tensor_split(x, 3, dim=0)

        model = Model()
        x = torch.arange(21, dtype=torch.float32).reshape((7, 3))
        expected = model(x)
        onx = to_onnx(model, (x,), target_opset=21)
        self.dump_onnx("test_aten_tensor_split_sections_unequal.onnx", onx)
        self.assertIn("Split", [n.op_type for n in onx.graph.node])
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_tensor_split_indices(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.tensor_split(x, [1, 4], dim=0)

        model = Model()
        x = torch.arange(18, dtype=torch.float32).reshape((6, 3))
        expected = model(x)
        onx = to_onnx(model, (x,), target_opset=21)
        self.dump_onnx("test_aten_tensor_split_indices.onnx", onx)
        self.assertIn("Split", [n.op_type for n in onx.graph.node])
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_tensor_split_negative_index(self):
        class ConstantIndex(torch.nn.Module):
            def forward(self, x):
                return torch.tensor_split(x, [-2])

        class RuntimeIndex(torch.nn.Module):
            def forward(self, x, indices):
                return torch.tensor_split(x, indices)

        x = torch.arange(6, dtype=torch.float32)
        cases = [(ConstantIndex(), (x,)), (RuntimeIndex(), (x, torch.tensor([-2])))]
        for model, inputs in cases:
            with self.subTest(model=type(model).__name__):
                expected = model(*inputs)
                onx = to_onnx(model, inputs, target_opset=18, optimize=False)
                self.assertEqual(len(onx.graph.output), len(expected))
                for output, reference in zip(onx.graph.output, expected):
                    tensor_type = output.type.tensor_type
                    if tensor_type.HasField("shape"):
                        dims = tensor_type.shape.dim
                        self.assertEqual(len(dims), reference.ndim)
                        for dim, size in zip(dims, reference.shape):
                            if dim.HasField("dim_value"):
                                self.assertEqual(dim.dim_value, size)
                self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_tensor_split_descending_indices(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.tensor_split(x, [4, 1])

        model = Model()
        x = torch.arange(6, dtype=torch.float32)
        expected = model(x)
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                onx = to_onnx(model, (x,), target_opset=18, optimize=optimize)
                self.assertEqual(len(onx.graph.output), len(expected))
                for output, reference in zip(onx.graph.output, expected):
                    dims = output.type.tensor_type.shape.dim
                    self.assertEqual(len(dims), reference.ndim)
                    for dim, size in zip(dims, reference.shape):
                        if dim.HasField("dim_value"):
                            self.assertEqual(dim.dim_value, size)
                self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_tensor_split_runtime_indices_negative_axis(self):
        class Model(torch.nn.Module):
            def forward(self, x, indices):
                return torch.tensor_split(x, indices, dim=-2)

        model = Model()
        x = torch.arange(18, dtype=torch.float32).reshape(6, 3)
        inputs = (x, torch.tensor([1, 4], dtype=torch.int64))
        expected = model(*inputs)
        onx = to_onnx(model, inputs, target_opset=18, optimize=False)
        self.assertEqual(len(onx.graph.output), len(expected))
        for output, reference in zip(onx.graph.output, expected):
            tensor_type = output.type.tensor_type
            if tensor_type.HasField("shape"):
                dims = tensor_type.shape.dim
                self.assertEqual(len(dims), reference.ndim)
                for dim, size in zip(dims, reference.shape):
                    if dim.HasField("dim_value"):
                        self.assertEqual(dim.dim_value, size)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_tensor_split_runtime_descending_indices(self):
        class Model(torch.nn.Module):
            def forward(self, x, indices):
                return torch.tensor_split(x, indices, dim=-2)

        model = Model()
        x = torch.arange(36, dtype=torch.float32).reshape(2, 6, 3)
        onx = to_onnx(model, (x, torch.tensor([4, 1])), target_opset=18, optimize=False)
        session = self.make_inference_session(onx)
        for boundaries in ([4, 1], [1, 4], [2, 2], [-2, -8], [9, 1]):
            with self.subTest(boundaries=boundaries):
                indices = torch.tensor(boundaries)
                expected = model(x, indices)
                actual = session.run(None, {"x": x.numpy(), "indices": indices.numpy()})
                self.assertEqual(len(actual), len(expected))
                for result, reference in zip(actual, expected):
                    self.assertEqualArray(reference, result)

    @skipif_ci_windows("does not work on windows")
    def test_aten_bucketize_right(self):
        import torch

        def customize_bucketize(t, boundaries, right: bool):
            if right:
                cmp = t.unsqueeze(-1) >= boundaries
            else:
                cmp = t.unsqueeze(-1) > boundaries
            return cmp.sum(axis=-1)

        class Model(torch.nn.Module):
            def forward(self, mask):
                num_patches_per_side = 5
                boundaries = torch.arange(
                    torch.tensor(1 / num_patches_per_side, dtype=torch.float32),
                    torch.tensor(1.0, dtype=torch.float32),
                    torch.tensor(1 / num_patches_per_side, dtype=torch.float32),
                )
                w_len = torch.tensor(1, dtype=boundaries.dtype) / mask.sum()
                torch._check(w_len.item() > 0)
                fractional_coords_w = torch.arange(
                    torch.tensor(0.0, dtype=boundaries.dtype),
                    torch.tensor(1 - 1e-6, dtype=boundaries.dtype),
                    w_len,
                )
                bucket_coords_h = torch.bucketize(fractional_coords_w, boundaries, right=True)
                bucket = customize_bucketize(fractional_coords_w, boundaries, right=True)
                return bucket_coords_h * 2 - bucket

        model = Model()
        x = torch.zeros((10,), dtype=torch.bool)
        x[::2] = True
        expected = model(x)
        with apply_patches_for_model(patch_torch=True):
            # see https://github.com/pytorch/pytorch/issues/170548
            onx = to_onnx(model, (x,), target_opset=21, dynamic_shapes=({0: "length"},))
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    @skipif_ci_windows("does not work on windows")
    def test_aten_bucketize_left(self):
        import torch

        def customize_bucketize(t, boundaries, right: bool):
            if right:
                cmp = t.unsqueeze(-1) >= boundaries
            else:
                cmp = t.unsqueeze(-1) > boundaries
            return cmp.sum(axis=-1)

        class Model(torch.nn.Module):
            def forward(self, mask):
                num_patches_per_side = 5
                boundaries = torch.arange(
                    torch.tensor(1 / num_patches_per_side, dtype=torch.float32),
                    torch.tensor(1.0, dtype=torch.float32),
                    torch.tensor(1 / num_patches_per_side, dtype=torch.float32),
                )
                w_len = torch.tensor(1, dtype=boundaries.dtype) / mask.sum()
                torch._check(w_len.item() > 0)
                fractional_coords_w = torch.arange(
                    torch.tensor(0.0, dtype=boundaries.dtype),
                    torch.tensor(1 - 1e-6, dtype=boundaries.dtype),
                    w_len,
                )
                bucket_coords_h = torch.bucketize(fractional_coords_w, boundaries, right=False)
                bucket = customize_bucketize(fractional_coords_w, boundaries, right=False)
                return bucket_coords_h * 2 - bucket

        model = Model()
        x = torch.zeros((10,), dtype=torch.bool)
        x[::2] = True
        expected = model(x)
        with apply_patches_for_model(patch_torch=True):
            # see https://github.com/pytorch/pytorch/issues/170548
            onx = to_onnx(model, (x,), target_opset=21, dynamic_shapes=({0: "length"},))
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_index_put_where_not_the_same_shape(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, tensor, mask, values):
                t = tensor.clone()
                t[mask] = values
                return t

        model = Model()
        inputs = (
            torch.zeros((10,), dtype=torch.float32),
            torch.zeros((10,), dtype=torch.bool),
            (torch.arange(5) + 1).to(torch.float32),
        )
        inputs[1][::2] = True
        expected = model(*inputs)
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_index_put_bool_mask_row_values(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, tensor, mask, values):
                t = tensor.clone()
                t[mask] = values
                return t

        model = Model()
        inputs = (
            torch.zeros((5, 3), dtype=torch.float32),
            torch.tensor([True, False, True, True, False], dtype=torch.bool),
            torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]),
        )
        expected = model(*inputs)
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_movedim1(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.movedim(0, 2)

        model = Model()
        inputs = (torch.rand((1, 2, 3, 4), dtype=torch.float32),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_movedim10(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.movedim(2, 2)

        model = Model()
        inputs = (torch.rand((1, 2, 3, 4), dtype=torch.float32),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_movedim11(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.movedim(2, 0)

        model = Model()
        inputs = (torch.rand((1, 2, 3, 4), dtype=torch.float32),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_movedim2(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.movedim((0, 1), (2, 3))

        model = Model()
        inputs = (torch.rand((1, 2, 3, 4), dtype=torch.float32),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_add_batch_dim11(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, y):
                f = lambda x, y: x * y + 1  # noqa: E731
                return torch.vmap(f)(x, y)

        inputs = (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([0.1, 0.2, 0.3]))
        DYN = torch.export.Dim.DYNAMIC
        dynamic = {"x": {0: DYN}, "y": {0: DYN}}

        model = Model()
        expected = model(*torch_deepcopy(inputs))

        ep = torch.export.export(model, inputs, dynamic_shapes=dynamic, strict=False)
        ep_dec = ep.run_decompositions()
        # _add_batch_dim / _remove_batch_dim should be present
        # in ep but absent after decomposition
        names = [str(n.target) for n in ep.graph.nodes]
        names_dec = [str(n.target) for n in ep_dec.graph.nodes]
        self.assertTrue(
            any("_add_batch_dim" in n for n in names),
            f"_add_batch_dim not found in ep nodes: {names}",
        )
        self.assertFalse(
            any("_add_batch_dim" in n for n in names_dec),
            f"_add_batch_dim unexpectedly found in ep_dec nodes: {names_dec}",
        )

        with apply_patches_for_model(patch_torch=True, model=model):
            onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=dynamic)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_fused_rms(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._fused_rms_norm(
                    x, [4], torch.ones((x.shape[1]), dtype=x.dtype) * 2, eps=1e-5
                )

        inputs = (torch.rand((3, 4)),)
        DYN = torch.export.Dim.DYNAMIC
        dynamic = ({0: DYN},)

        model = Model()
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=dynamic)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-4)

    def test_aten_fused_rms_none(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._fused_rms_norm(x, [4], None, None)

        inputs = (torch.rand((3, 4)),)
        DYN = torch.export.Dim.DYNAMIC
        dynamic = ({0: DYN},)

        model = Model()
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=dynamic)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-4)

    def test_aten_fused_rms_none_float16(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._fused_rms_norm(x, [4], None, None)

        inputs = (torch.rand((3, 4), dtype=torch.float16),)
        DYN = torch.export.Dim.DYNAMIC
        dynamic = ({0: DYN},)

        model = Model()
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=dynamic)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-4)

    def test_aten_rms_norm_float16_ort_optim(self):
        # Regression test for a type conflict triggered by the
        # SimplifiedLayerNormalization/RMSNormalization pattern when the model
        # uses an upcast-to-float32 RMSNorm pattern on float16 inputs. The
        # ``rsqrt`` intermediate is computed in float32 (stash_type=FLOAT) but
        # the fused-pattern shape inference previously used the scale input
        # (float16) for ``InvStdDev``, raising:
        #   AssertionError: Type for name 'rsqrt' already exists and it is
        #   different, known is 1 != 10 (new)
        import torch

        class RMS(torch.nn.Module):
            def __init__(self, hidden_size=4, eps=1e-6):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(hidden_size))
                self.variance_epsilon = eps

            def forward(self, hidden_states):
                input_dtype = hidden_states.dtype
                hidden_states = hidden_states.to(torch.float32)
                variance = hidden_states.pow(2).mean(-1, keepdim=True)
                hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
                return self.weight * hidden_states.to(input_dtype)

        model = RMS(4).eval().to(torch.float16)
        inputs = (torch.randn(2, 4, dtype=torch.float16),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(
            model,
            inputs,
            options=OptimizationOptions(patterns="default+onnxruntime", verbose=0),
            target_opset=22,
        )
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-2)

    def test_aten_fused_rms_none_float16_rstd_output(self):
        # Regression test for a type conflict in _aten_getitem when accessing
        # a named tuple element whose ONNX type (float32, for numerical
        # stability in the rstd computation) differs from the FX metadata
        # dtype (float16, following the float16 input).  Previously, getitem
        # pre-registered outputs[0] as float16 from FX metadata, then the
        # Identity node propagation tried to set it to float32 (the
        # established ONNX type of the source), raising:
        #   AssertionError: Type for name 'rsqrt' already exists and it is
        #   different, known is 1 != 10 (new)
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                _out, rstd = torch.ops.aten._fused_rms_norm(x, [4], None, None)
                return rstd

        inputs = (torch.rand((3, 4), dtype=torch.float16),)
        DYN = torch.export.Dim.DYNAMIC
        dynamic = ({0: DYN},)

        model = Model()
        expected = model(*torch_deepcopy(inputs))
        # to_onnx raises AssertionError without the _aten_getitem fix
        onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=dynamic)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-4)

    def test_identity_model(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return x

        inputs = (torch.rand((3, 4), dtype=torch.float16),)
        DYN = torch.export.Dim.DYNAMIC
        dynamic = ({0: DYN},)

        model = Model()
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=dynamic)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-4)

    def test_weird_model(self):
        import torch
        import torchvision.models as tv_models

        class X(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model
                self.mean = torch.Tensor([0.0, 0.0, 0.0]).reshape(1, 3, 1, 1, 1)

            def forward(self, v):
                return self.model(v - self.mean)

            def __setattr__(self, n, v):
                if isinstance(v, torch.nn.Module):
                    v.eval()
                torch.nn.Module.__setattr__(self, n, v)

        inputs = (torch.randn(1, 3, 16, 112, 112),)
        model = X(tv_models.video.r2plus1d_18())
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-4)

    @requires_onnxscript()
    def test_torchvision_deform_conv2d_dynamo_185195(self):
        import torch
        import torchvision.ops as tv_ops

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.rand((6, 4, 3, 3), dtype=torch.float32))
                self.bias = torch.nn.Parameter(torch.rand((6,), dtype=torch.float32))

            def forward(self, x, offset, mask):
                return tv_ops.deform_conv2d(
                    x, offset, self.weight, self.bias, stride=(1, 1), padding=(1, 1), mask=mask
                )

        inputs = (
            torch.rand((1, 4, 8, 8), dtype=torch.float32),
            torch.rand((1, 18, 8, 8), dtype=torch.float32),
            torch.rand((1, 9, 8, 8), dtype=torch.float32),
        )
        model_path = self._call_exporter(
            "test_torchvision_deform_conv2d_dynamo_185195", "dynamo", Model().eval(), inputs
        )
        onx = onnx.load(model_path)
        check_model(onx.proto)
        self.assertIn(("DeformConv", ""), {(n.op_type, n.domain) for n in onx.graph.node})

    def test_aten_histc_float(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.histc(x, 3, 0, 2)

        inputs = ((torch.arange(20) / 10).to(torch.float32),)
        model = Model()
        expected = model(*inputs)
        onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=({0: "batch"},))
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-4)
        sess = self._check_with_ort(onx)
        for k in range(101):
            with self.subTest(k=k):
                inputs = (torch.tensor([(k - 1) / 49.0], dtype=torch.float32),)
                expected = model(*inputs)
                got = sess.run(None, {"x": inputs[0].detach().numpy()})
                self.assertEqualArray(expected, got[0])

    def test_aten_bincount(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.bincount(x, minlength=5)

        inputs = (torch.tensor([0, 1, 1, 3, 2, 1], dtype=torch.int64),)
        model = Model()
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=({0: "length"},))
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_bincount_default_minlength(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.bincount(x)

        inputs = (torch.tensor([2, 2, 2], dtype=torch.int64),)
        model = Model()
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=({0: "length"},))
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_bincount_empty_input(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.bincount(x, minlength=4)

        inputs = (torch.tensor([], dtype=torch.int64),)
        model = Model()
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=({0: "length"},))
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_histc_float_bigger(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.histc(x, 60, -10, 10)

        inputs = ((torch.arange(20) / 10).to(torch.float32),)
        model = Model()
        expected = model(*inputs)
        onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=({0: "batch"},))
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-4)

    @unittest.skip("won't fix: see https://github.com/pytorch/pytorch/issues/174668")
    def test_aten_histc_float16_rounding(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.histc(x, 20, -5, 5)

        keep = []
        hh = np.array(0.997, dtype=np.float16)
        for _ in range(20):
            keep.append(float(hh))
            hh = np.nextafter(hh, np.array(np.inf, dtype=np.float16), dtype=np.float16)

        inputs = [
            (torch.tensor(keep[::-1], dtype=torch.float16).reshape((-1, 10)),),
            (torch.tensor(keep, dtype=torch.float16).reshape((-1, 10)),),
            ((torch.tensor(keep[::-1], dtype=torch.float16) + 0.5).reshape((-1, 10)),),
            ((torch.tensor(keep, dtype=torch.float16) + 0.5).reshape((-1, 10)),),
            ((torch.tensor(keep[::-1], dtype=torch.float16) - 0.5).reshape((-1, 10)),),
            ((torch.tensor(keep, dtype=torch.float16) - 0.5).reshape((-1, 10)),),
            ((torch.tensor(keep[::-1], dtype=torch.float16) - 1).reshape((-1, 10)),),
            ((torch.tensor(keep, dtype=torch.float16) - 1).reshape((-1, 10)),),
        ]
        model = Model()
        onx = to_onnx(model, inputs[1], target_opset=21, dynamic_shapes=({0: "batch"},))
        sess = self._check_with_ort(onx)
        for i in range(len(inputs)):
            with self.subTest(i=i):
                expected = model(*inputs[i])
                got = sess.run(None, {"x": inputs[i][0].numpy()})
                diff = max_diff(expected, got[0])
                if diff["abs"] > 0:
                    ti = inputs[i][0].reshape((-1,))
                    for ind in range(inputs[i][0].numel()):
                        t = ti.clone()
                        t *= 0
                        t[ind] = ti[ind]
                        t[t == 0] = torch.nan
                        t = t.reshape(inputs[i][0].shape)
                        e = model(t)
                        g = sess.run(None, {"x": t.numpy()})
                        md = max_diff(e, g[0])
                        if md["abs"] > 0:
                            thres = (torch.arange(21) * (0.5) - 5).to(torch.float16)
                            e = e.to(torch.int)
                            g[0] = torch.from_numpy(g[0]).to(torch.int)
                            raise AssertionError(
                                f"{ind=}, issue with {ti[ind]=}, "
                                f"(as float {ti[ind].to(torch.float32)}) error={md}, "
                                f"\n---{e=}\n{g[0]=}\n{thres=}\n"
                                f"{_tune_thresholds_histc(thres, 20, -5, 5)}"
                            )
                self.assertEqualArray(expected, got[0])

    def test_aten_histc_float32_rounding(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.histc(x, 20, -5, 5)

        keep = []
        hh = np.array(0.999, dtype=np.float32)
        for _ in range(20):
            keep.append(float(hh))
            hh = np.nextafter(hh, np.array(np.inf, dtype=np.float32), dtype=np.float32)

        inputs = [
            (torch.tensor(keep[::-1], dtype=torch.float32).reshape((-1, 10)),),
            (torch.tensor(keep, dtype=torch.float32).reshape((-1, 10)),),
            ((torch.tensor(keep[::-1], dtype=torch.float32) + 0.5).reshape((-1, 10)),),
            ((torch.tensor(keep, dtype=torch.float32) + 0.5).reshape((-1, 10)),),
            ((torch.tensor(keep[::-1], dtype=torch.float32) - 0.5).reshape((-1, 10)),),
            ((torch.tensor(keep, dtype=torch.float32) - 0.5).reshape((-1, 10)),),
            ((torch.tensor(keep[::-1], dtype=torch.float32) - 1).reshape((-1, 10)),),
            ((torch.tensor(keep, dtype=torch.float32) - 1).reshape((-1, 10)),),
        ]
        model = Model()
        onx = to_onnx(model, inputs[1], target_opset=21, dynamic_shapes=({0: "batch"},))
        sess = self._check_with_ort(onx)
        for i in range(len(inputs)):
            with self.subTest(i=i):
                expected = model(*inputs[i])
                got = sess.run(None, {"x": inputs[i][0].numpy()})
                diff = max_diff(expected, got[0])
                if diff["abs"] > 0:
                    ti = inputs[i][0].reshape((-1,))
                    for ind in range(inputs[i][0].numel()):
                        t = ti.clone()
                        t *= 0
                        t[ind] = ti[ind]
                        t[t == 0] = torch.nan
                        t = t.reshape(inputs[i][0].shape)
                        e = model(t)
                        g = sess.run(None, {"x": t.numpy()})
                        md = max_diff(e, g[0])
                        if md["abs"] > 0:
                            thres = (torch.arange(21) * (0.5) - 5).to(torch.float32)
                            e = e.to(torch.int)
                            g[0] = torch.from_numpy(g[0]).to(torch.int)
                            raise AssertionError(
                                f"{ind=}, issue with {ti[ind]=}, "
                                f"(as float {ti[ind].to(torch.float32)}) error={md}, "
                                f"\n---{e=}\n{g[0]=}\n{thres=}"
                            )
                self.assertEqualArray(expected, got[0])

    def test_aten_histc_float16(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.histc(x, 3, 0, 2)

        inputs = ((torch.arange(20) / 10).to(torch.float16),)
        model = Model()
        expected = model(*inputs)
        onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=({0: "batch"},))
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-4)
        sess = self._check_with_ort(onx)
        for k in range(101):
            with self.subTest(k=k):
                inputs = (torch.tensor([(k - 1) / 49.0], dtype=torch.float16),)
                expected = model(*inputs)
                got = sess.run(None, {"x": inputs[0].detach().numpy()})
                self.assertEqualArray(expected, got[0])

    def test_aten_histc_float_00(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.histc(x, 3, 0, 0)

        inputs = ((torch.arange(20) / 10).to(torch.float32),)
        model = Model()
        expected = model(*inputs)
        onx = to_onnx(
            model,
            inputs,
            target_opset=21,
            dynamic_shapes=({0: "batch"},),
            export_options=ExportOptions(aten_as_function=set()),
            optimize=True,
        )
        self.dump_onnx("test_aten_histc_float_00.onnx", onx)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-4)
        sess = self._check_with_ort(onx)
        for k in range(101):
            with self.subTest(k=k):
                inputs = (torch.tensor([0, (k - 1) / 49.0, 2], dtype=torch.float32),)
                expected = model(*inputs)
                got = sess.run(None, {"x": inputs[0].detach().numpy()})
                self.assertEqualArray(expected, got[0])

    @unittest.skip("won't fix: histc not supported on ints")
    def test_aten_histc_int(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.histc(x, 3, 0, 2)

        inputs = ((torch.arange(20) / 10).to(torch.int64),)
        model = Model()
        expected = model(*inputs)
        onx = to_onnx(model, inputs, target_opset=21, dynamic_shapes=({0: "batch"},))
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-4)
        sess = self._check_with_ort(onx)
        for k in range(101):
            with self.subTest(k=k):
                inputs = (torch.tensor([(k - 1) / 49.0], dtype=torch.int64),)
                expected = model(*inputs)
                got = sess.run(None, {"x": inputs[0].detach().numpy()})
                self.assertEqualArray(expected, got[0])

    @requires_transformers("5.0")
    @skipif_ci_windows(
        "torch bfloat16 CPU grouped_mm crashes with an illegal instruction "
        "(0xc000001d) on the Windows CI runner"
    )
    def test_aten_grouped_mm_no_offset(self):
        import torch

        # Test with all model input dtypes: float16, float32, bfloat16.
        # The model always casts inputs to bfloat16 before calling grouped_mm
        # (PyTorch's grouped_mm only accepts bfloat16 in torch.export).
        # The converter upcasts bfloat16 to float32 for MatMul since ORT
        # does not support bfloat16 MatMul on CPU.
        # Cyclic integer inputs {1, 2, 3} are exactly representable in all
        # tested dtypes, produce distinct non-trivial outputs, and their dot
        # products (max K*9=576) are also exact — results are deterministic.
        G, M, N, K = 4, 16, 32, 64
        a_src = (torch.arange(G * M * K, dtype=torch.float32).reshape(G, M, K) % 3) + 1
        b_src = (torch.arange(G * N * K, dtype=torch.float32).reshape(G, N, K) % 3) + 1

        for dtype in (torch.float16, torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):

                def make_model():
                    class Model(torch.nn.Module):
                        def forward(self, a, b):
                            res = torch.nn.functional.grouped_mm(
                                a.to(torch.bfloat16), b.transpose(-2, -1).to(torch.bfloat16)
                            )
                            return res.to(torch.float32)

                    return Model()

                a, b = a_src.to(dtype), b_src.to(dtype)
                model = make_model()
                expected = model(a, b)
                ep = torch.export.export(model, (a, b))
                names = [str(n.target) for n in ep.graph.nodes]
                self.assertIn("aten._grouped_mm.default", names)
                onx = to_onnx(
                    model,
                    (a, b),
                    target_opset=21,
                    dynamic_shapes=({0: "G", 1: "M", 2: "K"}, {0: "G", 1: "N", 2: "K"}),
                )
                self.dump_onnx(f"test_aten_grouped_mm_no_offset_{dtype}.onnx", onx)
                if dtype != torch.bfloat16:
                    # ORT cannot execute models with bfloat16 inputs on CPU
                    self.assert_conversion_with_ort_on_cpu(onx, expected, (a, b), atol=1e-5)

    @skipif_ci_windows(
        "torch bfloat16 CPU grouped_mm crashes with an illegal instruction "
        "(0xc000001d) on the Windows CI runner"
    )
    def test_aten_grouped_mm_offsets(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, a, b):
                res = torch.nn.functional.grouped_mm(
                    a.to(torch.bfloat16),
                    b.T.to(torch.bfloat16),
                    offs=torch.tensor([1, 4], dtype=torch.int32),
                )
                torch._check(res.dtype == torch.bfloat16, lambda: f"{res.dtype=}")
                return res.to(torch.float32)

        M, N, K = 2, 2, 16
        a = torch.ones(M, K, device="cpu", dtype=torch.float32)
        b = torch.ones(N, K, device="cpu", dtype=torch.float32)
        model = Model()
        expected = model(a, b)
        ab, bb = a.to(torch.bfloat16), b.to(torch.bfloat16)
        acc = []
        last = 0
        for off in [1, 4]:
            acc.append(ab[:, last:off] @ bb[:, last:off].T)
            last = off
        acc = [t.unsqueeze(0) for t in acc]
        self.assertEqualArray(expected, torch.cat(acc, dim=0).to(torch.float32))
        ep = torch.export.export(model, (a, b))
        names = [str(n.target) for n in ep.graph.nodes]
        self.assertIn("aten._grouped_mm.default", names)
        onx = to_onnx(
            model, (a, b), target_opset=21, dynamic_shapes=({0: "M", 1: "K"}, {0: "N", 1: "K"})
        )
        self.dump_onnx("test_aten_grouped_mm_offsets.onnx", onx)
        self.assert_conversion_with_ort_on_cpu(onx, expected, (a, b), atol=1e-4)

    @skipif_ci_windows(
        "torch bfloat16 CPU grouped_mm crashes with an illegal instruction "
        "(0xc000001d) on the Windows CI runner"
    )
    def test_aten_grouped_mm_offsets_no_constant(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, a, b, offs):
                res = torch.nn.functional.grouped_mm(
                    a.to(torch.bfloat16), b.T.to(torch.bfloat16), offs=offs
                )
                torch._check(res.dtype == torch.bfloat16, lambda: f"{res.dtype=}")
                return res.to(torch.float32)

        M, N, K = 2, 2, 16
        a = torch.ones(M, K, device="cpu", dtype=torch.float32)
        b = torch.ones(N, K, device="cpu", dtype=torch.float32)
        offs = torch.tensor([1, 4, 6], dtype=torch.int32)
        model = Model()
        expected = model(a, b, offs)
        ab, bb = a.to(torch.bfloat16), b.to(torch.bfloat16)
        acc = []
        last = 0
        for off in offs:
            acc.append(ab[:, last:off] @ bb[:, last:off].T)
            last = off
        acc = [t.unsqueeze(0) for t in acc]
        self.assertEqualArray(expected, torch.cat(acc, dim=0).to(torch.float32))
        ep = torch.export.export(model, (a, b, offs))
        names = [str(n.target) for n in ep.graph.nodes]
        self.assertIn("aten._grouped_mm.default", names)
        for inline in (False, True):
            with self.subTest(inline=inline):
                onx = to_onnx(
                    model,
                    (a, b, offs),
                    target_opset=21,
                    dynamic_shapes=({0: "M", 1: "K"}, {0: "N", 1: "K"}, {0: "S"}),
                    inline=inline,
                )
                check_model(onx.proto)
                model_functions = [f for f in onx.functions if f.domain != "onnx.light.rewriting"]
                self.assertEqual(0 if inline else 1, len(model_functions))
                for f in onx.functions:
                    if f.domain == "onnx.light.rewriting":
                        self.assertTrue(f.name.startswith("PrepareInitializer"))
                nodes = onx.graph.node if inline else model_functions[0].node
                self.assertEqual(1, sum(n.op_type == "Scan" for n in nodes))
                if not inline:
                    function = model_functions[0]
                    self.assertEqual(
                        1,
                        sum(
                            (n.domain, n.op_type) == (function.domain, function.name)
                            for n in onx.graph.node
                        ),
                    )
                self.dump_onnx(
                    f"test_aten_grouped_mm_offsets_no_constant_inline_{inline}.onnx", onx
                )
                self.assert_conversion_with_ort_on_cpu(onx, expected, (a, b, offs), atol=1e-4)

    @skipif_ci_windows(
        "torch bfloat16 CPU grouped_mm crashes with an illegal instruction "
        "(0xc000001d) on the Windows CI runner"
    )
    def test_aten_grouped_mm_offsets_semi_constant(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, a, b, offs):
                res = torch.nn.functional.grouped_mm(
                    a.to(torch.bfloat16), b.T.to(torch.bfloat16), offs=offs
                )
                torch._check(res.dtype == torch.bfloat16, lambda: f"{res.dtype=}")
                return res.to(torch.float32)

        M, N, K = 2, 2, 16
        a = torch.ones(M, K, device="cpu", dtype=torch.float32)
        b = torch.ones(N, K, device="cpu", dtype=torch.float32)
        offs = torch.tensor([1, 4, 6], dtype=torch.int32)
        model = Model()
        expected = model(a, b, offs)
        ab, bb = a.to(torch.bfloat16), b.to(torch.bfloat16)
        acc = []
        last = 0
        for off in offs:
            acc.append(ab[:, last:off] @ bb[:, last:off].T)
            last = off
        acc = [t.unsqueeze(0) for t in acc]
        self.assertEqualArray(expected, torch.cat(acc, dim=0).to(torch.float32))
        ep = torch.export.export(model, (a, b, offs))
        names = [str(n.target) for n in ep.graph.nodes]
        self.assertIn("aten._grouped_mm.default", names)
        onx = to_onnx(
            model,
            (a, b, offs),
            target_opset=21,
            dynamic_shapes=({0: "M", 1: "K"}, {0: "N", 1: "K"}, {}),
        )
        self.dump_onnx("test_aten_grouped_mm_offsets_semi_constant.onnx", onx)
        check_model(onx.proto)
        self.assertEqual(
            [], [f.name for f in onx.functions if f.domain != "onnx.light.rewriting"]
        )
        for f in onx.functions:
            self.assertTrue(f.name.startswith("PrepareInitializer"))
        self.assertEqual(2, sum(n.op_type == "Split" for n in onx.graph.node))
        self.assertEqual(3, sum(n.op_type == "MatMul" for n in onx.graph.node))
        self.assertNotIn("Scan", [n.op_type for n in onx.graph.node])
        self.assert_conversion_with_ort_on_cpu(onx, expected, (a, b, offs), atol=1e-4)

    def test_aten_max_pool3d(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.max_pool3d(x, kernel_size=2, stride=1)

        model = Model()
        inputs = (torch.rand((2, 4, 6, 6, 6), dtype=torch.float32),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_avg_pool3d(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.avg_pool3d(x, kernel_size=2, stride=1)

        model = Model()
        inputs = (torch.rand((2, 4, 6, 6, 6), dtype=torch.float32),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_avg_pool2d_unbatched(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.avg_pool2d(x, 2, 2)

        x = torch.arange(192, dtype=torch.float32).reshape(3, 8, 8)
        model = Model()
        expected = model(x)
        onx = to_onnx(model, (x,), target_opset=18, optimize=False)
        dims = onx.graph.output[0].type.tensor_type.shape.dim
        self.assertEqual(tuple(expected.shape), tuple(d.dim_value for d in dims))
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x,))

    def test_aten_avg_pool2d_ceil_count_include_pad_opset18(self):
        # Regression test: with target_opset<19 and both ceil_mode and
        # count_include_pad enabled, ONNX AveragePool would include the extra
        # padding inserted by ceil_mode in the average, while PyTorch does not.
        import torch

        class Model(torch.nn.Module):
            def __init__(self, ceil_mode):
                super().__init__()
                self.ceil_mode = ceil_mode

            def forward(self, x):
                return torch.nn.functional.avg_pool2d(
                    x,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    ceil_mode=self.ceil_mode,
                    count_include_pad=True,
                )

        values = torch.arange(1, 17, dtype=torch.float32)
        for shape, ceil_mode in itertools.product(((1, 1, 4, 4), (1, 4, 4)), (False, True)):
            with self.subTest(shape=shape, ceil_mode=ceil_mode):
                x = values.reshape(shape)
                model = Model(ceil_mode=ceil_mode).eval()
                expected = model(x)
                onx = to_onnx(model, (x,), target_opset=18)
                self.assert_conversion_with_ort_on_cpu(onx, expected, (x,), atol=1e-5)

    def test_aten_addmm(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, bias, x, weight):
                return torch.addmm(bias, x, weight)

        model = Model()
        inputs = (
            torch.rand((4,), dtype=torch.float32),
            torch.rand((3, 5), dtype=torch.float32),
            torch.rand((5, 4), dtype=torch.float32),
        )
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_all_dim(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.all(x, dim=1)

        model = Model()
        inputs = (torch.tensor([[True, False, True], [True, True, True]]),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_or(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x | y

        model = Model()
        inputs = (
            torch.tensor([True, False, True, False]),
            torch.tensor([True, True, False, False]),
        )
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_any(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.any(x)

        model = Model()
        inputs = (torch.tensor([False, True, False]),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_any_dim(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.any(x, dim=1)

        model = Model()
        inputs = (torch.tensor([[False, True], [False, False]]),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_any_dim_numeric(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.any(x, dim=0)

        model = Model()
        for values in ([0.5], [-1.0, 0.0], [0.0, 0.0]):
            with self.subTest(values=values):
                inputs = (torch.tensor(values),)
                expected = model(*inputs)
                onx = to_onnx(model, inputs, target_opset=18, optimize=False)
                self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_argmax(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.argmax(x, dim=1)

        model = Model()
        inputs = (torch.rand((3, 5), dtype=torch.float32),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_argmin(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.argmin(x, dim=1)

        model = Model()
        inputs = (torch.rand((3, 5), dtype=torch.float32),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    def test_aten_arg_reductions_shape(self):
        import torch
        from onnx_light.onnx import TensorProto
        from yobx.torch.interpreter._aten_functions import aten_argmax, aten_argmin
        from yobx.torch.interpreter.graph_builder import TorchOnnxLightGraphBuilder

        x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        for lower, reference in ((aten_argmax, torch.argmax), (aten_argmin, torch.argmin)):
            for dim in (None, 1, -1):
                for keepdim in (False, True):
                    with self.subTest(operator=lower.__name__, dim=dim, keepdim=keepdim):
                        builder = TorchOnnxLightGraphBuilder(18)
                        builder.make_tensor_input("X", TensorProto.FLOAT, tuple(x.shape))
                        result = lower(builder, None, ["Y"], "X", dim, keepdim)
                        expected = reference(x, dim=dim, keepdim=keepdim)
                        self.assertEqual(builder.get_shape(result), tuple(expected.shape))
                        builder.make_tensor_output(result)
                        self.assert_conversion_with_ort_on_cpu(
                            builder.to_onnx(optimize=False), expected, (x,)
                        )

    def test_aten_asin(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.asin(x)

        model = Model()
        inputs = (torch.rand((3, 4), dtype=torch.float32) * 0.9,)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_asinh(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.asinh(x)

        model = Model()
        inputs = (torch.rand((3, 4), dtype=torch.float32),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_atan(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.atan(x)

        model = Model()
        inputs = (torch.rand((3, 4), dtype=torch.float32),)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_atanh(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.atanh(x)

        model = Model()
        inputs = (torch.rand((3, 4), dtype=torch.float32) * 0.9,)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_atan2(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, y, x):
                return torch.atan2(y, x)

        model = Model()
        # Values covering all four quadrants, x == 0, and y == 0.
        y = torch.tensor([-1.0, 0.0, 1.0, 0.0, 1.0, -1.0, 0.0])
        x = torch.tensor([0.0, -1.0, 0.0, 1.0, 1.0, -1.0, 0.0])
        inputs = (y, x)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_div_tensor_mode_trunc_float(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return torch.div(x, y, rounding_mode="trunc")

        model = Model()
        x = torch.tensor([-7.0, -7.0, 7.0, 7.0])
        y = torch.tensor([2.0, -2.0, 2.0, -2.0])
        expected = model(x, y)
        onx = to_onnx(model, (x, y), target_opset=21)
        self.dump_onnx("test_aten_div_tensor_mode_trunc_float.onnx", onx)
        self.assert_conversion_with_ort_on_cpu(onx, (expected,), (x, y))

    def test_aten_div_tensor_mode_trunc_int(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return torch.div(x, y, rounding_mode="trunc")

        model = Model()
        x = torch.tensor([-7, -7, 7, 7], dtype=torch.int64)
        y = torch.tensor([2, -2, 2, -2], dtype=torch.int64)
        expected = model(x, y)
        onx = to_onnx(model, (x, y), target_opset=21)
        self.dump_onnx("test_aten_div_tensor_mode_trunc_int.onnx", onx)
        self.assert_conversion_with_ort_on_cpu(onx, (expected,), (x, y))

    @skipif_ci_windows("not working on windows")
    def test_aten_pixel_unshuffle(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.pixel_unshuffle(x, 2)

        model = Model()
        # Input: (N, C, H*r, W*r) → Output: (N, C*r^2, H, W)
        x = torch.tensor(
            [[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]], dtype=torch.float32
        )
        inputs = (x,)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        op_types = [n.op_type for n in onx.graph.node]
        self.assertIn("Transpose", op_types)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    @skipif_ci_windows("not working on windows")
    def test_aten_pixel_shuffle(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.pixel_shuffle(x, 2)

        model = Model()
        # Input: (N, C*r^2, H, W) → Output: (N, C, H*r, W*r)
        x = torch.arange(1, 1 + 8, dtype=torch.float32).reshape(1, 8, 1, 1)
        inputs = (x,)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        op_types = [n.op_type for n in onx.graph.node]
        self.assertIn("DepthToSpace", op_types)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)

    @skipif_ci_windows("not working on windows")
    def test_aten_pixel_unshuffle_multichannel(self):
        """Verifies pixel_unshuffle matches PyTorch for C>1.

        Regression for https://github.com/pytorch/pytorch/issues/186080 which
        reported wrong output ordering when exporting PixelUnshuffle with
        ``dynamo=True``.  The yobx converter uses Reshape/Transpose/Reshape
        directly, bypassing the dynamo path and matching PyTorch's channel
        ordering.
        """
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.pixel_unshuffle(x, 2)

        model = Model()
        # C=2, r=2: input (1, 2, 4, 4) → output (1, 8, 2, 2)
        x = torch.arange(1, 1 + 2 * 4 * 4, dtype=torch.float32).reshape(1, 2, 4, 4)
        inputs = (x,)
        expected = model(*torch_deepcopy(inputs))
        onx = to_onnx(model, inputs, target_opset=21)
        op_types = [n.op_type for n in onx.graph.node]
        self.assertIn("Transpose", op_types)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
