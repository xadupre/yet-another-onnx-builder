"""Tests that verify CustomTracer works for aten ops through to_onnx(..., tracing=True)."""

import unittest
import torch
from yobx.ext_test_case import ExtTestCase, requires_torch
from yobx.torch.torch_helper import torch_deepcopy
from yobx.torch import ExportOptions
from yobx.torch.interpreter import to_onnx


@requires_torch("2.0")
class TestOnnxExportAtenTracing(ExtTestCase):
    """Tests that aten ops are exported correctly when tracing=True."""

    def _to_onnx_tracing(self, model, inputs, dynamic_shapes=None):
        """Exports *model* with the tracing path and returns the ONNX proto."""
        return to_onnx(
            model,
            inputs,
            target_opset=21,
            export_options=ExportOptions(tracing=True),
            dynamic_shapes=dynamic_shapes,
        )

    def test_aten_setitem_full_slice(self):
        class Model(torch.nn.Module):
            def forward(self, x, values):
                x = x.clone()
                x[:] = values
                return x

        model = Model()
        x = torch.arange(4, dtype=torch.float32)
        names = ["input_0", "input_1"]
        for tracing, values in self.subloop(
            (False, True), (torch.tensor([9.0, 8.0, 7.0, 6.0]), torch.tensor([9.0]))
        ):
            inputs = (x, values)
            onx = to_onnx(
                model,
                inputs,
                input_names=names,
                target_opset=18,
                optimize=False,
                export_options=ExportOptions(tracing="tracing") if tracing else None,
            )
            outputs = onx.proto.graph.output
            self.assertEqual(len(outputs), 1)
            self.assertEqual(
                tuple(d.dim_value for d in outputs[0].type.tensor_type.shape.dim), x.shape
            )
            runtime_inputs = tuple(inputs[names.index(i.name)] for i in onx.proto.graph.input)
            self.assert_conversion_with_ort_on_cpu(onx, (model(*inputs),), runtime_inputs)

    def test_aten_setitem_explicit_unit_step(self):
        class Model(torch.nn.Module):
            def forward(self, x, values):
                x = x.clone()
                x[:, 0:1:1] = values
                return x

        model = Model()
        inputs = (
            torch.arange(6, dtype=torch.float32).reshape(2, 3),
            torch.tensor([[9.0], [8.0]]),
        )
        expected = model(*inputs)
        for tracing in (False, True):
            with self.subTest(tracing=tracing):
                onx = to_onnx(
                    model,
                    inputs,
                    target_opset=18,
                    optimize=False,
                    export_options=ExportOptions(tracing=True) if tracing else None,
                )
                self.assert_conversion_with_ort_on_cpu(onx, (expected,), inputs)

    def test_aten_setitem_prefix_broadcast(self):
        class Model(torch.nn.Module):
            def forward(self, x, values):
                x = x.clone()
                x[:2] = values
                return x

        model = Model()
        x = torch.arange(4, dtype=torch.float32)
        for tracing in (None, "tracing"):
            for values in (torch.tensor([9.0]), torch.tensor([9.0, 8.0])):
                with self.subTest(tracing=tracing, value_shape=values.shape):
                    inputs = (x, values)
                    onx = to_onnx(
                        model,
                        inputs,
                        target_opset=18,
                        optimize=False,
                        export_options=ExportOptions(tracing=tracing) if tracing else None,
                    )
                    dims = onx.proto.graph.output[0].type.tensor_type.shape.dim
                    self.assertEqual(tuple(d.dim_value for d in dims), tuple(x.shape))
                    self.assert_conversion_with_ort_on_cpu(onx, (model(*inputs),), inputs)

    def test_aten_setitem_slice_overwrite_nonfinite(self):
        class Model(torch.nn.Module):
            def forward(self, x, values):
                x = x.clone()
                x[:, :1] = values
                return x

        model = Model()
        x = torch.tensor(
            [
                [float("nan"), 1.0, float("inf")],
                [float("inf"), float("nan"), 5.0],
                [-float("inf"), 7.0, -float("inf")],
            ]
        )
        inputs = (x, torch.tensor([[9.0], [8.0], [7.0]]))
        onx = to_onnx(model, inputs, target_opset=18, optimize=False)
        self.assert_conversion_with_ort_on_cpu(onx, (model(*inputs),), inputs)

    def test_aten_setitem_mask_values(self):
        class Model(torch.nn.Module):
            def forward(self, x, mask, values):
                x = x.clone()
                x[mask] = values
                return x

        model = Model()
        x = torch.arange(4, dtype=torch.float32)
        mask = torch.tensor([True, False, True, False])
        values = torch.tensor([9.0, 8.0])
        for tracing in (False, True):
            with self.subTest(tracing=tracing):
                inputs = (x, mask, values)
                onx = to_onnx(
                    model,
                    inputs,
                    target_opset=18,
                    optimize=False,
                    export_options=ExportOptions(tracing="tracing") if tracing else None,
                )
                output_shape = onx.proto.graph.output[0].type.tensor_type.shape
                self.assertEqual(len(output_shape.dim), x.ndim)
                self.assertEqual(output_shape.dim[0].dim_value, x.shape[0])
                for runtime_mask in (mask, ~mask):
                    runtime_inputs = (x, runtime_mask, values)
                    self.assert_conversion_with_ort_on_cpu(
                        onx, (model(*runtime_inputs),), runtime_inputs
                    )

        for inputs in (
            (x.reshape(2, 2), mask.reshape(2, 2), values),
            (x.reshape(2, 2), torch.tensor([False, True]), values),
            (
                torch.arange(6, dtype=x.dtype).reshape(3, 2),
                torch.tensor([True, False, True]),
                values.reshape(2, 1),
            ),
            (x, mask, values.unsqueeze(0)),
            (x, torch.zeros_like(mask), values[:0]),
            (x, mask, values[0]),
        ):
            with self.subTest(shapes=[t.shape for t in inputs]):
                onx = to_onnx(
                    model,
                    inputs,
                    target_opset=18,
                    optimize=False,
                    export_options=ExportOptions(tracing="tracing"),
                )
                self.assert_conversion_with_ort_on_cpu(onx, (model(*inputs),), inputs)

    # ------------------------------------------------------------------
    # Basic arithmetic ops
    # ------------------------------------------------------------------

    def test_aten_add_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        model = Model()
        inputs = (torch.rand(3, 4), torch.rand(3, 4))
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_sub_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x - y

        model = Model()
        inputs = (torch.rand(3, 4), torch.rand(3, 4))
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_mul_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x * y

        model = Model()
        inputs = (torch.rand(3, 4), torch.rand(3, 4))
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_div_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x / y

        model = Model()
        inputs = (torch.rand(3, 4) + 0.5, torch.rand(3, 4) + 0.5)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_add_scalar_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 3.0

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_mul_scalar_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x * 2.5

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_addcmul_method_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y, z):
                return x.addcmul(y, z, value=0.25)

        model = Model()
        inputs = (torch.rand(3, 4), torch.rand(3, 4), torch.rand(3, 4))
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_addcmul_inplace_method_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y, z):
                xc = x.clone()
                xc.addcmul_(y, z, value=0.25)
                return xc

        model = Model()
        inputs = (torch.rand(3, 4), torch.rand(3, 4), torch.rand(3, 4))
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    # ------------------------------------------------------------------
    # Unary ops
    # ------------------------------------------------------------------

    def test_aten_abs_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.abs(x)

        model = Model()
        inputs = (torch.rand(3, 4) - 0.5,)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_neg_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return -x

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_relu_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.relu(x)

        model = Model()
        inputs = (torch.rand(3, 4) - 0.5,)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_exp_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.exp(x)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_log_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.log(x)

        model = Model()
        inputs = (torch.rand(3, 4) + 0.5,)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_sqrt_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.sqrt(x)

        model = Model()
        inputs = (torch.rand(3, 4) + 0.1,)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_sin_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.sin(x)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_cos_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.cos(x)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_tanh_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.tanh(x)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_sigmoid_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.sigmoid(x)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    # ------------------------------------------------------------------
    # Reduction ops
    # ------------------------------------------------------------------

    def test_aten_sum_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.sum()

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_sum_dim_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.sum(dim=1, keepdim=True)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_mean_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.mean()

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_bincount_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.bincount(x, minlength=7)

        model = Model()
        inputs = (torch.tensor([0, 1, 1, 3, 2, 1], dtype=torch.int64),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=0)

    def test_aten_bincount_default_minlength_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.bincount(x)

        model = Model()
        inputs = (torch.tensor([2, 2, 2], dtype=torch.int64),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=0)

    def test_aten_bincount_empty_input_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.bincount(x, minlength=4)

        model = Model()
        inputs = (torch.tensor([], dtype=torch.int64),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=0)

    def test_aten_mean_dim_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.mean(dim=0)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_max_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.max()

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_min_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.min()

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_max_dim_keepdim_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                top_probs, top = x.max(1, keepdim=True)
                return top_probs, top

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        op_types = {n.op_type for n in onx.graph.node}
        self.assertNotIn("ReduceMax", op_types)
        self.assertNotIn("ArgMax", op_types)
        self.assertIn("TopK", op_types)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_max_dim_no_keepdim_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                top_probs, top = x.max(1)
                return top_probs, top

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        op_types = {n.op_type for n in onx.graph.node}
        self.assertNotIn("ReduceMax", op_types)
        self.assertNotIn("ArgMax", op_types)
        self.assertIn("TopK", op_types)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_min_dim_keepdim_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                bot_probs, bot = x.min(1, keepdim=True)
                return bot_probs, bot

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        op_types = {n.op_type for n in onx.graph.node}
        self.assertNotIn("ReduceMin", op_types)
        self.assertNotIn("ArgMin", op_types)
        self.assertIn("TopK", op_types)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_topk_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                top_probs, top = x.topk(1, dim=1)
                return top_probs, top

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        op_types = {n.op_type for n in onx.graph.node}
        self.assertNotIn("ReduceMax", op_types)
        self.assertIn("TopK", op_types)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    # ------------------------------------------------------------------
    # Matrix / linear algebra ops
    # ------------------------------------------------------------------

    def test_aten_matmul_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return torch.matmul(x, y)

        model = Model()
        inputs = (torch.rand(3, 5), torch.rand(5, 4))
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_mm_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return torch.mm(x, y)

        model = Model()
        inputs = (torch.rand(3, 5), torch.rand(5, 4))
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_bmm_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return torch.bmm(x, y)

        model = Model()
        inputs = (torch.rand(2, 3, 5), torch.rand(2, 5, 4))
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_linear_tracing(self):
        """Tests that nn.Linear (addmm internally) works via tracing."""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(5, 3, bias=True)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        model.eval()
        inputs = (torch.rand(4, 5),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_linear_no_bias_tracing(self):
        """Tests that nn.Linear without bias works via tracing."""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(5, 3, bias=False)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        model.eval()
        inputs = (torch.rand(4, 5),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    # ------------------------------------------------------------------
    # Shape / layout ops
    # ------------------------------------------------------------------

    def test_aten_reshape_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.reshape(2, 6)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_transpose_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.transpose(0, 1)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_permute_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.permute(0, 2, 1)

        model = Model()
        inputs = (torch.rand(2, 3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_squeeze_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.squeeze(0)

        model = Model()
        inputs = (torch.rand(1, 3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_unsqueeze_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.unsqueeze(0)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_flatten_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.flatten()

        model = Model()
        inputs = (torch.rand(2, 3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_cat_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return torch.cat([x, y], dim=0)

        model = Model()
        inputs = (torch.rand(2, 4), torch.rand(3, 4))
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    # ------------------------------------------------------------------
    # Comparison / selection ops
    # ------------------------------------------------------------------

    def test_aten_clamp_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.clamp(x, min=0.2, max=0.8)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_where_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, cond, x, y):
                return torch.where(cond, x, y)

        model = Model()
        cond = torch.tensor([[True, False, True, False], [False, True, False, True]])
        x = torch.rand(2, 4)
        y = torch.rand(2, 4)
        inputs = (cond, x, y)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    # ------------------------------------------------------------------
    # Misc ops
    # ------------------------------------------------------------------

    def test_aten_clone_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.clone()

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_cast_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.to(torch.float64)

        model = Model()
        inputs = (torch.rand(3, 4).to(torch.float32),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-6)

    def test_aten_pow_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.pow(x, 2.0)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_softmax_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.softmax(dim=-1)

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_layer_norm_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.layer_norm(x, [x.shape[-1]])

        model = Model()
        inputs = (torch.rand(2, 3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=2e-4)

    def test_aten_split_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                parts = torch.split(x, 2, dim=1)
                return parts[0] + parts[1]

        model = Model()
        inputs = (torch.rand(3, 4),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    def test_aten_stack_tracing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return torch.stack([x, y], dim=0)

        model = Model()
        inputs = (torch.rand(3, 4), torch.rand(3, 4))
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)

    # ------------------------------------------------------------------
    # Composite model: verify tracing handles multiple ops in sequence
    # ------------------------------------------------------------------

    def test_multi_op_model_tracing(self):
        """Tests a model that combines several aten ops via tracing."""

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.rand(4, 5))
                self.bias = torch.nn.Parameter(torch.rand(4))

            def forward(self, x):
                y = torch.relu(x @ self.weight.t() + self.bias)
                return y / y.sum(dim=-1, keepdim=True)

        model = Model()
        model.eval()
        inputs = (torch.rand(2, 5),)
        expected = model(*torch_deepcopy(inputs))
        onx = self._to_onnx_tracing(model, inputs)
        self.assert_conversion_with_ort_on_cpu(onx, expected, inputs, atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
