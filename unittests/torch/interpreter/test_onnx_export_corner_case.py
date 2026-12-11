import contextlib
import itertools
import os
import unittest
import warnings
from io import StringIO
from yobx._onnx_shim import onnx
from onnx_light.onnx.reference import ReferenceEvaluator
from yobx.ext_test_case import (
    requires_onnxruntime,
    ExtTestCase,
    has_onnxruntime,
    ignore_warnings,
    skipif_ci_windows,
    requires_cuda,
    requires_onnx_light,
    requires_onnxscript,
    requires_torch,
    hide_stdout,
)
from yobx.builder.onnxlight import OnnxLightOptimizationOptions as OptimizationOptions
from yobx.torch import ExportOptions
from yobx.torch.interpreter import to_onnx, Dispatcher, check_model_weights
from yobx.helpers.onnx_helper import pretty_onnx


def return_module_cls_conv():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import torch
        from torch import nn

    class MyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 128, 5)

        def forward(self, x):
            return self.conv1(x).abs()

    input_tensor = torch.rand((1, 1, 128, 128), dtype=torch.float32)
    return MyModel(), input_tensor


def return_module_cls_relu():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import torch
        from torch import nn

    class MyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 128, 5)

        def forward(self, x):
            return torch.relu(self.conv1(x))

    input_tensor = torch.rand((1, 1, 128, 128), dtype=torch.float32)
    return MyModel(), input_tensor


def return_module_cls_pool():
    import torch
    from torch import nn
    import torch.nn.functional as F

    class MyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 16, 5)
            self.conv2 = nn.Conv2d(16, 16, 5)
            self.fc1 = nn.Linear(13456, 8)
            self.fc2 = nn.Linear(8, 8)
            self.fc3 = nn.Linear(8, 10)

        def forward(self, x):
            x = F.max_pool2d(F.relu(self.conv1(x)), (2, 2))
            x = F.max_pool2d(F.relu(self.conv2(x)), 2)
            x = torch.flatten(x, 1)
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = self.fc3(x)
            return x

    input_tensor = torch.rand((1, 1, 128, 128), dtype=torch.float32)
    return MyModel(), input_tensor


def export_utils(
    prefix,
    model,
    *args,
    remove_unused=False,
    constant_folding=True,
    verbose=0,
    rename_input=True,
    expected_weights=None,
):
    import torch

    names = []
    name = f"{prefix}_script.onnx"
    if os.path.exists(name):
        os.remove(name)
    torch.onnx.export(model, *args, name, input_names=["input"])
    names.append(name)

    name = f"{prefix}_simple.onnx"
    if os.path.exists(name):
        os.remove(name)

    onx = to_onnx(
        model,
        tuple(args),
        target_opset=21,
        input_names=["input"] if rename_input else None,
        options=OptimizationOptions(
            remove_unused=remove_unused,
            constant_folding=constant_folding,
            verbose=verbose,
            patterns=None,
        ),
        verbose=verbose,
    )
    if expected_weights is not None:
        assert len(onx.graph.initializer) == expected_weights, (
            f"The model has {len(onx.graph.initializer)} initializers, "
            f"expecting {expected_weights}, inputs are "
            f"{[_.name for _ in onx.graph.input]}, "
            f"op_type are {[n.op_type for n in onx.graph.node]}"
        )
    with open(name, "wb") as f:
        f.write(onx.SerializeToString())
    names.append(name)
    return names


class TestOnnxExportCornerCase(ExtTestCase):
    def check_export_shape_edge_case(self, model, x, optimize=False, **kwargs):
        import torch
        from onnxruntime import InferenceSession, SessionOptions

        expected, _ = torch.utils._pytree.tree_flatten(model(x))
        proto = to_onnx(
            model, (x,), input_names=["x"], target_opset=18, optimize=optimize, **kwargs
        )
        self.assertEqual(len(proto.graph.output), len(expected))
        for output, reference in zip(proto.graph.output, expected):
            tensor_type = output.type.tensor_type
            self.assertTrue(tensor_type.HasField("shape"))
            self.assertEqual(len(tensor_type.shape.dim), reference.ndim)
            for dim, size in zip(tensor_type.shape.dim, reference.shape):
                if dim.HasField("dim_value"):
                    self.assertEqual(dim.dim_value, size)
        options = SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = InferenceSession(
            proto.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        actual = session.run(None, {i.name: x.numpy() for i in session.get_inputs()})
        self.assertEqual(len(actual), len(expected))
        for reference, result in zip(expected, actual):
            self.assertEqualArray(reference.numpy(), result)

    @requires_onnxruntime()
    def test_unbind_singleton(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.unbind(x, dim=0)

        self.check_export_shape_edge_case(Model(), torch.arange(3, dtype=torch.float32)[None])

    @requires_onnxruntime()
    def test_unflatten_literal_zero(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.unflatten(1, [1, 0])

        for shape, optimize in itertools.product(((2, 0), (2, 0, 3)), (False, True)):
            with self.subTest(shape=shape, optimize=optimize):
                self.check_export_shape_edge_case(Model(), torch.empty(shape), optimize=optimize)

    @requires_onnxruntime()
    def test_unflatten_symbolic_first_axis_tracing(self):
        import torch

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.unflatten.int(x, 0, [2, 3])

        self.check_export_shape_edge_case(
            Model(),
            torch.arange(24, dtype=torch.float32).reshape(6, 4),
            dynamic_shapes=({0: "rows"},),
            export_options=ExportOptions(tracing=True),
        )

    @requires_onnxruntime()
    def test_unfold_edge_cases(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self, dimension, size, step):
                super().__init__()
                self.dimension = dimension
                self.size = size
                self.step = step

            def forward(self, x):
                return x.unfold(self.dimension, self.size, self.step)

        for x, dimension, size, step in (
            (torch.arange(8, dtype=torch.float32).reshape(2, 4), -1, 2, 1),
            (torch.arange(3, dtype=torch.float32), 0, 0, 1),
            (torch.empty(0), 0, 0, 1),
            (torch.tensor(7.0), 0, 1, 1),
            (torch.tensor(7.0), -1, 0, 1),
        ):
            with self.subTest(shape=x.shape, dimension=dimension, size=size, step=step):
                self.check_export_shape_edge_case(Model(dimension, size, step), x)

    @requires_onnxruntime()
    def test_arange_float16(self):
        import torch
        from onnxruntime import InferenceSession

        class Model(torch.nn.Module):
            def forward(self):
                return torch.arange(0, 5, 1, dtype=torch.float16)

        model = Model()
        expected = model().numpy()
        proto = to_onnx(model, (), target_opset=18, optimize=False)
        tensor_type = proto.graph.output[0].type.tensor_type
        self.assertEqual(tensor_type.elem_type, onnx.TensorProto.FLOAT16)
        self.assertTrue(tensor_type.HasField("shape"))
        self.assertEqual(len(tensor_type.shape.dim), expected.ndim)
        if tensor_type.shape.dim[0].HasField("dim_value"):
            self.assertEqual(tensor_type.shape.dim[0].dim_value, expected.size)
        session = InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
        (actual,) = session.run(None, {})
        self.assertEqualArray(expected, actual)

    @requires_onnxruntime()
    def test_prims_broadcast_in_dim_scalar(self):
        import torch
        from onnxruntime import InferenceSession

        class Model(torch.nn.Module):
            def __init__(self, shape):
                super().__init__()
                self.shape = shape

            def forward(self, x):
                return torch.ops.prims.broadcast_in_dim.default(x, self.shape, [])

        x = torch.tensor(3.0)
        for shape in ([2, 3], []):
            with self.subTest(shape=shape):
                model = Model(shape)
                expected = model(x).numpy()
                proto = to_onnx(model, (x,), input_names=["x"], target_opset=18, optimize=False)
                tensor_type = proto.graph.output[0].type.tensor_type
                self.assertTrue(tensor_type.HasField("shape"))
                self.assertEqual(
                    [dim.dim_value for dim in tensor_type.shape.dim], list(expected.shape)
                )
                session = InferenceSession(
                    proto.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                (actual,) = session.run(None, {"x": x.numpy()})
                self.assertEqualArray(expected, actual)

    def test_export_options(self):
        for k in ExportOptions._allowed:
            st = ExportOptions(strategy=k)
            s = repr(st)
            self.assertIn("ExportOptions(", s)

    def check_model_ort(self, name):
        if not has_onnxruntime():
            return
        from onnxruntime import InferenceSession

        if isinstance(name, str):
            try:
                InferenceSession(name, providers=["CPUExecutionProvider"])
            except Exception as e:
                from yobx._onnx_shim import onnx

                raise AssertionError(
                    f"onnxruntime cannot load the model "
                    f"due to {e}\n{pretty_onnx(onnx.load(name))}"
                )
            return
        try:
            InferenceSession(name.SerializeToString(), providers=["CPUExecutionProvider"])
        except Exception as e:
            raise AssertionError(
                f"onnxruntime cannot load the modeldue to {e}\n{pretty_onnx(name)}"
            )

    @skipif_ci_windows("torch dynamo not supported on windows")
    @ignore_warnings((UserWarning, DeprecationWarning))
    @requires_torch("2.12")
    @requires_onnxscript()
    def test_simple_export_conv_rename(self):
        model, input_tensor = return_module_cls_conv()
        names = export_utils(
            "test_simple_export_conv_rename", model, input_tensor, expected_weights=2
        )
        x = input_tensor.numpy()
        results = []
        for name in names:
            with self.subTest(name=name):
                ref = ReferenceEvaluator(name)
                results.append(ref.run(None, {"input": x})[0])
                self.check_model_ort(name)
        if len(names) == len(results):
            self.assertEqualArray(results[0], results[1])

    @skipif_ci_windows("torch dynamo not supported on windows")
    @ignore_warnings((UserWarning, DeprecationWarning))
    @requires_torch("2.12")
    @requires_onnxscript()
    def test_simple_export_conv_norename(self):
        model, input_tensor = return_module_cls_conv()
        names = export_utils(
            "test_simple_export_conv_norename",
            model,
            input_tensor,
            rename_input=False,
            expected_weights=2,
            verbose=0,
        )
        x = input_tensor.numpy()
        results = []
        for name in names:
            with self.subTest(name=name):
                ref = ReferenceEvaluator(name)
                input_name = ref.input_names[0]
                results.append(ref.run(None, {input_name: x})[0])
                self.check_model_ort(name)
        if len(names) == len(results):
            self.assertEqualArray(results[0], results[1])

    @skipif_ci_windows("torch dynamo not supported on windows")
    @ignore_warnings((UserWarning, DeprecationWarning))
    @requires_torch("2.12")
    @requires_onnxscript()
    @hide_stdout()
    def test_simple_export_relu(self):
        model, input_tensor = return_module_cls_relu()
        names = export_utils("test_simple_export_relu", model, input_tensor)
        x = input_tensor.numpy()
        results = []
        for name in names:
            ref = ReferenceEvaluator(name)
            results.append(ref.run(None, {"input": x})[0])
            self.check_model_ort(name)
        self.assertEqualArray(results[0], results[1])

    @skipif_ci_windows("torch dynamo not supported on windows")
    @ignore_warnings((UserWarning, DeprecationWarning))
    @requires_torch("2.13")
    def test_simple_export_remainder_scalar_tensor_padding_147973(self):
        import torch

        class Mod(torch.nn.Module):
            def forward(self, x, window_size):
                _, height, width, _ = x.shape
                pad_h = (window_size - height % window_size) % window_size
                pad_w = (window_size - width % window_size) % window_size
                pad_h_ = pad_h.item()
                pad_w_ = pad_w.item()
                torch._check_is_size(pad_h_)
                torch._check_is_size(pad_w_)
                return torch.nn.functional.pad(x, (0, 0, 0, pad_w_, 0, pad_h_))

        model = Mod()
        x = torch.rand(1, 200, 204, 3)
        window_size = torch.tensor(8)
        expected = model(x, window_size)
        onx = to_onnx(model, (x, window_size), target_opset=21)
        self.assert_conversion_with_ort_on_cpu(onx, expected, (x, window_size))

    @skipif_ci_windows("torch dynamo not supported on windows")
    @ignore_warnings((UserWarning, DeprecationWarning))
    @requires_torch("2.12")
    @requires_onnxscript()
    @requires_onnxruntime()
    def test_simple_export_pool(self):
        from onnxruntime import InferenceSession

        model, input_tensor = return_module_cls_pool()
        names = export_utils("test_simple_export_pool", model, input_tensor)
        x = input_tensor.numpy()
        results = []
        for name in names:
            ref = InferenceSession(name, providers=["CPUExecutionProvider"])
            results.append(ref.run(None, {"input": x})[0])
        self.assertEqualArray(results[0], results[1])

    @skipif_ci_windows("torch dynamo not supported on windows")
    @ignore_warnings((UserWarning, DeprecationWarning))
    @requires_cuda()
    @requires_torch("2.13")
    @requires_onnxscript()
    @hide_stdout()
    @requires_onnxruntime()
    def test_simple_export_pool_bfloat16(self):
        import torch
        from onnxruntime import InferenceSession
        from yobx.reference._inference_session_torch import InferenceSessionForTorch

        class Neuron(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x + torch.transpose(x, 1, 0)

        model, input_tensor = Neuron(), torch.rand(4, 4)
        model = model.to(torch.bfloat16)
        input_tensor = input_tensor.to(torch.bfloat16)
        expected = model(input_tensor)
        names = export_utils("test_simple_export_pool_bfloat16", model, input_tensor)
        results = []
        for name in names:
            sess = InferenceSession(name, providers=["CUDAExecutionProvider"])
            ref = InferenceSessionForTorch(sess)
            results.append(ref.run(None, {"input": input_tensor})[0])

        def move_to(obj):
            if hasattr(obj, "to_dlpack"):
                from torch._C import _from_dlpack

                return _from_dlpack(obj.to_dlpack()).to("cpu")
            return torch.Tensor(obj.numpy()).to("cpu")

        self.assertEqualArray(expected, move_to(results[0]))
        self.assertEqualArray(expected, move_to(results[1]))

    @requires_onnxruntime()
    @skipif_ci_windows("torch dynamo not supported on windows")
    @ignore_warnings((UserWarning, DeprecationWarning))
    @requires_torch("2.12")
    @requires_onnx_light("0.1.31", "xadupre/onnx-light#5174")
    def test_remove_unused_nodes(self):
        model, input_tensor = return_module_cls_pool()
        onx1 = to_onnx(
            model,
            (input_tensor,),
            target_opset=21,
            input_names=["input"],
            options=OptimizationOptions(remove_unused=False, patterns=None),
        )
        onx2 = to_onnx(
            model,
            (input_tensor,),
            target_opset=21,
            input_names=["input"],
            options=OptimizationOptions(remove_unused=True),
        )
        self.assertGreater(len(onx1.graph.node), len(onx2.graph.node))
        p1 = [n for n in onx1.graph.node if n.op_type == "Identity"]
        p2 = [n for n in onx2.graph.node if n.op_type == "Identity"]
        self.assertEqual(len(p1), 0)
        self.assertEqual(len(p2), 0)

        sub1 = [n for n in onx1.graph.node if n.op_type == "Sub"]
        sub2 = [n for n in onx2.graph.node if n.op_type == "Sub"]
        self.assertIn(len(sub1), {0, 2})
        self.assertEqual(len(sub2), 0)

        p1 = [n for n in onx1.graph.node if n.op_type == "MaxPool"]
        p2 = [n for n in onx2.graph.node if n.op_type == "MaxPool"]
        self.assertIn(len(p1), {2, 4})
        self.assertEqual(len(p2), 2, f"Mismatch number of MaxPool, {pretty_onnx(onx2)}")
        self.check_model_ort(onx2)

    @skipif_ci_windows("torch dynamo not supported on windows")
    @ignore_warnings((UserWarning, DeprecationWarning))
    @requires_torch("2.12")
    @requires_onnxscript()
    @requires_onnxruntime()
    def test_simple_export_pool_unused(self):
        from onnxruntime import InferenceSession

        model, input_tensor = return_module_cls_pool()
        names = export_utils(
            "test_simple_export_pool_unused", model, input_tensor, remove_unused=True
        )
        x = input_tensor.numpy()
        results = []
        for name in names:
            ref = InferenceSession(name, providers=["CPUExecutionProvider"])
            results.append(ref.run(None, {"input": x})[0])
        self.assertEqualArray(results[0], results[1])

    @requires_onnxruntime()
    @skipif_ci_windows("torch dynamo not supported on windows")
    @ignore_warnings((UserWarning, DeprecationWarning))
    @requires_torch("2.12")
    def test_constant_folding(self):
        model, input_tensor = return_module_cls_pool()
        onx1 = to_onnx(
            model,
            (input_tensor,),
            target_opset=21,
            input_names=["input"],
            options=OptimizationOptions(constant_folding=False, patterns=[]),
        )
        self.assertGreater(
            len(onx1.graph.node),
            5,
            msg=f"Mismath number of node {len(onx1.graph.node)}, {pretty_onnx(onx1)}",
        )
        self.assertEqual(len(onx1.graph.input), 1)
        self.assertEqual(len(onx1.graph.output), 1)
        with open("dummy.onnx", "wb") as f:
            f.write(onx1.SerializeToString())
        onx2 = to_onnx(
            model,
            (input_tensor,),
            target_opset=21,
            input_names=["input"],
            options=OptimizationOptions(constant_folding=True, patterns=None),
        )
        self.assertGreater(len(onx2.graph.node), 5)
        self.assertGreaterOrEqual(len(onx1.graph.node), len(onx2.graph.node))
        self.assertEqual(len(onx2.graph.input), 1)
        self.assertEqual(len(onx2.graph.output), 1)

        p1 = [n for n in onx1.graph.node if n.op_type == "Identity"]
        p2 = [n for n in onx2.graph.node if n.op_type == "Identity"]
        self.assertEqual(len(p1), 0)
        self.assertEqual(len(p2), 0)

        p1 = [n for n in onx1.graph.node if n.op_type == "MaxPool"]
        p2 = [n for n in onx2.graph.node if n.op_type == "MaxPool"]
        self.assertEqual(len(p1), 2)
        self.assertEqual(len(p2), 2, f"Mismatch number of MaxPool, {pretty_onnx(onx2)}")
        self.check_model_ort(onx2)

        p1 = [n for n in onx1.graph.node if n.op_type == "Transpose"]
        p2 = [n for n in onx2.graph.node if n.op_type == "Transpose"]
        self.assertEqual(len(p1), 3, f"Mismatch Transpose\n{pretty_onnx(onx1)}")
        self.assertEqual(len(p2), 0, f"Mismatch Transpose\n{pretty_onnx(onx2)}")
        self.check_model_ort(onx2)

    @skipif_ci_windows("torch dynamo not supported on windows")
    @ignore_warnings((UserWarning, DeprecationWarning))
    @requires_torch("2.12")
    @requires_onnxscript()
    @hide_stdout()
    @requires_onnxruntime()
    def test_simple_export_pool_constant_folding(self):
        from onnxruntime import InferenceSession

        model, input_tensor = return_module_cls_pool()
        names = export_utils(
            "test_simple_export_pool_unused_noopt",
            model,
            input_tensor,
            remove_unused=True,
            constant_folding=True,
        )
        onx1 = onnx.load(names[-1])
        names, out, _ = self.capture(
            lambda: export_utils(
                "test_simple_export_pool_unused_opt",
                model,
                input_tensor,
                remove_unused=True,
                constant_folding=True,
                verbose=1,
            )
        )
        self.assertIn("[GraphBuilder", out)
        onx2 = onnx.load(names[-1])
        for att in ["node", "initializer"]:
            v1 = getattr(onx1.graph, att)
            v2 = getattr(onx2.graph, att)
            self.assertEqual(len(v1), len(v2))
        x = input_tensor.numpy()
        results = []
        for name in names:
            ref = InferenceSession(name, providers=["CPUExecutionProvider"])
            results.append(ref.run(None, {"input": x})[0])
        self.assertEqualArray(results[0], results[1])

    @skipif_ci_windows("torch dynamo not supported on windows")
    def test_dispatcher_function(self):
        import torch

        T = str

        class NotFoundUTError(Exception):
            pass

        def aten_celu(g, sts, outputs, x: T, alpha=1.0, inplace=False) -> T:
            assert not inplace, f"not implemented if inplace=True{g.get_debug_msg()}"
            raise NotFoundUTError("not implemented")

        class Neuron(torch.nn.Module):
            def __init__(self, n_dims: int, n_targets: int):
                super().__init__()
                self.linear = torch.nn.Linear(n_dims, n_targets)

            def forward(self, x):
                return torch.celu(self.linear(x))

        x = torch.rand(5, 3)
        model = Neuron(3, 1)

        dispatcher = Dispatcher({"aten::celu": aten_celu}, verbose=4)

        s = StringIO()
        with contextlib.redirect_stdout(s):
            self.assertRaise(
                lambda: to_onnx(
                    model, (x,), target_opset=21, input_names=["x"], dispatcher=dispatcher
                ),
                NotFoundUTError,
            )
        self.assertIn("[Dispatcher.find_function]", s.getvalue())

    @skipif_ci_windows("torch dynamo not supported on windows")
    def test_dispatcher_method(self):
        import torch

        T = str

        class NotFoundUTError(Exception):
            pass

        def aten_celu(g, sts, outputs, x: T, alpha=1.0, inplace=False) -> T:
            assert not inplace, f"not implemented if inplace=True{g.get_debug_msg()}"
            raise NotFoundUTError("not implemented")

        class Neuron(torch.nn.Module):
            def __init__(self, n_dims: int, n_targets: int):
                super().__init__()
                self.linear = torch.nn.Linear(n_dims, n_targets)

            def forward(self, x):
                return torch.celu(self.linear(x))

        x = torch.rand(5, 3)
        model = Neuron(3, 1)

        dispatcher = Dispatcher({"aten::celu": aten_celu}, verbose=4)

        s = StringIO()
        with contextlib.redirect_stdout(s):
            self.assertRaise(
                lambda: to_onnx(
                    model, (x,), target_opset=21, input_names=["x"], dispatcher=dispatcher
                ),
                NotFoundUTError,
            )
        self.assertIn("[Dispatcher.find_function]", s.getvalue())

    def test_batch_norm_2d(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self, training, affine, track_running_stats):
                super().__init__()
                self.bn1 = torch.nn.BatchNorm2d(
                    3, affine=affine, track_running_stats=track_running_stats
                )
                self.bn1.training = training

            def forward(self, x):
                return -self.bn1(-x)

        for train, affine, track in itertools.product(
            [False, True], [False, True], [False, True]
        ):
            with self.subTest(train=train, affine=affine, track=track):
                model = Model(train, affine, track)
                x = torch.randn(1, 3, 224, 224)
                expected = model(x)
                self.assertIsInstance(expected, torch.Tensor)
                ep = torch.export.export(model, (x,))
                got = ep.module()(x)
                self.assertEqualArray(expected, got)

        for train, affine, track in itertools.product(
            [False, True], [False, True], [False, True]
        ):
            with self.subTest(train=train, affine=affine, track=track):
                model = Model(train, affine, track).eval()
                x = torch.randn(1, 3, 224, 224)
                expected = model(x)
                self.assertIsInstance(expected, torch.Tensor)
                ep = torch.export.export(model, (x,))
                got = ep.module()(x)
                self.assertEqualArray(expected, got)

    def test_mobilenet_v2(self):
        import torch
        from torchvision import models

        model = models.mobilenet_v2(weights=None).eval()
        x = torch.randn(1, 3, 224, 224)
        expected = model(x)
        ep = torch.export.export(model, (x,))
        got = ep.module()(x)
        torch.testing.assert_close(expected, got)
        self.assertEqualArray(expected, got)

    @requires_torch()
    @ignore_warnings((UserWarning, DeprecationWarning))
    def test_com_microsoft_opset_triggers_ort_optimizations(self):
        """When target_opset includes 'com.microsoft', ort optimizations are auto-enabled."""
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        x = torch.randn(2, 3)
        y = torch.randn(2, 3)

        # No explicit options — 'com.microsoft' in target_opset should trigger
        # OptimizationOptions(patterns="default+onnxruntime") automatically.
        onx = to_onnx(
            Model(), (x, y), target_opset={"": 22, "com.microsoft": 1}, return_builder=True
        )
        builder_ort = onx.builder
        self.assertEqual(builder_ort.optimization_options.patterns, "default+onnxruntime")

        # Default opset (integer) should use the standard default patterns.
        onx2 = to_onnx(Model(), (x, y), target_opset=22, return_builder=True)
        builder_default = onx2.builder
        self.assertIsNone(builder_default.optimization_options.patterns)

    @requires_torch()
    @ignore_warnings((UserWarning, DeprecationWarning))
    def test_com_microsoft_opset_does_not_override_explicit_options(self):
        """Explicit options must not be overridden when target_opset includes 'com.microsoft'."""
        import torch

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        x = torch.randn(2, 3)
        y = torch.randn(2, 3)

        explicit_options = OptimizationOptions(patterns="default")
        onx = to_onnx(
            Model(),
            (x, y),
            target_opset={"": 22, "com.microsoft": 1},
            options=explicit_options,
            return_builder=True,
        )
        self.assertIs(
            onx.builder.optimization_options,
            explicit_options,
            "Explicit options should not be replaced by the auto-detected ort options",
        )

    @requires_torch()
    @ignore_warnings((UserWarning, DeprecationWarning))
    def test_check_model_weights_match(self):
        """check_model_weights returns 'match' for a simple linear model."""
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 3, bias=True)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        x = torch.randn(2, 4)
        onx = to_onnx(model, (x,), target_opset=21, optimize=False)
        results = check_model_weights(model, onx)
        by_name = {name: (status, orig_shape) for name, status, orig_shape in results}
        self.assertIn("linear.weight", by_name)
        self.assertIn("linear.bias", by_name)
        # Without optimization the shapes should be identical.
        self.assertEqual(by_name["linear.weight"][0], "match")
        self.assertEqual(by_name["linear.bias"][0], "match")
        # Results must also be stored in the model metadata_props.
        meta = {p.key: p.value for p in onx.metadata_props}
        self.assertNotIn("check_model_weights", meta)
        for init in onx.graph.initializer:
            meta = {p.key: p.value for p in init.metadata_props}
            self.assertIn("status", meta)

    @requires_torch()
    @ignore_warnings((UserWarning, DeprecationWarning))
    def test_check_model_weights_transposed(self):
        """check_model_weights detects a transposed initializer."""
        import onnx_light.onnx.helper as oh
        from onnx_light.onnx import TensorProto
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 3, bias=False)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        x = torch.randn(2, 4)
        onx = to_onnx(model, (x,), target_opset=21, optimize=False)

        # Manually transpose the initializer to simulate a folded Transpose node.
        weight = dict(model.named_parameters())["linear.weight"].detach().numpy()
        transposed = weight.T  # shape (4, 3) instead of (3, 4)
        new_inits = []
        for init in onx.graph.initializer:
            if init.name == "linear.weight":
                t = oh.make_tensor(
                    "linear.weight",
                    TensorProto.FLOAT,
                    list(transposed.shape),
                    transposed.flatten().tolist(),
                )
                new_inits.append(t)
            else:
                new_inits.append(init)
        del onx.graph.initializer[:]
        onx.graph.initializer.extend(new_inits)

        results = check_model_weights(model, onx)
        by_name = {name: status for name, status, _ in results}
        self.assertEqual(by_name["linear.weight"], "transposed")

    @requires_torch()
    @ignore_warnings((UserWarning, DeprecationWarning))
    def test_check_model_weights_unknown(self):
        """check_model_weights flags an initializer whose name is not in the model."""
        import numpy as np
        import onnx_light.onnx.helper as oh
        from onnx_light.onnx import TensorProto
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 3, bias=False)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        x = torch.randn(2, 4)
        onx = to_onnx(model, (x,), target_opset=21, optimize=False)

        # Rename the initializer to something not in the model.
        extra = oh.make_tensor(
            "some_unknown_weight",
            TensorProto.FLOAT,
            [2, 2],
            np.zeros((2, 2), dtype=np.float32).flatten().tolist(),
        )
        onx.graph.initializer.append(extra)

        results = check_model_weights(model, onx)
        by_name = {name: status for name, status, _ in results}
        self.assertNotIn("some_unknown_weight", by_name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
